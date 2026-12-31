# -*- coding: utf-8 -*-
"""
快層分層（model.yaml 的 fast_splits、experiments_fast）：設定解析、切點、分層欄位、把分層登記成 feel_trainer 的 split。

  切點兩種：
  - 固定（沒有 window_hours）：訓練期間決策點的 w_cap 加權分位數（累積權重第一次 ≥ q 的值），整個期間都用同一組；
    重複的切點（離散欄位，例如下注額檔位）只留一個。群名帶範圍，例如「注額≤1.8」「注額1.8–6」「注額>6」。
  - 浮動（window_hours）：每 update_minutes 分鐘一個時點 h（UTC），切點 = [h − window_hours, h) 內全體決策點的分位數
    （不加權；累積比例第一次 ≥ q 的值）；時點 h 到下一個時點之間的決策點用 h 的切點，只用到它之前的資料。
    群名只寫高低，例如「注額低」「注額中」「注額高」。窗口內沒有資料 → 缺值。
  - 分層：x ≤ 切點1 → 第一層；切點1 < x ≤ 切點2 → 第二層；… x > 最後一個切點 → 最後一層；缺值 → 「缺值」（不建模）。
  - 登記：在執行期把分層加進 feel_trainer.modeling.model 的 SPLIT_SEGMENTS／SEG_TO_TAG（不改 feel_trainer 的檔案），
    讓 fit_split 照原本的方式「各層各建一棵樹」。分層欄位 SEG_fast_{名稱} 只附加在記憶體中的 DataFrame，dataset 不動。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from feel_trainer.modeling import model as fm

SEG_PREFIX = "SEG_fast_"            # 記憶體中附加的分層欄位
PSEUDO_TAG_PREFIX = "FT_"           # SEG_TO_TAG 需要對應一個 TAG_ 欄位；用 X 裡不會出現的名稱，分層欄位就不會被當成「群內為常數」移出 X
MISSING = "缺值"
MONEY = {"SY_bet", "SY_balance", "SY_first_balance"}   # 金額欄位：原始值 = 實際金額 × 100
UNITS = {"raw": "（×100）", "php": " PHP"}               # 金額的顯示單位：raw = 原始值（預設）、php = ÷100
LEVELS = {1: ["低", "高"], 2: ["低", "中", "高"]}
WEIGHT = "w_cap"
TIME = "spin_ts"
DEFAULT_UPDATE_MINUTES = 10


class FastTagError(ValueError):
    """model.yaml 的 fast_splits／experiments_fast 不合法。"""


def parse(mcfg: dict) -> dict:
    """model.yaml 的 fast_splits、experiments_fast → {splits: {名稱: {column, quantiles, label, window_hours, update_minutes}},
    experiments: [{split, tags}]}；不合法 → FastTagError。window_hours 為 None = 固定切點。"""
    splits, errors = {}, []
    for name, spec in (mcfg.get("fast_splits") or {}).items():
        name = str(name)
        col, qs = spec.get("column"), [float(q) for q in spec.get("quantiles") or []]
        if name in fm.SPLIT_SEGMENTS and fm.SPLIT_SEGMENTS[name] != SEG_PREFIX + name:
            errors.append(f"{name}：和 feel_trainer 原本的 split 同名")
        if col not in mcfg["fast"]:
            errors.append(f"{name}：column {col} 不是 model.yaml fast 列出的快層欄位")
        if not qs or any(not 0 < q < 1 for q in qs) or qs != sorted(set(qs)):
            errors.append(f"{name}：quantiles 要是遞增、介於 0 與 1 之間的數，收到 {spec.get('quantiles')}")
        window = spec.get("window_hours")
        update = None
        if window is not None:
            window, update = float(window), int(spec.get("update_minutes", DEFAULT_UPDATE_MINUTES))
            if window <= 0 or update <= 0 or 1440 % update:
                errors.append(f"{name}：window_hours 要 > 0，update_minutes 要能整除一天（收到 {window}、{update}）")
        splits[name] = {"column": col, "quantiles": qs, "label": str(spec.get("label") or col),
                        "window_hours": window, "update_minutes": update}
    experiments = [{"split": str(e["split"]), "tags": str(e["tags"])} for e in mcfg.get("experiments_fast") or []]
    for e in experiments:
        if e["split"] != "all" and e["split"] not in splits:
            errors.append(f"experiments_fast {e}：split 只能是 all 或 fast_splits 的名稱")
        if e["tags"] not in mcfg["tags"]:
            errors.append(f"experiments_fast {e}：tags 只能是 {list(mcfg['tags'])}")
    if not experiments:
        errors.append("experiments_fast 是空的")
    if errors:
        raise FastTagError("model.yaml 的 fast_splits／experiments_fast 不合法：" + "；".join(errors))
    return {"splits": splits, "experiments": experiments}


def is_rolling(spec: dict) -> bool:
    return spec.get("window_hours") is not None


def register(splits: dict) -> None:
    """把分層登記成 feel_trainer 的 split（只在這個行程有效）。"""
    for name in splits:
        fm.SPLIT_SEGMENTS[name] = SEG_PREFIX + name
        fm.SEG_TO_TAG[SEG_PREFIX + name] = PSEUDO_TAG_PREFIX + name


def model_config(mcfg: dict, ft: dict) -> dict:
    """給 fit_split／evaluate／summary 用的設定：同 model.yaml，但實驗清單換成 experiments_fast。"""
    return {**mcfg, "experiments": ft["experiments"]}


def weighted_quantiles(x: np.ndarray, w: np.ndarray, qs: list[float]) -> list[float]:
    """累積權重第一次 ≥ q 的 x（同一個值的權重一起算）。"""
    keep = ~np.isnan(x)
    x, w = x[keep], w[keep]
    order = np.argsort(x, kind="stable")
    x, c = x[order], np.cumsum(w[order]) / w.sum()
    return [float(x[min(np.searchsorted(c, q - 1e-12), len(x) - 1)]) for q in qs]


def fmt(v: float, money: bool, unit: str = "raw") -> str:
    """顯示用的數字：金額欄位在 unit = php 時 ÷100，其他照原始值。"""
    v = v / 100 if money and unit == "php" else v
    return f"{v:,.2f}".rstrip("0").rstrip(".")


def tier_labels(label: str, cuts: list[float], money: bool, unit: str = "raw") -> list[str]:
    """固定切點的群名：原始值「注額≤180」「注額180–600」「注額>600」；unit = php 時「注額≤1.8」…。"""
    t = [fmt(c, money, unit) for c in cuts]
    out = [f"{label}≤{t[0]}"]
    out += [f"{label}{t[i - 1]}–{t[i]}" for i in range(1, len(t))]
    out.append(f"{label}>{t[-1]}")
    return out


def rolling_labels(label: str, n_cuts: int) -> list[str]:
    """浮動切點的群名：「注額低」「注額中」「注額高」。"""
    return [f"{label}{lv}" for lv in LEVELS.get(n_cuts, [f"第{i + 1}層" for i in range(n_cuts + 1)])]


def _grid_key(spec: dict) -> tuple:
    return spec["column"], spec["window_hours"], spec["update_minutes"]


def rolling_table(history: pd.DataFrame, column: str, qs: list[float], window_hours: float, update_minutes: int,
                  start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """每 update_minutes 一個時點 h（UTC，含 start 到 end）：n = [h − window, h) 內的決策點數、q{q} = 該窗口的分位數（不加權）。"""
    t = history[TIME].dt.tz_convert("UTC").dt.tz_localize(None).to_numpy().astype("datetime64[ns]").astype("int64")
    order = np.argsort(t, kind="stable")
    t_ns = t[order]
    v = history[column].to_numpy(dtype=float)[order]
    grid = pd.date_range(start.floor(f"{update_minutes}min"), end, freq=f"{update_minutes}min")
    hi = np.searchsorted(t_ns, grid.asi8, "left")
    lo = np.searchsorted(t_ns, grid.asi8 - int(window_hours * 3600 * 10**9), "left")
    rows = []
    for a, b in zip(lo, hi):
        x = v[a:b]
        x = x[~np.isnan(x)]
        rows.append([len(x), *(np.quantile(x, qs, method="inverted_cdf") if len(x) else [np.nan] * len(qs))])
    return pd.DataFrame(rows, columns=["n", *[f"q{q:g}" for q in qs]], index=grid)


def compute_cuts(train: pd.DataFrame, splits: dict, history: pd.DataFrame | None = None,
                 span: tuple[pd.Timestamp, pd.Timestamp] | None = None, unit: str = "raw") -> tuple[dict, dict]:
    """（每個分層的切點與群名（可寫成 JSON）, 浮動切點的時間表 {名稱: DataFrame}）。
    固定切點用 train；浮動切點用 history（含訓練期間之前 window_hours 的決策點），時點涵蓋 span（UTC）。
    切點一律存原始值；unit 只決定群名與頁面上金額的寫法（raw = 原始值 ×100、php = ÷100）。"""
    if unit not in UNITS:
        raise FastTagError(f"金額單位只能是 {list(UNITS)}，收到 {unit}")
    out, tables, grids = {}, {}, {}
    for name, spec in splits.items():
        col, money = spec["column"], spec["column"] in MONEY
        if not is_rolling(spec):
            raw = weighted_quantiles(train[col].to_numpy(dtype=float), train[WEIGHT].to_numpy(dtype=float), spec["quantiles"])
            cuts = sorted(set(raw))
            out[name] = {**spec, "quantile_values": raw, "cuts": cuts, "merged_duplicates": len(cuts) < len(raw),
                         "labels": tier_labels(spec["label"], cuts, money, unit), "money": money, "unit": unit}
            continue
        if history is None or span is None:
            raise FastTagError(f"{name}：浮動切點需要訓練期間之前 {spec['window_hours']:g} 小時起的決策點（history）")
        key = _grid_key(spec)
        qs_all = sorted({q for s in splits.values() if is_rolling(s) and _grid_key(s) == key for q in s["quantiles"]})
        if key not in grids:
            grids[key] = rolling_table(history, col, qs_all, spec["window_hours"], spec["update_minutes"], *span)
        tab = grids[key][["n", *[f"q{q:g}" for q in spec["quantiles"]]]]
        tables[name] = tab
        full = tab[tab["n"] >= 0.5 * tab["n"].median()]          # 窗口資料完整的時點（期間首尾不足一個窗口的不列入摘要）
        summary = {f"q{q:g}": {k: float(f(full[f"q{q:g}"])) for k, f in
                               [("min", np.min), ("p10", lambda s: s.quantile(0.1)), ("median", np.median),
                                ("p90", lambda s: s.quantile(0.9)), ("max", np.max)]} for q in spec["quantiles"]}
        out[name] = {**spec, "labels": rolling_labels(spec["label"], len(spec["quantiles"])), "money": money, "unit": unit,
                     "rolling_summary": summary, "n_points": int(len(tab)), "window_n_median": float(tab["n"].median())}
    return out, tables


def assign(df: pd.DataFrame, spec: dict, table: pd.DataFrame | None = None) -> pd.Series:
    """每個決策點的群名（缺值 → 缺值）。浮動切點：決策點所在時段起點的切點（table）。"""
    x = df[spec["column"]].to_numpy(dtype=float)
    labels = spec["labels"]
    if table is None:
        cuts = [np.full(len(df), c) for c in spec["cuts"]]
    else:
        h = df[TIME].dt.tz_convert("UTC").dt.floor(f"{spec['update_minutes']}min")
        cuts = [table[f"q{q:g}"].reindex(h).to_numpy(dtype=float) for q in spec["quantiles"]]
    out = np.select([x <= c for c in cuts], labels[:-1], labels[-1]).astype(object)
    out[np.isnan(x) | np.isnan(np.column_stack(cuts)).any(axis=1)] = MISSING
    return pd.Series(out, index=df.index)


def attach(df: pd.DataFrame, cuts: dict, tables: dict | None = None) -> pd.DataFrame:
    """附加每個分層的 SEG_fast_{名稱} 欄位。"""
    tables = tables or {}
    return df.assign(**{SEG_PREFIX + name: assign(df, spec, tables.get(name)) for name, spec in cuts.items()})


def tier_table(df: pd.DataFrame, cuts: dict, tables: dict | None = None) -> dict:
    """每個分層、每一層的決策點數、加權佔比、加權流失率（群名依切點順序）。"""
    tables = tables or {}
    out = {}
    w, y = df[WEIGHT].to_numpy(dtype=float), df[fm.LABEL].to_numpy(dtype=float)
    for name, spec in cuts.items():
        g = assign(df, spec, tables.get(name)).to_numpy()
        rows = []
        for lab in [*spec["labels"], MISSING]:
            m = g == lab
            if not m.any():
                continue
            rows.append({"群": lab, "決策點": int(m.sum()), "佔比": float(w[m].sum() / w.sum()),
                         "流失率": float((w[m] * y[m]).sum() / w[m].sum())})
        out[name] = rows
    return out


COLUMN_WORD = {"SY_bet": "當手下注額", "SY_balance": "當手下注前餘額", "SY_first_balance": "session 起始餘額"}
QUANTILE_NAME = {0.25: "Q1", 0.5: "Q2", 0.75: "Q3"}


def deliver_spec(c: dict) -> tuple[dict, dict]:
    """交付用：固定切點的分層（fast_tags_cuts.json 的一筆）→（合成規則檔的設定 {column, cuts, labels, name}，
    報告的分群說明 {word, how, note, head, rows, flow_extra}）。浮動切點的切點隨時間變，不能合成固定的規則檔。"""
    if is_rolling(c):
        raise FastTagError("浮動切點的分層不能合成固定的規則檔（切點隨時間變）")
    col, cuts, labels = c["column"], [float(x) for x in c["cuts"]], list(c["labels"])
    word = COLUMN_WORD.get(col, col)
    t = [fmt(x, False) for x in cuts]                    # 規則檔與判斷方式一律用原始值
    conds = [f"{col} ≤ {t[0]}", *[f"{t[i - 1]} < {col} ≤ {t[i]}" for i in range(1, len(t))], f"{col} > {t[-1]}"]
    qn = "、".join(QUANTILE_NAME.get(q, f"P{q * 100:g}") for q in c["quantiles"])
    money = "（金額為原始值 ×100）" if c.get("money") else ""
    note = (f"切點 = 訓練期間決策點{word}的 w_cap 加權分位數（{qn}）：{'、'.join(t)}{money}。"
            f"規則檔把各群的樹合成一棵，根節點直接判斷 {col}，後端只要傳特徵。"
            + ("BUY 手照當手下注額分層。" if col == "SY_bet" else ""))
    info = {"word": word, "how": f"依{word}分 {len(labels)} 群（{'、'.join(labels)}），各長一棵樹", "note": note,
            "head": ["本報告的群", "判斷方式（規則檔的根節點）", "規則"],
            "rows": [[lab, cond, "建模"] for lab, cond in zip(labels, conds)], "flow_extra": f"並依{word}分層"}
    return {"column": col, "cuts": cuts, "labels": labels, "name": f"{c['label']}分層"}, info
