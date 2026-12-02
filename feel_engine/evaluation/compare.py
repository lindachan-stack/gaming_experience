# -*- coding: utf-8 -*-
"""
決策樹的實驗比較（跨實驗 = split × tags）→ output/{run}/summary.json：AUC ＋ 信心分數。

- 讀 run 產生的 output/{run}/model/{split}/tag_{tags}/valid_predictions.parquet；
  排序依 model.yaml 的 experiments，清單外的結果附在最後並標示。
- 共同樣本：每個實驗都有預測的驗證期間決策點（value 只建模低／中／高時，共同樣本就是這三群），在同一批決策點上比較。
- AUC 以 w_cap 加權；95% 區間與「與基準（split = all、TAG_ = 無）差」用玩家層級 Poisson(1) bootstrap，
  所有實驗共用同一組重抽權重；差的區間不含 0 才寫「較佳／較差」，否則「無顯著差異」（SPEC 8.2）。
- 信心分數（evaluate 之後才有）：共同樣本中（維持現狀的葉子不計入），落在信心高／中／低／無法比較葉子的決策點佔比
  （w_cap 加權），分數 = 100 × (高佔比 + 0.5 × 中佔比)；原始葉子與合併後各算一次（CONF_POINTS）。
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from feel_engine.paths import RunPaths

log = logging.getLogger("feel_engine.evaluation.compare")

PLAYER = "member_account"
KEY = [PLAYER, "spin_ts"]
BASELINE = ("all", "none")
CONF_POINTS = {"高": 1.0, "中": 0.5, "低": 0.0, "無法比較": 0.0}   # 信心分數的給分（依據見 SPEC 8.2）；維持現狀的葉子不計入
CONF_LEVELS = tuple(CONF_POINTS)


def tag_label(tags: str) -> str:
    return "無" if tags == "none" else tags.replace("_", "＋")


def exp_label(key: tuple[str, str]) -> str:
    return f"{key[0]}／{tag_label(key[1])}"


# ---------------------------------------------------------------------------
# 指標
# ---------------------------------------------------------------------------
def bucket_auc(score: np.ndarray, y: np.ndarray, w: np.ndarray, player: np.ndarray, reps: np.ndarray) -> np.ndarray:
    """加權 AUC（同分各給一半），每一欄 reps[:, r] 是一組玩家權重；回傳長度 = reps 欄數。

    先把 w × y、w × (1 − y) 依（預測值, 玩家）加總，再乘上玩家權重矩陣，一次算完所有重抽。
    """
    levels, k = np.unique(score, return_inverse=True)               # 由低到高
    n_players = reps.shape[0]
    pos = np.zeros((len(levels), n_players))
    neg = np.zeros((len(levels), n_players))
    np.add.at(pos, (k, player), w * y)
    np.add.at(neg, (k, player), w * (1 - y))
    P, N = pos @ reps, neg @ reps                                     # 每個預測值 × 每次重抽
    below = np.cumsum(N, axis=0) - N
    num = (P * (below + 0.5 * N)).sum(axis=0)
    den = P.sum(axis=0) * N.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)


def verdict(lo: float, hi: float) -> str:
    if np.isnan(lo) or np.isnan(hi):
        return "—"
    return "較佳" if lo > 0 else ("較差" if hi < 0 else "無顯著差異")


# ---------------------------------------------------------------------------
# 讀取、比較
# ---------------------------------------------------------------------------
def load_predictions(rp: RunPaths, order: list[tuple[str, str]]) -> dict[tuple[str, str], pd.DataFrame]:
    """依實驗清單排序；清單外但已跑過的結果附在最後（_listed = False）。"""
    found = {}
    for path in (rp.output_dir / "model").glob("*/tag_*/valid_predictions.parquet"):
        key = (path.parent.parent.name, path.parent.name.removeprefix("tag_"))
        found[key] = pd.read_parquet(path).assign(_listed=key in order)
    rank = {k: i for i, k in enumerate(order)}
    return dict(sorted(found.items(), key=lambda kv: (rank.get(kv[0], len(rank)), kv[0])))


def common_keys(preds: dict[tuple[str, str], pd.DataFrame]) -> pd.MultiIndex:
    """共同樣本：每個實驗都有預測的驗證期間決策點（KEY）。"""
    common = None
    for df in preds.values():
        idx = pd.MultiIndex.from_frame(df[KEY])
        common = idx if common is None else common.intersection(idx)
    return common.sort_values()


def compare_auc(preds: dict[tuple[str, str], pd.DataFrame], n_reps: int, seed: int) -> dict:
    """在共同樣本上算每個實驗的 AUC（95% 區間）與相對基準的差距。"""
    keys = list(preds)
    common = common_keys(preds)
    aligned = {k: df.set_index(KEY).loc[common] for k, df in preds.items()}
    first = aligned[keys[0]]
    y, w = first["y"].to_numpy(dtype=float), first["w"].to_numpy(dtype=float)
    player, players = pd.factorize(common.get_level_values(PLAYER))
    rng = np.random.default_rng(seed)
    reps = np.column_stack([np.ones(len(players)), rng.poisson(1.0, size=(len(players), n_reps))])
    auc = {k: bucket_auc(aligned[k]["p"].to_numpy(), y, w, player, reps) for k in keys}
    rows = []
    for i, k in enumerate(keys, 1):
        row = {"#": i, "split": k[0], "tags": k[1], "實驗": exp_label(k), "在清單": bool(preds[k]["_listed"].iloc[0]),
               "AUC": auc[k][0], "AUC_lo": np.nanpercentile(auc[k][1:], 2.5), "AUC_hi": np.nanpercentile(auc[k][1:], 97.5),
               "− 基準": np.nan, "− 基準_lo": np.nan, "− 基準_hi": np.nan, "判定": "基準" if k == BASELINE else "—"}
        if BASELINE in auc and k != BASELINE:
            d = auc[k] - auc[BASELINE]
            lo, hi = np.nanpercentile(d[1:], 2.5), np.nanpercentile(d[1:], 97.5)
            row.update({"− 基準": d[0], "− 基準_lo": lo, "− 基準_hi": hi, "判定": verdict(lo, hi)})
        rows.append(row)
    return {"metrics": pd.DataFrame(rows), "n_common": len(common), "n_players": len(players), "n_reps": n_reps,
            "common": common}


def confidence_summary(rows: pd.DataFrame, conf: dict) -> dict:
    """rows：某實驗在共同樣本上的預測（葉子、w）；conf：leaf_confidence.json。
    回傳 {orig／merged: {share: 高／中／低／無法比較的決策點佔比（w 加權，合計 1）, score: 0–100}}；找不到信心的葉子當無法比較。
    維持現狀（現行分派讓大家幾乎都是同一版本）的葉子不計入；全部都是維持現狀時 share 為空、score 為 NaN。"""
    w = rows["w"].to_numpy(dtype=float)
    views = {"orig": rows["葉子"].map(conf["orig"]),
             "merged": rows["葉子"].map(conf["merge_map"]).map(conf["merged"])}
    out = {}
    for view, level in views.items():
        level = level.fillna("無法比較").to_numpy()
        scored = np.isin(level, CONF_LEVELS)
        total = w[scored].sum()
        share = {lv: float(w[level == lv].sum() / total) if total > 0 else float("nan") for lv in CONF_LEVELS}
        out[view] = {"share": share,
                     "score": 100 * sum(CONF_POINTS[lv] * share[lv] for lv in CONF_LEVELS) if total > 0 else float("nan")}
    return out


def load_confidence(rp: RunPaths, key: tuple[str, str]) -> dict | None:
    """evaluate 寫的 leaf_confidence.json；比 valid_predictions.parquet 舊（run 之後還沒 evaluate）→ None。"""
    path, pred = rp.leaf_confidence(*key), rp.model_predictions(*key)
    if not path.exists() or path.stat().st_mtime < pred.stat().st_mtime:
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def summary_data(rp: RunPaths, cfg: dict, mcfg: dict) -> dict | None:
    """實驗比較的內容（summary.json）：每個實驗的 AUC 與區間、與基準的差與判定、信心分數；共同樣本大小、run 的期間。
    沒有任何 valid_predictions.parquet → None。"""
    order = [(e["split"], e["tags"]) for e in mcfg.get("experiments") or []]
    preds = load_predictions(rp, order)
    if not preds:
        return None
    res = compare_auc(preds, int(cfg["leaf_eval"]["bootstrap_reps"]), int(cfg["seed"]))
    m = res["metrics"]
    first = rp.tree_rules(*next(iter(preds)))
    rules = json.loads(first.read_text(encoding="utf-8")) if first.exists() else {}
    nan = lambda v: None if v != v else float(v)                    # noqa: E731
    experiments = []
    for r in m.to_dict(orient="records"):
        k = (r["split"], r["tags"])
        c = load_confidence(rp, k)
        experiments.append({
            "no": int(r["#"]), "split": r["split"], "tags": r["tags"], "label": r["實驗"], "listed": bool(r["在清單"]),
            "auc": float(r["AUC"]), "auc_lo": float(r["AUC_lo"]), "auc_hi": float(r["AUC_hi"]),
            "diff": nan(r["− 基準"]), "diff_lo": nan(r["− 基準_lo"]), "diff_hi": nan(r["− 基準_hi"]), "verdict": r["判定"],
            "conf": None if c is None else confidence_summary(preds[k].set_index(KEY).loc[res["common"]].reset_index(), c)})
    base = m.loc[(m["split"] == BASELINE[0]) & (m["tags"] == BASELINE[1]), "AUC"]
    keys = ("agent_code", "currency", "game_id", "train_start", "train_end", "valid_start", "valid_end")
    return {"experiments": experiments, "missing": [exp_label(k) for k in order if k not in preds],
            "baseline_auc": float(base.iloc[0]) if len(base) else None,
            "n_common": int(res["n_common"]), "n_players": int(res["n_players"]), "n_reps": int(res["n_reps"]),
            "run": {k: rules[k] for k in keys if k in rules}}


def write_summary(rp: RunPaths, cfg: dict, mcfg: dict) -> Path | None:
    """output/{run}/summary.json；沒有任何實驗的預測 → None。"""
    data = summary_data(rp, cfg, mcfg)
    if data is None:
        log.warning("沒有任何 valid_predictions.parquet，請先執行 run")
        return None
    rp.summary_json.parent.mkdir(parents=True, exist_ok=True)
    rp.summary_json.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    return rp.summary_json
