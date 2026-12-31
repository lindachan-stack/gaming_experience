# -*- coding: utf-8 -*-
"""
deliver 的規則檔（JSON，給後端實作）：決策樹（合併相近建議後）＋補位，葉子只有版本代號。

  來源   output/{run}/model/{split}/tag_{tags}/ 的 tree_rules.json（節點的 split = 完整精度門檻）、
         leaf_confidence.json（simple_nodes = 合併後的葉子節點、simple_best = 每片葉子的建議版本）、
         five_feelings[_2].json（placed 的 rules = 補位子規則的數值條件、after = 先補的版本）
  節點   問題 {id, feature, op: <=／>／==／!=, threshold | value, yes, no}（yes = sklearn 的左分支）；
         補位 {id, all: [條件…], yes, no}；葉子 {id, arm}（arm = null → 維持現行分派）；id = 在 nodes 中的位置
  補位   同一片葉子的多個補位依 after 由少到多串接：後補的只在前面沒拿走的決策點裡找（與 five.py 相同）
交付時每棵樹一個規則檔（split_by_tree）；走樹函式是固定的 pick_arm.py（只用標準函式庫，可一次載入多個規則檔）；
walk_rules 是同樣規則的批次版（驗證用）。
"""
from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd

from feel_trainer.modeling.model import NOT_MODELED, SEG_TO_TAG, SPLIT_SEGMENTS, TRAINED, numeric_cond
from feel_trainer.pipeline.data import BUY_BIT, FREE_BIT, MEDIUM_UPPER, SMALL_UPPER, TINY_UPPER

TIMEZONE = "America/New_York"
DECISION_TIMING = "每個 session 的第 0、20、40…手（session_spin_idx % 20 == 0）判斷一次，結果套用到接下來 20 手"
NODE_FORMAT = {
    "問題節點": "{id, feature, op, threshold | value, yes, no}：條件成立走 yes，否則走 no；op 為 <=、>（數值）或 ==、!=（類別）",
    "補位節點": "{id, all: [條件…], yes, no}：所有條件都成立走 yes（補位版本），否則走 no",
    "葉子": "{id, arm}：arm = 要發的版本代號；null = 維持現行分派",
    "id": "節點在 nodes 中的位置；從 root 開始走",
}
GROUP_TEXT = {
    "SEG_lifecycle": "上週生命週期標籤（決策週之前最新一筆週標籤，不含本週；無紀錄 → 新手）",
    "SEG_value": "上週價值等級（決策週之前最新一筆週標籤，不含本週）",
}
# 特徵定義（給後端照著算）：「今日」= 美東 0 點起、到當手之前的所有付費手；比率類今日首手是 0 ÷ 0 → 缺值
FEATURE_DOCS = {
    "GP_dailySpinCount": ("今日已玩付費手數", "今日到當手之前", "不含當手"),
    "GP_dailyRate_NO_WIN": ("今日未中（0 倍）的手數 ÷ 今日已玩手數", "今日到當手之前", "不含當手"),
    "GP_dailyRate_TINY_WIN": ("今日中獎 0–1 倍（不含 1）的手數比例", "今日到當手之前", "不含當手"),
    "GP_dailyRate_SMALL_WIN": ("今日中獎 1–7 倍（含 1、不含 7）的手數比例", "今日到當手之前", "不含當手"),
    "GP_dailyRate_MEDIUM_WIN": ("今日中獎 7–30 倍（含 7、不含 30）的手數比例", "今日到當手之前", "不含當手"),
    "GP_dailyRate_BIG_WIN": ("今日中獎 30 倍以上的手數比例", "今日到當手之前", "不含當手"),
    "GP_dailyRtp": ("今日 Σ贏分 ÷ Σ下注（現行版本分派依此切換）", "今日到當手之前", "不含當手"),
    "GP_dailyNoWin_x_spins": ("今日未中比例 × ln(1 ＋ 今日已玩手數)", "今日到當手之前", "不含當手"),
    "GP_dailyRate_FREE_GAME": ("今日含 FreeGame 的手數比例（game_mode 位元 2，含 BUY 手）", "今日到當手之前", "不含當手"),
    "SY_bet": ("當手下注額", "當手", "含當手"),
    "SY_isBuyFeature": ("當手是否購買特色（game_mode 位元 16）：1 = 是、0 = 否", "當手", "含當手"),
    "SY_balance": ("當手下注前餘額", "當手", "含當手"),
    "SY_balanceToBet": ("當手下注前餘額 ÷ 當手下注額（還能玩幾手）", "當手", "含當手"),
    "SY_first_balance": ("本 session 第一手下注前餘額（整個 session 固定）", "本 session 第一手", "—"),
    "NGP_dailyTotalWinToBet": ("今日 Σ贏分 ÷ 當手下注額", "今日到當手之前＋當手下注額", "含（分母是當手下注額）"),
    "TAG_lifecycle": ("上週生命週期標籤（決策週之前最新一筆週標籤）", "上週", "—"),
    "TAG_value_combined": ("上週價值等級（低／中／高；其他類別不等於任何一類）", "上週", "—"),
    "GP_noWinStreak": ("本 session 當手之前連續未中（0 倍）的手數", "本 session 到當手之前", "不含當手"),
    "GP_lastSpinGapSec": ("距上一個付費手的秒數（不因 session 歸零；上限 6 小時）", "上一手＋當手時間", "用當手時間"),
    "GP_lastBet": ("本 session 上一個非 BUY 手的下注額（session 第一手缺值）", "本 session 上一個非 BUY 手", "不含當手"),
    "GP_dailyPeakBalance": ("今日最高餘額：今日當手之前各手下注前與開獎後餘額的最高值（今日首手缺值）", "今日到當手之前", "不含當手"),
    "GP_dailyLowBalance": ("今日最低餘額：今日當手之前各手下注前與開獎後餘額的最低值（今日首手缺值）", "今日到當手之前", "不含當手"),
    "GP_dailyMaxMultiplier": ("今日最大倍數：今日當手之前各手 贏分 ÷ 下注額 的最大值（含 BUY 手；今日首手缺值）", "今日到當手之前", "不含當手"),
    "GP_dailyBetMax": ("今日最大注額：今日當手之前非 BUY 手的最大下注額（還沒有非 BUY 手時缺值）", "今日到當手之前", "不含當手"),
    "GP_dailyBetUpCount": ("今日升注次數（非 BUY 手比前一個非 BUY 手的下注額高）", "今日到當手之前", "不含當手"),
    "GP_dailyBetDownCount": ("今日降注次數（非 BUY 手比前一個非 BUY 手的下注額低）", "今日到當手之前", "不含當手"),
    "SY_slotLevel": ("當手的玩家等級（等級表「玩家 × 等級」區間；等級表沒有的玩家缺值）", "當手時間", "用當手時間"),
    "TAG_bet_points": ("上週總下注額等級（週標籤表 `bet_points_tag`；無紀錄 → 無紀錄）", "上週", "—"),
    "TAG_avg_bet_points": ("上週平均下注額等級（週標籤表 `avg_bet_points_tag`；無紀錄 → 無紀錄）", "上週", "—"),
    "TAG_bet_counts": ("上週下注手數等級（週標籤表 `bet_counts_tag`；無紀錄 → 無紀錄）", "上週", "—"),
    "TAG_fund_level": ("上週資金水位（週標籤表 `fund_level_tag`；無紀錄 → 無紀錄）", "上週", "—"),
    "TAG_buy_feature": ("上週購買特色（週標籤表 `buy_feature_tag`；無紀錄 → 無紀錄）", "上週", "—"),
    "TAG_bet_intensity": ("上週下注強度（週標籤表 `bet_intensity_tag`；無紀錄 → 無紀錄）", "上週", "—"),
}

_T, _S, _M = (f"{x:g}" for x in (TINY_UPPER, SMALL_UPPER, MEDIUM_UPPER))
# 特徵公式（給應用者對應自己的欄位；原始欄位用下注紀錄 bet_records 的欄名，名詞定義見 build.py 的 feature_md；
# game_mode 與標籤兩列依使用者 12-02 手改的寫法）
FEATURE_FORMULAS = {
    "GP_dailySpinCount": "n",
    "GP_dailyRate_NO_WIN": "今日倍數 ≤ 0 的手數 ÷ n",
    "GP_dailyRate_TINY_WIN": f"今日 0 < 倍數 < {_T} 的手數 ÷ n",
    "GP_dailyRate_SMALL_WIN": f"今日 {_T} ≤ 倍數 < {_S} 的手數 ÷ n",
    "GP_dailyRate_MEDIUM_WIN": f"今日 {_S} ≤ 倍數 < {_M} 的手數 ÷ n",
    "GP_dailyRate_BIG_WIN": f"今日倍數 ≥ {_M} 的手數 ÷ n",
    "GP_dailyRtp": "今日 Σ一手贏分 ÷ 今日 Σ`bet_points`",
    "GP_dailyNoWin_x_spins": "`GP_dailyRate_NO_WIN` × ln(1 ＋ n)",
    "GP_dailyRate_FREE_GAME": f"今日 當`game_mode` 含 {FREE_BIT} 的手數 ÷ n",
    "SY_bet": "當手 `bet_points`",
    "SY_isBuyFeature": f"當手 `game_mode` 含 {BUY_BIT}",
    "SY_balance": "當手 `points`",
    "SY_balanceToBet": "當手 `points` ÷ 當手 `bet_points`",
    "SY_first_balance": "本 session 第一手的 `points`",
    "NGP_dailyTotalWinToBet": "今日 Σ一手贏分 ÷ 當手 `bet_points`",
    "TAG_lifecycle": "上週標籤的 `lifecycle_tag`；新手、一般、活躍、下滑、回流；無紀錄 = 新手",
    "TAG_value_combined": "上週標籤的 `value_combined_tag`；低／中／高",
    "GP_noWinStreak": "本 session 當手之前，從上一手往回數 `prize` = 0 的連續手數",
    "GP_lastSpinGapSec": "當手 `create_at` − 上一個付費手 `create_at`（秒），上限 21,600",
    "GP_lastBet": "本 session 上一個非 BUY 手的 `bet_points`",
    "GP_dailyPeakBalance": "今日當手之前各手 `points` 與 `last_points` 的最大值",
    "GP_dailyLowBalance": "今日當手之前各手 `points` 與 `last_points` 的最小值",
    "GP_dailyMaxMultiplier": "今日當手之前各手 一手贏分 ÷ `bet_points` 的最大值",
    "GP_dailyBetMax": "今日當手之前非 BUY 手 `bet_points` 的最大值",
    "GP_dailyBetUpCount": "今日之前，非 BUY 手 `bet_points` ＞ 前一個非 BUY 手的次數",
    "GP_dailyBetDownCount": "今日之前，非 BUY 手 `bet_points` ＜ 前一個非 BUY 手的次數",
    "SY_slotLevel": "等級表中最後出現時間 ≥ 當手 `create_at` 的最低等級；都早於當手 → 最高等級",
    "TAG_bet_points": "上週標籤的 `bet_points_tag`；無紀錄 = 無紀錄",
    "TAG_avg_bet_points": "上週標籤的 `avg_bet_points_tag`；無紀錄 = 無紀錄",
    "TAG_bet_counts": "上週標籤的 `bet_counts_tag`；無紀錄 = 無紀錄",
    "TAG_fund_level": "上週標籤的 `fund_level_tag`；無紀錄 = 無紀錄",
    "TAG_buy_feature": "上週標籤的 `buy_feature_tag`；無紀錄 = 無紀錄",
    "TAG_bet_intensity": "上週標籤的 `bet_intensity_tag`；無紀錄 = 無紀錄",
}

# 每個特徵用到的 bet_records 欄位（說明檔的「bet_records 欄位」欄；玩家一律以 member_account 區分，不逐列寫）
_DAY, _WIN = "`create_at`、`bet_points`", "`create_at`、`bet_points`、`prize`"
_TAG = "`create_at`（決定是哪一週；標籤取自週標籤表）"
FEATURE_SOURCES = {
    "GP_dailySpinCount": _DAY,
    "GP_dailyRate_NO_WIN": _WIN,
    "GP_dailyRate_TINY_WIN": _WIN,
    "GP_dailyRate_SMALL_WIN": _WIN,
    "GP_dailyRate_MEDIUM_WIN": _WIN,
    "GP_dailyRate_BIG_WIN": _WIN,
    "GP_dailyRtp": _WIN,
    "GP_dailyNoWin_x_spins": _WIN,
    "GP_dailyRate_FREE_GAME": "`create_at`、`bet_points`、`game_mode`",
    "SY_bet": "`bet_points`",
    "SY_isBuyFeature": "`game_mode`",
    "SY_balance": "`points`",
    "SY_balanceToBet": "`points`、`bet_points`",
    "SY_first_balance": "`create_at`、`bet_points`、`points`",
    "NGP_dailyTotalWinToBet": _WIN,
    "TAG_lifecycle": _TAG,
    "TAG_value_combined": _TAG,
    "GP_noWinStreak": _WIN,
    "GP_lastSpinGapSec": "`create_at`、`bet_points`",
    "GP_lastBet": "`create_at`、`bet_points`、`game_mode`",
    "GP_dailyPeakBalance": "`create_at`、`bet_points`、`points`、`last_points`",
    "GP_dailyLowBalance": "`create_at`、`bet_points`、`points`、`last_points`",
    "GP_dailyMaxMultiplier": _WIN,
    "GP_dailyBetMax": "`create_at`、`bet_points`、`game_mode`",
    "GP_dailyBetUpCount": "`create_at`、`bet_points`、`game_mode`",
    "GP_dailyBetDownCount": "`create_at`、`bet_points`、`game_mode`",
    "SY_slotLevel": "`create_at`（等級取自玩家等級表）",
    "TAG_bet_points": _TAG,
    "TAG_avg_bet_points": _TAG,
    "TAG_bet_counts": _TAG,
    "TAG_fund_level": _TAG,
    "TAG_buy_feature": _TAG,
    "TAG_bet_intensity": _TAG,
}
AMOUNT_SCALE = 100                       # bet_records 的金額欄位 = 實際金額 × 100（沒有除回去）


def _sorted_fills(five: dict | None) -> dict[str, list[tuple[int, dict]]]:
    """葉子 → [(placed 的第幾筆, placed)]，依 after 由少到多（先補的在前）。"""
    out: dict[str, list[tuple[int, dict]]] = {}
    for i, p in enumerate((five or {}).get("placed") or []):
        out.setdefault(p["leaf"], []).append((i, p))
    return {leaf: sorted(ps, key=lambda ip: len(ip[1].get("after") or ())) for leaf, ps in out.items()}


def _tree_nodes(tree: dict, merged: dict[str, str], best: dict, fills: dict[str, list[tuple[int, dict]]]
                ) -> tuple[list[dict], dict[int, str], dict[int, int], dict[int, int]]:
    """一棵樹（tree_rules 的節點）→ 規則檔節點（前序編號）、葉子節點 → 合併後葉子名稱、補位葉子節點 → placed 序號、
    問題節點 → tree_rules 的原節點 id（報告的問句用）。"""
    orig = {n["id"]: n for n in tree["nodes"]}
    out: list[dict] = []
    leaf_of: dict[int, str] = {}
    fill_of: dict[int, int] = {}
    orig_of: dict[int, int] = {}

    def new(node: dict) -> dict:
        node = {"id": len(out), **node}
        out.append(node)
        return node

    def leaf(arm: str | None, name: str, fill: int | None = None) -> int:
        node = new({"arm": arm})
        leaf_of[node["id"]] = name
        if fill is not None:
            fill_of[node["id"]] = fill
        return node["id"]

    def chain(name: str, ps: list[tuple[int, dict]]) -> int:
        if not ps:
            return leaf(best[name]["arm"], name)
        (i, p), rest = ps[0], ps[1:]
        node = new({"all": [dict(c) for c in p["rules"]]})
        node["yes"] = leaf(p["version"], name, i)
        node["no"] = chain(name, rest)
        return node["id"]

    def emit(nid: int) -> int:
        if str(nid) in merged:
            return chain(merged[str(nid)], fills.get(merged[str(nid)], []))
        s = orig[nid]["split"]
        node = new(numeric_cond(s["kind"], s["source"], s["category"], "le", s["threshold"]))
        orig_of[node["id"]] = nid
        node["yes"] = emit(orig[nid]["left"])
        node["no"] = emit(orig[nid]["right"])
        return node["id"]

    emit(0)
    return out, leaf_of, fill_of, orig_of


def _features(trees: dict, labels: dict) -> dict[str, dict]:
    used: dict[str, str] = {}
    for t in trees.values():
        for n in t["nodes"]:
            for c in n.get("all") or ([n] if "op" in n else []):
                kind = "category" if c["op"] in ("==", "!=") else "numeric"
                used[c["feature"]] = "category" if used.get(c["feature"]) == "category" else kind
    out = {}
    for f, kind in used.items():
        doc = FEATURE_DOCS.get(f, (labels.get(f, f), "", ""))
        out[f] = {"type": kind, "名稱": labels.get(f, f), "定義": doc[0], "時間範圍": doc[1], "是否含當手": doc[2]}
    return out


def build_rule_file(tree_rules: dict, leaf_conf: dict, five: dict | None, *, exp_no: int, fill_label: str,
                    generated_at: str | None = None, prefix: str | None = None) -> tuple[dict, dict]:
    """prefix：實驗代號的前綴（reporter.cli 用 V2_、fast_tagger 用 V2_F → rule_set_id V2_F2_…、experiment.no "V2_F2"；
    None → exp5_…、5）。
    規則檔（dict）與對照 {leaf_of: {樹: {節點: 合併後葉子}}, fill_of: {樹: {節點: placed 序號}},
    orig_of: {樹: {問題節點: tree_rules 的原節點}}}（驗證與報告用）。"""
    split, tags = tree_rules["split"], tree_rules["tags"]
    seg = SPLIT_SEGMENTS[split]
    regroup = tree_rules.get("regroup") or {}
    fills = _sorted_fills(five)
    trees, leaf_of, fill_of, orig_of = {}, {}, {}, {}
    for name, tree in tree_rules["trees"].items():
        nodes, leaf_of[name], fill_of[name], orig_of[name] = _tree_nodes(
            tree, leaf_conf["simple_nodes"][name], leaf_conf["simple_best"], fills)
        trees[name] = {"root": 0, "nodes": nodes}
    if seg is None:
        group = {"column": None, "default_tree": "all"}
    else:
        groups = tree_rules["groups"]
        group = {"column": seg, "說明": GROUP_TEXT.get(seg, seg), "regroup": dict(regroup.get(SEG_TO_TAG[seg]) or {}),
                 "trees": {g["群"]: (g["樹"] if g["策略"] == TRAINED else "all") for g in groups if g["策略"] != NOT_MODELED},
                 "not_modeled": [g["群"] for g in groups if g["策略"] == NOT_MODELED]}
    features = _features(trees, tree_rules.get("labels") or {})
    p = tree_rules["params"]
    period = lambda a, b, text: {"start": tree_rules[a], "end": tree_rules[b], "timezone": TIMEZONE, "說明": text}  # noqa: E731
    rule_file = {
        "rule_set_id": f"{prefix or 'exp'}{exp_no}_{split}_{tags}_train{tree_rules['train_start'].replace('-', '')}-"
                       f"{tree_rules['train_end'].replace('-', '')}_valid{tree_rules['valid_start'].replace('-', '')}-"
                       f"{tree_rules['valid_end'].replace('-', '')}",
        "experiment": {"no": f"{prefix}{exp_no}" if prefix else exp_no, "split": split, "tags": tags},
        # 商戶／幣別／遊戲：欄位名稱同標籤表與注單（agent_code、currency、game_id）；只說明規則屬於哪裡，走樹不用
        "agent_code": tree_rules["agent_code"], "currency": tree_rules["currency"], "game_id": tree_rules["game_id"],
        "train_period": period("train_start", "train_end", "美東日期、含頭尾；用這段期間的決策點長出決策樹"),
        "valid_period": period("valid_start", "valid_end", "美東日期、含頭尾；用這段期間比較各版本留存、決定建議與補位"),
        "model": {"演算法": "sklearn DecisionTreeClassifier", "auc_valid": tree_rules.get("auc_valid"),
                  "run_at": tree_rules.get("run_at"), "model_config_sha": tree_rules.get("model_config_sha"),
                  "dataset_signature": tree_rules.get("dataset_signature"),
                  "params": {k: p[k] for k in ("max_depth", "min_samples_leaf", "min_impurity_decrease", "seed")}},
        "補位": fill_label,
        "generated_at": generated_at or datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "判斷時機": DECISION_TIMING,
        "group": group,
        "category_regroup": {f: dict(m) for f, m in regroup.items() if f in features},
        "missing": {"fill": (tree_rules.get("missing") or {}).get("fill", -1),
                    "說明": "數值特徵缺值（null、NaN；例如今日首手的比率類特徵 0 ÷ 0、分母為 0）一律以此值代入再比較"},
        "node_format": NODE_FORMAT,
        "features": features,
        "versions": sorted({n["arm"] for t in trees.values() for n in t["nodes"] if n.get("arm")}),
        "trees": trees,
    }
    return rule_file, {"leaf_of": leaf_of, "fill_of": fill_of, "orig_of": orig_of}


# ---------------------------------------------------------------------------
# 批次走樹（與 pick_arm 同樣的規則）
# ---------------------------------------------------------------------------
def _holds(rf: dict, cond: dict, frame: pd.DataFrame, rows: np.ndarray) -> np.ndarray:
    f, op = cond["feature"], cond["op"]
    raw = frame[f].to_numpy()[rows]
    if op in ("is_null", "not_null"):
        miss = pd.isna(raw)
        return miss if op == "is_null" else ~miss
    if rf["features"][f]["type"] == "category":
        mapping = rf.get("category_regroup", {}).get(f, {})
        v = np.array([None if pd.isna(x) else mapping.get(str(x), str(x)) for x in raw], dtype=object)
        return (v == cond["value"]) if op == "==" else (v != cond["value"])
    v = pd.to_numeric(pd.Series(raw), errors="coerce").to_numpy(dtype=float)
    v = np.where(np.isnan(v), float(rf["missing"]["fill"]), v)
    return v <= cond["threshold"] if op == "<=" else v > cond["threshold"]


def tree_names(rf: dict, frame: pd.DataFrame) -> np.ndarray:
    """每列要走的樹（None = 不套用規則）。"""
    g = rf["group"]
    if g.get("column") is None:
        return np.full(len(frame), g.get("default_tree"), dtype=object)
    groups = frame[g["column"]].astype(object).to_numpy()
    reg, trees = g.get("regroup", {}), g["trees"]
    return np.array([None if pd.isna(x) else trees.get(reg.get(str(x), str(x))) for x in groups], dtype=object)


def walk_rules(rf: dict, frame: pd.DataFrame) -> pd.DataFrame:
    """每列：樹、葉子節點 id（不套用規則 = -1）、版本代號（None = 維持現行分派）；索引同 frame。"""
    tree = tree_names(rf, frame)
    node = np.full(len(frame), -1, dtype=int)
    arm = np.full(len(frame), None, dtype=object)
    for name, t in rf["trees"].items():
        stack = [(t["root"], np.flatnonzero(tree == name))]
        while stack:
            nid, rows = stack.pop()
            if not len(rows):
                continue
            n = t["nodes"][nid]
            if "arm" in n:
                node[rows], arm[rows] = nid, n["arm"]
                continue
            ok = np.ones(len(rows), dtype=bool)
            for c in n.get("all") or [n]:
                ok &= _holds(rf, c, frame, rows)
            stack += [(n["yes"], rows[ok]), (n["no"], rows[~ok])]
    return pd.DataFrame({"tree": tree, "node": node, "arm": arm}, index=frame.index)


def merge_tiers(rf: dict, *, column: str, cuts: list[float], labels: list[str], name: str) -> dict:
    """快層分層（固定切點）的規則檔合成一棵樹：根節點直接判斷分層欄位（column ≤ 切點1 → 第一層的樹 …，
    > 最後一個切點 → 最後一層的樹），後端只傳特徵、不用傳群（group.column = null）。labels[i] = 第 i 層的群名，
    依 rf["group"]["trees"] 找到該層的樹。缺值以 missing.fill 代入（同其他數值特徵）。"""
    if len(labels) != len(cuts) + 1:
        raise ValueError(f"分層 {len(labels)} 層、切點 {len(cuts)} 個，對不上")
    tree_of = rf["group"]["trees"]
    nodes: list[dict] = [{} for _ in cuts]                 # 先留分層節點的位置（id 0…）
    roots = []
    for lab in labels:
        sub, base = rf["trees"][tree_of[lab]]["nodes"], len(nodes)
        roots.append(base + rf["trees"][tree_of[lab]]["root"])
        for n in sub:
            m = {**n, "id": n["id"] + base}
            if "yes" in m:
                m.update(yes=n["yes"] + base, no=n["no"] + base)
            nodes.append(m)
    for i, c in enumerate(cuts):                          # 第 i 個切點：是 → 第 i 層；否 → 下一個切點（最後一個 → 最後一層）
        nodes[i] = {"id": i, "feature": column, "op": "<=", "threshold": float(c), "yes": roots[i],
                    "no": i + 1 if i + 1 < len(cuts) else roots[-1]}
    trees = {name: {"root": 0, "nodes": nodes}}
    labels_of = {column: FEATURE_DOCS.get(column, (column,))[0], **{f: v["名稱"] for f, v in rf["features"].items()}}
    used = {c["feature"] for n in nodes for c in (n.get("all") or ([n] if "op" in n else []))}
    new = {"group": {"column": None, "default_tree": name},
           "category_regroup": {f: m for f, m in (rf.get("category_regroup") or {}).items() if f in used},
           "features": _features(trees, labels_of),
           "versions": sorted({n["arm"] for n in nodes if n.get("arm")}), "trees": trees}
    return {k: new.get(k, v) for k, v in rf.items()}                # 欄位順序同原本的規則檔


def split_by_tree(rf: dict) -> dict[str, dict]:
    """整個實驗的規則檔 → 每棵樹一個規則檔：只留這棵樹、用到這棵樹的群（與併進這些群的類別）、這棵樹用到的特徵與版本。
    每個檔案都可以單獨給 pick_arm；多個檔案一起給時，依玩家分群自動挑對應的那一個。"""
    out = {}
    g = rf["group"]
    for name, tree in rf["trees"].items():
        one = {"trees": {name: tree}}
        used = {c["feature"] for n in tree["nodes"] for c in (n.get("all") or ([n] if "op" in n else []))}
        if g.get("column") is None:
            group = dict(g)
        else:
            groups = {k: v for k, v in g["trees"].items() if v == name}
            group = {k: v for k, v in g.items() if k not in ("trees", "regroup", "not_modeled")}
            group.update(regroup={k: v for k, v in (g.get("regroup") or {}).items() if v in groups}, trees=groups)
        part = {k: v for k, v in rf.items() if k not in ("trees", "group", "features", "versions", "category_regroup")}
        part.update(rule_set_id=f"{rf['rule_set_id']}_{name}", tree=name, group=group,
                    category_regroup={f: m for f, m in (rf.get("category_regroup") or {}).items() if f in used},
                    features={f: v for f, v in rf["features"].items() if f in used},
                    versions=sorted({n["arm"] for n in tree["nodes"] if n.get("arm")}), **one)
        out[name] = part
    return out
