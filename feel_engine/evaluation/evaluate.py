# -*- coding: utf-8 -*-
"""
第 9 節主流程：葉子 × arm 評估（只用驗證期間）→ 每片葉子留存率最高的 arm；只寫資料檔，頁面由本機的 report/ 產生。

  檢查      run 的輸出要對得上目前的 dataset 與 model.yaml（stale_reason、unmatched_predictions）
  9.1       傾向分數與結果模型：所有實驗共用、只配適一次（propensity.py）
  9.1–9.2   每片葉子的共同範圍、葉子內校準、雙重穩健加權留存率、bootstrap、最高留存 arm 與信心（leaf_eval.py）
  合併      無法比較的葉子併回父節點，再合併相近建議；每次合併後重算 9.2（merge.py）
  9.4       五個體感補位，以「合併相近建議」為準（five.py）

暫代模式（version_map 未填）：arm = game_version；不換算 M1–M7（第 10 節）。
輸出：output/.../leaf_confidence.json（每片葉子的信心）、five_feelings.json／five_feelings_2.json（補位結果；
      five_feelings.enabled 時，正式實驗兩種「五個體感1」「五個體感2」，變體一種）、
      evaluation/（三種葉子的統計、合併節點與補位，bundle.py）；最後重做 summary.json（AUC ＋ 信心分數）。
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from feel_engine.evaluation.bundle import write_bundle
from feel_engine.evaluation.five import FiveResult, fill_versions
from feel_engine.evaluation.labels import KEEP_CURRENT, arm_short, display_conf
from feel_engine.evaluation.leaf_eval import comparable_fn, evaluate_leaves
from feel_engine.evaluation.merge import (collapse_names, merge_incomparable, merge_recommendations,
                                          recommended_version)
from feel_engine.evaluation.propensity import KEY, Propensity, build_propensity
from feel_engine.modeling.model import feature_columns
from feel_engine.paths import RunPaths, rel

log = logging.getLogger("feel_engine.evaluation.evaluate")
SIMPLIFY_ROUNDS = 10                              # 合併相近建議：合併 → 重算 → 再合併，最多幾輪


class StaleOutputError(RuntimeError):
    """run 的輸出（樹、驗證期間預測）對不上目前的 dataset，須重跑 run。"""


# ---------------------------------------------------------------------------
# evaluate 前的檢查：run 的輸出要對得上目前的 dataset 與 model.yaml
# ---------------------------------------------------------------------------
def stale_reason(rules: dict, mcfg: dict, tags: str, dataset_signature: str | None,
                 regroup: dict | None = None) -> str | None:
    """tree_rules.json（run 當時）與現在不一致的原因；一致 → None。

    dataset：run 記下的簽章（store.dataset_signature）與現在不同 = run 之後有日子重建過，樹與預測是舊 dataset 的。
             舊版輸出沒記簽章、或呼叫端沒給（變體：剛跑完就評估）→ 不比，改由 unmatched_predictions 逐筆把關。
    regroup：config.yaml 的類別合併與 run 時不同（群名、TAG_ 類別對不上）；沒記的輸出 = 沒合併。
    model.yaml：這個實驗的 X 欄位、缺值填補或 one-hot 類別與 run 時不同（傾向分數的共變數取自現在的 model.yaml）。
    """
    recorded = rules.get("dataset_signature")
    if recorded and dataset_signature and recorded != dataset_signature:
        return "dataset 在 run 之後重建過"
    if (rules.get("regroup") or {}) != (regroup or {}):
        return "config.yaml 的 regroup（類別合併）與 run 時不同"
    now = (feature_columns(mcfg, tags) if tags in mcfg.get("tags", {}) else None, mcfg.get("missing"),
           mcfg.get("categories") or {})
    then = (rules.get("features"), rules.get("missing"), (rules.get("params") or {}).get("categories") or {})
    if now != then:
        return "model.yaml 的欄位、缺值或類別設定與 run 時不同"
    return None


def unmatched_predictions(pred: pd.DataFrame, valid: pd.DataFrame) -> int:
    """驗證期間預測中，在目前 dataset 找不到的決策點筆數（> 0 = 預測是另一份 dataset 的）。"""
    found = pred[KEY].merge(valid[KEY].drop_duplicates(), on=KEY, how="left", indicator=True)["_merge"]
    return int((found != "both").sum())


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def _tag_label(tags: str) -> str:
    return "無" if tags == "none" else tags.replace("_", "＋")


def leaf_summary(best: pd.DataFrame, stats: pd.DataFrame) -> dict[str, dict]:
    """leaf_confidence.json 的 simple_best（deliver 的規則檔與報告用）：每片葉子的建議版本（同 recommended_version；
    無法比較 = None）、信心、建議版本的加權留存率（維持現狀 = 葉子實際留存率）、次高版本與其加權留存率、
    葉子驗證期間決策點、實際留存率、可比較比例。"""
    est = stats.set_index(["葉子", "arm"])["加權留存率"].to_dict()
    num = lambda x: None if x is None or pd.isna(x) else float(x)          # noqa: E731
    out = {}
    for r in best.to_dict(orient="records"):
        conf, arm = display_conf(r), recommended_version(r)
        second = r.get("次高 arm") if r.get("次高 arm") not in (None, "—") and conf != KEEP_CURRENT else None
        out[r["葉子"]] = {
            "arm": arm, "conf": conf,
            "retention": num(r["葉子留存率"]) if conf == KEEP_CURRENT else (num(est.get((r["葉子"], arm))) if arm else None),
            "second_arm": second, "second_retention": num(est.get((r["葉子"], second))) if second else None,
            "leaf_decision_points": int(r["葉子決策點"]), "leaf_retention": num(r["葉子留存率"]),
            "comparable_share": num(r.get("可比較比例"))}
    return out


def prepare_evaluation(valid: pd.DataFrame, cfg: dict, mcfg: dict) -> tuple[pd.DataFrame, Propensity, pd.DataFrame]:
    """所有實驗共用：（驗證期間資料（重設索引）, 傾向分數與結果模型（9.1，只配適一次）, ps.table 加列號 _z）。"""
    tag_cols = list(dict.fromkeys(c for cols in mcfg["tags"].values() for c in cols))
    V = valid.reset_index(drop=True)
    num_cols = [c for c in mcfg["fast"] if pd.api.types.is_numeric_dtype(V[c])]
    cat_cols = [c for c in [*mcfg["fast"], *tag_cols] if c not in num_cols]
    ps = build_propensity(V, num_cols, cat_cols, cfg)
    log.info("傾向分數與結果模型：驗證期間 %s 筆、%d 個版本", f"{len(ps.table):,}", len(ps.arms))
    return V, ps, ps.table.assign(_z=np.arange(len(ps.table)))


def evaluate_experiments(rp: RunPaths, cfg: dict, mcfg: dict, valid: pd.DataFrame, provisional: bool,
                         dataset_signature: str | None = None) -> list[Path]:
    """對 model.yaml experiments 中已跑過決策樹的實驗，做第 9 節的葉子 × arm 評估，每個實驗寫一份評估結果（evaluation/）。

    dataset_signature：目前 dataset 的簽章（store.dataset_signature）。任何一個實驗的輸出對不上目前的 dataset、
    config.yaml 的 regroup 或 model.yaml（stale_reason）→ 全部不評估、回傳空清單（先重跑 run；在配適傾向分數之前就擋下）。"""
    if provisional:
        log.info("版本 = game_version（暫代，version_map 未填），尚未對應到體感模組 M1–M7")
    experiments = [(e["split"], e["tags"]) for e in mcfg["experiments"]]
    present = [k for k in experiments if rp.model_predictions(*k).exists() and rp.tree_rules(*k).exists()]
    if not present:
        log.warning("沒有任何實驗的 valid_predictions.parquet，請先執行 run")
        return []
    stale = {k: stale_reason(json.loads(rp.tree_rules(*k).read_text(encoding="utf-8")), mcfg, k[1], dataset_signature,
                             cfg.get("regroup"))
             for k in present}
    if any(stale.values()):
        for (split, tags), why in stale.items():
            if why:
                log.error("實驗 %s／%s 的樹與預測已過期：%s", split, _tag_label(tags), why)
        log.error("請重跑 run（或 bash run_experiments.sh）後再 evaluate")
        return []
    V, ps, base = prepare_evaluation(valid, cfg, mcfg)
    paths = []
    for split, tags in present:
        title = f"實驗 {experiments.index((split, tags)) + 1}：{split}／{_tag_label(tags)}"
        paths.append(evaluate_experiment(rp, cfg, split, tags, title, V, ps, base, two_five_tabs=True))
    from feel_engine.evaluation.compare import write_summary      # 信心更新後重做 summary.json（AUC ＋ 信心分數）

    write_summary(rp, cfg, mcfg)
    return paths


def evaluate_experiment(rp: RunPaths, cfg: dict, split: str, tags: str, title: str, V: pd.DataFrame, ps: Propensity,
                        base: pd.DataFrame, variant: dict | None = None, two_five_tabs: bool = False) -> Path:
    """一個實驗（rp.model_predictions、rp.tree_rules 已存在）：9.1–9.2、合併、五個體感；寫 leaf_confidence.json、
    five_feelings.json 與評估結果（rp.evaluation_dir），回傳評估結果的資料夾。V、ps、base 來自 prepare_evaluation；
    variant：變體的變更說明與對照正式實驗的 AUC（variants.py，存進評估結果）；two_five_tabs（正式實驗）且 config 有
    five_feelings_2 → 兩種補位「五個體感1」「五個體感2」（後者另寫 five_feelings_2.json），否則一種「五個體感」。"""
    le, seed = cfg["leaf_eval"], int(cfg["seed"])
    ff = cfg.get("five_feelings") or {}
    five_on, max_loss = bool(ff.get("enabled", False)), float(ff.get("max_loss_pp", 2.0))
    min_share = float(ff.get("min_comparable_share", 0.5))

    pred = pd.read_parquet(rp.model_predictions(split, tags), columns=[*KEY, "群", "樹", "葉子"])
    lost = unmatched_predictions(pred, V)
    if lost:                                      # 不靜默丟列：預測是另一份 dataset 的
        raise StaleOutputError(f"實驗 {split}／{_tag_label(tags)}：{lost:,} 筆驗證期間預測在目前的 dataset 找不到"
                               f"（共 {len(pred):,} 筆），請重跑 run")
    df = pred.merge(base, on=KEY, how="inner")           # 只留 arm 已知的決策點（R4 的 arm 不明不評估）
    rules = json.loads(rp.tree_rules(split, tags).read_text(encoding="utf-8"))
    leaf_order = [l["葉子"] for t in rules["trees"].values() for l in t["leaves"]]
    stats_o, best_o, cis_o = evaluate_leaves(df, ps, le, seed, leaf_order)
    rename = {l: l for l in leaf_order}

    comparable = comparable_fn(df, ps.P, le)
    merge = {name: merge_incomparable(t["nodes"], comparable) for name, t in rules["trees"].items()}
    if any(m[0] for m in merge.values()):
        rename = {leaf: m[2][node] for m in merge.values() for leaf, node in m[1].items()}
        stats_m, best_m, cis_m = evaluate_leaves(df.assign(葉子=df["葉子"].map(rename)), ps, le, seed,
                                                  list(dict.fromkeys(rename[l] for l in leaf_order)))
    else:
        stats_m, best_m, cis_m = stats_o, best_o, cis_o

    # 合併相近建議：建議相同的相鄰葉子併成一片；樹枝過於龐大（仍超過 similar_merge_over_leaves 片）的樹，
    # 再併建議不同但都不是高信心的相鄰葉子 → 重算 → 再合併，直到不再變化
    over_leaves = int(le.get("similar_merge_over_leaves", 8))
    simple = {name: (merge[name][0], merge[name][2]) for name in rules["trees"]}
    rename_s, stats_s, best_s, cis_s = rename, stats_m, best_m, cis_m
    for _ in range(SIMPLIFY_ROUNDS):
        by_s = {r["葉子"]: r for r in best_s.to_dict(orient="records")}
        nxt, rename_n = {}, {}
        for name, t in rules["trees"].items():
            rows = {node: by_s.get(leaf) for node, leaf in simple[name][1].items()}
            rec = {node: recommended_version(r) for node, r in rows.items()}
            strong = {node: r is not None and display_conf(r) == "高" for node, r in rows.items()}
            collapsed_s = merge_recommendations(t["nodes"], simple[name][0], rec, strong, over_leaves)
            owner_s, names_s = collapse_names(t["nodes"], collapsed_s)
            nxt[name] = (collapsed_s, names_s)
            rename_n.update({leaf: names_s[node] for leaf, node in owner_s.items()})
        if rename_n == rename_s:
            break
        simple, rename_s = nxt, rename_n
        stats_s, best_s, cis_s = evaluate_leaves(df.assign(葉子=df["葉子"].map(rename_s)), ps, le, seed,
                                                  list(dict.fromkeys(rename_s[l] for l in leaf_order)))

    modes = []                                # （分頁鍵, 分頁名稱, 補位設定, 補位結果檔後綴）
    if five_on:
        ff2 = cfg.get("five_feelings_2")
        modes = ([("five", "五個體感1", ff, ""), ("five2", "五個體感2", {**ff, **ff2}, "2")] if two_five_tabs and ff2
                 else [("five", "五個體感", ff, "")])
    fives: dict[str, tuple[str, dict, FiveResult]] = {}
    for key, label, f, suffix in modes:       # SPEC 9.4：以「合併相近建議」為準補位
        res = fill_versions(df.assign(葉子=df["葉子"].map(rename_s)), V, ps.rows, best_s, rules, ps, le, f, seed, stats_s)
        rp.five_feelings(split, tags, suffix).write_text(json.dumps(res.to_json(max_loss), ensure_ascii=False, indent=1),
                                                         encoding="utf-8")
        fives[key] = (label, f, res)
    conf = lambda best: {r["葉子"]: display_conf(r) for r in best.to_dict(orient="records")}   # noqa: E731
    rp.leaf_confidence(split, tags).write_text(json.dumps({
        "propensity_model": ps.model, "balance_calibration": bool(le.get("balance_calibration", True)),
        "orig": conf(best_o), "merged": conf(best_m), "merge_map": rename,
        "simple": conf(best_s), "simple_map": rename_s,
        "simple_nodes": {name: {str(node): leaf for node, leaf in simple[name][1].items()} for name in rules["trees"]},
        "simple_best": leaf_summary(best_s, stats_s)}, ensure_ascii=False, indent=1), encoding="utf-8")
    n_conf = best_m.assign(c=[display_conf(r) for r in best_m.to_dict(orient="records")])["c"].value_counts()
    folder = rp.evaluation_dir(split, tags)
    write_bundle(folder, info={"title": title, "split": split, "tags": tags, "n_decision_points": len(df),
                               "arms": list(ps.arms), "le": le,
                               "five_settings": {"min_share": min_share, "max_loss": max_loss}, "variant": variant},
                 tables={"orig": (best_o, stats_o, cis_o), "merged": (best_m, stats_m, cis_m),
                         "simple": (best_s, stats_s, cis_s)},
                 merged={name: (merge[name][0], merge[name][2]) for name in rules["trees"]}, simple=simple,
                 fives=[(key, label, f, res) for key, (label, f, res) in fives.items()])
    for label, _, five in fives.values():
        log.info("%s %s 補位：%s", title, label, "；".join(
            [f"{arm_short(p['version'])} → {p['leaf']}（差距 {p['gap_pp']:.2f} pp）" for p in five.placed]
            + [f"{arm_short(u['version'])} " + (f"只補到 {u['placed_n']} 片（其他樹：{u['reason']}）" if u.get("placed_n")
                                                      else (f"在樹 {u['tree']} " if u.get("tree") else "")
                                                      + f"找不到（{u['reason']}）") for u in five.unplaced]
            + [f"樹 {u['tree']} 沒補滿（{u['reason']}）" for u in five.unfilled_trees]) or "不需補位")
    log.info("%s → %s（原始 %d 片葉子、合併無法比較後 %d 片、合併相近建議後 %d 片；合併後信心高 %d）", title, rel(folder),
             len(best_o), len(best_m), len(best_s), int(n_conf.get("高", 0)))
    return folder
