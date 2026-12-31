# -*- coding: utf-8 -*-
"""
每個實驗一頁 HTML：讀 evaluate 的評估結果（feel_trainer/evaluation/bundle.py）與 tree_rules.json。

  分頁：原始葉子、合併無法比較的葉子、合併相近建議；有補位時再加五個體感分頁（「五個體感1」「五個體感2」）
  每棵樹：決策樹（葉子標最佳版本與信心；五個體感分頁接上補位子規則）＋ 葉子 × 版本留存率熱圖
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from feel_trainer.evaluation.bundle import read_bundle
from feel_trainer.evaluation.five import FiveResult
from feel_trainer.evaluation.labels import KEEP_CURRENT
from reporter import pages


def augment_tree(nodes: list[dict], collapsed: set[int], names: dict[int, str], info: dict[int, dict],
                 placed: list[dict], colors: dict[str, str]) -> tuple[list[dict], set[int], dict[int, dict]]:
    """「五個體感」樹圖：被選中的葉子改畫成提問節點（子規則的條件），「是」→ 補位葉子、「否」→ 原葉子其餘部分；
    子規則就是整片葉子時，直接把那片葉子改標補位。同一片葉子補多個版本（after）時，後補的子規則接在「其餘」上。
    names（節點 → 葉子名稱）、info、collapsed 同 pages.tree_svg 的輸入；不改動傳入的物件。
    新增的葉子用 stat 顯示驗證期間筆數（原樹節點的筆數是訓練期間）。"""
    by_id = {n["id"]: dict(n) for n in nodes}
    collapsed, info = set(collapsed), dict(info)
    node_of = {leaf: i for i, leaf in names.items()}
    next_id = max(by_id) + 1
    rest_of: dict[str, int] = {}                  # 葉子 → 目前的「其餘」節點
    for p in sorted(placed, key=lambda p: len(p.get("after") or ())):
        k = rest_of.get(p["leaf"], node_of[p["leaf"]])
        short = pages.short_leaf(p["leaf"])
        fill = {"name": f"{short} {pages.FILL}", "best": pages.arm_short(p["version"]), "color": colors.get(p["version"]),
                "conf": pages.FILL, "retention": p["retention_v"],
                "detail": f"比 {pages.arm_short(p['base_version'])} {'低' if p['gap_pp'] >= 0 else '高'} "
                          f"{abs(p['gap_pp']):.1f} pp" + ("，超過門檻" if p.get("outside") else "")}
        conds = p["conditions"]
        if not conds:
            info[k] = fill
            continue
        text = ([f"{pages.FILL_MARK} {conds[0]}", f"且 {' 且 '.join(conds[1:])}？"] if len(conds) > 1
                else [pages.FILL_MARK, f"{conds[0]}？"])     # 補位的問題一律以「(補)」開頭
        yes, no = next_id, next_id + 1
        next_id += 2
        by_id[k].update(left=yes, right=no, text=text, left_label="是", right_label="否")
        collapsed.discard(k)
        rest = p["leaf_decision_points"] - p["decision_points"]
        by_id[yes] = {"id": yes, "left": -1, "right": -1, "leaf": p["leaf"], "stat": f"驗證 {p['decision_points']:,} 筆"}
        by_id[no] = {"id": no, "left": -1, "right": -1, "leaf": p["leaf"], "stat": f"驗證 {rest:,} 筆"}
        info[yes] = fill
        info[no] = {**info.pop(k), "name": f"{short} 其餘"}
        rest_of[p["leaf"]] = no
    return list(by_id.values()), collapsed, info


def _tree_view(name: str, tree: dict, rules: dict, collapsed: set[int], names: dict[int, str], best: pd.DataFrame,
               stats: pd.DataFrame, cis: dict, arms: list[str], colors: dict[str, str], le: dict, merged: bool,
               base_collapsed: set[int] | None = None, five: FiveResult | None = None) -> dict:
    by_leaf = {r["葉子"]: r for r in best.to_dict(orient="records")}
    est = stats.set_index(["葉子", "arm"])["加權留存率"].to_dict()
    info = {}
    for node, leaf in names.items():
        r = by_leaf.get(leaf)
        conf = pages.display_conf(r) if r else pages.NOT_COMPARABLE
        arm = None if r is None else {pages.NOT_COMPARABLE: None, KEEP_CURRENT: r.get("最多版本")}.get(conf, r["最高留存 arm"])
        retention = r["葉子留存率"] if conf == KEEP_CURRENT else est.get((leaf, arm))    # 維持現狀 = 現行分派下的整體留存
        info[node] = {"name": pages.short_leaf(leaf), "best": pages.arm_short(arm) if arm else None,
                      "color": colors.get(arm), "conf": conf, "retention": retention}
    shown = list(names.values())
    best, stats = best[best["葉子"].isin(shown)], stats[stats["葉子"].isin(shown)]
    root = tree["nodes"][0]
    users = [g["群"] for g in rules["groups"] if g["樹"] == name and g["群"] != name]
    sub = f"訓練期間 {root['n']:,} 筆 → 驗證期間 {int(best['葉子決策點'].sum()):,} 筆"
    if users:
        sub += f"；{'、'.join(users)} 樣本不足，沿用這棵樹"
    note = None
    if base_collapsed is not None:                # 合併相近建議：只列這一步新併的
        new = [names[i] for i in sorted(collapsed) if i in names and i not in base_collapsed]
        note = ("沒有建議相同或差異不顯著的相鄰葉子，與「合併無法比較的葉子」相同。" if not new else
                f"再合併了 {len(new)} 處建議相同或差異不顯著的葉子：{'、'.join(pages.short_leaf(t) for t in new)}。")
    elif merged:
        tops = [names[i] for i in sorted(collapsed) if i in names]
        note = ("所有葉子都至少有兩個版本樣本足夠，與原始葉子相同。" if not tops else
                f"合併了 {len(tops)} 處：{'、'.join(pages.short_leaf(t) for t in tops)}。"
                + ("整棵樹合併後仍無法比較。" if 0 in collapsed and info.get(0, {}).get("conf") == pages.NOT_COMPARABLE else ""))
    title = "決策樹" if name == "all" and rules["split"] == "all" else f"樹：{name}"
    table = pages.leaf_arm_table(best, stats, cis, arms, colors, int(le["min_n_per_arm"]), float(le["smd_threshold"]))
    if five is not None:                          # 五個體感：在「合併相近建議」的樹上接補位子規則（SPEC 9.4）
        here = [p for p in five.placed if p["leaf"] in set(names.values())]
        nodes, drawn, info = augment_tree(tree["nodes"], collapsed, names, info, here, colors)
        why = {u["tree"]: u["reason"] for u in five.unfilled_trees}.get(name)      # min_per_tree 沒補滿的原因
        done = "、".join(f"{pages.arm_short(p['version'])}（{pages.short_leaf(p['leaf'])}）" for p in here)
        note = ("這棵樹補位：" + done + (f"（未達每棵樹 {five.min_per_tree} 片：{why}）" if why else "")
                if here else "這棵樹沒有補位" + (f"（{why}）" if why else "") + "。")
        if five.per_tree:                         # every_version_per_tree：原本建議的版本 ＋ 補位 = 全部版本
            own = "、".join(pages.arm_short(a) for a in arms if a not in five.need.get(name, []))
            lack = "、".join(f"{pages.arm_short(u['version'])}（{u['reason']}）" for u in five.unplaced
                             if u.get("tree") == name)
            note = (f"這棵樹的葉子建議 {own}；" + (f"補位：{done}" if here else "不需補位")
                    + (f"；補不到：{lack}" if lack else "") + "。")
        return {"title": title, "sub": sub, "note": note, "svg": pages.tree_svg(nodes, info, drawn), "table": table}
    return {"title": title, "sub": sub, "note": note, "svg": pages.tree_svg(tree["nodes"], info, collapsed), "table": table}


def _five_note(label: str, five: FiveResult, ff: dict, min_share: float, max_loss: float) -> str:
    """「怎麼讀」裡五個體感分頁的說明（依補位設定）。"""
    return (f"<b>{label}</b>：{'每棵樹的葉子沒建議到的版本，在同一棵樹的' if five.per_tree else '沒被建議的版本，在'}"
            f"葉子內找子規則補位：可比區至少佔 {min_share:.0%}（min_comparable_share）、"
            f"比原建議低不超過 {max_loss:g} pp（max_loss_pp）；"
            + ("每棵樹內每個版本各一條（every_version_per_tree：每棵樹都要有每個版本）" if five.per_tree
               else "每個版本在整個實驗至少一條")
            + "，挑整體留存損失最小的位置"
            + ("；補位不能讓任何一群玩家的預估局數下降（no_spin_loss：每棵樹補位的留存損失合計 ≤ 該樹建議規則的預估提升）"
               if five.no_spin_loss else "")
            + (f"；這個實驗的決策樹超過 {int(ff.get('many_trees', 3))} 棵，每個版本補 {five.per_version} 片、分在不同的樹"
               if five.per_version > 1 else "")
            + (f"；每棵樹至少補 {five.min_per_tree} 片（min_per_tree，優先於每個版本的片數）" if five.min_per_tree else "")
            + (("；門檻內沒有可用的位置時，可比區不足的候選也可以用（force_coverage），標「超過門檻」；"
                f"比原建議低超過 {max_loss:g} pp 的位置一律不用" if five.per_tree else
                "；每棵樹、每個版本都一定要補到（force_coverage）：門檻內沒有可用的位置時，改用門檻外的候選"
                "（先求門檻外的片數最少，再求整體留存損失最小），標「超過門檻」")
               if five.force else "")
            + "。")


def render_experiment(model_dir: Path, summary_name: str) -> str:
    """model_dir：output/{run}/model/{split}/tag_{tags}/，內有 tree_rules.json 與 evaluation/；
    summary_name：實驗比較頁的檔名。"""
    b = read_bundle(model_dir / "evaluation")
    rules = json.loads((model_dir / "tree_rules.json").read_text(encoding="utf-8"))
    le, arms = b["le"], b["arms"]
    colors = pages.arm_colors(arms)
    (best_o, stats_o, cis_o), (best_m, stats_m, cis_m), (best_s, stats_s, cis_s) = (
        b["tables"][v] for v in ("orig", "merged", "simple"))
    min_n, share_min = int(le["min_n_per_arm"]), float(le["min_overlap_share"])
    min_share, max_loss = b["five_settings"]["min_share"], b["five_settings"]["max_loss"]
    fives = {f["key"]: (f["label"], f["config"], f["result"]) for f in b["fives"]}

    views = {"orig": [], "merged": [], "simple": [], **{key: [] for key in fives}}
    for name, t in rules["trees"].items():
        leaf_names = {n["id"]: n["leaf"] for n in t["nodes"] if n["left"] == -1}
        merged, simple = b["trees"][name]["merged"], b["trees"][name]["simple"]
        views["orig"].append(_tree_view(name, t, rules, set(), leaf_names, best_o, stats_o, cis_o, arms, colors, le,
                                        merged=False))
        views["merged"].append(_tree_view(name, t, rules, merged[0], merged[1], best_m, stats_m, cis_m,
                                          arms, colors, le, merged=True))
        views["simple"].append(_tree_view(name, t, rules, simple[0], simple[1], best_s, stats_s, cis_s,
                                          arms, colors, le, merged=True, base_collapsed=merged[0]))
        for key, (_, _, res) in fives.items():
            views[key].append(_tree_view(name, t, rules, simple[0], simple[1], best_s, stats_s, cis_s,
                                         arms, colors, le, merged=True, five=res))
    skipped = [g["群"] for g in rules["groups"] if g["策略"] == "不建模"]
    n_conf = best_m.assign(c=[pages.display_conf(r) for r in best_m.to_dict(orient="records")])["c"].value_counts()
    cmp_m = best_m[best_m["樣本足夠 arm 數"] >= 2]                # 頁首只報合併無法比較後的葉子
    covered = float((cmp_m["可比較比例"] * cmp_m["葉子決策點"]).sum() / max(int(best_m["葉子決策點"].sum()), 1))
    meta = [f'<a href="{pages.esc(summary_name)}">← 實驗比較（AUC）</a>']
    conf_order = ["高", "中", "低", pages.NOT_COMPARABLE, KEEP_CURRENT]
    conf_text = "、".join(f"{k} {int(n_conf[k])}" for k in [*conf_order, *[k for k in n_conf.index if k not in conf_order]]
                         if k in n_conf.index)
    facts = [
        f"商戶／幣別／遊戲：{pages.esc(rules['agent_code'])}／{pages.esc(rules['currency'])}／{pages.esc(rules['game_id'])}",
        f"訓練期間：美東 {pages.esc(rules['train_start'])}～{pages.esc(rules['train_end'])}（用來長決策樹）",
        f"驗證期間：{pages.esc(pages.period(rules['valid_start'], rules['valid_end']))}（用來算留存率與信心），"
        f"共 {b['n_decision_points']:,} 個決策點",
        f"合併後葉子的信心：{conf_text}",
        f"在共同範圍內比較的決策點：{covered:.0%}",
        *([f"不建模的群：{pages.esc('、'.join(skipped))}"] if skipped else []),
    ]
    dominant = float(le.get("dominant_share", 0.8))
    notes = [
        "<b>留存率</b>：20 手內沒離場，或離場後 24 小時內回來（1 − churnNext20）。",
        "<b>加權留存率</b>：依玩家狀態校正後的留存率，可以在版本間直接比較（雙重穩健估計，w_cap 加權）。",
        f"<b>共同範圍</b>：葉子內每個比較版本都有機會被發到（機率 ≥ {float(le['overlap_min']):.0%}，overlap_min）的決策點，只在這裡比較。",
        f"<b>樣本足夠</b>：共同範圍內至少 {min_n} 筆（min_n_per_arm）。",
        f"<b>信心</b>：高 = 最佳版本平衡，且顯著勝過次佳；中 = 平衡但不顯著；低 = 未平衡，或共同範圍不到葉子 {share_min:.0%}；"
        f"無法比較 = 樣本足夠的版本不到兩個；維持現狀_X = 同一版本佔葉子超過 {dominant:.0%}。",
        f"<b>平衡／顯著</b>：平衡 = 加權後各特徵相差不到 {le['smd_threshold']} 個標準差（smd_threshold）；"
        "顯著 = 最佳減次佳的 95% 區間不含 0。",
        "<b>合併</b>：無法比較的葉子併回上一層；再把建議相同的相鄰葉子併成一片。樹枝過於龐大（仍超過 "
        f"{int(le.get('similar_merge_over_leaves', 8))} 片，similar_merge_over_leaves）的樹，建議不同但兩片都不是高信心的也併；"
        "併完重算、直到不再變化。只影響建議，不影響決策樹與 AUC。",
        *[_five_note(label, res, f, min_share, max_loss) for label, f, res in fives.values()],
        "<b>注意</b>：信心低或可比區小時，差距可能來自玩家狀態，不一定是版本本身的效果。",
    ]
    results = {key: pages.five_section(res.placed, res.unplaced, res.candidates, colors, res.unfilled_trees)
               for key, (_, _, res) in fives.items()}
    labels = {key: label for key, (label, _, _) in fives.items()}
    return pages.experiment_page(b["title"], meta, views, notes, facts=facts, five_results=results, five_labels=labels)
