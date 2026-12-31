# -*- coding: utf-8 -*-
"""
deliver 的報告（給業務／企劃看的單一 HTML）：照規則檔發版本，留存與局數會多多少、補位的影響、版本配比。

  樹與葉子   規則檔的樹（合併相近建議後＋補位），條件寫成口語（text.py）；問句方塊用 tree_rules 的提問
  預期效果   每片葉子的共同範圍內：換成建議版本的留存 = 結果模型預測的 w_cap 加權和 ＋ 範圍內 w_cap 總和 ×
             實際拿到建議版本者的校準後殘差平均（雙重穩健，同 evaluate 的加權留存率與 five.py 的 rule_gain_pp）；
             共同範圍外與沒有規則的決策點維持現況（不外推結果模型）。補位的 impact_pp（整體尺度）
             取負（impact_pp 正 = 留存損失）後依補位族群的 w_cap 分攤到各群。局數提升率 = 現況離場率 ÷ 照規則離場率 − 1；
             「全部玩家」的局數提升率 = 各群局數提升率依各群驗證期局數比例加權。
  區間       玩家層級 Poisson(1) 重抽（W、結果模型固定）；補位的誤差以 impact_ci 寬度 ÷ 3.92 當標準誤加入
  保守估計   玩家隨機對半：一半挑每片葉子的最佳版本、另一半評估，兩個方向、多次平均（扣掉挑最好的樂觀偏誤）
  版本配比   未加權決策點；照規則 = 有規則的決策點改發規則的版本，其餘不變
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from reporter.pages import FILL_MARK
from reporter.deliver.rules import walk_rules
from reporter.deliver.text import category_phrase, fill_phrase, interval_phrase, short_label
from feel_trainer.evaluation.leaf_eval import calibrate_leaf_weights, common_range

TEMPLATE = Path(__file__).resolve().parents[1] / "templates" / "deliver_report.html"
BALANCE_EDGES = (5, 10, 13, 20, 40, 80, 160)          # 「餘額還夠下幾注」分組；前三組（≤ 13 注）= 流失熱點
HOTSPOT_BUCKETS = 3
LIFE_REAL = {"新手": "新手第一或第二週", "回流": "當週回流或回流兩週"}
GROUP_WORD = {"lifecycle": "生命週期", "value": "價值等級", "all": "全部"}
GROUP_INFO: dict[str, dict] = {}   # 其他分群的說明（split → word、how、note、head、rows、flow_extra），由呼叫端登記（fast_tagger）
SPIN_LOSS = "補了會讓這群玩家的預估局數下降"


def short(arm: str | None) -> str | None:
    return None if arm is None else "_" + str(arm).rsplit("_", 1)[-1]


def spin_up(cur, pi):
    """局數提升率：每 20 手一個決策點，離場率下降 → 平均多玩的手數比例 = 現況離場率 ÷ 照規則離場率 − 1。"""
    return (1 - np.asarray(cur, dtype=float)) / (1 - np.asarray(pi, dtype=float)) - 1


def _valid_rows(leaf, rec, a, y, M, W, in_cmp, S=None):
    """共同範圍 S 內、有建議版本的列：（列號, 建議版本的結果模型預測, 殘差列遮罩, 葉子可用 = 範圍內有人拿到建議版本）。"""
    ok = (leaf >= 0) & (S if S is not None else True)
    r = np.full(len(leaf), -1)
    r[ok] = rec[leaf[ok]]
    idx = np.flatnonzero(ok & (r >= 0))
    m = M[idx, r[idx]]
    resid = in_cmp[idx] & (a[idx] == r[idx])
    D = np.bincount(leaf[idx][resid], weights=W[idx][resid], minlength=len(rec))
    return idx, m, resid, D > 0


def gain_rows(leaf, rec, a, w, y, M, W, in_cmp, S=None) -> np.ndarray:
    """每列換成建議版本的留存增量（w_cap 加權）：共同範圍 S 內 = w ×（m_建議 ＋ 葉子的校準後殘差平均 − y），
    範圍外 = 0（維持現況，不外推結果模型；S = None 視為全部在範圍內）。leaf = 葉子編號（−1 = 不套用規則）、
    rec = 葉子 → 建議版本編號（−1 = 無）；範圍內沒有人拿到建議版本的葉子 = 0。"""
    g = np.zeros(len(leaf))
    idx, m, resid, good = _valid_rows(leaf, rec, a, y, M, W, in_cmp, S)
    if not len(idx):
        return g
    lf = leaf[idx]
    C = np.bincount(lf[resid], weights=(W[idx] * (y[idx] - m))[resid], minlength=len(rec))
    D = np.bincount(lf[resid], weights=W[idx][resid], minlength=len(rec))
    ratio = np.divide(C, D, out=np.zeros(len(rec)), where=D > 0)
    use = good[lf]
    g[idx[use]] = w[idx[use]] * (m[use] + ratio[lf[use]] - y[idx[use]])
    return g


def scope_totals(player, scope, n_scope, leaf, rec, a, w, y, M, W, in_cmp, R, S=None):
    """各範圍 × 每次重抽的（w_cap 總和 T, 實際留存加權和 Y, 換成建議版本的增量 G）；R = 玩家 × 重抽的權重
    （第 0 欄全 1 = 點估計）。增量只算共同範圍 S 內；殘差平均在每次重抽各自重算（W、結果模型固定）。"""
    n_p, L = R.shape[0], len(rec)

    def agg(keys, n_keys, vals, rows=slice(None)):
        return sparse.csr_matrix((vals, (keys, player[rows])), shape=(n_keys, n_p))

    T = np.asarray(agg(scope, n_scope, w) @ R)
    Y = np.asarray(agg(scope, n_scope, w * y) @ R)
    idx, m, resid, good = _valid_rows(leaf, rec, a, y, M, W, in_cmp, S)
    use = good[leaf[idx]]
    v, mv = idx[use], m[use]
    A1 = np.asarray(agg(scope[v], n_scope, w[v] * (mv - y[v]), v) @ R)
    B = np.asarray(agg(scope[v] * L + leaf[v], n_scope * L, w[v], v) @ R).reshape(n_scope, L, -1)
    rr = idx[resid]
    C = np.asarray(agg(leaf[rr], L, W[rr] * (y[rr] - m[resid]), rr) @ R)
    D = np.asarray(agg(leaf[rr], L, W[rr], rr) @ R)
    ratio = np.divide(C, D, out=np.zeros_like(C), where=D > 0)
    return T, Y, A1 + np.einsum("slr,lr->sr", B, ratio)


def importance(tree_rules: dict, labels: dict) -> list[list]:
    """各特徵佔決策樹判斷依據的比例（%）：所有樹、所有切分的 w_cap 加權 Gini 下降（訓練期間）；[名稱, %, 是否餘額相關]。"""
    gini = lambda p: 2 * (p or 0.0) * (1 - (p or 0.0))          # noqa: E731
    dec: dict[str, float] = {}
    for t in tree_rules["trees"].values():
        nodes = {n["id"]: n for n in t["nodes"]}
        for n in nodes.values():
            if n["left"] == -1 or "split" not in n:
                continue
            lt, rt = nodes[n["left"]], nodes[n["right"]]
            d = n["w"] * gini(n["churn"]) - lt["w"] * gini(lt["churn"]) - rt["w"] * gini(rt["churn"])
            dec[n["split"]["source"]] = dec.get(n["split"]["source"], 0.0) + max(d, 0.0)
    total = sum(dec.values()) or 1.0
    rows = [[*short_label(f, labels), round(100 * d / total, 1)] for f, d in dec.items()]
    rows = [[lab, pct, flag] for lab, flag, pct in rows if pct >= 0.05]
    return sorted(rows, key=lambda r: -r[1])


def balance_bucket(x, fill: float = -1.0) -> np.ndarray:
    """「餘額還夠下幾注」的分組（缺值以 fill 代入）：≤5、5–10、10–13、13–20、20–40、40–80、80–160、>160。"""
    x = np.asarray(x, dtype=float)
    return np.searchsorted(np.array(BALANCE_EDGES, dtype=float), np.where(np.isnan(x), fill, x), side="left")


# ---------------------------------------------------------------------------
# 樹：口語條件（D.trees）與問句方塊（D.qt）
# ---------------------------------------------------------------------------
def _cond_text(c: dict, labels: dict) -> str:
    name = labels.get(c["feature"], c["feature"])
    sym = {"<=": "≤", ">": ">", "==": "=", "!=": "≠"}.get(c["op"], c["op"])
    return f"{name} {sym} {c['value'] if 'value' in c else format(c['threshold'], '.6g')}"


def plain_trees(rf: dict, info: dict, tree_rules: dict, five: dict | None, labels: dict) -> tuple[list[dict], dict]:
    """規則檔的樹 → 報告的口語樹（[{g, kids: [{c, f, kids | leaf}]}]）與問句樹（{樹: {q, yes, no} | {leaf}}）。
    補位葉子名稱 = 「葉子 補位_X」；補位節點的另一側寫「其他」（模板再展開成完整定義）。"""
    labels = {**labels, **(tree_rules.get("labels") or {})}
    fill = float(rf["missing"]["fill"])
    placed = (five or {}).get("placed") or []
    trees, qts = [], {}
    for name, t in rf["trees"].items():
        nodes = t["nodes"]
        leaf_of, fill_of, orig_of = info["leaf_of"][name], info["fill_of"][name], info["orig_of"][name]
        orig = {n["id"]: n for n in tree_rules["trees"][name]["nodes"]}

        def leaf_name(nid: int) -> str:
            return f"{leaf_of[nid]} 補位{short(nodes[nid]['arm'])}" if nid in fill_of else leaf_of[nid]

        def item(nid: int, c: str, f: list, bounds: dict) -> dict:
            if "arm" in nodes[nid]:
                return {"c": c, "f": f, "leaf": leaf_name(nid)}
            return {"c": c, "f": f, "kids": kids(nid, bounds)}

        def kids(nid: int, bounds: dict) -> list[dict]:
            n = nodes[nid]
            if "all" in n:
                fs = [[labels.get(c["feature"], c["feature"]), c["feature"]] for c in n["all"]]
                fs = [x for i, x in enumerate(fs) if x not in fs[:i]]
                return [item(n["yes"], fill_phrase(n["all"], labels, fill), fs, bounds), item(n["no"], "其他", [], bounds)]
            feat = n["feature"]
            fl = [[labels.get(feat, feat), feat]]
            if n["op"] in ("==", "!="):
                other = "!=" if n["op"] == "==" else "=="
                return [item(n["yes"], category_phrase(feat, n["op"], n["value"], labels), fl, bounds),
                        item(n["no"], category_phrase(feat, other, n["value"], labels), fl, bounds)]
            lo, hi = bounds.get(feat, (None, None))
            thr = n["threshold"]
            yes_b = {**bounds, feat: (lo, thr if hi is None else min(hi, thr))}
            no_b = {**bounds, feat: (thr if lo is None else max(lo, thr), hi)}
            return [item(n["yes"], interval_phrase(feat, *yes_b[feat], labels, fill=fill), fl, yes_b),
                    item(n["no"], interval_phrase(feat, *no_b[feat], labels, fill=fill), fl, no_b)]

        def q(nid: int) -> dict:
            n = nodes[nid]
            if "arm" in n:
                return {"leaf": leaf_name(nid)}
            if "all" in n:
                i = fill_of.get(n["yes"])
                texts = (placed[i].get("conditions") if i is not None and i < len(placed) else None) \
                    or [_cond_text(c, labels) for c in n["all"]]
                lines = [f"{FILL_MARK} {texts[0]}", *(f"且 {x}" for x in texts[1:])]     # 補位的問題一律以「(補)」開頭
                lines[-1] += "？"
                return {"q": lines, "yes": q(n["yes"]), "no": q(n["no"])}
            o = orig[orig_of[nid]]
            text, left_label = o.get("text"), o.get("left_label")
            if text is None:                      # 舊版 tree_rules 沒有提問：依切分自己寫
                s = o["split"]
                lab = labels.get(s["source"], s["source"])
                text, left_label = ([lab, f"= {s['category']}？"], "否") if s["kind"] == "onehot" else (
                    [lab, f"≤ {s['threshold']:.4g}？"], "是")
            yes, no = (n["yes"], n["no"]) if left_label != "否" else (n["no"], n["yes"])
            return {"q": list(text), "yes": q(yes), "no": q(no)}

        root = nodes[t["root"]]
        top = [{"c": "全部", "f": [], "leaf": leaf_name(t["root"])}] if "arm" in root else kids(t["root"], {})
        trees.append({"g": name, "kids": top})
        qts[name] = q(t["root"])
    return trees, qts


def leaf_paths(trees: list[dict]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}

    def walk(kids: list[dict], path: list[str]) -> None:
        for k in kids:
            p = [*path, k["c"]]
            if "leaf" in k:
                out[k["leaf"]] = p
            else:
                walk(k["kids"], p)

    for t in trees:
        walk(t["kids"], [])
    return out


# ---------------------------------------------------------------------------
# 預期效果
# ---------------------------------------------------------------------------
def _pct_ci(x: np.ndarray) -> list[float]:
    return [float(v) for v in np.nanpercentile(x, [2.5, 97.5])] if x.size else [float("nan")] * 2


def _crossfit(player, scope, n_scope, leaf, rec, cmp_sets, a, w, y, M, W, in_cmp, S, fill_s, share, reps, seed):
    """保守估計：玩家對半，一半挑最佳版本（共同範圍內的雙重穩健留存最高）、另一半評估；兩個方向 × reps 次平均。
    回傳（各範圍的留存提升, 各範圍的局數提升率；最後一項 = 全部）。"""
    rng = np.random.default_rng(seed)
    n_p, L, K = int(player.max()) + 1, len(rec), M.shape[1]
    has = leaf >= 0
    d_out, s_out = [], []
    for _ in range(reps):
        h = rng.uniform(size=n_p) < 0.5
        for A in (h, ~h):
            ra, rb = A[player], ~A[player]
            sa = S & ra & has
            Sw = np.bincount(leaf[sa], weights=w[sa], minlength=L)
            choice = rec.copy()
            best = np.full(L, -np.inf)
            for c in range(K):
                SwM = np.bincount(leaf[sa], weights=(w * M[:, c])[sa], minlength=L)
                rc = in_cmp & ra & has & (a == c)
                C = np.bincount(leaf[rc], weights=(W * (y - M[:, c]))[rc], minlength=L)
                D = np.bincount(leaf[rc], weights=W[rc], minlength=L)
                ret = np.where((Sw > 0) & (D > 0), np.divide(SwM, Sw, out=np.zeros(L), where=Sw > 0)
                               + np.divide(C, D, out=np.zeros(L), where=D > 0), -np.inf)
                ok = np.array([c in cmp_sets[l] for l in range(L)]) & (ret > best)
                choice[ok], best[ok] = c, ret[ok]
            sel = has & rb
            g = gain_rows(np.where(sel, leaf, -1), choice, a, w, y, M, W, in_cmp & rb, S)
            T = np.bincount(scope[rb], weights=w[rb], minlength=n_scope)
            Yb = np.bincount(scope[rb], weights=(w * y)[rb], minlength=n_scope)
            G = np.bincount(scope, weights=g, minlength=n_scope)
            cur = np.divide(Yb, T, out=np.zeros(n_scope), where=T > 0)
            pi = np.divide(Yb + G, T, out=np.zeros(n_scope), where=T > 0) + fill_s[:-1]
            cur_all, pi_all = Yb.sum() / T.sum(), (Yb.sum() + G.sum()) / T.sum() + fill_s[-1]
            sp = spin_up(cur, pi)
            d_out.append(np.r_[pi - cur, pi_all - cur_all])
            s_out.append(np.r_[sp, (share * sp).sum() if share is not None else spin_up(cur_all, pi_all)])
    return np.mean(d_out, axis=0), np.mean(s_out, axis=0)


def estimates(*, player, scope, scope_names, modeled, leaf, rec, cmp_sets, keep_rec, a, w, y, M, W, in_cmp, S,
              fill_rows, fills, rule_mask, rules_per_scope, spins, boot_reps, boot_seed, cf_reps, cf_seed) -> dict:
    """D.est：{'all' | 群: {cur, pi, d, d_ci, spin_up, spin_up_ci, cf_d, cf_spin_up, d_leaf, fill, nofill_d, nofill_spin,
    rules, dp_share, …}}。fill_rows：每列屬於第幾筆補位（−1 = 不是）；fills：five_feelings 的 placed。"""
    n_scope, n_p = len(scope_names), int(player.max()) + 1
    total_w5 = float(w[leaf >= 0].sum())                 # five.py 的 impact_pp 以實驗的 w_cap 總和為分母
    phi = np.zeros(len(w))
    se_parts = []                                         # 每筆補位：(各範圍 w_cap 佔比, 標準誤（加權和尺度）)
    for i, p in enumerate(fills):
        rows = fill_rows == i
        sw = float(w[rows].sum())
        if sw <= 0:
            continue
        phi[rows] -= p["impact_pp"] / 100 * total_w5 * w[rows] / sw      # impact_pp 正 = 留存損失 → 留存變化取負
        lo, hi = p.get("impact_ci") or (p["impact_pp"], p["impact_pp"])
        se_parts.append((np.bincount(scope[rows], weights=w[rows], minlength=n_scope) / sw,
                         (hi - lo) / 3.92 / 100 * total_w5))
    spin_total = sum(spins.get(s, 0) for s in scope_names)
    share = np.array([spins.get(s, 0) / spin_total for s in scope_names]) if modeled and spin_total else None

    rng = np.random.default_rng(boot_seed)
    Ts, Ys, Gs = [], [], []
    for start in range(0, boot_reps + 1, 200):
        k = min(200, boot_reps + 1 - start)
        R = rng.poisson(1.0, size=(n_p, k)).astype(float)
        if start == 0:
            R[:, 0] = 1.0
        T, Y, G = scope_totals(player, scope, n_scope, leaf, rec, a, w, y, M, W, in_cmp, R, S)
        Ts.append(T), Ys.append(Y), Gs.append(G)
    T, Y, G = np.hstack(Ts), np.hstack(Ys), np.hstack(Gs)
    T_all, Y_all, G_all = T.sum(axis=0), Y.sum(axis=0), G.sum(axis=0)
    fill_s = np.r_[np.bincount(scope, weights=phi, minlength=n_scope) / T[:, 0], phi.sum() / T_all[0]]
    se_s = np.sqrt(np.r_[sum((sh * se / T[:, 0]) ** 2 for sh, se in se_parts) if se_parts else np.zeros(n_scope),
                         sum((se / T_all[0]) ** 2 for _, se in se_parts) if se_parts else 0.0])
    noise = rng.normal(size=(n_scope + 1, T.shape[1])) * se_s[:, None]
    noise[:, 0] = 0.0
    cur = np.vstack([Y / T, Y_all / T_all])
    pi_leaf = np.vstack([(Y + G) / T, (Y_all + G_all) / T_all])
    pi = pi_leaf + fill_s[:, None] + noise
    sp, sp_leaf = spin_up(cur, pi), spin_up(cur, pi_leaf)
    if share is not None:                                 # 全部玩家 = 各群局數提升率依局數比例加權
        sp[-1], sp_leaf[-1] = (share[:, None] * sp[:-1]).sum(axis=0), (share[:, None] * sp_leaf[:-1]).sum(axis=0)
    cf_cmp = [set() if keep_rec[l] else set(cmp_sets[l]) for l in range(len(rec))]
    cf_d, cf_sp = _crossfit(player, scope, n_scope, leaf, rec, cf_cmp, a, w, y, M, W, in_cmp, S, fill_s, share,
                            cf_reps, cf_seed)
    out = {}
    names = [*scope_names, "all"]
    dp = np.r_[np.bincount(scope, weights=rule_mask.astype(float), minlength=n_scope) /
               np.maximum(np.bincount(scope, minlength=n_scope), 1), rule_mask.mean()]
    for i, s in enumerate(names):
        d = pi[i] - cur[i]
        out[s] = {"cur": float(cur[i, 0]), "pi_leaf": float(pi_leaf[i, 0]), "pi": float(pi[i, 0]),
                  "d_leaf": float(pi_leaf[i, 0] - cur[i, 0]), "d_leaf_ci": _pct_ci(pi_leaf[i, 1:] - cur[i, 1:]),
                  "fill": float(fill_s[i]), "fill_se": float(se_s[i]), "d": float(d[0]), "d_ci": _pct_ci(d[1:]),
                  "spin_up": float(sp[i, 0]), "spin_up_ci": _pct_ci(sp[i, 1:]),
                  "spin_up_pooled": float(spin_up(cur[i, 0], pi[i, 0])),
                  "nofill_d": float(pi_leaf[i, 0] - cur[i, 0]), "nofill_spin": float(sp_leaf[i, 0]),
                  "cf_d": float(cf_d[i]), "cf_spin_up": float(cf_sp[i]),
                  "rules": int(rules_per_scope.get(s, 0)), "dp_share": float(dp[i])}
    return out


# ---------------------------------------------------------------------------
# 組出報告資料 D
# ---------------------------------------------------------------------------
def _group_meta(split: str, modeled: list[str], unmodeled: list[str], regroup: dict, n_trees: int) -> dict:
    if split in GROUP_INFO:                               # 其他程式登記的分群（例如 fast_tagger 的快層分層）
        g = GROUP_INFO[split]
        return {"group_word": g["word"], "group_titles": {x: f"{x}的玩家" for x in modeled}, "group_rows": g["rows"],
                "group_head": g["head"], "group_note": g["note"], "how": g["how"], "flow_extra": g["flow_extra"]}
    word = GROUP_WORD.get(split, split)
    if split == "lifecycle":
        merged = {g: [g, *[k for k, v in regroup.items() if v == g]] for g in modeled}
        rows = [[g, "＋".join(merged[g]) + ("（含無紀錄）" if g == "新手" else ""), LIFE_REAL.get(g, g)] for g in modeled]
        titles = {g: f"{g}玩家" + (f"（當週：{LIFE_REAL[g]}）" if g in LIFE_REAL else "") for g in modeled}
        note = "系統標籤是依上週行為貼的；放到當週代表的狀態如右欄。" + \
            ("".join(f"本版把「{k}」併入「{v}」。" for k, v in regroup.items()))
        how = f"依生命週期分 {n_trees} 群" + ("（" + "、".join(f"{k}併入{v}" for k, v in regroup.items()) + "）" if regroup else "")
        head = ["本報告的群", "系統標籤", "當週代表"]
    elif split == "value":
        rows = [[g, g, "建模"] for g in modeled] + [[g, g, "不建模：維持現行分派"] for g in unmodeled]
        titles = {g: f"價值等級{g}的玩家" for g in modeled}
        note = "系統標籤是依上週行為貼的價值等級；只對列為建模的群長樹，其他群不套用規則、維持現行分派。"
        how = f"依價值等級分群，對 {'、'.join(modeled)} {len(modeled)} 群各長一棵樹（其他群不建模）"
        head = ["本報告的群", "系統標籤", "規則"]
    else:
        rows, titles, note, how, head = [], {}, "", "所有玩家共用一棵樹", ["", "", ""]
    return {"group_word": word, "group_titles": titles, "group_rows": rows, "group_head": head, "group_note": note,
            "how": how, "flow_extra": f"和上週的{word}標籤"}


def _rule_simple(rf: dict, labels: dict, imp_top: str | None) -> tuple[str, str]:
    """（「規則很單純」的第一句, 重要度方塊的補充句）：各樹第一個問題；整棵樹合併成一片葉子（根是葉子或補位）= 不分支。"""
    roots = {}
    for name, t in rf["trees"].items():
        r = t["nodes"][t["root"]]
        roots[name] = None if ("arm" in r or "all" in r) else r
    branching = [k for k, v in roots.items() if v]
    flat = [k for k, v in roots.items() if not v]
    flat_txt = f"（{'、'.join(flat)}樹不分支，整群一個建議）" if flat else ""
    feats = {roots[k]["feature"] for k in branching}
    if len(feats) != 1:
        parts = [f"{k}「{short_label(roots[k]['feature'], labels)[0]}」" for k in branching]
        return ("各樹第一個問題：" + "、".join(parts) if parts else "每棵樹都不分支") + flat_txt, ""
    f = feats.pop()
    lab = short_label(f, labels)[0]
    who = f"{len(branching)} 棵樹第一個問題都是" if len(branching) > 1 else f"{branching[0]}樹第一個問題是"
    text = f"{who}「{lab}」"
    thr = [roots[k]["threshold"] for k in branching if "threshold" in roots[k]]
    if f == "SY_balanceToBet" and thr:
        lo, hi = min(thr), max(thr)
        text += f"，分界約 {lo:.0f} 注" if round(lo) == round(hi) else f"，分界約 {lo:.0f}–{hi:.0f} 注"
    same = ""
    if imp_top == lab:
        same = f"{len(branching)} 棵樹的第一個問題都是它" if len(branching) > 1 else f"{branching[0]}樹的第一個問題就是它"
    return text + flat_txt, same


def report_data(*, exp_label: str, rule_file: dict, info: dict, tree_rules: dict, leaf_conf: dict, five: dict | None,
                U: pd.DataFrame, ps, le: dict, versions: dict[str, str], spins_total: int, max_loss: float,
                fill_label: str, source: str, valid_days: int, boot_reps: int = 2000, cf_reps: int = 100,
                boot_seed: int = 20261029, cf_seed: int = 7) -> tuple[dict, dict]:
    """（報告資料 D, 檢查結果）。U：驗證期間、arm 已知的決策點，第 i 列 = ps 的第 i 列（_z = i）。"""
    labels = {**(tree_rules.get("labels") or {})}
    split = tree_rules["split"]
    col = rule_file["group"].get("column")
    n = len(U)
    walked = walk_rules(rule_file, U)
    tree_arr, node_arr, rule_arm = walked["tree"].to_numpy(), walked["node"].to_numpy(), walked["arm"].to_numpy()
    leaf_names = list(dict.fromkeys(lf for m in info["leaf_of"].values() for lf in m.values()))
    code_of = {lf: i for i, lf in enumerate(leaf_names)}
    key = pd.Series(tree_arr.astype(str), dtype=object) + "#" + pd.Series(node_arr.astype(str), dtype=object)
    leaf = key.map({f"{t}#{nid}": code_of[lf] for t, m in info["leaf_of"].items() for nid, lf in m.items()}) \
        .fillna(-1).astype(int).to_numpy()
    fill_rows = key.map({f"{t}#{nid}": i for t, m in info["fill_of"].items() for nid, i in m.items()}) \
        .fillna(-1).astype(int).to_numpy()
    best = leaf_conf["simple_best"]
    rec = np.array([ps.arms.index(best[lf]["arm"]) if best[lf].get("arm") else -1 for lf in leaf_names])
    keep_rec = np.array([best[lf].get("conf") not in ("高", "中", "低") for lf in leaf_names])

    a = U["_a"].to_numpy() if "_a" in U else ps.table["_a"].to_numpy()
    z = np.arange(n)
    w = U["w_cap"].to_numpy(dtype=float)
    y = 1 - U["churnNext20"].to_numpy(dtype=float)
    M = ps.M[z]
    modeled_rows = np.flatnonzero(leaf >= 0)
    df = pd.DataFrame({"葉子": np.array(leaf_names, dtype=object)[leaf[modeled_rows]], "_a": a[modeled_rows],
                       "_z": z[modeled_rows], "w_cap": w[modeled_rows], "arm": U["arm"].to_numpy()[modeled_rows]})
    df, cr = common_range(df, ps.P, le)
    Wm = calibrate_leaf_weights(df, ps.Z, float(le.get("balance_tolerance", 0.05))) \
        if le.get("balance_calibration", True) else df["W"].to_numpy()
    W, in_cmp, S = np.zeros(n), np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)
    W[modeled_rows], in_cmp[modeled_rows], S[modeled_rows] = Wm, df["比較"].to_numpy(), df["共同範圍"].to_numpy()
    cmp_sets = [tuple(cr.get(lf, {}).get("比較", ())) for lf in leaf_names]

    # 檢查：共同範圍內的雙重穩健留存要等於 evaluate 寫下的（同一份傾向分數、共同範圍與校準）
    diffs = []
    for l, lf in enumerate(leaf_names):
        r = rec[l]
        if r < 0 or r not in cmp_sets[l] or best[lf].get("retention") is None or keep_rec[l]:
            continue
        s = S & (leaf == l)
        k = in_cmp & (leaf == l) & (a == r)
        dr = (w[s] * M[s, r]).sum() / w[s].sum() + (W[k] * (y[k] - M[k, r])).sum() / W[k].sum()
        diffs.append(abs(dr - best[lf]["retention"]))
    checks = {"dr_max_diff": max(diffs) if diffs else 0.0}
    budget = ((five or {}).get("no_spin_loss") or {})             # 各樹建議規則的提升 = five.py 的 rule_gain_pp
    if budget:
        g = gain_rows(leaf, rec, a, w, y, M, W, in_cmp, S)
        total5 = float(w[leaf >= 0].sum())
        mine = pd.Series(g).groupby(tree_arr).sum() / total5 * 100
        checks["rule_gain_max_diff"] = max(abs(float(mine.get(t, 0.0)) - v["rule_gain_pp"]) for t, v in budget.items())

    # 群與範圍
    if col:
        groups = U[col].astype(str).map(lambda v: rule_file["group"].get("regroup", {}).get(v, v)).to_numpy()
        modeled = [g for g in rule_file["group"]["trees"] if g in set(groups)]
        others = sorted(set(groups) - set(modeled))
        scope_names = [*modeled, *others]
    else:
        groups, modeled, others, scope_names = np.full(n, "all", dtype=object), [], [], ["全部"]
    scope = pd.Series(groups).map({g: i for i, g in enumerate(scope_names)}).fillna(0).astype(int).to_numpy() \
        if col else np.zeros(n, dtype=int)
    player = pd.factorize(U["member_account"])[0]

    # 各群驗證期局數：依 session 局數（最大 session_spin_idx ＋ 1）比例分攤逐日 stats.spins 合計
    sess = pd.DataFrame({"p": U["member_account"].to_numpy(), "s": U["session_id"].to_numpy(),
                         "i": U["session_spin_idx"].to_numpy(), "g": groups}).groupby(["p", "s"]).agg(
        i=("i", "max"), g=("g", "first"))
    by_g = (sess["i"] + 1).groupby(sess["g"]).sum()
    spins = {g: int(round(spins_total * by_g.get(g, 0) / by_g.sum())) for g in scope_names}
    spins["all"] = int(spins_total)

    tree_of_group = rule_file["group"].get("trees") or {}
    n_rules = {t: sum(1 for m in [info["leaf_of"][t]] for nid, lf in m.items() if nid not in info["fill_of"][t]
                      and best[lf].get("arm")) + len(info["fill_of"][t]) for t in rule_file["trees"]}
    rules_per_scope = {g: n_rules.get(tree_of_group.get(g), 0) for g in modeled}
    rules_per_scope["all"] = sum(n_rules.values())
    est = estimates(player=player, scope=scope, scope_names=scope_names, modeled=modeled, leaf=leaf, rec=rec,
                    cmp_sets=cmp_sets, keep_rec=keep_rec, a=a, w=w, y=y, M=M, W=W, in_cmp=in_cmp, S=S,
                    fill_rows=fill_rows, fills=(five or {}).get("placed") or [], rule_mask=np.array([x is not None
                                                                                                    for x in rule_arm]),
                    rules_per_scope=rules_per_scope, spins=spins, boot_reps=boot_reps, boot_seed=boot_seed,
                    cf_reps=cf_reps, cf_seed=cf_seed)

    # 版本配比（未加權）、留存 × 餘額還夠下幾注
    vorder = [short(v) for v in versions]
    actual = np.array([short(v) for v in U["arm"].astype(str)], dtype=object)
    after = np.array([short(r) if r is not None else x for r, x in zip(rule_arm, actual)], dtype=object)

    def shares(arr, mask):
        tot = max(int(mask.sum()), 1)
        return [round(100 * float(((arr == v) & mask).sum()) / tot, 1) for v in vorder]

    everyone = np.ones(n, dtype=bool)
    churn = U["churnNext20"].to_numpy(dtype=float)
    bucket = balance_bucket(U["SY_balanceToBet"].to_numpy(dtype=float), float(rule_file["missing"]["fill"]))
    nb = len(BALANCE_EDGES) + 1
    cnt, ch = np.bincount(bucket, minlength=nb), np.bincount(bucket, weights=churn, minlength=nb)
    ret_all = [round(100 * (1 - ch[i] / cnt[i]), 1) if cnt[i] else None for i in range(nb)]

    def gret(g):
        m = groups == g
        c, h = np.bincount(bucket[m], minlength=nb), np.bincount(bucket[m], weights=churn[m], minlength=nb)
        return [round(100 * (1 - h[i] / c[i]), 1) if c[i] else ret_all[i] for i in range(nb)]

    mixb = [[round(100 * cnt[i] / n, 2), round(100 * ch[i] / max(ch.sum(), 1), 2)] for i in range(nb)]
    mix = {"all": {"s0": shares(actual, everyone), "s1": shares(after, everyone)},
           "changed": {"s1": float((after != actual).mean())},
           "life": {g: {"s0": shares(actual, groups == g), "s1": shares(after, groups == g)} for g in modeled},
           "hotspot": [sum(r[0] for r in mixb[:HOTSPOT_BUCKETS]), sum(r[1] for r in mixb[:HOTSPOT_BUCKETS])],
           "mixb": mixb, "ret_all": ret_all, "gret": {g: gret(g) for g in modeled}}

    # 樹、葉子
    trees, qt = plain_trees(rule_file, info, tree_rules, five, labels)
    paths = leaf_paths(trees)
    leaves = {}
    placed = (five or {}).get("placed") or []
    for t, m in info["leaf_of"].items():
        for nid, lf in m.items():
            if nid in info["fill_of"][t]:
                p = placed[info["fill_of"][t][nid]]
                name = f"{lf} 補位{short(p['version'])}"
                leaves[name] = {"path": paths[name], "parent": lf, "g": t, "v": short(p["version"]), "conf": "補位",
                                "over": bool(p["gap_pp"] > max_loss), "reason": "", "ret": 100 * p["retention_v"],
                                "alt": [short(p["base_version"]), 100 * p["retention_base"]],
                                "n": int(p["decision_points"]), "share": float(p["share"]), "gap": float(p["gap_pp"]),
                                "gap_ci": [float(x) for x in p["gap_ci"]],
                                # 報告的「整體留存變化」：正 = 補位較高（= −impact_pp）；gap 仍是原建議 − 補位
                                "impact": -float(p["impact_pp"]),
                                "impact_ci": [-float(p["impact_ci"][1]), -float(p["impact_ci"][0])],
                                "after": [short(x) for x in p.get("after") or []]}
            elif lf not in leaves:
                b = best[lf]
                leaves[lf] = {"path": paths[lf], "g": t, "v": short(b.get("arm")), "conf": b.get("conf"),
                              "ret": None if b.get("retention") is None else 100 * b["retention"],
                              "alt": [short(b["second_arm"]), 100 * b["second_retention"]] if b.get("second_arm") else None,
                              "n": int(b["leaf_decision_points"]),
                              "leafret": None if b.get("leaf_retention") is None else 100 * b["leaf_retention"]}
    imp = importance(tree_rules, labels)
    rule_simple, root_same = _rule_simple(rule_file, labels, imp[0][0] if imp else None)
    comp = [b for b in best.values() if b.get("conf") in ("高", "中", "低") and b.get("comparable_share") is not None]
    overlap = round(100 * sum(b["comparable_share"] * b["leaf_decision_points"] for b in comp)
                    / max(sum(b["leaf_decision_points"] for b in comp), 1))
    unplaced = [{"v": short(u["version"]), "tree": u.get("tree", ""), "reason": u["reason"],
                 "removed": u["reason"] == SPIN_LOSS} for u in (five or {}).get("unplaced") or []]
    regroup = rule_file["group"].get("regroup") or {}
    gm = _group_meta(split, modeled, others, regroup, len(rule_file["trees"]))
    tr = tree_rules
    unmodeled_share = float(np.isin(groups, others).mean()) if others else 0.0
    unmodeled_txt = f"{'、'.join(others)}不建模（佔 {unmodeled_share:.0%} 決策點），不套用規則、維持現行分派" if others else ""
    limits = [f"只有 {valid_days} 天驗證資料；換一段期間結果可能不同。",
              "預期效果是用歷史資料回推，沒有計入玩家行為改變（例如留更久後狀態不同），也沒有計入碼量與實際 RTP。",
              "信心低與補位的規則，差距可能來自玩家狀態，不一定是版本本身的效果，需 A/B 確認。"]
    if placed:
        limits.append(f"補位族群的留存差是只在補位族群（這條補位涵蓋的決策點）裡估的，補位最多比原建議低 {max_loss:g} 個百分點；"
                      "部分補位那一小塊可比較的時間點不到一半，估計較不穩。")
    if unmodeled_txt:
        limits.append(unmodeled_txt + "；這些決策點已計入「全部玩家」的現況與照規則。")
    limits.append("體感版本名稱與代號的對應是推測，系統尚未正式填寫版本對應表。")
    tag_txt = "無" if tr["tags"] == "none" else tr["tags"].replace("_", "＋")
    meta = {
        **gm,
        "title": f"{exp_label} 體感決策樹",
        "eyebrow": f"遊戲 {tr['game_id']} · {tr['agent_code']} / {tr['currency']} · {exp_label}（{split}／{tag_txt}）",
        "lead": f"每個決策點依玩家的{gm['group_word']}走一棵決策樹，葉子就是要發的版本代號；條件都是下注前就知道的資訊。"
                "以下用驗證期資料回推預期效果，實際效果以 A/B 測試為準。",
        "flow": [["整理資料", f"從注單每 20 局取一個時間點（決策點），記下玩家當下的餘額、單注、今天輸贏與局數，{gm['flow_extra']}。"],
                 ["長決策樹", f"用 {tr['train_start'][5:]}～{tr['train_end'][5:]} 的資料，{gm['how']}，找出「什麼狀態的玩家接下來 20 局容易離開」。"],
                 ["比較體感", f"用 {tr['valid_start'][5:]}～{tr['valid_end'][5:]} 的資料，在樹的每一個分支裡，比較拿到不同體感的玩家留存，挑最好的當建議。"],
                 ["估效果", "把建議與補位版本的留存換掉現況，回推整體留存與局數會多多少；補位對留存的影響另外列出。"]],
        "periods": [f"訓練 {tr['train_start']}～{tr['train_end'][5:]}（美東）", f"驗證 {tr['valid_start']}～{tr['valid_end'][5:]}"],
        "valid_txt": f"{tr['valid_start'][5:]}～{tr['valid_end'][5:]}",
        "rule_simple": rule_simple, "root_same": root_same, "unmodeled_txt": unmodeled_txt,
        "limits": limits, "source": source, "fill_label": fill_label,
    }
    D = {"trees": trees, "qt": qt, "leaves": leaves, "imp": imp, "est": est, "mix": mix, "unplaced": unplaced,
         "spins": spins, "groups": modeled, "auc": [round(float(tr["auc_valid"]), 4)] if tr.get("auc_valid") else [],
         "dp": int(n), "players": int(U["member_account"].nunique()), "hard_max": None, "max_loss": max_loss,
         "overlap": overlap,
         "versions": [{"code": short(v), "full": v, "name": name, "cls": f"v{short(v)[1:]}"} for v, name in versions.items()],
         "meta": meta}
    return D, checks


def _clean(o):
    """JSON 不允許 NaN／inf → null；numpy 數字轉成 Python 數字。"""
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


_MARK = re.compile(r"^\s*(?:<!--|/\*) (full|simple):(start|end) (?:-->|\*/)\s*$")


def select_blocks(html: str, simple: bool) -> str:
    """模板裡的 full／simple 區塊：完整報告留 full、刪 simple，簡易報告反過來；標記行本身都刪掉
    （完整報告因此與加標記前的模板逐字相同）。"""
    drop, out, skipping = ("full" if simple else "simple"), [], False
    for line in html.split("\n"):
        m = _MARK.match(line)
        if m:
            if m.group(1) == drop:
                skipping = m.group(2) == "start"
            continue
        if not skipping:
            out.append(line)
    return "\n".join(out)


def simple_report_data(D: dict) -> dict:
    """簡易報告的資料：拿掉預期效果的估計（est、spins，原始碼裡也不留），只留規則涵蓋的決策點比例；
    說明文字中提到預期效果、回推整體留存的句子改掉或拿掉。"""
    S = {k: v for k, v in D.items() if k not in ("est", "spins")}
    S["simple"] = True
    S["coverage"] = D["est"]["all"]["dp_share"]
    meta = dict(D["meta"])
    meta["title"] = meta["title"].replace("體感決策樹", "簡易體感決策樹")
    meta["lead"] = meta["lead"].replace("以下用驗證期資料回推預期效果，實際效果以 A/B 測試為準。", "規則的實際效果以 A/B 測試為準。")
    meta["flow"] = [f for f in meta["flow"] if f[0] != "估效果"]
    meta["limits"] = [x.replace("；這些決策點已計入「全部玩家」的現況與照規則。", "。") for x in meta["limits"]
                      if not x.startswith("預期效果是用歷史資料回推")]
    meta["source"] = meta["source"].replace("；預期效果與版本變化以驗證期資料回推。", "；版本變化以驗證期資料回推。")
    S["meta"] = meta
    return S


def render_report(D: dict, template: Path = TEMPLATE) -> str:
    """把 D 放進模板（單一 HTML，離線可開）；D 有 simple → 簡易報告（拿掉預期效果的區塊）。"""
    html = select_blocks(template.read_text(encoding="utf-8"), bool(D.get("simple")))
    data = json.dumps(_clean(D), ensure_ascii=False, allow_nan=False).replace("</", "<\\/")
    title = D["meta"]["title"].replace("&", "&amp;").replace("<", "&lt;")
    return html.replace("__TITLE__", title).replace("__DATA__", data)
