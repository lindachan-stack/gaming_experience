# -*- coding: utf-8 -*-
"""體感決策樹的固定走樹函式：讀規則檔（JSON），回傳要發的版本代號。

規則檔每次重訓都會換；這支程式不用改（只用 Python 標準函式庫），所有實驗共用這一份。每棵樹一個規則檔，
可以只給一個，也可以把一個實驗資料夾的規則檔一起給，依玩家分群自動挑對應的那一棵。

用法：
    import glob, json
    from pick_arm import pick_arm

    rules = [json.load(open(p, encoding="utf-8")) for p in glob.glob("實驗5_lifecycle_tag_none/實驗5_*_決策樹規則檔.json")]
    arm = pick_arm(rules, group="活躍", x={"SY_balanceToBet": 12.3, "SY_balance": 860.0, ...})
    # → "22071_1.0.0_5"；None = 這個決策點不套用規則，維持現行分派

規則（與規則檔的 node_format 相同）：
  - group：玩家的分群標籤（規則檔 group.column）。先依 group.regroup 併類別，再由 group.trees 找到要走的樹；
    沒有任何規則檔列出這個群（例如不建模的群）→ None。group.column 為 null 時所有玩家都走 group.default_tree。
  - 每個節點用 id 取（id = 在 nodes 中的位置），從 root 開始：
      問題節點 {feature, op, threshold | value, yes, no}：條件成立走 yes，否則走 no；
      補位節點 {all: [條件…], yes, no}：所有條件都成立走 yes，否則走 no；
      葉子 {arm}：回傳 arm（null → None）。
  - 數值特徵缺值（None、NaN、空字串）以 missing.fill（-1）代入再比較；類別特徵先依 category_regroup 併類別，
    缺值不等於任何類別。
"""
from __future__ import annotations

import math


def _missing(v) -> bool:
    return v is None or v == "" or (isinstance(v, float) and math.isnan(v))


def _value(rules: dict, feature: str, x: dict):
    v = x.get(feature)
    if rules["features"].get(feature, {}).get("type") == "category":
        if _missing(v):
            return None
        v = str(v)
        return rules.get("category_regroup", {}).get(feature, {}).get(v, v)
    if _missing(v):
        return float(rules["missing"]["fill"])
    v = float(v)
    return float(rules["missing"]["fill"]) if math.isnan(v) else v


def _holds(rules: dict, cond: dict, x: dict) -> bool:
    op = cond["op"]
    if op in ("is_null", "not_null"):
        return _missing(x.get(cond["feature"])) == (op == "is_null")
    v = _value(rules, cond["feature"], x)
    if op == "<=":
        return v <= cond["threshold"]
    if op == ">":
        return v > cond["threshold"]
    if op == "==":
        return v == cond["value"]
    if op == "!=":
        return v != cond["value"]
    raise ValueError(f"不認得的條件：{cond}")


def tree_of(rules: dict, group) -> str | None:
    """分群標籤 → 要走的樹名稱；不套用規則 → None。"""
    g = rules["group"]
    if g.get("column") is None:
        return g.get("default_tree")
    if _missing(group):
        return None
    group = str(group)
    group = g.get("regroup", {}).get(group, group)
    return g["trees"].get(group)


def pick_arm(rules: dict | list[dict], group, x: dict) -> str | None:
    """回傳要發的版本代號；None = 維持現行分派。rules：一個規則檔或多個（依 group 挑出列有這個群的那一個）；
    x：特徵名稱 → 值（規則檔 features 列出的欄位）。"""
    if isinstance(rules, (list, tuple)):
        for one in rules:
            if tree_of(one, group) is not None:
                return pick_arm(one, group, x)
        return None
    name = tree_of(rules, group)
    if name is None:
        return None
    tree = rules["trees"][name]
    nodes = tree["nodes"]
    node = nodes[tree["root"]]
    while "arm" not in node:
        conds = node["all"] if "all" in node else (node,)
        node = nodes[node["yes"] if all(_holds(rules, c, x) for c in conds) else node["no"]]
    return node["arm"]
