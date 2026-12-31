# -*- coding: utf-8 -*-
"""實驗頁：五個體感的樹圖（補位子規則接在葉子上）；由評估結果組出整頁（合成資料）。"""
from __future__ import annotations

from reporter import pages
from reporter.experiment import augment_tree


TREE = [{"id": 0, "left": 1, "right": 2, "n": 1000, "churn": 0.1, "text": ["今日已玩手數", "≤ 35？"],
         "left_label": "是", "right_label": "否"},
        {"id": 1, "left": -1, "right": -1, "n": 400, "churn": 0.2, "leaf": "t/L1"},
        {"id": 2, "left": -1, "right": -1, "n": 600, "churn": 0.05, "leaf": "t/L2"}]
INFO = {1: {"name": "L1", "best": "_0", "color": "#0072B2", "conf": "中", "retention": 0.93},
        2: {"name": "L2", "best": "_2", "color": "#009E73", "conf": "高", "retention": 0.97}}
PLACE = {"version": "a_1", "leaf": "t/L1", "base_version": "a_0", "conditions": ["餘額÷下注額 ≤ 40", "今日已玩手數 ≤ 20"],
         "decision_points": 120, "leaf_decision_points": 400, "retention_v": 0.92, "gap_pp": 1.0}


def test_augment_tree_adds_sub_rule_question_and_fill_leaf():
    nodes, collapsed, info = augment_tree(TREE, set(), {1: "t/L1", 2: "t/L2"}, INFO, [PLACE], {"a_1": "#E69F00"})
    svg = pages.tree_svg(nodes, info, collapsed)
    q = next(n for n in nodes if n["id"] == 1)
    assert q["text"] == ["(補) 餘額÷下注額 ≤ 40", "且 今日已玩手數 ≤ 20？"]        # 補位的問題一律以「(補)」開頭
    for text in ("(補) 餘額÷下注額 ≤ 40", "且 今日已玩手數 ≤ 20？", "L1 補位", "補位 _1 · 92.0%", "比 _0 低 1.0 pp",
                 "驗證 120 筆", "L1 其餘", "驗證 280 筆", "最佳 _0 · 93.0%", "最佳 _2"):
        assert text in svg
    assert TREE[1]["left"] == -1 and 1 in INFO                       # 不改動傳入的節點與 info


def test_augment_tree_whole_leaf_and_collapsed_leaf():
    _, _, info = augment_tree(TREE, set(), {1: "t/L1", 2: "t/L2"}, INFO, [dict(PLACE, conditions=[])], {"a_1": "#E69F00"})
    assert info[1]["conf"] == pages.FILL and info[1]["name"] == "L1 補位"   # 子規則 = 整片葉子：直接改標
    merged = {0: {"name": "L1–L2", "best": "_0", "color": "#0072B2", "conf": "低", "retention": 0.93}}
    nodes, collapsed, info = augment_tree(TREE, {0}, {0: "t/L1–L2"}, merged,
                                          [dict(PLACE, leaf="t/L1–L2", leaf_decision_points=1000)], {"a_1": "#E69F00"})
    svg = pages.tree_svg(nodes, info, collapsed)
    assert collapsed == set() and "≤ 35？" not in svg and "L1–L2 補位" in svg and "驗證 880 筆" in svg


def test_augment_tree_chains_second_placement_on_rest():
    second = dict(PLACE, version="a_2", conditions=["今日已玩手數 > 50"], decision_points=100, leaf_decision_points=280,
                  after=["a_1"])
    nodes, collapsed, info = augment_tree(TREE, set(), {1: "t/L1", 2: "t/L2"}, INFO, [second, PLACE],
                                          {"a_1": "#E69F00", "a_2": "#CC79A7"})
    svg = pages.tree_svg(nodes, info, collapsed)
    for text in ("補位 _1 · 92.0%", "補位 _2 · 92.0%", "今日已玩手數 &gt; 50？", "驗證 280 筆", "驗證 100 筆", "驗證 180 筆"):
        assert text in svg
    assert sum(1 for n in nodes if n["left"] == -1) == 4                # L2、_1 補位、_2 補位、L1 其餘
    one = next(n for n in nodes if n.get("text") and "今日已玩手數 > 50？" in n["text"][-1])
    assert one["text"] == ["(補)", "今日已玩手數 > 50？"] and "補位條件" not in svg   # 一個條件也是「(補)」開頭
