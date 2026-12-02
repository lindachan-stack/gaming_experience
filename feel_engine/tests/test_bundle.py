# -*- coding: utf-8 -*-
"""評估結果（evaluation/）寫入再讀回不變；feel_engine 不 import 產生頁面的程式。"""
from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np
import pandas as pd

from feel_engine.evaluation.bundle import VIEWS, read_bundle, write_bundle
from feel_engine.evaluation.five import FiveResult

PACKAGE = Path(__file__).resolve().parents[1]


def test_bundle_round_trip_keeps_tables_nodes_and_five_result(tmp_path):
    best = pd.DataFrame({"葉子": ["t/L1", "t/L2"], "樣本足夠 arm 數": [2, 1], "信心": ["中", "—"],
                         "最高留存 arm": ["a_0", "—"], "加權留存率": [0.93, np.nan], "葉子決策點": [100, 50]})
    stats = pd.DataFrame({"葉子": ["t/L1", "t/L1"], "arm": ["a_0", "a_1"], "加權留存率": [0.93, 0.91],
                          "樣本足夠": [True, True], "max_smd": [0.1, np.nan]})
    cis = {("t/L1", "a_0"): (0.9, 0.95), ("t/L1", "a_1"): (0.88, 0.94)}
    res = FiveResult(used=["a_0"], missing=["a_1"],
                     placed=[{"version": "a_1", "leaf": "t/L1", "gap_pp": np.float64(1.25), "gap_ci": (0.5, 2.0),
                              "decision_points": np.int64(40), "after": ("a_2",), "balanced": np.bool_(True)}],
                     need={"t": ["a_1"]}, no_spin_loss=True, rule_gain_pp={"t": 0.3})
    folder = write_bundle(tmp_path / "evaluation", info={"title": "實驗 1", "arms": ["a_0", "a_1"], "variant": None},
                          tables={v: (best, stats, cis) for v in VIEWS},
                          merged={"t": ({0}, {0: "t/L1–L2"})}, simple={"t": (set(), {1: "t/L1", 2: "t/L2"})},
                          fives=[("five", "五個體感1", {"max_loss_pp": 2.0}, res)]).parent
    b = read_bundle(folder)
    for view in VIEWS:
        got_best, got_stats, got_cis = b["tables"][view]
        pd.testing.assert_frame_equal(got_best, best)
        pd.testing.assert_frame_equal(got_stats, stats)
        assert got_cis == cis
    assert b["trees"]["t"]["merged"] == ({0}, {0: "t/L1–L2"}) and b["trees"]["t"]["simple"] == (set(), {1: "t/L1", 2: "t/L2"})
    five = b["fives"][0]
    assert (five["key"], five["label"], five["config"]) == ("five", "五個體感1", {"max_loss_pp": 2.0})
    got = five["result"]
    assert isinstance(got, FiveResult) and got.no_spin_loss and got.need == {"t": ["a_1"]} and got.rule_gain_pp == {"t": 0.3}
    p = got.placed[0]
    assert p["gap_pp"] == 1.25 and list(p["gap_ci"]) == [0.5, 2.0] and p["decision_points"] == 40 and p["balanced"] is True
    assert b["title"] == "實驗 1" and b["variant"] is None and not math.isnan(b["tables"]["orig"][0]["加權留存率"][0])


def test_algorithm_package_does_not_import_page_or_report_code():
    """演算法只寫資料檔：feel_engine 不 import report（本機的頁面與交付程式），也不再有 feel_engine.html。"""
    bad = []
    for path in PACKAGE.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = ([a.name for a in node.names] if isinstance(node, ast.Import)
                     else [node.module or ""] if isinstance(node, ast.ImportFrom) else [])
            bad += [f"{path.relative_to(PACKAGE)}: {n}" for n in names
                    if n == "report" or n.startswith(("report.", "feel_engine.html", "feel_engine.deliver"))]
    assert bad == []
    assert not (PACKAGE / "html").exists() and not (PACKAGE / "deliver").exists()
