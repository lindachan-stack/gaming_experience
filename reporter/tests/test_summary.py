# -*- coding: utf-8 -*-
"""實驗比較頁（summary.json → summary.html）（合成資料）。"""
from __future__ import annotations

from reporter.summary import render_summary

LE = {"min_overlap_share": 0.5, "dominant_share": 0.8}


def _exp(no, split, tags, label, listed=True, diff=None, verdict="基準", conf=None):
    return {"no": no, "split": split, "tags": tags, "label": label, "listed": listed, "auc": 0.81, "auc_lo": 0.80,
            "auc_hi": 0.82, "diff": diff, "diff_lo": None if diff is None else diff - 0.001,
            "diff_hi": None if diff is None else diff + 0.001, "verdict": verdict, "conf": conf}


def test_summary_page_links_experiments_and_flags_missing_and_unlisted():
    conf = {"n_leaves": 10, "counts": {"高": 5, "中": 2, "低": 2, "無法比較": 1, "維持現狀": 0}, "ratio": 0.7}
    data = {"experiments": [_exp(1, "all", "none", "all／無", conf=conf),
                            _exp(2, "value", "x", "value／x", listed=False, diff=0.004, verdict="較佳")],
            "missing": ["lifecycle／無"], "baseline_auc": 0.81, "n_common": 1234, "n_players": 56, "n_reps": 10,
            "run": {"agent_code": "TCG", "currency": "PHP", "game_id": "22071", "train_start": "2026-09-28",
                    "train_end": "2026-10-11", "valid_start": "2026-10-12", "valid_end": "2026-10-18"}}
    html = render_summary(data, LE, lambda s, t: f"{s}_tag_{t}.html")
    for text in ('href="all_tag_none.html"', "#1 all／無", "#2 value／x（清單外）", "實驗清單中尚未跑：lifecycle／無",
                 "不在實驗清單、但已跑過（附在最後）：value／x", "1,234 個決策點、56 位玩家", "TCG／PHP／22071",
                 "2026-10-12～2026-10-18", "+0.0040", "共同範圍不到葉子 50%", "超過 80%",
                 "<td><b>70%</b></td><td>10</td><td>5</td><td>2</td><td>2</td><td>1</td><td>0</td>",
                 "<td><b>70%</b>（7／10 片）</td>", "中高葉子佔比", "合併相近建議後的葉子"):
        assert text in html
    fast = render_summary(data, LE, lambda s, t: f"{s}_tag_{t}.html", no_prefix="F")
    assert "F1 all／無" in fast and "F2 value／x（清單外）" in fast and "#1 " not in fast
    v2 = render_summary(data, LE, lambda s, t: f"{s}_tag_{t}.html", no_prefix="V2_")
    assert "V2_1 all／無" in v2 and "V2_2 value／x（清單外）" in v2


def test_experiment_codes_follow_config():
    """快層＋慢層 V2_1…、快層分層 V2_F1…；config.yaml 的 experiment_code 可換代號（V2b → V2b_1、V2b_F1）。"""
    from reporter.deliver.build import exp_names
    from reporter.paths import exp_prefix

    assert exp_names(3, exp_prefix({})) == ("V2_3", "V2_3")
    assert exp_names(10, exp_prefix({}, fast=True)) == ("V2_F10", "V2_F10")
    v2b = {"experiment_code": "V2b"}
    assert exp_prefix(v2b) == "V2b_" and exp_prefix(v2b, fast=True) == "V2b_F"
