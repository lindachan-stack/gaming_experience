# -*- coding: utf-8 -*-
"""data_loader/level_loader.py 的等級區間表：錨點版本＋全遊戲分鐘下注 → 玩家在各時段的等級（合成資料，不連 DB）。"""
from __future__ import annotations

from datetime import datetime

import numpy as np
import polars as pl

from data_loader.level_loader import anchors_of, build_intervals, level_at

TH = np.array([100, 300, 600])            # 累積下注 ≥ 100 → 1 級、≥ 300 → 2 級、≥ 600 → 3 級
START, END = datetime(2026, 10, 5), datetime(2026, 10, 6)
T = lambda h, m, s=0: datetime(2026, 10, 5, h, m, s)  # noqa: E731


def bets(rows):
    return pl.DataFrame(rows, schema={'member_account': pl.String, 'bet_minute': pl.Datetime('us'), 'bet': pl.Int64},
                        orient='row')


def anchors(rows):
    return pl.DataFrame(rows, schema={'member_account': pl.String, 't': pl.Datetime('us'), 'tb': pl.Int64}, orient='row')


def test_level_rises_the_minute_after_bets_cross_a_threshold():
    """錨點 10:00:30 的 totalBet 150（含 10:00 那一分鐘的 50）；10:10 再下 100 → 350 跨過 300，10:11 起是 2 級。"""
    b = bets([('p1', T(10, 0), 50), ('p1', T(10, 5), 100), ('p1', T(10, 10), 100)])
    iv = build_intervals(anchors([('p1', T(10, 0, 30), 150)]), b, TH, START, END)
    assert iv.rows() == [('p1', 1, START, T(10, 11)), ('p1', 2, T(10, 11), END)]
    got = level_at(iv, pl.DataFrame({'member_account': ['p1', 'p1', 'p1'], 'time': [T(10, 10, 30), T(10, 11), T(23, 0)]}))
    assert got['level'].to_list() == [1, 2, 2]


def test_before_the_first_anchor_uses_that_anchor_backwards():
    """錨點前的時段：totalBet = 錨點 − 其間的下注；錨點 12:00 為 400、之前 09:00 下了 200 → 09:01 前是 200（1 級）。"""
    b = bets([('p1', T(9, 0), 200)])
    iv = build_intervals(anchors([('p1', T(12, 0), 400)]), b, TH, START, END)
    assert iv.rows() == [('p1', 1, START, T(9, 1)), ('p1', 2, T(9, 1), END)]


def test_players_without_anchor_are_left_out_and_query_returns_null():
    b = bets([('p1', T(10, 0), 50), ('p2', T(10, 0), 999)])
    iv = build_intervals(anchors([('p1', T(10, 0, 30), 150)]), b, TH, START, END)
    assert set(iv['member_account']) == {'p1'}
    got = level_at(iv, pl.DataFrame({'member_account': ['p2', 'p1'], 'time': [T(11, 0), T(11, 0)]}))
    assert got['level'].to_list() == [None, 1]                        # 保持輸入順序


def test_level_never_goes_down_when_anchors_disagree():
    """後一個錨點的 totalBet 比前一個重建值低（資料不一致）→ 等級維持，不倒退。"""
    iv = build_intervals(anchors([('p1', T(9, 0), 700), ('p1', T(12, 0), 500)]), bets([]), TH, START, END)
    assert iv.rows() == [('p1', 3, START, END)]


def test_each_anchor_resets_the_offset():
    """兩個錨點之間用前一個錨點；後一個錨點比重建值高（其間有漏抓的下注）→ 從後一個錨點起採用它。"""
    b = bets([('p1', T(10, 0), 50)])
    iv = build_intervals(anchors([('p1', T(9, 0), 120), ('p1', T(15, 0), 650)]), b, TH, START, END)
    assert iv.rows() == [('p1', 1, START, T(15, 0)), ('p1', 3, T(15, 0), END)]


def test_anchors_of_takes_first_and_last_version_per_day():
    docs = pl.DataFrame({'member_account': ['p1', 'p1'], 'first_utc': [T(9, 0), T(9, 0)], 'first_tb': [10, 10],
                         'last_utc': [T(18, 0), T(9, 0)], 'last_tb': [90, 10]})
    a = anchors_of(docs)
    assert a.rows() == [('p1', T(9, 0), 10), ('p1', T(18, 0), 90)]  # 去重
