# -*- coding: utf-8 -*-
"""tmp_tagger/card.py：上週是否用卡牌（合成資料，不讀快取）。"""
from __future__ import annotations

from datetime import date, datetime

import polars as pl

from tmp_tagger.card import card_rows_by_week, complete_apply_weeks


def raw(rows):
    return pl.DataFrame(rows, schema={"member_account": pl.String, "create_at": pl.Datetime("us"),
                                      "game_version": pl.String, "bet_points": pl.Int64}, orient="row")


def test_card_rows_are_counted_in_the_et_week_and_applied_to_the_next_week():
    """美東週一～週日；UTC 2026-08-24 03:00 = 美東 08-23（週日）23:00 → 屬 08-17 那週、套用週 08-24。"""
    got = card_rows_by_week(raw([
        ("a", datetime(2026, 8, 24, 3, 0), "22071_card_1.0.0_4", 0),
        ("a", datetime(2026, 8, 24, 5, 0), "22071_card_1.0.0_4", 0),    # 美東 08-24 01:00 → 套用週 08-31
        ("b", datetime(2026, 8, 20, 5, 0), "22071_card_1.0.0_4", 0),
        ("c", datetime(2026, 8, 20, 5, 0), "22071_1.0.0_0", 0),          # 一般版本的免費局不算
        ("d", datetime(2026, 8, 20, 5, 0), "22071_card_1.0.0_4", 100),   # 付費手不算
    ]), "22071")
    assert sorted(got.rows()) == [(date(2026, 8, 24), "a", 1), (date(2026, 8, 24), "b", 1), (date(2026, 8, 31), "a", 1)]


def test_only_weeks_fully_inside_the_cache_are_complete():
    """注單快取 UTC 08-01～10-27：第一個完整美東週 08-03（UTC 08-03 04:00 起），最後一個 10-19～10-25。"""
    weeks = complete_apply_weeks(date(2026, 8, 1), date(2026, 10, 27))
    assert weeks[0] == date(2026, 8, 10) and weeks[-1] == date(2026, 10, 26)
    assert complete_apply_weeks(date(2026, 8, 4), date(2026, 8, 16)) == []    # 08-03 那週缺週一
