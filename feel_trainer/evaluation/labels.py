# -*- coding: utf-8 -*-
"""葉子信心與版本的名稱（評估、補位、合併共用；不含 HTML）。"""
from __future__ import annotations

from feel_trainer.evaluation.leaf_eval import KEEP_CURRENT

NOT_COMPARABLE = "無法比較"
FILL = "補位"                                 # 五個體感補位的葉子（five.py）

__all__ = ["FILL", "KEEP_CURRENT", "NOT_COMPARABLE", "arm_short", "display_conf", "short_leaf"]


def arm_short(arm) -> str:
    """22071_1.0.0_2 → _2。"""
    return "_" + arm.rsplit("_", 1)[-1] if isinstance(arm, str) and "_" in arm else str(arm)


def short_leaf(name: str) -> str:
    """「高/L3」→「L3」（樹名已在小標題）。"""
    return str(name).split("/", 1)[-1]


def display_conf(row: dict) -> str:
    """葉子的信心：維持現狀；樣本足夠的版本不到兩個 → 無法比較；其他照 leaf_eval 的高／中／低。"""
    if row.get("信心") == KEEP_CURRENT:
        return KEEP_CURRENT
    return NOT_COMPARABLE if row["樣本足夠 arm 數"] < 2 else row["信心"]
