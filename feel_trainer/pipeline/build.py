# -*- coding: utf-8 -*-
"""
第二段：逐桶建立逐手序列、狀態、Y、決策點、權重、特徵（SPEC 5.1–6），合併後附加慢層標籤與分群欄位（7、8.1）。

每桶依序：
  ⓪ raw_row_stats         R8 建模前檢查：原始列逐日 × 付費／免費 × 版本的 hit_rate、RTP 材料（第 12 節）
  ① merge_free_spins      逐手序列：排序、併入免費局（5.1）
  ② add_pool_state        逐手狀態：日水池（5.2）                                ┐ 在完整序列上計算
  ③ add_sessions          session 表與 Y、截尾、窗口主版本（5.3、5.4）           ┘
  ④ select_decisions      抽決策點：session 起點在本次 build 的日子、未截尾、主版本 ≥ arm_dominance（5.4）
  ⑤ add_weights           附加 w_cap，不刪列（5.5）
  ⑥ add_features          快層特徵（第 6 節；SY_slotLevel 除外）
合併後：attach_slot_level  當手的玩家等級（6.6，等級區間檔）
        attach_tags        每個決策點取該玩家 week_index < W 的最新一筆標籤、上週是否用卡牌、分群欄位（7、8.1）
→ 依 session_date 一天一檔寫入逐日 dataset（store.py）。
③ 之後只篩選列或附加欄位，不平移、不重算（5.0）。

一次 build 處理一段連續的日子；決策點的 session_date（session 起點的美東日期）決定它屬於哪一天，跨午夜的 session
整段歸起點那天。一天的決策點與 build 一次建幾天無關（截尾以該日為準、session_id 含日期）。
dataset 欄位順序見 DATASET_COLUMNS。
"""
from __future__ import annotations

import json
import logging
import re
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from feel_trainer.pipeline.data import (
    OUTCOMES,
    TZ,
    DataCheckError,
    lit_et,
    outcome_expr,
    peak_rss_mb,
)
from feel_trainer.pipeline.store import current_tag_weeks, write_json
from feel_trainer.paths import RunPaths, StorePaths, card_tag_path, level_path, rel, tag_dir

N_DEBUG_PLAYERS = 5
PLAYER = "member_account"
NA_ARM = "<NA>"

# 快層（第 6 節）
#   GP_ ：水池類，只用當手之前的手
#   SY_ ：系統端狀態：當手下注額、是否 BUY、下注前餘額、餘額 ÷ 下注額、session 起始餘額
#   NGP_：由水池與系統端組合的衍生特徵（用到當手開獎前資訊）
GP_FEATURES = (
    "GP_dailySpinCount",                              # 6.2 日水池
    *(f"GP_dailyRate_{o}" for o in OUTCOMES),
    "GP_dailyRtp",
    "GP_dailyMaxMultiplier",                          # 今日當手之前各手 贏分 ÷ 下注額 的最大值（含 BUY 手）
    "GP_dailyRate_FREE_GAME",                         # 今日含 FreeGame 的手數比例（當手之前）
    "GP_dailyNoWin_x_spins",                          # 6.3 交互作用與多條件
    "GP_flag_dryLong",
    "GP_dailyPeakBalance",                            # 6.5 今日最高／最低餘額：當手之前各手下注前／開獎後餘額
    "GP_dailyLowBalance",
    "GP_noWinStreak",                                 # 6.5 上一手與今日注額：本 session 當手之前連續未中手數
    "GP_lastSpinGapSec",                              # 距上一個付費手的秒數（上限 pre_hours）
    "GP_lastBet",                                     # 本 session 上一個非 BUY 手的注額
    "GP_dailyBetMax",                                 # 今日當手之前非 BUY 手的最大注額
    "GP_dailyBetUpCount",                             # 今日當手之前的升注次數（非 BUY 手之間）
    "GP_dailyBetDownCount",                           # 今日當手之前的降注次數（非 BUY 手之間）
)
SY_FEATURES = (
    "SY_bet",                                         # 當手下注額
    "SY_isBuyFeature",                                # 當手是否購買特色
    "SY_balance",                                     # 當手下注前餘額
    "SY_balanceToBet",                                # 當手下注前餘額 ÷ 當手下注額
    "SY_first_balance",                               # session 第一手下注前餘額（整個 session 固定）
    "SY_slotLevel",                                   # 6.6 當手的玩家等級（等級區間檔；合併後附加）
)
NGP_FEATURES = (
    "NGP_dailyTotalWinToBet",                         # 今日總贏分（gamePotSave totalWin 的日版本，到當手之前）÷ 當手下注額
)
FEATURES = (*GP_FEATURES, *SY_FEATURES, *NGP_FEATURES)   # = model.yaml fast 列出的欄位（含註解掉、暫不放進 X 的）
LEVEL_FEATURES = ("SY_slotLevel",)                          # 合併後由 attach_slot_level 附加，不在分桶中間檔
LABEL_COLUMNS = ("churnNext20", "w_cap")
# 分桶中間檔；week_start 只供 attach_tags 合併標籤，不進 dataset
PART_COLUMNS = (
    PLAYER, "spin_ts", "session_date", "session_id", "session_spin_idx", "week_start",
    "game_version", "arm", "arm_ratio", *(f for f in FEATURES if f not in LEVEL_FEATURES), *LABEL_COLUMNS,
)
# 6.6 等級區間檔（data_loader/level_loader.py --per-level）：檔名結尾 _{起}_{迄}.parquet（當地日，UTC−4）
LEVEL_READ_COLUMNS = ("member_account", "level", "last_utc")
LEVEL_FILE_DAYS = re.compile(r"_(\d{8})_(\d{8})\.parquet$")
SESSION_ID_STRIDE = 1000      # dataset 的 session_id = session_date（yyyymmdd）× 1000 ＋ 該玩家當天第幾個 session

# 7、8.1
# 週標籤表的類別標籤 → dataset 欄位（lifecycle、value_combined 另有無紀錄的補法與分群用途）
EXTRA_TAGS = {
    "TAG_bet_points": "bet_points_tag",               # 總下注額
    "TAG_avg_bet_points": "avg_bet_points_tag",       # 平均下注額
    "TAG_bet_counts": "bet_counts_tag",               # 下注手數
    "TAG_fund_level": "fund_level_tag",               # 資金水位
    "TAG_buy_feature": "buy_feature_tag",             # 購買特色
    "TAG_bet_intensity": "bet_intensity_tag",         # 下注強度
}
TAG_READ_COLUMNS = ("member_account", "week_index", "is_zero_fill", "lifecycle_tag", "value_combined_tag",
                    *EXTRA_TAGS.values())
NEW_PLAYER_LIFECYCLE = "新手"
NO_RECORD_VALUE = "無紀錄"
TAG_SOURCE_PREV, TAG_SOURCE_OLDER, TAG_SOURCE_NONE = "W-1", "更早", "無紀錄"
TAG_FEATURES = ("TAG_lifecycle", "TAG_value_combined", "TAG_card", *EXTRA_TAGS)   # 可放進 X 的慢層欄位（第 7 節）
TAG_COLUMNS = (*TAG_FEATURES, "TAG_source", "TAG_week_index", "TAG_is_zero_fill")
SEG_COLUMNS = ("SEG_lifecycle", "SEG_value")              # split = lifecycle／value（8.1）

# dataset 欄位順序：索引 → 遊戲版本 → 快層（GP_ → SY_ → NGP_）→ 慢層（TAG_）→ 分群（SEG_）→ Y／權重
INDEX_COLUMNS = (PLAYER, "spin_ts", "session_date", "session_id", "session_spin_idx", "week_index")
VERSION_COLUMNS = ("game_version", "arm", "arm_ratio")
DATASET_COLUMNS = (*INDEX_COLUMNS, *VERSION_COLUMNS, *FEATURES, *TAG_COLUMNS, *SEG_COLUMNS, *LABEL_COLUMNS)

log = logging.getLogger("feel_trainer.pipeline.build")


@dataclass(frozen=True)
class BuildParams:
    window: int                       # churn_window_spins（同時是決策間隔）
    session_gap: timedelta
    return_window: timedelta
    days: tuple[date, ...]            # 美東；只抽 session 起點在這些日期的決策點（本次 build 的連續日子）
    data_end: datetime                # 美東，tz-aware；讀取範圍終點（後段不足時為快取終點）
    arm_dominance: float
    player_day_cap: float
    dry_min_spins: int
    seed: int
    version_map: dict
    provisional_arm: bool = False     # True：version_map 未填完時以 game_version 暫代 arm
    post_hours: timedelta = timedelta(hours=12)   # 截尾以 session 起點日為準：session 須在隔天 0 點 ＋ 此值前結束（5.3）
    spin_gap_cap: timedelta = timedelta(hours=6)  # GP_lastSpinGapSec 的上限 = pre_hours（讀取範圍往前多讀的長度，6.5）

    @property
    def arms(self) -> tuple[str, ...]:
        if self.provisional_arm:
            return tuple(sorted(self.version_map))
        return tuple(sorted({v for v in self.version_map.values() if v is not None}))


def params_from_config(cfg: dict, meta: dict, provisional_arm: bool) -> BuildParams:
    """meta：第一段的回傳（本次 build 的連續日子 first_day～last_day 與讀取範圍）。"""
    derived = cfg["features"]["derived"]
    first, last = date.fromisoformat(meta["first_day"]), date.fromisoformat(meta["last_day"])
    return BuildParams(
        window=int(cfg["labels"]["churn_window_spins"]),
        session_gap=timedelta(minutes=cfg["labels"]["session_gap_minutes"]),
        return_window=timedelta(hours=cfg["labels"]["return_window_hours"]),
        days=tuple(first + timedelta(days=i) for i in range((last - first).days + 1)),
        data_end=datetime.fromisoformat(meta["read_plan"]["data_end"]),
        arm_dominance=float(cfg["labels"]["arm_dominance"]),
        player_day_cap=float(cfg["weighting"]["player_day_cap"]),
        dry_min_spins=int(derived["dry_min_spins"]),
        seed=int(cfg["seed"]),
        version_map=dict(cfg["modules"]["version_map"]),
        provisional_arm=provisional_arm,
        post_hours=timedelta(hours=float(cfg["data"].get("post_hours", 0))),
        spin_gap_cap=timedelta(hours=float(cfg["data"]["pre_hours"])),
    )


def _ratio(num: pl.Expr, den: pl.Expr) -> pl.Expr:
    """除以 0（或分母缺值）→ 缺值（6.1）。"""
    return pl.when(den > 0).then(num.cast(pl.Float64) / den).otherwise(None)


def rows_by_day(df: pl.DataFrame, day_col: str) -> dict[str, dict]:
    """group_by 的結果 → {日期字串: {欄: 值}}（逐日統計）。"""
    return {str(r.pop(day_col)): r for r in df.iter_rows(named=True)}


def count_by_day(df: pl.DataFrame, day_col: str = "session_date") -> dict[str, int]:
    g = df.group_by(day_col).len()
    return {str(d): n for d, n in zip(g[day_col].to_list(), g["len"].to_list())}


def add_stats(a: dict, b: dict) -> dict:
    """逐鍵相加（巢狀 dict 遞迴）：合併各桶的逐日統計、或彙總多天。"""
    out = dict(a)
    for k, v in b.items():
        out[k] = add_stats(out.get(k, {}), v) if isinstance(v, dict) else out.get(k, 0) + (v or 0)
    return out


# ---------------------------------------------------------------------------
# ① 逐手序列
# ---------------------------------------------------------------------------
def merge_free_spins(raw: pl.DataFrame, late_after: timedelta = timedelta(minutes=30)) -> tuple[pl.DataFrame, dict]:
    """依 member_account、seq 穩定排序，把 bet_points = 0 的列併入同玩家前一個付費手。

    回傳（付費手表, 統計）。統計：
      r6_orphan_free_rows  找不到前一個付費手而排除的 bet_points = 0 列（R6）
      free_merged          併入的 bet_points = 0 列
      free_late / free_late_prize  其中晚於付費手 late_after 以上才出現的列數與贏分（待確認事項）
      by_day               以上各項依該列的美東日期分開（逐日 dataset 的報告用）
    """
    raw = (
        raw.sort([PLAYER, "seq"])
        .with_columns(is_paid=pl.col("bet_points") > 0)
        .with_columns(spin_no=pl.col("is_paid").cast(pl.Int64).cum_sum().over(PLAYER))
    )
    # 間隔要在篩選前算：組內第一列才是付費手
    raw = raw.with_columns(late=(pl.col("ts") - pl.col("ts").first().over([PLAYER, "spin_no"])) > late_after)
    free = raw.filter(~pl.col("is_paid") & (pl.col("spin_no") > 0))
    stats = {
        "r6_orphan_free_rows": raw.filter(pl.col("spin_no") == 0).height,
        "free_merged": free.height,
        "free_late": int(free["late"].sum()),
        "free_late_prize": int(free.filter(pl.col("late"))["prize"].sum()),
        "free_prize": int(free["prize"].sum()),
    }
    merged, late = pl.col("spin_no") > 0, (pl.col("spin_no") > 0) & pl.col("late")
    per_day = raw.filter(~pl.col("is_paid")).group_by(et_date=pl.col("ts").dt.date()).agg(
        r6_orphan_free_rows=(~merged).sum(), free_merged=merged.sum(), free_late=late.sum(),
        free_late_prize=pl.col("prize").filter(late).sum(), free_prize=pl.col("prize").filter(merged).sum(),
    )
    stats["by_day"] = rows_by_day(per_day, "et_date")
    spins = (
        raw.filter(pl.col("spin_no") > 0)
        .group_by([PLAYER, "spin_no"], maintain_order=True)
        .agg(
            spin_ts=pl.col("ts").first(),
            bet=pl.col("bet_points").first(),
            balance_before=pl.col("points").first(),
            game_version=pl.col("game_version").first(),   # 付費手的版本；免費局列不影響
            is_buy=pl.col("is_buy").first(),               # 付費手的 game_mode
            is_free=pl.col("is_free").first(),             # 付費手含 FreeGame（game_mode 位元 2；開獎結果）
            prize=pl.col("prize").sum(),
            balance_after=pl.col("last_points").last(),
            n_free=pl.len() - 1,
        )
    )
    spins = spins.with_columns(mult=pl.col("prize").cast(pl.Float64) / pl.col("bet"))
    return spins.with_columns(outcome=outcome_expr(pl.col("mult"))), stats


def attach_arm(spins: pl.DataFrame, version_map: dict, provisional: bool) -> pl.DataFrame:
    """game_version → arm（第 4 節）。對應不到 → 缺值（R4，不進第 9–11 節）。"""
    if provisional:
        arm = pl.when(pl.col("game_version").is_in(list(version_map))).then(pl.col("game_version")).otherwise(None)
    else:
        mapping = {k: v for k, v in version_map.items() if v is not None}
        arm = pl.col("game_version").replace_strict(mapping, default=None, return_dtype=pl.String)
    return spins.with_columns(arm=arm)


# ---------------------------------------------------------------------------
# ② 逐手狀態
# ---------------------------------------------------------------------------
def add_pool_state(spins: pl.DataFrame) -> pl.DataFrame:
    """第 i 手的狀態只累計同一美東日內第 i − 1 手（含）以前的付費手（5.2）；含 FreeGame 手數同樣不含當手。

    「累計到本手 − 本手」等同「shift(1) 後依日分組累計」，單次掃描。
    今日最高／最低餘額：之前各手下注前與開獎後餘額的最高／最低值；今日最大倍數：之前各手 贏分 ÷ 下注額 的最大值（含 BUY 手）；
    今日最大注額：之前非 BUY 手的最大下注額；升降注：非 BUY 手與今日前一個非 BUY 手比較。今日首手（最大注額：今日還沒有非 BUY 手）缺值。
    """
    day = [PLAYER, "et_date"]
    nb_bet = pl.when(~pl.col("is_buy")).then(pl.col("bet"))            # BUY 手的下注額是購買價，不算注額檔位
    prev_nb_bet = nb_bet.shift(1).forward_fill().over(day)
    spins = spins.with_columns(
        et_date=pl.col("spin_ts").dt.date(),
        **{f"is_{o}": (pl.col("outcome") == o).cast(pl.Int64) for o in OUTCOMES},
        is_FREE_GAME=pl.col("is_free").cast(pl.Int64),
    ).with_columns(
        is_BET_UP=(~pl.col("is_buy") & (pl.col("bet") > prev_nb_bet)).fill_null(False).cast(pl.Int64),
        is_BET_DOWN=(~pl.col("is_buy") & (pl.col("bet") < prev_nb_bet)).fill_null(False).cast(pl.Int64),
        _peak=pl.max_horizontal("balance_before", "balance_after"),
        _low=pl.min_horizontal("balance_before", "balance_after"),
    )
    before = lambda col, keys: pl.col(col).cum_sum().over(keys) - pl.col(col)  # noqa: E731
    return spins.with_columns(
        st_d_count=pl.int_range(pl.len()).over(day),
        st_d_bet=before("bet", day),
        st_d_prize=before("prize", day),
        **{f"st_d_{o}": before(f"is_{o}", day) for o in OUTCOMES},
        st_d_FREE_GAME=before("is_FREE_GAME", day),
        st_d_bet_up=before("is_BET_UP", day),
        st_d_bet_down=before("is_BET_DOWN", day),
        st_d_peak_balance=pl.col("_peak").shift(1).cum_max().over(day),
        st_d_low_balance=pl.col("_low").shift(1).cum_min().over(day),
        st_d_max_mult=pl.col("mult").shift(1).cum_max().over(day),
        st_d_bet_max=nb_bet.cum_max().forward_fill().shift(1).over(day),
    ).select(pl.exclude("_peak", "_low"))


def add_session_state(spins: pl.DataFrame, p: BuildParams) -> pl.DataFrame:
    """6.5：本 session 當手之前連續未中手數、上一個非 BUY 手的注額（session 第一手：0／缺值）；
    距同玩家上一個付費手的秒數（不因 session 歸零；超過 spin_gap_cap 或之前沒有手 → spin_gap_cap）。

    上限 = pre_hours：dataset 的手都在讀取範圍起點 pre_hours 之後，上限內的上一手一定讀得到，
    所以一天的值與 build 一次建幾天無關。"""
    sess = [PLAYER, "session_id"]
    nowin = (pl.col("outcome") == "NO_WIN").cast(pl.Int64)
    cap = int(p.spin_gap_cap.total_seconds())
    spins = spins.with_columns(_run=(1 - nowin).cum_sum().over(sess), _nowin=nowin)
    return spins.with_columns(
        st_s_nowin_streak=pl.col("_nowin").cum_sum().over([*sess, "_run"]).shift(1).over(sess).fill_null(0),
        st_s_last_bet=pl.when(~pl.col("is_buy")).then(pl.col("bet")).shift(1).forward_fill().over(sess),
        st_gap_sec=pl.col("spin_ts").diff().over(PLAYER).dt.total_seconds().clip(upper_bound=cap).fill_null(cap),
    ).select(pl.exclude("_run", "_nowin"))


# ---------------------------------------------------------------------------
# ③ session、Y、截尾、窗口主版本
# ---------------------------------------------------------------------------
def add_window_dominance(spins: pl.DataFrame, arms: tuple[str, ...], window: int) -> pl.DataFrame:
    """窗口（第 i 至 i + window − 1 手或至 session 結束）內手數最多的 arm 與其佔比（5.4）。

    每個 arm 的窗口手數 = session 內累計次數在窗口尾 − 窗口頭前一手，單次掃描。
    """
    sess = [PLAYER, "session_id"]
    keys = (*arms, NA_ARM)
    arm_key = pl.col("arm").fill_null(NA_ARM)
    spins = spins.with_columns(**{f"_c{i}": (arm_key == a).cast(pl.Int32).cum_sum().over(sess) for i, a in enumerate(keys)})
    spins = spins.with_columns(**{
        f"_w{i}": (
            pl.col(f"_c{i}").shift(-(window - 1)).over(sess).fill_null(pl.col(f"_c{i}").last().over(sess))
            - pl.col(f"_c{i}") + (arm_key == a).cast(pl.Int32)
        )
        for i, a in enumerate(keys)
    })
    w_cols = [f"_w{i}" for i in range(len(keys))]
    dom_count = pl.max_horizontal(w_cols)
    dom_arm = pl.when(pl.col(w_cols[0]) == dom_count).then(pl.lit(keys[0]))
    for i in range(1, len(keys)):
        dom_arm = dom_arm.when(pl.col(w_cols[i]) == dom_count).then(pl.lit(keys[i]))
    win_len = pl.min_horizontal(pl.lit(window), pl.col("session_n") - pl.col("session_spin_idx"))
    spins = spins.with_columns(
        arm_ratio=dom_count.cast(pl.Float64) / win_len,
        dom_arm=pl.when(dom_arm == NA_ARM).then(None).otherwise(dom_arm),
    )
    return spins.select(pl.exclude([f"_c{i}" for i in range(len(keys))] + w_cols))


def add_sessions(spins: pl.DataFrame, p: BuildParams, pre_last: pl.DataFrame | None = None) -> pl.DataFrame:
    """建立 session 表並在每手標記決策點、Y、截尾、session 起點是否完整與窗口主版本（5.3、5.4）。

    pre_last：讀取範圍起點前 session_gap 內每位玩家最後一個付費手（UTC naive）。玩家在範圍內第一手與它的間隔
    ≤ session_gap 時，範圍內第一個 session 其實更早開始（起點是被讀取範圍切出來的）→ session_truncated。
    """
    sess_keys = [PLAYER, "session_id"]
    gap = pl.col("spin_ts").diff().over(PLAYER)
    spins = spins.with_columns(new_session=gap.is_null() | (gap > p.session_gap)) \
        .with_columns(session_id=pl.col("new_session").cast(pl.Int64).cum_sum().over(PLAYER))
    spins = spins.with_columns(
        session_spin_idx=pl.int_range(pl.len()).over(sess_keys),
        st_session_start_balance=pl.col("balance_before").first().over(sess_keys),
    )
    cut_players = pl.Series(PLAYER, [], dtype=pl.String)
    if pre_last is not None and pre_last.height:
        first_in = spins.group_by(PLAYER).agg(first_ts=pl.col("spin_ts").min())
        last_pre = pre_last.with_columns(pl.col("last_paid").dt.replace_time_zone("UTC").dt.convert_time_zone(TZ))
        cut_players = (first_in.join(last_pre, on=PLAYER)
                       .filter(pl.col("first_ts") - pl.col("last_paid") <= p.session_gap)[PLAYER])
    spins = spins.with_columns(
        session_truncated=(pl.col("session_id") == 1) & pl.col(PLAYER).is_in(cut_players.implode()),
    )

    # 截尾以 session 起點日為準（與 build 一次建幾天無關）：須在隔天 0 點 ＋ post_hours 前結束、且之後 return_window 都讀得到
    start_date = pl.col("session_start").dt.date()
    day_horizon = (start_date.cast(pl.Datetime("us")).dt.offset_by("1d").dt.replace_time_zone(TZ)
                   + pl.duration(seconds=p.post_hours.total_seconds()))
    sessions = (
        spins.group_by(sess_keys, maintain_order=True)
        .agg(session_end=pl.col("spin_ts").last(), session_start=pl.col("spin_ts").first(), session_n=pl.len())
        .with_columns(next_session_start=pl.col("session_start").shift(-1).over(PLAYER))
        .with_columns(
            session_churn=pl.col("next_session_start").is_null()
            | (pl.col("next_session_start") > pl.col("session_end") + p.return_window),
            session_censored=(pl.col("session_end") > day_horizon)
            | ((pl.col("session_end") + p.return_window) > lit_et(p.data_end)),
            session_day_no=pl.int_range(1, pl.len() + 1).over([PLAYER, start_date]),   # 該玩家當天第幾個 session
        )
    )
    spins = spins.join(
        sessions.select([*sess_keys, "session_start", "session_end", "session_n", "session_churn", "session_censored",
                         "session_day_no"]),
        on=sess_keys, how="left", maintain_order="left",
    )
    w = p.window
    spins = spins.with_columns(
        is_dp=pl.col("session_spin_idx") % w == 0,
        is_last_dp=pl.col("session_spin_idx") == (pl.col("session_n") - 1) // w * w,
    ).with_columns(
        churnNext20=(pl.col("is_last_dp") & pl.col("session_churn")).cast(pl.Int8),
        censored=pl.col("session_censored"),          # 看不完 Y 的 session 整段不抽（只刪最後一筆會讓流失率偏低）
    )
    return add_window_dominance(spins, p.arms, w)


def build_spin_table(raw: pl.DataFrame, p: BuildParams,
                     pre_last: pl.DataFrame | None = None) -> tuple[pl.DataFrame, dict]:
    """①②③：回傳（含狀態與 Y 的完整逐手表, 併入免費局的統計）。"""
    spins, merge_stats = merge_free_spins(raw, p.session_gap)
    spins = attach_arm(spins, p.version_map, p.provisional_arm)
    spins = add_pool_state(spins)
    return add_session_state(add_sessions(spins, p, pre_last), p), merge_stats


# ---------------------------------------------------------------------------
# ④ 決策點、⑤ 權重、⑥ 特徵
# ---------------------------------------------------------------------------
def add_features(df: pl.DataFrame, p: BuildParams) -> pl.DataFrame:
    """⑥ 由狀態算快層特徵（第 6 節）；只用開獎前已知的欄位，不用當手開獎結果。SY_slotLevel 合併後才附加（6.6）。"""
    df = df.with_columns(
        GP_dailySpinCount=pl.col("st_d_count"),
        **{f"GP_dailyRate_{o}": _ratio(pl.col(f"st_d_{o}"), pl.col("st_d_count")) for o in OUTCOMES},
        GP_dailyRtp=_ratio(pl.col("st_d_prize"), pl.col("st_d_bet")),
        GP_dailyRate_FREE_GAME=_ratio(pl.col("st_d_FREE_GAME"), pl.col("st_d_count")),
        SY_bet=pl.col("bet"),
        SY_isBuyFeature=pl.col("is_buy").cast(pl.Int8),
        SY_balance=pl.col("balance_before"),
        SY_balanceToBet=_ratio(pl.col("balance_before"), pl.col("bet")),
        SY_first_balance=pl.col("st_session_start_balance"),
        NGP_dailyTotalWinToBet=_ratio(pl.col("st_d_prize"), pl.col("bet")),
        GP_noWinStreak=pl.col("st_s_nowin_streak"),
        GP_lastSpinGapSec=pl.col("st_gap_sec"),
        GP_lastBet=pl.col("st_s_last_bet"),
        GP_dailyPeakBalance=pl.col("st_d_peak_balance"),
        GP_dailyLowBalance=pl.col("st_d_low_balance"),
        GP_dailyMaxMultiplier=pl.col("st_d_max_mult"),
        GP_dailyBetMax=pl.col("st_d_bet_max"),
        GP_dailyBetUpCount=pl.col("st_d_bet_up"),
        GP_dailyBetDownCount=pl.col("st_d_bet_down"),
    )
    medium_plus = pl.col("GP_dailyRate_MEDIUM_WIN") + pl.col("GP_dailyRate_BIG_WIN")     # 今日 7 倍以上比例
    return df.with_columns(
        GP_dailyNoWin_x_spins=pl.col("GP_dailyRate_NO_WIN") * pl.col("GP_dailySpinCount").cast(pl.Float64).log1p(),
        GP_flag_dryLong=((pl.col("GP_dailySpinCount") >= p.dry_min_spins) & (medium_plus == 0))
        .fill_null(False).cast(pl.Int8),
    )


def select_decisions(spins: pl.DataFrame, p: BuildParams) -> tuple[pl.DataFrame, dict]:
    """④ 只篩選列並附加特徵；回傳（決策點, 各步驟統計）。樣本的 arm = 窗口主版本。統計的 by_day 依 session_date 分開。"""
    funnel, counts = {}, {}
    dp = spins.filter(pl.col("is_dp"))
    funnel["dp_all"] = dp.height
    # 決策點歸屬日 session_date = session 起點的美東日期：跨午夜的 session 整段歸起點那天（訓練期間／驗證期間交界的 session 歸訓練日）
    dp = dp.with_columns(session_date=pl.col("session_start").dt.date()).filter(pl.col("session_date").is_in(list(p.days)))
    funnel["on_days"], counts["on_days"] = dp.height, count_by_day(dp)
    dp = dp.filter(~pl.col("censored"))
    funnel["after_censor"], counts["after_censor"] = dp.height, count_by_day(dp)
    dp = dp.filter(~pl.col("session_truncated"))                  # session 起點被讀取範圍切到 → 不抽
    funnel["after_session_start"], counts["after_session_start"] = dp.height, count_by_day(dp)

    dp = add_features(dp, p).with_columns(meet=pl.col("arm_ratio") >= p.arm_dominance)
    dom = dp.group_by("session_date", "meet").agg(
        n=pl.len(), churn=pl.col("churnNext20").cast(pl.Int64).sum(),
        rtp_sum=pl.col("GP_dailyRtp").sum(), rtp_n=pl.col("GP_dailyRtp").count(),
    )
    by_day: dict[str, dict] = {d: {"funnel": {}} for d in counts["on_days"]}
    for r in dom.iter_rows(named=True):
        by_day[str(r["session_date"])].setdefault("dominance", {})["meet" if r["meet"] else "miss"] = {
            k: r[k] for k in ("n", "churn", "rtp_sum", "rtp_n")}
    dominance = {}
    for day in by_day.values():
        dominance = add_stats(dominance, day.get("dominance", {}))

    dp = dp.filter(pl.col("meet")).with_columns(
        arm=pl.col("dom_arm"),
    )
    funnel["after_dominance"], counts["after_dominance"] = dp.height, count_by_day(dp)
    for step, c in counts.items():
        for d, n in c.items():
            by_day[d]["funnel"][step] = n
    return dp, {"funnel": funnel, "dominance": dominance, "by_day": by_day}


def add_weights(dp: pl.DataFrame, cap: float) -> tuple[pl.DataFrame, dict]:
    """⑤ w_cap = min(1, cap ÷ 玩家當天決策點數)；全部保留（5.5）。當天 = session_date（session 起點日）。"""
    keys = [PLAYER, "session_date"]
    dp = dp.with_columns(_n=pl.len().over(keys)).with_columns(
        w_cap=pl.min_horizontal(pl.lit(1.0), pl.lit(cap) / pl.col("_n"))
    )
    per_day = dp.group_by(keys).agg(pl.col("_n").first())
    stats = {
        "player_days": per_day.height,
        "player_days_capped": int((per_day["_n"] > cap).sum()),
        "n": dp.height,
        "players": dp[PLAYER].n_unique(),
        "churn_sum": int(dp["churnNext20"].cast(pl.Int64).sum()),
        "w_sum": float(dp["w_cap"].sum()),
        "wy_sum": float((dp["w_cap"] * dp["churnNext20"]).sum()),
    }
    days = per_day.group_by("session_date").agg(player_days=pl.len(), player_days_capped=(pl.col("_n") > cap).sum())
    rows = dp.group_by("session_date").agg(
        n=pl.len(), churn_sum=pl.col("churnNext20").cast(pl.Int64).sum(),
        w_sum=pl.col("w_cap").sum(), wy_sum=(pl.col("w_cap") * pl.col("churnNext20")).sum(),
    )
    stats["by_day"] = rows_by_day(days.join(rows, on="session_date"), "session_date")
    return dp.select(pl.exclude("_n")), stats


def dataset_session_id() -> pl.Expr:
    """dataset 的 session_id = session_date（yyyymmdd）× 1000 ＋ 該玩家當天第幾個 session（起點依序）。
    只由當天的資料決定，與 build 一次建幾天無關；（玩家, session_id）跨天也唯一。"""
    d = pl.col("session_date")
    ymd = d.dt.year().cast(pl.Int64) * 10_000 + d.dt.month().cast(pl.Int64) * 100 + d.dt.day().cast(pl.Int64)
    return ymd * SESSION_ID_STRIDE + pl.col("session_day_no").cast(pl.Int64)


def decision_table(spins: pl.DataFrame, p: BuildParams) -> tuple[pl.DataFrame, dict]:
    """④⑤⑥：回傳（決策點樣本, 統計）；session_id 換成 dataset 的編號（dataset_session_id）。"""
    dp, stats = select_decisions(spins, p)
    dp, wstats = add_weights(dp, p.player_day_cap)
    dp = dp.with_columns(
        week_start=pl.col("session_date") - pl.duration(days=pl.col("session_date").dt.weekday() - 1),
        session_id=dataset_session_id(),
    )
    by_day = stats.pop("by_day")
    for d, w in wstats.pop("by_day").items():
        by_day[d]["weights"] = w
    for r in dp.group_by("session_date", "arm").len().iter_rows(named=True):
        by_day[str(r["session_date"])].setdefault("arm_counts", {})[str(r["arm"])] = r["len"]
    return dp, {**stats, "weights": wstats, "by_day": by_day}


# ---------------------------------------------------------------------------
# 7、8.1：慢層標籤與分群欄位
# ---------------------------------------------------------------------------
def iso_week_index(d: date) -> int:
    y, w, _ = d.isocalendar()
    return y * 100 + w


def load_tag_rows(tag_dir: Path, week_starts: list[date]) -> dict[date, pl.DataFrame]:
    """讀需要的標籤列。as-of 快取（apply_week=W.parquet）只讀該週檔；否則讀整個週標籤快取。"""
    out = {}
    weekly = sorted(tag_dir.glob("week_index=*.parquet"))
    for w in week_starts:
        asof = tag_dir / f"apply_week={w:%Y-%m-%d}.parquet"
        if asof.exists():
            out[w] = pl.read_parquet(asof, columns=list(TAG_READ_COLUMNS))
        elif weekly:
            out[w] = pl.concat([pl.read_parquet(f, columns=list(TAG_READ_COLUMNS)) for f in weekly], how="diagonal_relaxed")
        else:
            raise DataCheckError(f"標籤快取 {tag_dir} 沒有 apply_week={w} 的檔案，請先執行 data_loader/tag_loader.py")
    return out


def latest_tags(rows: pl.DataFrame, week_start: date) -> pl.DataFrame:
    """7：每位玩家取 week_index < W 的最新一筆（含補零列）。"""
    w_idx = iso_week_index(week_start)
    latest = (rows.filter(pl.col("week_index") < w_idx)
              .sort([PLAYER, "week_index"], descending=[False, True])
              .unique(PLAYER, keep="first", maintain_order=True))
    return latest.select(
        PLAYER,
        TAG_week_index=pl.col("week_index"),
        TAG_is_zero_fill=pl.col("is_zero_fill"),
        TAG_lifecycle=pl.col("lifecycle_tag"),
        TAG_value_combined=pl.col("value_combined_tag"),
        **{col: pl.col(src) for col, src in EXTRA_TAGS.items()},
    )


def load_card_rows(path: Path, week_starts: list[date]) -> dict[date, pl.DataFrame]:
    """上週是否用卡牌（第 7 節，tmp_tagger 產生）：套用週 W → 在 W − 1 週有卡牌局的玩家。
    W − 1 週不完整（不在 manifest 的 apply_weeks）時不能判為 0 → DataCheckError。"""
    meta_path = path.with_suffix(".json")
    if not path.exists() or not meta_path.exists():
        raise DataCheckError(f"找不到卡牌週檔 {rel(path)}，請先執行 python -m tmp_tagger.card")
    known = set(json.loads(meta_path.read_text(encoding="utf-8"))["apply_weeks"])
    missing = [str(w) for w in week_starts if str(w) not in known]
    if missing:
        raise DataCheckError(f"卡牌週檔沒有套用週 {missing}（前一週不在注單快取內），請補抓注單後重跑 python -m tmp_tagger.card")
    rows = pl.read_parquet(path, columns=["apply_week", PLAYER])
    return {w: rows.filter(pl.col("apply_week") == w).select(PLAYER).unique() for w in week_starts}


def attach_tags(ds: pl.DataFrame, tag_rows: dict[date, pl.DataFrame], card_rows: dict[date, pl.DataFrame]) -> pl.DataFrame:
    """依決策點所在美東週 W 附加 week_index（= W）、TAG_ 慢層欄位與 SEG_ 分群欄位（只附加欄位）。

    week_index 是決策點自己的週；TAG_week_index 是實際取到的那筆標籤的週（< W 的最新一筆，無紀錄為空）。
    TAG_card：W − 1 週（週一～週日）有卡牌局 → 1，否則 0（card_rows[W] 是那些玩家）。
    EXTRA_TAGS（總下注額等 6 個類別標籤）：與價值等級相同，無紀錄 → 「無紀錄」。
    分群（8.1）：SEG_lifecycle = TAG_lifecycle、SEG_value = TAG_value_combined。
    """
    cards = pl.concat([rows.select(PLAYER).with_columns(week_start=pl.lit(w), TAG_card=pl.lit(1, pl.Int8))
                       for w, rows in card_rows.items()])
    ds = ds.join(cards, on=[PLAYER, "week_start"], how="left", maintain_order="left") \
        .with_columns(pl.col("TAG_card").fill_null(0))
    tags = pl.concat([latest_tags(rows, w).with_columns(week_start=pl.lit(w)) for w, rows in tag_rows.items()])
    week_idx = {w: iso_week_index(w) for w in tag_rows}
    prev_idx = {w: iso_week_index(w - timedelta(weeks=1)) for w in tag_rows}

    ds = ds.join(tags, on=[PLAYER, "week_start"], how="left", maintain_order="left").with_columns(
        week_index=pl.col("week_start").replace_strict(week_idx, return_dtype=pl.Int64),
        _prev_idx=pl.col("week_start").replace_strict(prev_idx, return_dtype=pl.Int64),
    )
    no_record = pl.col("TAG_week_index").is_null()
    ds = ds.with_columns(
        TAG_source=pl.when(no_record).then(pl.lit(TAG_SOURCE_NONE))
        .when(pl.col("TAG_week_index") == pl.col("_prev_idx")).then(pl.lit(TAG_SOURCE_PREV))
        .otherwise(pl.lit(TAG_SOURCE_OLDER)),
        TAG_lifecycle=pl.when(no_record).then(pl.lit(NEW_PLAYER_LIFECYCLE)).otherwise(pl.col("TAG_lifecycle")),
        TAG_value_combined=pl.when(no_record).then(pl.lit(NO_RECORD_VALUE)).otherwise(pl.col("TAG_value_combined")),
        **{col: pl.when(no_record).then(pl.lit(NO_RECORD_VALUE)).otherwise(pl.col(col)) for col in EXTRA_TAGS},
    ).with_columns(
        SEG_lifecycle=pl.col("TAG_lifecycle"),
        SEG_value=pl.col("TAG_value_combined"),
    )
    return ds.select(pl.exclude("_prev_idx"))


# ---------------------------------------------------------------------------
# 6.6：當手的玩家等級
# ---------------------------------------------------------------------------
def check_level_coverage(path: Path, days: list[date]) -> None:
    """等級區間檔的期間（檔名的當地日，含頭尾）要涵蓋每個 build 日 D 與 D ＋ 1（session 可延到隔天 post_hours）。"""
    m = LEVEL_FILE_DAYS.search(path.name)
    if not m:
        raise DataCheckError(f"等級區間檔名 {path.name} 沒有 _起_迄 日期")
    start, end = (datetime.strptime(x, "%Y%m%d").date() for x in m.groups())
    outside = [str(d) for d in days if d < start or d + timedelta(days=1) > end]
    if outside:
        raise DataCheckError(f"等級區間檔 {path.name} 涵蓋不到 {outside}；請用 data_loader/level_loader.py --per-level 抓更長的期間，"
                             "並改 config.yaml 的 data.level_file")


def check_supplements(cfg: dict, days: list[date]) -> None:
    """build 前先查：等級區間檔涵蓋這些日子、卡牌週檔有這些日子所在週（缺了在第一段之前就停下）。"""
    if not days:
        return
    check_level_coverage(level_path(cfg["data"]["level_file"]), days)
    if not level_path(cfg["data"]["level_file"]).exists():
        raise DataCheckError(f"找不到等級區間檔 {rel(level_path(cfg['data']['level_file']))}，"
                             "請先執行 python data_loader/level_loader.py --per-level")
    weeks = sorted({d - timedelta(days=d.weekday()) for d in days})
    load_card_rows(card_tag_path(cfg["data"]["agent_code"], cfg["data"]["currency"], cfg["data"]["game_id"]), weeks)


def load_level_rows(path: Path, players: pl.Series) -> pl.DataFrame:
    if not path.exists():
        raise DataCheckError(f"找不到等級區間檔 {rel(path)}，請先執行 python data_loader/level_loader.py --per-level")
    return pl.read_parquet(path, columns=list(LEVEL_READ_COLUMNS)).join(players.unique().to_frame(), on=PLAYER, how="semi")


def attach_slot_level(ds: pl.DataFrame, levels: pl.DataFrame) -> pl.DataFrame:
    """SY_slotLevel：當手時間 t 落在 (上一級最後出現, 本級最後出現] 的那一級＝最後出現 ≥ t 的最低一級；
    t 晚於最高一級的最後出現 → 最高一級；等級表沒有的玩家 → 缺值。只附加欄位，保持列序。"""
    lv = levels.select(PLAYER, "level", _t=pl.col("last_utc").cast(pl.Datetime("us"))).sort("_t", "level")
    q = ds.select(PLAYER, _t=pl.col("spin_ts").dt.convert_time_zone("UTC").dt.replace_time_zone(None)
                  .cast(pl.Datetime("us"))).with_row_index("_i").sort("_t")
    hit = q.join_asof(lv, on="_t", by=PLAYER, strategy="forward", check_sortedness=False)
    top = levels.group_by(PLAYER).agg(_top=pl.col("level").max())
    hit = hit.join(top, on=PLAYER, how="left").sort("_i")
    return ds.with_columns(SY_slotLevel=pl.coalesce(hit["level"], hit["_top"]).cast(pl.Int64))


# ---------------------------------------------------------------------------
# 逐桶處理（可平行）
# ---------------------------------------------------------------------------
def spin_stats(spins: pl.DataFrame, days: tuple[date, ...]) -> dict[str, dict]:
    """逐日（每手的美東日期，只算 days）：手數、倍數區間分佈與 RTP、R5 balance 不相接、同 session 相鄰付費手換版本、
    session 數（起點在該日）、起點被讀取範圍切到的 session 數。"""
    prev = lambda c: pl.col(c).shift(1).over(PLAYER)  # noqa: E731
    within = ~pl.col("new_session")
    flags = spins.select(
        PLAYER, "et_date", "outcome", "is_buy", "bet", "prize", "new_session",
        within=within,
        has_prev=prev("balance_after").is_not_null(),
        mismatch=prev("balance_after").is_not_null() & (pl.col("balance_before") != prev("balance_after")),
        switched=within & (pl.col("game_version") != prev("game_version")),
        bet_changed=within & (pl.col("bet") != prev("bet")),
    ).filter(pl.col("et_date").is_in(list(days)))
    g = flags.group_by("et_date").agg(
        spins=pl.len(), players=pl.col(PLAYER).n_unique(), buy_spins=pl.col("is_buy").sum(),
        sum_bet=pl.col("bet").sum(), sum_prize=pl.col("prize").sum(), sessions=pl.col("new_session").sum(),
        within_total=(pl.col("has_prev") & pl.col("within")).sum(),
        within_mismatch=(pl.col("mismatch") & pl.col("within")).sum(),
        between_total=(pl.col("has_prev") & ~pl.col("within")).sum(),
        between_mismatch=(pl.col("mismatch") & ~pl.col("within")).sum(),
        within_spins=pl.col("within").sum(), switched=pl.col("switched").sum(),
        switched_bet_changed=(pl.col("switched") & pl.col("bet_changed")).sum(),
        kept_bet_changed=(pl.col("within") & ~pl.col("switched") & pl.col("bet_changed")).sum(),
    )
    outcome = flags.group_by("et_date", "outcome").len()
    truncated = count_by_day(spins.filter(pl.col("session_truncated") & (pl.col("session_spin_idx") == 0))
                             .with_columns(start_date=pl.col("session_start").dt.date()), "start_date")
    out = {}
    for d, r in rows_by_day(g, "et_date").items():
        out[d] = {
            **{k: r[k] for k in ("spins", "players", "buy_spins", "sum_bet", "sum_prize", "sessions")},
            "outcome_counts": {},
            "r5": {k: r[k] for k in ("within_total", "within_mismatch", "between_total", "between_mismatch")},
            "version_switch": {k: r[k] for k in ("within_spins", "switched", "switched_bet_changed", "kept_bet_changed")},
            "truncated_sessions": truncated.get(d, 0),
        }
    for r in outcome.iter_rows(named=True):
        out[str(r["et_date"])]["outcome_counts"][r["outcome"]] = r["len"]
    return out


def raw_row_stats(raw: pl.DataFrame, days: tuple[date, ...]) -> dict[str, dict]:
    """R8 建模前檢查（第 12 節）：逐日（每一列的美東日期，只算 days）× 付費手（bet_points > 0，paid）／免費手
    （bet_points = 0，free）× game_version 的列數、prize > 0 的列數、Σbet_points、Σprize。
    用去重後的原始列，免費手不併入付費手；回傳 {日期: {"r8": {"paid"|"free": {game_version: {...}}}}}。"""
    g = (
        raw.filter(pl.col("ts").dt.date().is_in(list(days)))
        .group_by(et_date=pl.col("ts").dt.date(),
                  kind=pl.when(pl.col("bet_points") > 0).then(pl.lit("paid")).otherwise(pl.lit("free")),
                  game_version=pl.col("game_version").fill_null(""))
        .agg(rows=pl.len(), hit_rows=(pl.col("prize") > 0).sum(),
             sum_bet=pl.col("bet_points").sum(), sum_prize=pl.col("prize").sum())
    )
    out: dict[str, dict] = {}
    for r in g.iter_rows(named=True):
        day = out.setdefault(str(r["et_date"]), {"r8": {"paid": {}, "free": {}}})
        day["r8"][r["kind"]][r["game_version"]] = {k: int(r[k]) for k in ("rows", "hit_rows", "sum_bet", "sum_prize")}
    return out


def process_bucket(bucket: int, p: BuildParams, debug: bool, store: StorePaths, rp: RunPaths) -> dict:
    """處理一個桶：寫出暫存的 dataset_parts/bucket=XX.parquet，回傳統計（by_day：本次各天的逐日統計）。"""
    t0 = time.time()
    raw = pl.read_parquet(store.buckets / f"bucket={bucket:02d}" / "*.parquet", hive_partitioning=False)
    n_raw = raw.height
    if not store.pre_range_last.exists():
        raise DataCheckError(f"找不到 {rel(store.pre_range_last)}：第一段沒有完成，請重跑 build")
    pre_last = pl.read_parquet(store.pre_range_last).join(raw.select(PLAYER).unique(), on=PLAYER, how="semi")
    raw_stats = raw_row_stats(raw, p.days)
    spins, merge_stats = build_spin_table(raw, p, pre_last)
    del raw
    dp, dstats = decision_table(spins, p)
    dp.select(PART_COLUMNS).write_parquet(store.dataset_parts / f"bucket={bucket:02d}.parquet", compression="zstd")

    if debug and dp.height:
        rng = np.random.default_rng([p.seed, bucket])
        players = dp[PLAYER].unique().sort()
        player = players[int(rng.integers(players.len()))]
        rp.state_debug.mkdir(parents=True, exist_ok=True)
        debug_cols = [c for c in spins.columns if not c.startswith("is_") or c in ("is_dp", "is_last_dp", "is_buy")]
        (spins.filter(pl.col(PLAYER) == player).select(debug_cols)
         .with_columns(pl.col(pl.Datetime).dt.to_string("%Y-%m-%d %H:%M:%S%z"))
         .write_csv(rp.state_debug / f"{p.days[0]}_bucket{bucket:02d}_{player}.csv"))

    per_spin_day = spin_stats(spins, p.days)
    by_day = {}
    for d in (str(x) for x in p.days):
        by_day[d] = {**per_spin_day.get(d, {}), **merge_stats["by_day"].get(d, {}), **dstats["by_day"].get(d, {}),
                     **raw_stats.get(d, {})}
    return {
        "bucket": bucket,
        "raw_rows": n_raw,
        "spins": spins.height,
        "players_spins": spins[PLAYER].n_unique(),
        "decisions": dp.height,
        "by_day": by_day,
        "seconds": round(time.time() - t0, 1),
        "peak_rss_mb": round(peak_rss_mb(), 1),
    }


def run_stage2(cfg: dict, meta: dict, provisional_arm: bool, store: StorePaths, rp: RunPaths,
               build_id: str, fingerprint: str) -> dict:
    """逐桶處理 → 合併 → 附加標籤與分群欄位 → 依 session_date 寫入逐日 dataset（每天一個 parquet ＋ json）；
    回傳並落地這次 build 的紀錄（builds/{build_id}.json）。"""
    from feel_trainer.pipeline.store import build_settings

    t0 = time.time()
    p = params_from_config(cfg, meta, provisional_arm)
    n_buckets = int(meta["n_buckets"])
    workers = int(cfg["compute"]["workers"])
    n_debug = min(N_DEBUG_PLAYERS, n_buckets)
    debug_buckets = set(np.random.default_rng(p.seed).choice(n_buckets, n_debug, replace=False).tolist())

    if store.dataset_parts.exists():
        shutil.rmtree(store.dataset_parts)  # 只清本程式自己產生的暫存
    store.dataset_parts.mkdir(parents=True)

    results = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(process_bucket, b, p, b in debug_buckets, store, rp) for b in range(n_buckets)]
        for f in futures:
            r = f.result()
            results.append(r)
            log.info("bucket %02d：%s 手 → %s 決策點（%.1fs，峰值 %.0f MB）",
                     r["bucket"], f"{r['spins']:,}", f"{r['decisions']:,}", r["seconds"], r["peak_rss_mb"])

    tag_t = time.time()
    ds = pl.read_parquet(store.dataset_parts / "*.parquet", hive_partitioning=False)
    weeks = sorted(ds["week_start"].unique().to_list())
    tdir = tag_dir(cfg["data"]["agent_code"], cfg["data"]["currency"], cfg["data"]["game_id"])
    ds = attach_slot_level(ds, load_level_rows(level_path(cfg["data"]["level_file"]), ds[PLAYER]))
    ds = attach_tags(ds, load_tag_rows(tdir, weeks), load_card_rows(card_tag_path(
        cfg["data"]["agent_code"], cfg["data"]["currency"], cfg["data"]["game_id"]), weeks))
    log.info("附加等級、標籤與分群欄位：%.1fs", time.time() - tag_t)

    tags_now = current_tag_weeks(cfg)
    day_stats: dict[str, dict] = {str(d): {} for d in p.days}
    for r in results:
        for d, st in r.pop("by_day").items():
            day_stats[d] = add_stats(day_stats[d], st)
    store.dataset_dir.mkdir(parents=True, exist_ok=True)
    for d in p.days:
        part = ds.filter(pl.col("session_date") == d).sort([PLAYER, "spin_ts"]).select(DATASET_COLUMNS)
        tmp = store.day(d).with_suffix(".parquet.tmp")
        part.write_parquet(tmp, compression="zstd")
        tmp.replace(store.day(d))
        write_json(store.day_meta(d), {
            "session_date": str(d), "build_id": build_id, "fingerprint": fingerprint,
            "provisional_arm": p.provisional_arm, "arms": list(p.arms), "rows": part.height,
            "tag_week": str(d - timedelta(days=d.weekday())), "stats": day_stats[str(d)],
        })
    shutil.rmtree(store.dataset_parts)

    build = {
        "build_id": build_id,
        "built_at": datetime.now().isoformat(timespec="seconds"),
        "run_name": rp.name,
        "first_day": meta["first_day"], "last_day": meta["last_day"],
        "fingerprint": fingerprint,
        "settings": build_settings(cfg),
        "provisional_arm": p.provisional_arm, "arms": list(p.arms),
        "stage1": meta,
        "tag_dir": tdir.name,
        "tag_weeks": {str(w): tags_now.get(str(w)) for w in weeks},
        "stage2": {
            "data_end": p.data_end.isoformat(),
            "buckets": results,
            "seconds": round(time.time() - t0, 1),
            "peak_rss_mb_main": round(peak_rss_mb(), 1),
        },
    }
    write_json(store.build_meta(build_id), build)
    log.info("第二段完成：%.1fs → %s（%s～%s，%s 筆）", build["stage2"]["seconds"], rel(store.dataset_dir),
             meta["first_day"], meta["last_day"], f"{ds.height:,}")
    return build
