# -*- coding: utf-8 -*-
"""
抓取 mochi.SlotLevelPool（玩家等級）每個當地日 × 玩家的第一版與最後一版，落地 parquet，供重建「下注當下的等級」。

規則見 .claude/agents/slot-level-pool.md：
  - 等級表時間是 UTC−4 的當地時間；本檔輸出的時間一律換成 UTC（+4 小時），與注單 create_at 對齊。
  - 同一份文件（id = 一位玩家）每次更新寫一列新版本，FINAL 不會去重；在 SQL 端 GROUP BY id 取第一版／最後一版。
  - agentAccount 是下層代理代碼（TCG／PHP 對應 FCTCG3001），不是 TCG。
  - modifyTime 不是分區鍵，每次查詢會掃該商戶幣別的全部分區，所以逐日查。

等級區間表（--intervals，只用本機快取、不連 DB）：
  10 月的版本很稀疏（一位玩家一天的版本數中位數 1），版本之間的升級由全部遊戲的下注推動，所以用重建：
      totalBet(t) = totalBet(錨點版本) − 累積下注(錨點) + 累積下注(t)
  - 累積下注 = 全部遊戲的「玩家 × 分鐘」下注累加（data_loader/bet_minute_loader.py）；版本算進它那一分鐘的下注。
  - 錨點 = 每個當地日的第一版與最後一版；每個時點用它之前最近的錨點（最早的錨點之前用第一個錨點）。
  - 等級 = 已跨過的門檻數；等級只升不降，取累計最大值。一分鐘內的下注讓等級改變時，新等級從下一分鐘起算。
  - 只算指定遊戲（預設 22071）有付費下注的玩家；沒有任何版本的玩家沒有錨點，不出現在表裡。
  一列 = 玩家在 [from_utc, to_utc) 是某個等級；查某時點的等級用 level_at()。

輸出：
  data/level/SlotLevelPool_doc_{AGENT_ACCOUNT}_{CUR}_{YYYYMMDD}_{YYYYMMDD}.parquet   一個當地日一檔（半開區間）
  data/level/level_thresholds_{AGENT_ACCOUNT}_{CUR}.parquet                        等級門檻
  data/level/level_intervals_{AGENT_ACCOUNT}_{CUR}_{YYYYMMDD}_{YYYYMMDD}.parquet  等級區間表（UTC 半開區間）
  data/level/SlotLevelPool_level_{AGENT_ACCOUNT}_{CUR}_{YYYYMMDD}_{YYYYMMDD}.parquet  玩家 × 等級：上一個等級的最後時間、
      本等級的最後／最早出現時間、版本數（--per-level；整段期間一次查，時間為 UTC）

用法（在專案根目錄執行）：
  python data_loader/level_loader.py --start 2026-09-26 --end 2026-10-27               # 抓版本：當地日（UTC−4），半開區間
  python data_loader/level_loader.py --start 2026-09-26 --end 2026-10-27 --intervals   # 產生區間表：UTC 日，半開區間
  python data_loader/level_loader.py --start 2026-09-01 --end 2026-10-27 --per-level   # 玩家 × 等級：當地日，半開區間

讀回：
  from data_loader.level_loader import load_level_docs, load_thresholds, level_of, load_intervals, level_at
"""
from __future__ import annotations

import argparse
import logging
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from db_manager import DatabaseManager  # noqa: E402

AGENT_ACCOUNT = 'FCTCG3001'   # 等級表的商戶：TCG／PHP 對應這一個下層代理
CURRENCY = 'PHP'
TO_UTC_HOURS = 4              # 等級表時間（UTC−4）＋ 4 小時 = UTC
USE_QUERY_CACHE = True
CACHE_DIR = PROJECT_ROOT / 'data' / 'level'

log = logging.getLogger('level_loader')

DOC_SQL = """
-- 粒度：玩家（一列一份文件）× 一個當地日
-- KEY：id
-- 分區：toYYYYMM(createTime)；本查詢濾 modifyTime，不裁剪分區
-- 來源：mochi.SlotLevelPool（唯讀；不加 FINAL，版本在 GROUP BY 去重）
SELECT id,
       any(memberAccount)                                  AS member_account,
       min(modifyTime) + toIntervalHour(%(to_utc_hours)s)  AS first_utc,
       argMin(totalBet, modifyTime)                        AS first_tb,
       argMin(level, modifyTime)                           AS first_lv,
       max(modifyTime) + toIntervalHour(%(to_utc_hours)s)  AS last_utc,
       argMax(totalBet, modifyTime)                        AS last_tb,
       argMax(level, modifyTime)                           AS last_lv,
       count()                                             AS n_versions
FROM mochi.SlotLevelPool
WHERE modifyTime >= %(start)s
  AND modifyTime <  %(end)s
  AND agentAccount = %(agent_account)s
  AND currency     = %(currency)s
GROUP BY id
ORDER BY first_utc, id
"""

PER_LEVEL_SQL = """
-- 粒度：玩家 × 等級（整段期間）
-- KEY：member_account, lv
-- 分區：toYYYYMM(createTime)；本查詢濾 modifyTime，不裁剪分區
-- 來源：mochi.SlotLevelPool（唯讀；不加 FINAL，版本在 GROUP BY 去重）
SELECT memberAccount                                       AS member_account,
       level                                               AS lv,
       min(modifyTime) + toIntervalHour(%(to_utc_hours)s)  AS first_utc,
       max(modifyTime) + toIntervalHour(%(to_utc_hours)s)  AS last_utc,
       count()                                             AS n_versions
FROM mochi.SlotLevelPool
WHERE modifyTime >= %(start)s
  AND modifyTime <  %(end)s
  AND agentAccount = %(agent_account)s
  AND currency     = %(currency)s
GROUP BY member_account, lv
ORDER BY member_account, last_utc
SETTINGS max_bytes_before_external_group_by = 4000000000, max_bytes_before_external_sort = 4000000000
"""

THRESHOLD_SQL = """
-- 粒度：等級
-- KEY：level
-- 分區：toYYYYMM(createTime)
-- 來源：mochi.SlotLevelPool（唯讀）
SELECT level AS lv, min(nextLevelBet) AS next_level_bet, max(nextLevelBet) AS nb_max
FROM mochi.SlotLevelPool
WHERE createTime >= %(start)s
  AND createTime <  %(end)s
  AND agentAccount = %(agent_account)s
  AND currency     = %(currency)s
GROUP BY lv
ORDER BY lv
"""


def doc_path(day: date) -> Path:
    return CACHE_DIR / f'SlotLevelPool_doc_{AGENT_ACCOUNT}_{CURRENCY}_{day:%Y%m%d}_{day + timedelta(days=1):%Y%m%d}.parquet'


def threshold_path() -> Path:
    return CACHE_DIR / f'level_thresholds_{AGENT_ACCOUNT}_{CURRENCY}.parquet'


def load_thresholds() -> np.ndarray:
    """等級門檻：第 L 個元素 = 從 L 級升到 L+1 級所需的累積下注（× 100）。"""
    return pd.read_parquet(threshold_path())['next_level_bet'].to_numpy()


def level_of(total_bet: pd.Series, thresholds: np.ndarray) -> pd.Series:
    """累積下注 → 等級（已跨過的門檻數，totalBet ≥ 門檻即升級）；total_bet 為 NaN 時回 NaN。"""
    lv = pd.Series(np.searchsorted(thresholds, total_bet.fillna(0), side='right'), index=total_bet.index)
    return lv.where(total_bet.notna())


def load_level_docs(start: str, end: str) -> pd.DataFrame:
    """讀回當地日 [start, end) 的「當地日 × 玩家」第一版／最後一版（時間為 UTC），依時間排序。"""
    days = pd.date_range(start, end, freq='D', inclusive='left').date
    missing = [str(d) for d in days if not doc_path(d).exists()]
    if missing:
        raise FileNotFoundError(f'缺少等級快取 {missing}，請先執行 python data_loader/level_loader.py')
    df = pd.concat([pd.read_parquet(doc_path(d)).assign(local_day=d) for d in days], ignore_index=True)
    return df.sort_values(['first_utc', 'id'], ignore_index=True)


# ---------------------------------------------------------------------------
# 等級區間表（只用本機快取）
# ---------------------------------------------------------------------------
GAME_ID = '22071'             # 只算這款遊戲有付費下注的玩家（玩家名單取自它的注單快取）
BET_CACHE = PROJECT_ROOT / 'data' / 'bet_records' / f'bet_records_TCG_{GAME_ID}_tz+0' / f'currency={CURRENCY}'
DT = pl.Datetime('us')


def interval_path(start: date, end: date) -> Path:
    return CACHE_DIR / f'level_intervals_{AGENT_ACCOUNT}_{CURRENCY}_{start:%Y%m%d}_{end:%Y%m%d}.parquet'


def anchors_of(docs: pl.DataFrame, which: tuple[str, ...] = ('first', 'last')) -> pl.DataFrame:
    """「當地日 × 玩家」的第一版／最後一版 → 錨點（member_account, t = 版本時間 UTC, tb = 該版 totalBet）。"""
    parts = [docs.select('member_account', t=pl.col(f'{w}_utc').cast(DT), tb=pl.col(f'{w}_tb').cast(pl.Int64)) for w in which]
    return pl.concat(parts).unique().sort('member_account', 't')


def build_intervals(anchors: pl.DataFrame, bets: pl.DataFrame, thresholds: np.ndarray,
                    start: datetime, end: datetime) -> pl.DataFrame:
    """錨點＋全遊戲分鐘下注 → 等級區間（member_account, level, from_utc, to_utc），UTC 半開區間 [start, end)。

    anchors：member_account, t, tb；bets：member_account, bet_minute（分鐘起點）, bet。只處理在 [start, end) 內有錨點的玩家。"""
    a = anchors.filter((pl.col('t') >= start) & (pl.col('t') < end))
    players = a.select('member_account').unique()
    b = (bets.join(players, on='member_account', how='semi')
         .filter((pl.col('bet_minute') >= start) & (pl.col('bet_minute') < end))
         .select('member_account', pl.col('bet_minute').cast(DT), pl.col('bet').cast(pl.Int64))
         .sort('member_account', 'bet_minute')
         .with_columns(cum=pl.col('bet').cum_sum().over('member_account')))
    # 錨點當下的累積下注：版本算進它那一分鐘的下注 → 偏移 = totalBet − 累積下注
    a = (a.with_columns(bet_minute=pl.col('t').dt.truncate('1m')).sort('member_account', 'bet_minute')
         .join_asof(b.select('member_account', 'bet_minute', 'cum'), on='bet_minute', by='member_account',
                    strategy='backward', check_sortedness=False)
         .with_columns(cum=pl.col('cum').fill_null(0))
         .with_columns(offset=pl.col('tb') - pl.col('cum'))
         .sort('member_account', 't'))
    # 事件：區間起點（累積 0）、每分鐘下注結束（下一分鐘起生效）、每個錨點
    ev = pl.concat([
        players.with_columns(time=pl.lit(start).cast(DT), cum=pl.lit(0, pl.Int64)),
        b.select('member_account', time=pl.col('bet_minute') + pl.duration(minutes=1), cum='cum'),
        a.select('member_account', time='t', cum='cum'),
    ]).filter(pl.col('time') < end).sort('member_account', 'time')
    off = a.select('member_account', time='t', offset='offset')
    ev = (ev.join_asof(off, on='time', by='member_account', strategy='backward', check_sortedness=False)
          .join_asof(off.rename({'offset': 'offset_next'}), on='time', by='member_account', strategy='forward',
                     check_sortedness=False)
          .with_columns(offset=pl.coalesce('offset', 'offset_next')).drop('offset_next'))
    level = np.searchsorted(thresholds, (ev['offset'] + ev['cum']).to_numpy(), side='right')
    ev = (ev.with_columns(level=pl.Series(level, dtype=pl.Int32))
          .with_columns(level=pl.col('level').cum_max().over('member_account')))    # 等級只升不降
    changed = ev.filter((pl.col('level') != pl.col('level').shift(1).over('member_account')).fill_null(True))
    return (changed.with_columns(to_utc=pl.col('time').shift(-1).over('member_account'))
            .with_columns(to_utc=pl.col('to_utc').fill_null(pl.lit(end).cast(DT)))
            .select('member_account', 'level', from_utc='time', to_utc='to_utc'))


def level_at(intervals: pl.DataFrame, points: pl.DataFrame, time_col: str = 'time') -> pl.DataFrame:
    """points（member_account, time_col）加上當時的等級 level；不在任何區間（沒有錨點、超出範圍）→ null。"""
    iv = intervals.sort('member_account', 'from_utc')
    out = (points.with_columns(pl.col(time_col).cast(DT)).with_row_index('_row').sort('member_account', time_col)
           .join_asof(iv, left_on=time_col, right_on='from_utc', by='member_account', strategy='backward',
                      check_sortedness=False)
           .with_columns(level=pl.when(pl.col(time_col) < pl.col('to_utc')).then(pl.col('level')))
           .sort('_row').drop('_row', 'from_utc', 'to_utc'))
    return out


def load_intervals(start: str, end: str) -> pl.DataFrame:
    path = interval_path(date.fromisoformat(start), date.fromisoformat(end))
    if not path.exists():
        raise FileNotFoundError(f'缺少 {path.name}，請先執行 python data_loader/level_loader.py --intervals')
    return pl.read_parquet(path)


def game_players(start: datetime, end: datetime) -> pl.DataFrame:
    """GAME_ID 注單快取中，UTC [start, end) 有付費下注的玩家。"""
    days = pd.date_range(start.date(), end.date(), freq='D', inclusive='left')
    files = [BET_CACHE / f'{d:%Y-%m-%d}.parquet' for d in days]
    missing = [f.name for f in files if not f.exists()]
    if missing:
        raise FileNotFoundError(f'缺少 {GAME_ID} 注單快取 {missing}，請先執行 python data_loader/bet_records_loader.py')
    return (pl.scan_parquet(files, hive_partitioning=False)
            .filter((pl.col('bet_points') > 0) & (pl.col('create_at') >= start) & (pl.col('create_at') < end))
            .select('member_account').unique().collect())


def run_intervals(args: argparse.Namespace) -> int:
    from data_loader.bet_minute_loader import day_path as bet_day_path
    s_day, e_day = date.fromisoformat(args.start), date.fromisoformat(args.end)
    start, end = datetime.combine(s_day, datetime.min.time()), datetime.combine(e_day, datetime.min.time())
    thresholds = load_thresholds()
    players = game_players(start, end)
    docs = pl.from_pandas(load_level_docs(args.start, args.end)).join(players, on='member_account', how='semi')
    bet_files = [bet_day_path(d) for d in pd.date_range(s_day, e_day, freq='D', inclusive='left')]
    missing = [f.name for f in bet_files if not f.exists()]
    if missing:
        raise FileNotFoundError(f'缺少全遊戲分鐘下注 {missing}，請先執行 python data_loader/bet_minute_loader.py')
    bets = pl.scan_parquet(bet_files).join(players.lazy(), on='member_account', how='semi').collect()
    log.info('%s 玩家 %s 位；有等級版本 %s 位（%.2f%%）；全遊戲分鐘下注 %s 列', GAME_ID, f'{players.height:,}',
             f'{docs["member_account"].n_unique():,}', 100 * docs['member_account'].n_unique() / players.height, f'{bets.height:,}')

    # 檢驗：只用每日最後一版當錨點，查第一版那一分鐘結束時的等級，和第一版記錄的等級比
    iv_last = build_intervals(anchors_of(docs, ('last',)), bets, thresholds, start, end)
    probe = (docs.filter(pl.col('first_utc') != pl.col('last_utc'))
             .select('member_account', time=pl.col('first_utc').cast(DT).dt.truncate('1m') + pl.duration(minutes=1),
                     actual=pl.col('first_lv').cast(pl.Int32)))
    got = level_at(iv_last, probe).drop_nulls('level')
    diff = got['level'] - got['actual']
    log.info('檢驗（沒拿來當錨點的第一版 %s 個）：等級一致 %.2f%%｜差 1 級以內 %.2f%%｜重建偏高 %.2f%%、偏低 %.2f%%',
             f'{got.height:,}', 100 * (diff == 0).mean(), 100 * (diff.abs() <= 1).mean(),
             100 * (diff > 0).mean(), 100 * (diff < 0).mean())

    iv = build_intervals(anchors_of(docs), bets, thresholds, start, end)
    path = interval_path(s_day, e_day)
    tmp = path.with_suffix('.parquet.tmp')
    iv.write_parquet(tmp)
    tmp.replace(path)
    log.info('等級區間 %s 列（玩家 %s 位、平均 %.1f 段）→ %s', f'{iv.height:,}', f'{iv["member_account"].n_unique():,}',
             iv.height / max(iv['member_account'].n_unique(), 1), path.name)
    return 0


def fetch_thresholds(db: DatabaseManager) -> None:
    # 用途：抓等級門檻並檢查每個等級只有一個門檻、等級連續、門檻遞增
    th = db.fetch_query_with_params(THRESHOLD_SQL, {
        'start': '2026-03-01 00:00:00', 'end': f'{date.today() + timedelta(days=1)} 00:00:00',
        'agent_account': AGENT_ACCOUNT, 'currency': CURRENCY})
    assert (th['next_level_bet'] == th['nb_max']).all(), '同一等級出現多個門檻'
    assert (th['lv'] == np.arange(len(th))).all(), '等級不連續'
    assert th['next_level_bet'].is_monotonic_increasing, '門檻不是遞增'
    th[['lv', 'next_level_bet']].to_parquet(threshold_path(), index=False)
    log.info('等級門檻：0～%d 級，寫入 %s', th['lv'].max(), threshold_path().name)


def per_level_path(start: date, end: date) -> Path:
    return CACHE_DIR / f'SlotLevelPool_level_{AGENT_ACCOUNT}_{CURRENCY}_{start:%Y%m%d}_{end:%Y%m%d}.parquet'


def load_per_level(start: str, end: str) -> pd.DataFrame:
    path = per_level_path(date.fromisoformat(start), date.fromisoformat(end))
    if not path.exists():
        raise FileNotFoundError(f'缺少 {path.name}，請先執行 python data_loader/level_loader.py --per-level')
    return pd.read_parquet(path)


def run_per_level(args: argparse.Namespace) -> int:
    # 用途：整段期間一次查「玩家 × 等級」的最早／最後出現時間（UTC），再依等級排序取上一個等級的最後時間
    # 區間（建樹時用）：玩家在 (prev_level_last_utc, last_utc] 是 level 級
    s_day, e_day = date.fromisoformat(args.start), date.fromisoformat(args.end)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    t0 = datetime.now()
    df = DatabaseManager('mochi').fetch_query_with_params(PER_LEVEL_SQL, {
        'start': f'{s_day} 00:00:00', 'end': f'{e_day} 00:00:00',
        'agent_account': AGENT_ACCOUNT, 'currency': CURRENCY, 'to_utc_hours': TO_UTC_HOURS})
    df = df.rename(columns={'lv': 'level'}).sort_values(['member_account', 'level'], ignore_index=True)
    df['prev_level_last_utc'] = df.groupby('member_account')['last_utc'].shift(1)
    # 等級只升不降：同一玩家的較高等級，最早出現不早於較低等級的最後出現
    bad = (df['first_utc'] < df['prev_level_last_utc']).sum()
    df = df[['member_account', 'level', 'prev_level_last_utc', 'last_utc', 'first_utc', 'n_versions']]
    path = per_level_path(s_day, e_day)
    tmp = path.with_suffix('.parquet.tmp')
    df.to_parquet(tmp, index=False)
    tmp.replace(path)
    log.info('當地日 %s～%s：玩家 %s 位、玩家 × 等級 %s 列、版本 %s 列；時間順序與等級不一致 %d 列（%.0fs）→ %s',
             s_day, e_day, f'{df["member_account"].nunique():,}', f'{len(df):,}', f'{int(df["n_versions"].sum()):,}',
             bad, (datetime.now() - t0).total_seconds(), path.name)
    return 0


def run(args: argparse.Namespace) -> int:
    if args.per_level:
        return run_per_level(args)
    if args.intervals:
        return run_intervals(args)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    db = DatabaseManager('mochi')
    if args.no_cache or not threshold_path().exists():
        fetch_thresholds(db)
    days = pd.date_range(args.start, args.end, freq='D', inclusive='left').date
    todo = [d for d in days if args.no_cache or not USE_QUERY_CACHE or not doc_path(d).exists()]
    log.info('當地日 %s～%s：%d 天，要抓 %d 天', args.start, args.end, len(days), len(todo))
    for d in todo:
        t0 = datetime.now()
        df = db.fetch_query_with_params(DOC_SQL, {
            'start': f'{d} 00:00:00', 'end': f'{d + timedelta(days=1)} 00:00:00',
            'agent_account': AGENT_ACCOUNT, 'currency': CURRENCY, 'to_utc_hours': TO_UTC_HOURS})
        tmp = doc_path(d).with_suffix('.parquet.tmp')
        df.to_parquet(tmp, index=False)
        tmp.replace(doc_path(d))
        log.info('%s：玩家 %s 位、版本 %s 列（%.0fs）→ %s', d, f'{len(df):,}', f'{int(df["n_versions"].sum()):,}',
                 (datetime.now() - t0).total_seconds(), doc_path(d).name)
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description='抓取等級表每個當地日 × 玩家的第一版／最後一版')
    p.add_argument('--start', required=True, help='當地日（UTC−4），含，YYYY-MM-DD')
    p.add_argument('--end', required=True, help='當地日（UTC−4），不含，YYYY-MM-DD')
    p.add_argument('--no-cache', action='store_true', help='忽略既有 parquet，重新查詢')
    p.add_argument('--per-level', action='store_true',
                   help='整段期間一次查「玩家 × 等級」的最早／最後出現時間（--start／--end 為當地日 UTC−4）')
    p.add_argument('--intervals', action='store_true',
                   help='不連 DB：用已抓的版本與全遊戲分鐘下注產生等級區間表（--start／--end 為 UTC 日）')
    return p.parse_args(argv)


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    sys.exit(run(parse_args()))
