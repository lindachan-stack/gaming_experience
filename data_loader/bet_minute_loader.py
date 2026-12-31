# -*- coding: utf-8 -*-
"""
抓取 tableau.bet_records 全部遊戲的「玩家 × 分鐘」付費下注，依 UTC 日落地 parquet，供重建玩家等級。

為什麼要全部遊戲：等級表的累積下注 totalBet 是同一位玩家在所有遊戲的下注合計（見 .claude/agents/slot-level-pool.md），
只用 22071 的注單快取會少算。

規則見 .claude/agents/bet-records.md：
  - 注單 create_at 是 UTC；WHERE 只濾裸 create_at，邊界在 Python 端算好；一個檔 = 一個 UTC 日 [d 00:00, d+1 00:00)。
  - 一次查詢查連續 --chunk-days 天（預設 7）再在本機切成日檔：排序鍵是 (agent_code, member_account, …)，
    create_at 只能靠月分區裁剪，查 1 天和查 7 天掃描量差不多（實測查 1 天約 20 分鐘）。
  - 不用 bet_record_pre_aggregations：它是小時粒度，而且實測會整小時缺漏或少算。
  - bet = sum(bet_points)（× 100）；spins = 付費局數（bet_points > 0），用卡局的 bet_points 是 0，不影響累積下注。

輸出：
  data/bets/minute_allgames/bet_minute_allgames_{AG}_{CUR}_{YYYYMMDD}.parquet（UTC 日）

用法（在專案根目錄執行）：
  python data_loader/bet_minute_loader.py --start 2026-09-26 --end 2026-10-27   # UTC 日，半開區間

讀回：
  from data_loader.bet_minute_loader import load_bet_minute
  bm = load_bet_minute('2026-10-05 04:00', '2026-10-06 04:00')   # UTC，半開區間
"""
from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from db_manager import DatabaseManager  # noqa: E402

AGENT_CODE, CURRENCY = 'TCG', 'PHP'
USE_QUERY_CACHE = True
CACHE_DIR = PROJECT_ROOT / 'data' / 'bets' / 'minute_allgames'

log = logging.getLogger('bet_minute_loader')

SQL_BET_MINUTE = """
-- 粒度：玩家 × 分鐘（UTC），全部遊戲合計
-- KEY：member_account, bet_minute
-- 分區：toYYYYMM(create_at)
-- 來源：tableau.bet_records（唯讀）
SELECT member_account,
       toStartOfMinute(create_at)  AS bet_minute,
       sum(bet_points)             AS bet,
       countIf(bet_points > 0)     AS spins
FROM bet_records
WHERE agent_code = %(agent_code)s
  AND currency   = %(currency)s
  AND create_at >= %(start)s
  AND create_at <  %(end)s
GROUP BY member_account, bet_minute
HAVING spins > 0
ORDER BY bet_minute, member_account
SETTINGS max_bytes_before_external_group_by = 4000000000, max_bytes_before_external_sort = 4000000000
"""


def day_path(day: pd.Timestamp) -> Path:
    return CACHE_DIR / f'bet_minute_allgames_{AGENT_CODE}_{CURRENCY}_{day:%Y%m%d}.parquet'


def chunks(days: list[pd.Timestamp], size: int) -> list[list[pd.Timestamp]]:
    """缺的日子切成連續區段，每段最多 size 天（區段不跨月，跨月分區不會變省）。"""
    out: list[list[pd.Timestamp]] = []
    for d in days:
        if out and d - out[-1][-1] == pd.Timedelta(days=1) and len(out[-1]) < size and d.month == out[-1][-1].month:
            out[-1].append(d)
        else:
            out.append([d])
    return out


def fetch_days(start: str, end: str, no_cache: bool = False, chunk_days: int = 7) -> None:
    # 用途：缺的 UTC 日依連續區段一次查詢，在本機切成日檔落地（已有快取的日子跳過）
    days = pd.date_range(start, end, freq='D', inclusive='left')
    todo = [d for d in days if no_cache or not (USE_QUERY_CACHE and day_path(d).exists())]
    log.info('UTC 日 %s～%s：%d 天，要抓 %d 天', start, end, len(days), len(todo))
    if not todo:
        return
    db = DatabaseManager('tableau')
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    for part in chunks(todo, chunk_days):
        t0 = datetime.now()
        df = db.fetch_query_with_params(SQL_BET_MINUTE, {
            'agent_code': AGENT_CODE, 'currency': CURRENCY,
            'start': part[0].to_pydatetime(), 'end': (part[-1] + pd.Timedelta(days=1)).to_pydatetime()})
        df['bet_minute'] = pd.to_datetime(df['bet_minute'])
        df['member_account'] = df['member_account'].astype(str)
        log.info('查詢 %s～%s：%s 列（%.0fs）', f'{part[0]:%Y-%m-%d}', f'{part[-1]:%Y-%m-%d}', f'{len(df):,}',
                 (datetime.now() - t0).total_seconds())
        day_of = df['bet_minute'].dt.normalize()
        for d in part:
            one = df[day_of == d].reset_index(drop=True)
            tmp = day_path(d).with_suffix('.parquet.tmp')
            one.to_parquet(tmp, index=False)
            tmp.replace(day_path(d))
            log.info('%s：%s 列、玩家 %s 位、下注 %s', f'{d:%Y-%m-%d}', f'{len(one):,}',
                     f'{one["member_account"].nunique():,}', f'{int(one["bet"].sum()):,}')
        del df


def load_bet_minute(start: str, end: str) -> pd.DataFrame:
    # 用途：讀回 UTC [start, end) 的玩家 × 分鐘付費下注（依玩家、分鐘排序）
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    days = pd.date_range(s.normalize(), e, freq='D', inclusive='left')
    missing = [f'{d:%Y-%m-%d}' for d in days if not day_path(d).exists()]
    if missing:
        raise FileNotFoundError(f'缺少 UTC 日檔：{missing}，請先執行 python data_loader/bet_minute_loader.py')
    df = pd.concat([pd.read_parquet(day_path(d)) for d in days], ignore_index=True)
    df = df[(df['bet_minute'] >= s) & (df['bet_minute'] < e)]
    return df.sort_values(['member_account', 'bet_minute'], ignore_index=True)


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    p = argparse.ArgumentParser(description='抓全部遊戲的玩家 × 分鐘付費下注（UTC 日檔）')
    p.add_argument('--start', required=True, help='UTC 日期，含')
    p.add_argument('--end', required=True, help='UTC 日期，不含')
    p.add_argument('--no-cache', action='store_true', help='忽略既有 parquet，重新查詢')
    p.add_argument('--chunk-days', type=int, default=7, help='一次查詢的天數（預設 7）')
    a = p.parse_args()
    fetch_days(a.start, a.end, a.no_cache, a.chunk_days)
