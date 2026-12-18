# -*- coding: utf-8 -*-
"""
上週是否用卡牌（SPEC 第 7 節 TAG_card）：週標籤表還沒有這個欄位，暫時由注單快取補。正式標籤表有了以後移除本資料夾。

卡牌局 = game_version 以「{game_id}_card」開頭、bet_points = 0 的列（免費卡）。依列的美東時間歸到週（週一～週日），
套用週 W = 那週的下一週：W 的決策點看 W − 1 週有沒有卡牌局。

輸出（feel_trainer/paths.py card_tag_path）：
  data/tags/card_lastweek_{商戶}_{幣別}_{遊戲}.parquet   apply_week、member_account、card_rows（W − 1 週的卡牌局列數）
  data/tags/card_lastweek_{商戶}_{幣別}_{遊戲}.json      apply_weeks：W − 1 週整週都在注單快取內的套用週 → {players, rows}
build 只接受 manifest 列出的套用週（不完整的週不能把沒出現的玩家判為 0）。

執行：python -m tmp_tagger.card            # 讀整個注單快取，覆寫輸出
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import date, datetime, time, timedelta, timezone

import polars as pl

from feel_trainer.paths import bet_records_dir, card_tag_path, rel
from feel_trainer.pipeline.data import ET, TZ, check_manifest, load_config

READ_COLUMNS = ("member_account", "create_at", "game_version", "bet_points")

log = logging.getLogger("tmp_tagger.card")


def is_card_row(game_id: str) -> pl.Expr:
    return pl.col("game_version").str.starts_with(f"{game_id}_card") & (pl.col("bet_points") == 0)


def card_rows_by_week(raw: pl.DataFrame, game_id: str) -> pl.DataFrame:
    """raw：READ_COLUMNS（create_at 為 UTC naive）→ apply_week、member_account、card_rows。"""
    et_day = pl.col("create_at").dt.replace_time_zone("UTC").dt.convert_time_zone(TZ).dt.date()
    return (
        raw.filter(is_card_row(game_id))
        .with_columns(apply_week=et_day - pl.duration(days=et_day.dt.weekday() - 1) + pl.duration(weeks=1))
        .group_by("apply_week", "member_account")
        .agg(card_rows=pl.len().cast(pl.Int64))
        .sort("apply_week", "member_account")
    )


def _et_midnight_utc(d: date) -> datetime:
    return datetime.combine(d, time.min, tzinfo=ET).astimezone(timezone.utc)


def complete_apply_weeks(first_utc_day: date, last_utc_day: date) -> list[date]:
    """注單快取涵蓋 UTC first_utc_day 00:00 ～ last_utc_day 24:00；回傳 W − 1 週（美東週一 0 點～下週一 0 點）整週在內的套用週 W。"""
    lo = datetime.combine(first_utc_day, time.min, tzinfo=timezone.utc)
    hi = datetime.combine(last_utc_day + timedelta(days=1), time.min, tzinfo=timezone.utc)
    monday = first_utc_day - timedelta(days=first_utc_day.weekday())
    out = []
    while _et_midnight_utc(monday) < hi:
        if _et_midnight_utc(monday) >= lo and _et_midnight_utc(monday + timedelta(weeks=1)) <= hi:
            out.append(monday + timedelta(weeks=1))
        monday += timedelta(weeks=1)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="上週是否用卡牌：由注單快取產生 TAG_card 的週檔")
    ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config()
    agent, currency, game_id = cfg["data"]["agent_code"], cfg["data"]["currency"], cfg["data"]["game_id"]
    files = check_manifest(bet_records_dir(agent, game_id), currency)           # R1：對帳一致、日期連續
    raw = (pl.scan_parquet(list(files.values()), hive_partitioning=False).select(READ_COLUMNS)
           .filter(is_card_row(game_id)).collect())                             # 只留卡牌局，不把整個快取讀進記憶體
    weeks = complete_apply_weeks(min(files), max(files))
    cards = card_rows_by_week(raw, game_id).filter(pl.col("apply_week").is_in(weeks))
    stats = cards.group_by("apply_week").agg(players=pl.len(), rows=pl.col("card_rows").sum())
    by_week = {r["apply_week"]: r for r in stats.iter_rows(named=True)}
    meta = {
        "source": rel(bet_records_dir(agent, game_id)),
        "bet_days_utc": [str(min(files)), str(max(files))],
        "apply_weeks": {str(w): {"players": int(by_week[w]["players"]) if w in by_week else 0,
                                 "rows": int(by_week[w]["rows"]) if w in by_week else 0} for w in weeks},
    }
    out = card_tag_path(agent, currency, game_id)
    out.parent.mkdir(parents=True, exist_ok=True)
    cards.write_parquet(out, compression="zstd")
    out.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    log.info("卡牌週檔：%s（套用週 %s～%s，%d 週、%s 列）", rel(out), weeks[0] if weeks else "-", weeks[-1] if weeks else "-",
             len(weeks), f"{cards.height:,}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
