# -*- coding: utf-8 -*-
"""
reporter.cli deliver：指定的實驗 → result/train_…/deliver/V2實驗{編號}_{split}_tag_{tags}/（reporter/config.yaml 的 deliver），一個實驗一個資料夾：

  V2實驗N_{樹}_決策樹規則檔.json   給後端：每棵樹一個（含補位），葉子只有版本代號（rules.py 的 split_by_tree）
  V2實驗N_{樹}_決策樹.png           每棵樹的是／否樹圖（同報告的樹圖，葉子寫版本代號；用無介面的 Chrome 轉檔）
  V2實驗N_體感決策樹報告.html       給業務／企劃：規則、補位、預期效果、版本配比（report.py）
  V2實驗N_簡易體感決策樹報告.html   同上但拿掉預期效果（整個分頁與其他分頁引用的估計值；資料裡也不留）

與實驗無關的檔案只放一份在同一個 deliver/ 底下，快層分層（fast_tagger）與所有實驗共用：

  pick_arm.py                    固定的走樹函式
  tag_data_{agent_code}_{currency}_{game_id}_for_{應用週起}_{應用週迄}.csv
                                 訓練期間最後一週有決策點的玩家：標籤來源週與應用週（起始、結束）、商戶、幣別、遊戲、玩家、標籤；
                                  （英文欄名）；價值標籤是本週無下注／手數過低 → 往前最多 deliver.value_backfill_weeks 週補
                                  最近的低／中／高，tag_filled 註記、value_combined_tag_raw 留原值；lifecycle_tag 流失併入回流；
                                  SY_slotLevel = 標籤來源週的最後等級
  tag_data_欄位說明.md            訓練資料每個欄位的意思、來源週與應用週
  決策樹規則檔_特徵計算說明.md     model.yaml 每個候選特徵用下注紀錄 bet_records 欄名寫的公式（對方的特徵名稱可能不同）

輸出前驗證（任一項不通過 → 不寫這個實驗的檔案）：
  1. 規則檔判出的葉子 = run 的驗證期間預測（valid_predictions）經 evaluate 合併後的葉子，逐筆 100% 相同
  2. 每條補位判到的決策點數 = five_feelings 記錄的 decision_points
  3. pick_arm.py 載入每棵樹的規則檔逐筆走樹 = 批次版 walk_rules，全部驗證期間決策點 100% 相同
需要 run 與 evaluate 都是現行版本的輸出（tree_rules 的節點有完整精度門檻、leaf_confidence 有 simple_best、
five_feelings 的補位有數值條件）；對不上目前的 dataset、regroup 或 model.yaml 也不產生。
"""
from __future__ import annotations

import base64
import copy
import json
import logging
import re
import shutil
import subprocess
import tempfile
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from reporter.deliver import pick_arm as pa
from reporter.deliver.report import render_report, report_data, simple_report_data
from reporter.deliver.rules import (AMOUNT_SCALE, FEATURE_FORMULAS, FEATURE_SOURCES, build_rule_file, merge_tiers,
                                  split_by_tree, walk_rules)
from feel_trainer.evaluation.evaluate import stale_reason
from feel_trainer.evaluation.propensity import KEY
from feel_trainer.paths import PROJECT_ROOT, RunPaths, rel
from feel_trainer.pipeline.data import TZ
from reporter.paths import deliver_dir, experiment_html

log = logging.getLogger("reporter.deliver")
FILL_SOURCES = {1: ("", "五個體感1"), 2: ("2", "五個體感2")}
VALUE_FILL_FROM = ("本週無下注", "手數過低")     # 價值標籤要補的值（= 標籤表 need_prev_tag_fill = 1 的兩類）
VALUE_VALID = ("低", "中", "高")
FILL_COLUMNS = ["tag_filled", "value_combined_tag_raw"]          # 價值標籤是否補值（1／0）、原價值標籤
LEVEL_COLUMN = "SY_slotLevel"                                  # 標籤來源週的最後等級
CHROME_CANDIDATES = ("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", "google-chrome", "chromium",
                     "chromium-browser", "chrome")
# 訓練資料的欄位（英文；有對應的沿用標籤表的欄名）：標籤來源週起始／結束、標籤應用週起始／結束、商戶、幣別、遊戲代號、
# 玩家代號、生命週期標籤、價值標籤
TAG_COLUMNS = ["start_date", "end_date", "apply_week_start", "apply_week_end", "agent_code", "currency", "game_id",
               "member_account", "lifecycle_tag", "value_combined_tag"]


class DeliverError(RuntimeError):
    """交付檔的來源過期或驗證不通過。"""


def parse_experiments(items) -> list[tuple[str, str]]:
    """["lifecycle/none", …] → [("lifecycle", "none"), …]。"""
    out = []
    for x in items or []:
        split, _, tags = str(x).partition("/")
        if not tags:
            raise DeliverError(f"deliver.experiments 要寫成 split/tags（例如 lifecycle/none）：{x}")
        out.append((split.strip(), tags.strip()))
    return out


def _load_sources(rp: RunPaths, split: str, tags: str, fill_mode: int) -> tuple[dict, dict, dict | None, str]:
    rules = json.loads(rp.tree_rules(split, tags).read_text(encoding="utf-8"))
    if any("split" not in n for t in rules["trees"].values() for n in t["nodes"] if n["left"] != -1):
        raise DeliverError(f"{split}／{tags} 的 tree_rules.json 沒有完整精度的門檻（舊版 run 的輸出），請重跑 run 與 evaluate")
    conf = json.loads(rp.leaf_confidence(split, tags).read_text(encoding="utf-8"))
    if "simple_best" not in conf or "simple_nodes" not in conf:
        raise DeliverError(f"{split}／{tags} 的 leaf_confidence.json 沒有建議版本（舊版 evaluate 的輸出），請重跑 evaluate")
    five, label = None, "不補位"
    if fill_mode:
        suffix, label = FILL_SOURCES[fill_mode]
        path = rp.five_feelings(split, tags, suffix)
        if not path.exists():
            raise DeliverError(f"找不到 {rel(path)}（{label}），請重跑 evaluate")
        five = json.loads(path.read_text(encoding="utf-8"))
        if any("rules" not in p for p in five.get("placed") or []):
            raise DeliverError(f"{rel(path)} 的補位沒有數值條件（舊版 evaluate 的輸出），請重跑 evaluate")
    return rules, conf, five, label


def _week(week_index) -> tuple[str, str]:
    """ISO 週（yyyyww）→（該週一, 該週日）的日期字串（美東週）；缺值 → 兩個空字串。"""
    if week_index is None or pd.isna(week_index):
        return "", ""
    w = int(week_index)
    start = date.fromisocalendar(w // 100, w % 100, 1)
    return str(start), str(start + timedelta(days=6))


def tag_table(frame: pd.DataFrame, agent_code: str, currency: str, game_id: str,
              lifecycle_regroup: dict | None = None) -> pd.DataFrame:
    """dataset 的決策點（member_account、week_index、TAG_week_index、TAG_lifecycle、TAG_value_combined）→ 每位玩家每週一列：
    start_date／end_date = 標籤來源週（取到的那筆標籤的週；無紀錄 = 空白）、apply_week_start／apply_week_end = 標籤應用週
    （決策點所在的週）、agent_code、currency、game_id、member_account、lifecycle_tag（依 config 的 regroup 併類別，
    同模型：流失併入回流）、value_combined_tag（系統原值；無紀錄 = 新手／無紀錄，同 build）。"""
    t = frame.drop_duplicates(["member_account", "week_index"], keep="first")
    src, app = [_week(w) for w in t["TAG_week_index"]], [_week(w) for w in t["week_index"]]
    return pd.DataFrame({
        "start_date": [a for a, _ in src], "end_date": [b for _, b in src],
        "apply_week_start": [a for a, _ in app], "apply_week_end": [b for _, b in app],
        "agent_code": agent_code, "currency": currency, "game_id": game_id,
        "member_account": t["member_account"].to_numpy(),
        "lifecycle_tag": t["TAG_lifecycle"].replace(lifecycle_regroup or {}).to_numpy(),
        "value_combined_tag": t["TAG_value_combined"].to_numpy()},
        columns=TAG_COLUMNS)


def history_weeks(source_starts, weeks: int) -> list[str]:
    """補價值標籤要讀的標籤週（週一）：每個來源週往前 1～weeks 週；空白（無紀錄）略過。"""
    return sorted({str(date.fromisoformat(x) - timedelta(weeks=k)) for x in set(source_starts) if x
                   for k in range(1, weeks + 1)})


def load_value_history(folder: Path, players, week_starts: list[str]) -> pd.DataFrame:
    """週標籤快取 → 指定玩家在指定週的價值標籤（member_account、week_index、value_combined_tag）。
    週 c 的標籤在 apply_week = c ＋ 7 天的 as-of 檔（每位玩家該檔的最新一筆，週 = c 才是那一週的標籤）。"""
    import polars as pl

    keep = pl.Series(list(set(players)), dtype=pl.String)
    parts = []
    for c in week_starts:
        f = folder / f"apply_week={date.fromisoformat(c) + timedelta(weeks=1)}.parquet"
        if not f.exists():
            log.warning("補價值標籤：找不到 %s，略過週 %s", rel(f), c)
            continue
        y, w, _ = date.fromisoformat(c).isocalendar()
        parts.append(pl.read_parquet(f, columns=["member_account", "week_index", "value_combined_tag"])
                     .filter((pl.col("week_index") == y * 100 + w) & pl.col("member_account").is_in(keep)))
    cols = ["member_account", "week_index", "value_combined_tag"]
    return pl.concat(parts).to_pandas() if parts else pd.DataFrame(columns=cols)


def backfill_value(table: pd.DataFrame, history: pd.DataFrame, weeks: int) -> pd.DataFrame:
    """value_combined_tag 是本週無下注／手數過低的列：從該列的標籤來源週（start_date）往前 1～weeks 週，取最近一週是
    低／中／高的標籤補上（找不到 → 維持原值）。新增 tag_filled（1 = 補值、0 = 沒補）與
    value_combined_tag_raw（原價值標籤）；lifecycle_tag 不動。只用在交付的訓練資料，建模不變。"""
    t = table.reset_index(drop=True)
    need = t["value_combined_tag"].isin(VALUE_FILL_FROM) & (t["start_date"] != "")
    n = t.loc[need, ["member_account", "start_date"]].reset_index()
    h = history[history["value_combined_tag"].isin(VALUE_VALID)]
    h = h.assign(week=[_week(w)[0] for w in h["week_index"]]).rename(columns={"value_combined_tag": "filled_tag"})
    m = n.merge(h, on="member_account")
    gap = (pd.to_datetime(m["start_date"]) - pd.to_datetime(m["week"])).dt.days // 7
    m = m[(gap >= 1) & (gap <= weeks)].sort_values("week", ascending=False).drop_duplicates("index").set_index("index")
    filled = pd.Series(t.index.isin(m.index), index=t.index)
    out = t.assign(value_combined_tag_raw=t["value_combined_tag"])
    out.loc[filled, "value_combined_tag"] = m["filled_tag"]
    out = out.assign(tag_filled=filled.astype(int))
    return out[[*TAG_COLUMNS, *FILL_COLUMNS]]


def _source_weeks(table: pd.DataFrame):
    """有標籤紀錄的玩家（polars）：member_account、_start、_end = 自己的 start_date～end_date（美東）換成 UTC，半開區間。"""
    import polars as pl

    t = table[table["end_date"].fillna("") != ""]
    utc = lambda x: (x.dt.tz_localize(TZ).dt.tz_convert("UTC").dt.tz_localize(None)                       # noqa: E731
                     .to_numpy().astype("datetime64[us]"))
    return pl.DataFrame({"member_account": pl.Series(t["member_account"].tolist(), dtype=pl.String),
                         "_start": utc(pd.to_datetime(t["start_date"])),
                         "_end": utc(pd.to_datetime(t["end_date"]) + pd.Timedelta(days=1))})   # 先加日曆日再換時區（夏令時間）


def last_paid_spins(folder: Path, table: pd.DataFrame):
    """每位玩家在自己的 start_date～end_date（標籤來源週，美東）的最後一手付費下注：member_account、spin_ts（UTC）；
    那一週沒有付費手、或無紀錄（start_date 空白）的玩家不在結果中。
    folder = 注單快取的 currency=… 資料夾（UTC 日檔），早於快取第一天的週視為沒有；中間缺日檔 → DeliverError。"""
    import polars as pl

    weeks = _source_weeks(table)
    have = {f.stem: f for f in folder.glob("*.parquet")}
    days = [str(d.date()) for d in pd.date_range(min(have), weeks["_end"].max(), freq="D")] if have and len(weeks) else []
    missing = [d for d in days if d not in have]
    if missing or not days:
        raise DeliverError(f"找最後一手的等級：注單快取缺 {'、'.join(missing) or '全部'}")
    return (pl.concat([pl.scan_parquet(have[d]).select(pl.col("member_account").cast(pl.String),
                                                       pl.col("create_at").cast(pl.Datetime("us")), "bet_points") for d in days])
            .filter(pl.col("bet_points") > 0).join(weeks.lazy(), on="member_account")
            .filter((pl.col("create_at") >= pl.col("_start")) & (pl.col("create_at") < pl.col("_end")))
            .group_by("member_account").agg(spin_ts=pl.col("create_at").max().dt.replace_time_zone("UTC"))
            .collect(engine="streaming"))


def add_last_level(table: pd.DataFrame, last, levels) -> pd.DataFrame:
    """加上 SY_slotLevel（玩家自己的標籤來源週 start_date～end_date 的最後等級）：
    1. 那一週有付費手 → 最後一手當時的等級（與規則檔的等級同一個定義，SPEC 6.6）；
    2. 沒有 → 等級表到 end_date 為止出現過的最高等級（等級只升不降，即那一週結束時的等級）；end_date 之後才出現的不看；
    3. 無紀錄（start_date 空白）、或等級表到 end_date 還沒有的玩家 → 留空。
    last = last_paid_spins 的結果；levels = 玩家 × 等級區間（member_account、level、first_utc、last_utc）。"""
    import polars as pl

    from feel_trainer.pipeline.build import attach_slot_level

    hit = attach_slot_level(last, levels).select("member_account", "SY_slotLevel").to_pandas()
    known = (levels.join(_source_weeks(table), on="member_account").filter(pl.col("first_utc") < pl.col("_end"))
             .group_by("member_account").agg(pl.col("level").max().cast(pl.Int64)).to_pandas())
    acct = table["member_account"]
    played = acct.map(hit.set_index("member_account")["SY_slotLevel"].astype("Int64")).astype("Int64")
    fill = acct.map(known.set_index("member_account")["level"].astype("Int64")).astype("Int64")
    return table.assign(**{LEVEL_COLUMN: played.fillna(fill)})


def mark_new_rows(md: str, previous: Path | None) -> str:
    """說明表最後加一欄「與上一版相比」：第一欄的名稱（`x`）不在上一版同名檔的表裡 → 「新增」，其餘留空。
    previous = 上一版的檔案；None = 不加這一欄。"""
    if previous is None:
        return md
    if not previous.exists():
        raise DeliverError(f"找不到上一版的說明檔 {previous}（reporter/config.yaml 的 deliver.previous_dir）")
    names = lambda text: [x.split("`")[1] for x in text.splitlines() if x.startswith("| `")]  # noqa: E731
    old = set(names(previous.read_text(encoding="utf-8")))
    out = []
    for x in md.split("\n"):
        if x.startswith("| `"):
            x += "  |" if x.split("`")[1] in old else " 新增 |"
        elif x.startswith("|---"):
            x += "---|"
        elif x.startswith("| "):
            x += " 與上一版相比 |"
        out.append(x)
    return "\n".join(out)


def omit_new_tags(md: str, deliver_dir: Path) -> str:
    """特徵計算說明（已有「與上一版相比」欄）：拿掉新增的 TAG_ 列，表格下方註記；交付的規則檔用到其中一個 → DeliverError。"""
    lines = md.split("\n")
    new = [x for x in lines if x.startswith("| `TAG_") and x.endswith(" 新增 |")]
    if not new:
        return md
    names = [x.split("`")[1] for x in new]
    used = sorted({n for f in deliver_dir.glob("*/*規則檔.json") for n in names if f'"{n}"' in f.read_text(encoding="utf-8")})
    if used:
        raise DeliverError(f"規則檔用到 {'、'.join(used)}，特徵計算說明不能省略")
    text = "\n".join(x for x in lines if x not in new).rstrip("\n")
    return f"{text}\n\n註：上週標籤（`TAG_`）只列上一版就有的；這一版新增的 {len(new)} 個標籤，目前交付的規則檔都沒有用到，所以不列。\n"


def previous_dir(dcfg: dict) -> Path | None:
    """reporter/config.yaml 的 deliver.previous_dir（相對於專案根目錄）；沒設定 → None。"""
    return PROJECT_ROOT / dcfg["previous_dir"] if dcfg.get("previous_dir") else None


def training_data_md(table: pd.DataFrame, weeks: int) -> str:
    """tag_data_欄位說明.md（直接給應用者，文字簡短；所有實驗共用）：欄位意思與例子（不寫分群欄位，使用者決定）。"""
    apply = f"{table['apply_week_start'].iloc[0]}～{table['apply_week_end'].iloc[0]}" if len(table) else "—"
    rows = [
        ("start_date", "標籤來源週第一天（週一）；無紀錄 = 空白", "2026-09-28"),
        ("end_date", "標籤來源週最後一天（週日）", "2026-10-04"),
        ("apply_week_start", "標籤應用週第一天", "2026-10-05"),
        ("apply_week_end", "標籤應用週最後一天", "2026-10-11"),
        ("agent_code", "商戶代號", "TCG"),
        ("currency", "幣別", "PHP"),
        ("game_id", "遊戲代號", "22071"),
        ("member_account", "玩家帳號", "TCG-xxxxxxxxxxx"),
        ("lifecycle_tag", "生命週期：新手、活躍、一般、下滑、回流（含流失）；無紀錄 = 新手", "回流"),
        ("value_combined_tag", f"價值等級：低、中、高、本週無下注、手數過低、無紀錄；本週無下注／手數過低已往前最多 {weeks} 週"
                               "補成最近的低／中／高", "中"),
        ("tag_filled", "value_combined_tag 是否補值：1 = 是、0 = 否", "1"),
        ("value_combined_tag_raw", "補值前的價值等級", "本週無下注"),
        (LEVEL_COLUMN, "玩家等級：start_date～end_date在本遊戲最後一手付費下注時的等級；那一週沒有下注 = 到 end_date 為止的最後等級；無紀錄或當時還沒有等級 = 空白", "26"),
    ]
    return "\n".join([
        "# 訓練資料欄位說明", "",
        f"一列一位玩家：{apply}（美東）有決策點的玩家，共 {len(table):,} 位。來源週 = 應用週之前最新一筆標籤的那一週。", "",
        "時區：日期與週都以美東時間（America/New_York）為準，週一 0 點換週。"
        "待確認：標籤表的換週時區（可能是 UTC），週日晚上交界的少數玩家可能對不上。", "",
        "| 欄位 | 意思 | 例子 |", "|---|---|---|", *[f"| `{c}` | {t} | {e} |" for c, t, e in rows], ""])


def write_training_data(deliver_dir: Path, table: pd.DataFrame, weeks: int, previous: Path | None = None) -> list[Path]:
    """訓練資料 CSV 與 tag_data_欄位說明.md 寫一份在傳入的資料夾（reporter.cli 傳 deliver/；內容與實驗無關，所有實驗共用）。
    CSV 檔名 = tag_data_{agent_code}_{currency}_{game_id}_for_{應用週起}_{應用週迄}.csv（日期 YYYYMMDD）。
    previous = 上一版的交付資料夾（說明表標出新增的欄位）。"""
    if table.empty:
        raise DeliverError("訓練資料沒有任何玩家，無法產生 tag_data")
    r = table.iloc[0]
    day = lambda v: str(v).replace("-", "")  # noqa: E731
    name = (f"tag_data_{r['agent_code']}_{r['currency']}_{r['game_id']}"
            f"_for_{day(r['apply_week_start'])}_{day(r['apply_week_end'])}.csv")
    deliver_dir.mkdir(parents=True, exist_ok=True)
    csv_path, md_path = deliver_dir / name, deliver_dir / "tag_data_欄位說明.md"
    table.to_csv(csv_path, index=False, encoding="utf-8-sig")
    md_path.write_text(mark_new_rows(training_data_md(table, weeks), previous and previous / md_path.name), encoding="utf-8")
    return [csv_path, md_path]


def feature_md(mcfg: dict, session_gap_minutes: float, data: dict) -> str:
    """決策樹規則檔_特徵計算說明.md（直接給應用者，文字簡短；所有實驗共用）：model.yaml 每個候選特徵（fast ＋ tags，
    依 model.yaml 順序）用下注紀錄 bet_records 的欄名寫用到的欄位與公式，讓對方對應到自己的欄位；
    data = config 的 data（agent_code、currency、game_id），寫資料範圍與金額單位。"""
    feats = [*mcfg["fast"], *dict.fromkeys(t for ts in mcfg["tags"].values() for t in ts)]
    missing = [f for f in feats if f not in FEATURE_FORMULAS or f not in FEATURE_SOURCES]
    if missing:
        raise DeliverError(f"特徵沒有公式：{'、'.join(missing)}（請補 deliver/rules.py 的 FEATURE_FORMULAS）")
    labels = mcfg.get("labels") or {}
    return "\n".join([
        "# 決策樹規則檔特徵計算說明", "",
        "規則檔 `feature` 的算法。原始欄位用下注紀錄（bet_records）的欄名，請對應到自己的欄位。", "",
        f"- 資料範圍：`agent_code` = {data['agent_code']}、`currency` = {data['currency']}、`game_id` = {data['game_id']} "
        "的紀錄；玩家以 `member_account` 區分。",
        f"- 金額：bet_points、prize、points、last_points 都是DB原始值（沒有除以 {AMOUNT_SCALE}），"      # 使用者手寫的寫法
        "四者同單位（last_points = points − bet_points ＋ prize）。"
        f"規則檔的金額門檻也是這個單位，例如門檻 989.5 = {989.5 / AMOUNT_SCALE:g} {data['currency']}；"
        "比值、倍數、比例、手數與金額單位無關。",
        "- 時間：`create_at` 是 UTC、精確到秒；「今日」「週」都換成美東時間（America/New_York，含夏令時間）判斷，"
        "每天美東 0 點重置；session 間隔以分鐘計。",
        "",                                                                                  # 同手寫版的空行
        "- 付費手：`bet_points` > 0 的紀錄；`bet_points` = 0 的紀錄（免費局）併入同玩家前一個付費手。"
        "同玩家依 `create_at` 排序，同一秒依紀錄順序。",
        "- 一手贏分 = 付費手的 `prize` ＋ 併入的免費局 `prize`；倍數 = 一手贏分 ÷ `bet_points`。",
        "- 當手：要判斷的那一手，只用下注時就知道的 `bet_points`、`points`（下注前餘額）、`game_mode`，不用開獎結果。",
        "- 今日：與當手同一個美東日期、在當手之前的付費手（不含當手）；n = 手數。",
        f"- session：同玩家相鄰付費手間隔超過 {session_gap_minutes:g} 分鐘就切新 session。",
        "- 上週標籤：session 第一手（美東）所在週（週一～週日）之前最新一筆週標籤。",
        f"- 缺值：分母為 0（例如今日第一手 n = 0）→ 缺值，套用規則檔時以 {(mcfg.get('missing') or {}).get('fill', -1)} 代入。",
        "", "| 特徵 | 名稱 | bet_records 欄位 | 公式 |", "|---|---|---|---|",
        *[f"| `{f}` | {labels.get(f, '')} | {FEATURE_SOURCES[f]} | {FEATURE_FORMULAS[f]} |" for f in feats], ""])


def write_feature_doc(deliver_dir: Path, mcfg: dict, session_gap_minutes: float, data: dict,
                      previous: Path | None = None) -> Path:
    """決策樹規則檔_特徵計算說明.md 寫一份在傳入的資料夾（reporter.cli 傳 deliver/；與實驗無關，所有實驗共用）。"""
    deliver_dir.mkdir(parents=True, exist_ok=True)
    path = deliver_dir / "決策樹規則檔_特徵計算說明.md"
    md = mark_new_rows(feature_md(mcfg, session_gap_minutes, data), previous and previous / path.name)
    path.write_text(omit_new_tags(md, deliver_dir), encoding="utf-8")
    return path


def safe_name(name: str) -> str:
    """檔名用的群名：> 改成「超過」、< 改成「未滿」（Windows 不允許這兩個字元）。"""
    return name.replace(">", "超過").replace("<", "未滿")


def file_code(pre: str) -> str:
    """交付的資料夾與檔名開頭：「實驗」接在版本後面（V2_F10 → V2實驗F10）；沒有版本的代號 → 實驗F2；已是「實驗5」不變。
    檔案內容（規則檔 ID、報告標題）仍用代號 V2_F10。"""
    if pre.startswith("實驗"):
        return pre
    m = re.fullmatch(r"(V\d+[a-z]*)_(.+)", pre)
    return f"{m[1]}實驗{m[2]}" if m else f"實驗{pre}"


def experiment_dir_name(pre: str, split: str, tags: str) -> str:
    """交付的實驗資料夾名（例：V2實驗F10_lvl_q123_tag_none）。"""
    return f"{file_code(pre)}_{split}_tag_{tags}"


def write_pick_arm(deliver_dir: Path) -> Path:
    """固定的走樹函式寫一份在傳入的資料夾（reporter.cli 傳 deliver/；所有實驗共用；只用標準函式庫，可一次載入一個實驗資料夾的規則檔）。"""
    deliver_dir.mkdir(parents=True, exist_ok=True)
    path = deliver_dir / "pick_arm.py"
    shutil.copyfile(Path(pa.__file__), path)
    return path


def find_chrome(configured: str | None = None) -> str | None:
    for c in ([configured] if configured else []) + list(CHROME_CANDIDATES):
        path = c if Path(c).exists() else shutil.which(c)
        if path:
            return str(path)
    return None


def tree_pngs(D: dict, chrome: str, timeout: int = 180) -> list[bytes]:
    """報告的樹圖（葉子的體感名稱換成版本代號）→ 每棵樹一張 PNG（2 倍解析度），順序同 D["trees"]。
    做法：無介面的 Chrome 打開報告、等頁面把樹圖轉成 PNG，再從 DOM 取出。"""
    D2 = copy.deepcopy(D)
    for v in D2["versions"]:
        v["name"] = v["full"]
    with tempfile.TemporaryDirectory() as tmp:
        page = Path(tmp) / "trees.html"
        page.write_text(render_report(D2), encoding="utf-8")
        out = subprocess.run([chrome, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--virtual-time-budget=20000",
                              f"--user-data-dir={tmp}/profile", "--dump-dom", page.as_uri()],
                             capture_output=True, text=True, timeout=timeout)
    dom = re.sub(r"<script.*?</script>", "", out.stdout, flags=re.S)     # 模板的 JS 原始碼裡也有 <img class="treeimg"
    imgs = re.findall(r'<img[^>]*class="treeimg"[^>]*>', dom)
    pngs = [re.search(r'src="data:image/png;base64,([^"]+)"', i) for i in imgs]
    if len(imgs) != len(D["trees"]) or not all(pngs):
        raise DeliverError(f"Chrome 沒有轉出每棵樹的 PNG（樹 {len(D['trees'])} 棵、取到 {sum(1 for x in pngs if x)} 張）")
    return [base64.b64decode(m.group(1)) for m in pngs]


def verify(rule_file: dict, info: dict, conf: dict, five: dict | None, U: pd.DataFrame, walked: pd.DataFrame,
           pred: pd.DataFrame) -> dict:
    """三項檢查（見模組說明）；回傳各項的筆數，任一項不通過 → DeliverError。"""
    leaf_by_node = {(t, nid): lf for t, m in info["leaf_of"].items() for nid, lf in m.items()}
    got = pd.Series([leaf_by_node.get((t, nid)) for t, nid in zip(walked["tree"], walked["node"])], index=U.index)
    p = pred.assign(期望=pred["葉子"].map(conf["simple_map"]))
    j = U[KEY].assign(得到=got.to_numpy()).merge(p[[*KEY, "期望"]], on=KEY, how="inner")
    leaf_bad = int((j["得到"] != j["期望"]).sum())
    checks = {"葉子比對筆數": len(j), "葉子不一致": leaf_bad}
    fill_by_node = {(t, nid): i for t, m in info["fill_of"].items() for nid, i in m.items()}
    fill_rows = pd.Series([fill_by_node.get((t, nid), -1) for t, nid in zip(walked["tree"], walked["node"])])
    fill_bad = []
    for i, pl in enumerate((five or {}).get("placed") or []):
        n = int((fill_rows == i).sum())
        if n != int(pl["decision_points"]):
            fill_bad.append(f"{pl['leaf']} 補位{pl['version']}：規則檔 {n:,} 筆、five_feelings {pl['decision_points']:,} 筆")
    checks["補位不一致"] = fill_bad
    feats = list(rule_file["features"])
    col = rule_file["group"].get("column")
    groups = U[col].to_numpy() if col else np.full(len(U), None)
    vals = [U[f].to_numpy() for f in feats]
    arms = walked["arm"].to_numpy()
    files = list(split_by_tree(rule_file).values())                 # 交付的是每棵樹一個規則檔
    arm_bad = sum(pa.pick_arm(files, groups[i], {f: v[i] for f, v in zip(feats, vals)}) != arms[i]
                  for i in range(len(U)))
    checks.update({"pick_arm 比對筆數": len(U), "pick_arm 不一致": int(arm_bad)})
    if leaf_bad or fill_bad or arm_bad:
        raise DeliverError(f"驗證不通過：{checks}")
    return checks


def exp_names(exp_no: int, prefix: str | None) -> tuple[str, str]:
    """（檔名前綴, 報告上的名稱）：None → 實驗5／實驗 5；有前綴 → 前綴＋編號，例如 V2_5、V2_F2。"""
    return (f"{prefix}{exp_no}",) * 2 if prefix else (f"實驗{exp_no}", f"實驗 {exp_no}")


def deliver_experiment(rp: RunPaths, cfg: dict, mcfg: dict, split: str, tags: str, *, V: pd.DataFrame, ps,
                       spins_total: int, valid_days: int, dataset_signature: str | None,
                       merge: dict | None = None, prefix: str | None = None) -> list[Path]:
    """一個實驗的交付檔。prefix：實驗編號的前綴（exp_names；fast_tagger 用 F）。V：驗證期間 dataset（已套 regroup、重設索引，與 prepare_evaluation 相同）。
    merge：快層分層（固定切點）時 {column, cuts, labels, name}：規則檔合成一個（rules.merge_tiers，根節點判斷分層欄位），
    並驗證合成檔不傳群、用 pick_arm 走出的版本與「先分層再走各層的樹」逐筆相同；樹圖仍是每層一張。"""
    dcfg = cfg.get("deliver") or {}
    experiments = [(e["split"], e["tags"]) for e in mcfg["experiments"]]
    if (split, tags) not in experiments:
        raise DeliverError(f"{split}／{tags} 不在 model.yaml 的 experiments_fast_slow")
    exp_no = experiments.index((split, tags)) + 1
    pre, shown = exp_names(exp_no, prefix)
    tree_rules, conf, five, fill_label = _load_sources(rp, split, tags, int(dcfg.get("five_feelings", 2)))
    why = stale_reason(tree_rules, mcfg, tags, dataset_signature, cfg.get("regroup"))
    if why:
        raise DeliverError(f"{split}／{tags} 的 run 輸出已過期：{why}；請重跑 run 與 evaluate")
    rule_file, info = build_rule_file(tree_rules, conf, five, exp_no=exp_no, fill_label=fill_label, prefix=prefix)

    U = V.iloc[ps.rows].reset_index(drop=True).assign(_a=ps.table["_a"].to_numpy())
    walked = walk_rules(rule_file, U)
    pred = pd.read_parquet(rp.model_predictions(split, tags), columns=[*KEY, "葉子"])
    checks = verify(rule_file, info, conf, five, U, walked, pred)
    log.info("%s %s／%s 驗證通過：葉子 %s 筆、pick_arm %s 筆全部相同；補位 %d 條筆數相同", shown, split, tags,
             f"{checks['葉子比對筆數']:,}", f"{checks['pick_arm 比對筆數']:,}", len((five or {}).get("placed") or []))

    le = cfg["leaf_eval"]
    D, rchecks = report_data(
        exp_label=shown, rule_file=rule_file, info=info, tree_rules=tree_rules, leaf_conf=conf, five=five, U=U, ps=ps,
        le=le, versions=dict(dcfg.get("version_names") or {a: a for a in ps.arms}), spins_total=spins_total,
        max_loss=float((cfg.get("five_feelings") or {}).get("max_loss_pp", 2.0)), fill_label=fill_label,
        source=f"資料來源：{rel(experiment_html(rp, split, tags))}（「{fill_label}」分頁的補位）；預期效果與版本變化以驗證期資料回推。",
        valid_days=valid_days, boot_reps=int(dcfg.get("bootstrap_reps", 2000)),
        cf_reps=int(dcfg.get("crossfit_reps", 100)))
    if rchecks["dr_max_diff"] > 1e-6:
        log.warning("%s 重算的葉子留存與 evaluate 不同（最大差 %.2e）", shown, rchecks["dr_max_diff"])
    if rchecks.get("rule_gain_max_diff", 0.0) > 1e-6:
        log.warning("%s 各樹建議規則的提升與 five_feelings 的 rule_gain_pp 不同（最大差 %.2e pp）", shown,
                    rchecks["rule_gain_max_diff"])
    log.info("%s 報告數字核對：葉子留存與 evaluate 最大差 %.1e、各樹規則提升與 rule_gain_pp 最大差 %.1e pp", shown,
             rchecks["dr_max_diff"], rchecks.get("rule_gain_max_diff", float("nan")))
    chrome = find_chrome(dcfg.get("chrome"))
    pngs = tree_pngs(D, chrome) if chrome else None

    out = deliver_dir(rp) / experiment_dir_name(pre, split, tags)
    if out.exists():
        shutil.rmtree(out)                                # 只清本程式產生的交付資料夾，避免殘留已不存在的樹
    out.mkdir(parents=True)
    written = []
    if merge:
        merged = merge_tiers(rule_file, **merge)
        feats = list(merged["features"])
        vals = [U[f].to_numpy() for f in feats]
        by_walk = walk_rules(merged, U)["arm"].to_numpy()
        by_pick = [pa.pick_arm(merged, None, {f: v[i] for f, v in zip(feats, vals)}) for i in range(len(U))]
        bad = int(sum(a != b for a, b in zip(by_walk, walked["arm"]))) + int(sum(a != b for a, b in zip(by_pick, walked["arm"])))
        if bad:
            raise DeliverError(f"合成的規則檔與分層走樹不一致：{bad:,} 筆")
        log.info("%s 合成規則檔（根節點 %s ≤ %s）驗證通過：%s 筆與分層走樹相同", shown, merge["column"],
                 "、".join(f"{c:g}" for c in merge["cuts"]), f"{len(U):,}")
        path = out / f"{file_code(pre)}_決策樹規則檔.json"
        path.write_text(json.dumps(merged, ensure_ascii=False, indent=1), encoding="utf-8")
        written.append(path)
    for i, (name, part) in enumerate(split_by_tree(rule_file).items()):
        if not merge:
            path = out / f"{file_code(pre)}_{safe_name(name)}_決策樹規則檔.json"
            path.write_text(json.dumps(part, ensure_ascii=False, indent=1), encoding="utf-8")
            written.append(path)
        if pngs:
            png = out / f"{file_code(pre)}_{safe_name(name)}_決策樹.png"
            png.write_bytes(pngs[i])
            written.append(png)
    if not pngs:
        log.warning("找不到 Chrome（可在 reporter/config.yaml 的 deliver.chrome 指定路徑），沒有產生決策樹 PNG")
    report_path = out / f"{file_code(pre)}_體感決策樹報告.html"
    report_path.write_text(render_report(D), encoding="utf-8")
    written.append(report_path)
    simple_path = out / f"{file_code(pre)}_簡易體感決策樹報告.html"          # 同一份報告拿掉預期效果（資料裡也不留）
    simple_path.write_text(render_report(simple_report_data(D)), encoding="utf-8")
    written.append(simple_path)
    A = D["est"]["all"]
    log.info("%s 預期效果：整體留存 %.2f%% → %.2f%%（%+.3f pp）、局數 %+.1f%%（保守 %+.1f%%）→ %s",
             shown, 100 * A["cur"], 100 * A["pi"], 100 * A["d"], 100 * A["spin_up"], 100 * A["cf_spin_up"], rel(out))
    return written
