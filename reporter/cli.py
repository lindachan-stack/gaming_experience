# -*- coding: utf-8 -*-
"""
報告與交付檔（reporter/；在專案根目錄執行）。讀 feel_trainer 的輸出，不重算模型：

  python -m reporter.cli pages                        # 實驗頁（每個實驗一頁）＋ summary.html（需先 run、evaluate）
  python -m reporter.cli deliver                      # 交付檔：reporter/config.yaml 的 deliver.experiments（需先 run、evaluate）
  python -m reporter.cli deliver --exp lifecycle/none # 只產生指定的實驗（可逗號分隔）
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import yaml

from feel_trainer.paths import CONFIG_PATH, MODEL_CONFIG_PATH, RunPaths, rel, run_paths
from feel_trainer.pipeline.data import load_config, run_name
from reporter.paths import REPORT_CONFIG_PATH, deliver_dir, exp_prefix, experiment_html, summary_html

log = logging.getLogger("reporter")


def load_report_config(path: Path = REPORT_CONFIG_PATH) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}


def _fresh(model_dir: Path) -> bool:
    """評估結果存在，且不比驗證期間預測舊（run 之後還沒 evaluate → 不產生頁面）。"""
    bundle, pred = model_dir / "evaluation" / "evaluation.json", model_dir / "valid_predictions.parquet"
    return bundle.exists() and pred.exists() and bundle.stat().st_mtime >= pred.stat().st_mtime


def write_pages(rp: RunPaths, cfg: dict) -> list[Path]:
    """先清掉 result/train_…/fast_slow/ 的實驗頁與 summary.html（只限本程式產生的檔案），再依目前的評估結果全部重寫。"""
    from reporter.experiment import render_experiment
    from reporter.summary import render_summary

    rp.result_dir.mkdir(parents=True, exist_ok=True)
    for old in [summary_html(rp), *sorted(rp.result_dir.glob("*_tag_*.html"))]:
        if old.exists():
            old.unlink()
    href = lambda split, tags: experiment_html(rp, split, tags).name       # noqa: E731
    written = []
    if rp.summary_json.exists():
        path = summary_html(rp)
        path.write_text(render_summary(json.loads(rp.summary_json.read_text(encoding="utf-8")), cfg["leaf_eval"], href,
                                       no_prefix=exp_prefix(cfg)),
                        encoding="utf-8")
        written.append(path)
    else:
        log.warning("沒有 %s，請先執行 feel_trainer.cli run", rel(rp.summary_json))
    for model_dir in sorted((rp.output_dir / "model").glob("*/tag_*")):
        if not _fresh(model_dir):
            if (model_dir / "valid_predictions.parquet").exists():
                log.warning("%s 還沒 evaluate（或評估結果比預測舊），不產生頁面", rel(model_dir))
            continue
        path = experiment_html(rp, model_dir.parent.name, model_dir.name.removeprefix("tag_"))
        path.write_text(render_experiment(model_dir, summary_html(rp).name), encoding="utf-8")
        written.append(path)
    return written


def cmd_pages(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    rp = run_paths(run_name(cfg))
    written = write_pages(rp, cfg)
    log.info("頁面 %d 個 → %s", len(written), rel(rp.result_dir))
    return 0 if written else 1


def cmd_deliver(args: argparse.Namespace) -> int:
    """交付檔（需先 run、evaluate）：每個指定實驗一個資料夾 result/train_…/deliver/V2實驗{編號}_{split}_tag_{tags}/：
    （快層分層的交付也在同一個 deliver/）
    每棵樹的規則檔與 PNG、報告；與實驗無關的走樹函式 pick_arm.py、訓練資料（最後一週的標籤）與欄位說明、
    特徵計算說明只放一份在 deliver/。"""
    from datetime import timedelta

    import polars as pl

    from feel_trainer.cli import _run_days
    from feel_trainer.evaluation.evaluate import prepare_evaluation
    from feel_trainer.modeling.model import ModelConfigError, apply_regroup, load_model_config
    from feel_trainer.paths import bet_records_dir, level_path, tag_dir
    from feel_trainer.pipeline import store as st
    from reporter.deliver.build import (VALUE_FILL_FROM, DeliverError, add_last_level, last_paid_spins, backfill_value, deliver_experiment,
                                      history_weeks, load_value_history, parse_experiments, tag_table,
                                      previous_dir, write_feature_doc, write_pick_arm, write_training_data)

    cfg = {**load_config(args.config), "deliver": load_report_config(args.report_config).get("deliver") or {}}
    try:
        mcfg = load_model_config(args.model_config)
        exps = parse_experiments(args.exp.split(",") if args.exp else cfg["deliver"].get("experiments"))
    except (ModelConfigError, DeliverError):
        log.exception("設定不合法，中止")
        return 1
    if not exps:
        log.error("沒有要產生的實驗：reporter/config.yaml 的 deliver.experiments 或 --exp")
        return 1
    rp = run_paths(run_name(cfg))
    train, valid_days = _run_days(cfg)
    problems = st.check_days(cfg, rp.store, [*train, *valid_days])
    if problems:
        for p in problems:
            log.error(p)
        log.error("請先執行 build、run、evaluate")
        return 1
    V, ps, _ = prepare_evaluation(apply_regroup(st.load_dataset(rp.store, valid_days).to_pandas(), cfg.get("regroup")),
                                  cfg, mcfg)
    last = max(train)                                    # 訓練期間最後一週（美東週一起）有決策點的玩家的標籤
    week = [d for d in train if d >= last - timedelta(days=last.weekday())]
    tags = st.load_dataset(rp.store, week, ["member_account", "week_index", "TAG_week_index", "TAG_lifecycle",
                                            "TAG_value_combined"]).to_pandas()
    d = cfg["data"]
    train_tags = tag_table(tags, d["agent_code"], d["currency"], d["game_id"],
                           lifecycle_regroup=(cfg.get("regroup") or {}).get("TAG_lifecycle"))   # 流失併入回流（同模型）
    n_weeks = int(cfg["deliver"].get("value_backfill_weeks", 4))   # 價值標籤補值（只用在交付的訓練資料）
    need = train_tags[train_tags["value_combined_tag"].isin(VALUE_FILL_FROM)]
    history = load_value_history(tag_dir(d["agent_code"], d["currency"], d["game_id"]), need["member_account"],
                                 history_weeks(need["start_date"], n_weeks))
    last_spins = last_paid_spins(bet_records_dir(d["agent_code"], d["game_id"]) / f"currency={d['currency']}",
                                 train_tags)
    train_tags = add_last_level(backfill_value(train_tags, history, n_weeks), last_spins,
                                pl.read_parquet(level_path(cfg["deliver"].get("level_file") or d["level_file"])))
    log.info("訓練資料：%s 位玩家，價值標籤要補 %s 位、往前 %d 週內補到 %s 位", f"{len(train_tags):,}", f"{len(need):,}",
             n_weeks, f"{int(train_tags['tag_filled'].sum()):,}")
    spins_total = sum(int(m["stats"]["spins"]) for m in st.day_metas(rp.store, valid_days).values())
    signature = st.dataset_signature(rp.store, [*train, *valid_days])
    written = []
    for split, tag_name in exps:
        try:
            written += deliver_experiment(rp, cfg, mcfg, split, tag_name, V=V, ps=ps, spins_total=spins_total,
                                          valid_days=len(valid_days), dataset_signature=signature, prefix=exp_prefix(cfg))
        except DeliverError:
            log.exception("實驗 %s／%s 沒有產生交付檔", split, tag_name)
            return 1
    out = deliver_dir(rp)
    written.append(write_pick_arm(out))                  # 走樹函式、訓練資料只放一份在 deliver/，所有實驗共用（快層分層也用同一份）
    written += write_training_data(out, train_tags, n_weeks, previous_dir(cfg["deliver"]))
    written.append(write_feature_doc(out, mcfg, cfg["labels"]["session_gap_minutes"], cfg["data"],
                                     previous_dir(cfg["deliver"])))
    log.info("交付檔 %d 個 → %s", len(written), rel(out))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="reporter")
    parser.add_argument("--config", default=CONFIG_PATH, help="feel_trainer 的 config.yaml（run 的期間）")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("pages", help="實驗頁（每個實驗一頁）＋ summary.html（需先 run、evaluate）")
    p.set_defaults(func=cmd_pages)
    d = sub.add_parser("deliver", help="交付檔：每個實驗一個資料夾（每棵樹的規則檔與 PNG、報告）＋共用的 pick_arm.py、訓練資料（需先 run、evaluate）")
    d.add_argument("--exp", help="split/tags，可逗號分隔（例：lifecycle/none,value/lifecycle）；不給 = reporter/config.yaml 的 deliver.experiments")
    d.add_argument("--model-config", type=Path, default=MODEL_CONFIG_PATH, help="特徵與實驗設定檔（取實驗編號）")
    d.add_argument("--report-config", type=Path, default=REPORT_CONFIG_PATH, help="報告與交付設定（deliver）")
    d.set_defaults(func=cmd_deliver)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
