# -*- coding: utf-8 -*-
"""
快層分層的決策樹比較（在專案根目錄執行；pages、deliver 要用本機的 reporter/）。
設定在 feel_trainer/config/model.yaml 的 fast_splits、experiments_fast；feel_trainer 不讀這兩段，這裡也不改 feel_trainer 的任何檔案。

  python -m fast_tagger.cli run        # 算切點（訓練期間）→ 每個實驗長樹、驗證期間預測 → summary.json
  python -m fast_tagger.cli evaluate   # 葉子 × 版本評估、信心、五個體感補位（同 feel_trainer evaluate）→ 更新 summary.json
  python -m fast_tagger.cli pages      # summary.html ＋ 每個實驗一頁（用本機 reporter/ 的元件）
  python -m fast_tagger.cli all        # 三步依序
  加 --money php：群名與頁面的金額 ÷100（預設 raw = 原始值 ×100，同 feel_trainer 的樹門檻）

輸出（與原本的 run 分開）：
  output/{商戶_幣別_遊戲}/fast_tags/train_{起}-{迄}_valid_{起}-{迄}/   樹、預測、評估、summary.json、fast_tags_cuts.json、
                                                                       fast_tags_rolling_cuts.parquet（浮動切點）
  result/train_{起}-{迄}_valid_{起}-{迄}/fast/                          summary.html、{split}_tag_{tags}.html
                                                                       （原本的實驗在 result/train_…/fast_slow/；交付檔在 result/train_…/deliver/）
"""
from __future__ import annotations

import argparse
import copy
import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from fast_tagger import tiers
from feel_trainer.paths import CONFIG_PATH, MODEL_CONFIG_PATH, RESULT_ROOT, RunPaths, rel
from feel_trainer.pipeline.data import load_config, run_name

log = logging.getLogger("fast_tagger")
CUTS_FILE = "fast_tags_cuts.json"
ROLLING_FILE = "fast_tags_rolling_cuts.parquet"     # 浮動切點的時間表（每個分層 × 每個時點）


RESULT_GROUP = "fast"              # result/train_…/fast/：快層分層（原本的實驗在 result/train_…/fast_slow/）


@dataclass(frozen=True)
class FastRunPaths(RunPaths):
    """output 照 RunPaths（output/{key}/fast_tags/train_…/）；給人看的頁面放 result/train_…/fast/。"""

    @property
    def result_run_dir(self) -> Path:
        return RESULT_ROOT / self.name.rsplit("/", 1)[-1]

    @property
    def result_dir(self) -> Path:
        return self.result_run_dir / RESULT_GROUP


def fast_run_name(cfg: dict) -> str:
    """{商戶_幣別_遊戲}/fast_tags/train_…_valid_…：和原本的 run 同一個 dataset、不同的輸出資料夾。"""
    key, rest = run_name(cfg).split("/", 1)
    return f"{key}/fast_tags/{rest}"


def _setup(args) -> tuple[dict, dict, dict, RunPaths]:
    from feel_trainer.modeling.model import load_model_config

    cfg = load_config(args.config)
    mcfg = load_model_config(args.model_config)
    ft = tiers.parse(mcfg)
    tiers.register(ft["splits"])
    return cfg, tiers.model_config(mcfg, ft), ft, FastRunPaths(fast_run_name(cfg))


def _days_signature(cfg: dict, rp: RunPaths):
    from feel_trainer.cli import _run_days
    from feel_trainer.pipeline.store import dataset_signature

    train, valid = _run_days(cfg)
    days = [*train, *valid]
    return days, dataset_signature(rp.store, days)


def _rolling_inputs(cfg: dict, rp: RunPaths, splits: dict, train: pd.DataFrame, valid: pd.DataFrame):
    """浮動切點要用的（history, span）：history = 訓練期間第一天往前 window 起、到驗證期間最後一天的決策點（只讀需要的欄位），
    span = 訓練與驗證期間決策點的最早、最晚時間（UTC）。沒有浮動分層 → (None, None)。"""
    from datetime import date, timedelta

    from feel_trainer.cli import _run_days
    from feel_trainer.pipeline import store as st

    rolling = [s for s in splits.values() if tiers.is_rolling(s)]
    if not rolling:
        return None, None
    train_days, valid_days = _run_days(cfg)
    back = max(int(np.ceil(s["window_hours"] / 24)) for s in rolling)
    first, last = train_days[0] - timedelta(days=back), valid_days[-1]
    days = [first + timedelta(days=i) for i in range((last - first).days + 1)]
    have = [d for d in days if rp.store.day(d).exists()]
    if len(have) < len(days):
        log.warning("浮動切點：缺 %s 的 dataset，這些時段的窗口資料會不足", [str(d) for d in days if d not in have])
    cols = sorted({tiers.TIME, *(s["column"] for s in rolling)})
    history = st.load_dataset(rp.store, have, columns=cols).to_pandas()
    times = pd.concat([train[tiers.TIME], valid[tiers.TIME]]).dt.tz_convert("UTC")
    return history, (times.min(), times.max())


def cmd_run(args) -> int:
    from feel_trainer.cli import _load_train_valid
    from feel_trainer.evaluation.compare import write_summary
    from feel_trainer.modeling.model import fit_split, write_split_outputs

    cfg, mcfg, ft, rp = _setup(args)
    loaded = _load_train_valid(cfg)
    if loaded is None:
        return 1
    train, valid = loaded
    history, span = _rolling_inputs(cfg, rp, ft["splits"], train, valid)
    cuts, tables = tiers.compute_cuts(train, ft["splits"], history, span, unit=args.money)
    train, valid = tiers.attach(train, cuts, tables), tiers.attach(valid, cuts, tables)
    run_cfg = copy.deepcopy(cfg)
    run_cfg["splits"].setdefault("groups", {}).update({name: c["labels"] for name, c in cuts.items()})   # 每一層都建模
    _, signature = _days_signature(cfg, rp)
    rp.output_dir.mkdir(parents=True, exist_ok=True)
    (rp.output_dir / CUTS_FILE).write_text(json.dumps({
        "cuts": cuts, "train": tiers.tier_table(train, cuts, tables), "valid": tiers.tier_table(valid, cuts, tables),
        "experiments": ft["experiments"]}, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    if tables:
        pd.concat({name: t for name, t in tables.items()}, names=["split", "time"]).reset_index().to_parquet(
            rp.output_dir / ROLLING_FILE, index=False)
    for name, c in cuts.items():
        if tiers.is_rolling(c):
            s = "；".join(f"{q}：{tiers.fmt(v['min'], c['money'], c['unit'])}～{tiers.fmt(v['max'], c['money'], c['unit'])}"
                         f"（中位 {tiers.fmt(v['median'], c['money'], c['unit'])}）" for q, v in c["rolling_summary"].items())
            log.info("%s（%s，過去 %g 小時、每 %d 分鐘）：%s → %s", name, c["column"], c["window_hours"],
                     c["update_minutes"], s, "｜".join(c["labels"]))
        else:
            log.info("%s（%s）：切點 %s → %s%s", name, c["column"], c["quantile_values"], "｜".join(c["labels"]),
                     "（有重複的分位數，已合併）" if c["merged_duplicates"] else "")
    for e in ft["experiments"]:
        res = fit_split(train, valid, e["split"], e["tags"], run_cfg, mcfg)
        write_split_outputs(res, rp.model_dir(e["split"], e["tags"]), mcfg, rp.model_predictions(e["split"], e["tags"]),
                            args.model_config, dataset_signature=signature, regroup=cfg.get("regroup"))
        log.info("%s／%s：%d 棵樹，驗證期間加權 AUC %s", e["split"], e["tags"], len(res.trees),
                 "—" if res.auc_valid is None else f"{res.auc_valid:.4f}")
    path = write_summary(rp, cfg, mcfg)
    log.info("實驗比較（AUC）→ %s；切點 → %s", rel(path) if path else "—", rel(rp.output_dir / CUTS_FILE))
    return 0


def cmd_evaluate(args) -> int:
    from feel_trainer.cli import _load_train_valid
    from feel_trainer.evaluation.evaluate import StaleOutputError, evaluate_experiments
    from feel_trainer.pipeline.store import provisional_arm

    cfg, mcfg, ft, rp = _setup(args)
    loaded = _load_train_valid(cfg, with_train=False)
    if loaded is None:
        return 1
    days, signature = _days_signature(cfg, rp)
    try:
        paths = evaluate_experiments(rp, cfg, mcfg, loaded[1], provisional_arm(rp.store, days), signature)
    except StaleOutputError:
        log.exception("run 的輸出對不上目前的 dataset，請先重跑 python -m fast_tagger.cli run")
        return 1
    log.info("評估結果 %d 個實驗；總覽 %s", len(paths), rel(rp.summary_json))
    return 0 if paths else 1


def _split_title(split: str, cuts: dict) -> str:
    """短名：全部、固定注額3層、浮動當手餘額2層…（AUC 圖的左欄放得下）。"""
    if split == "all":
        return "全部"
    c = cuts[split]
    return f"{'浮動' if tiers.is_rolling(c) else '固定'}{c['label']}{len(c['labels'])}層"


def _quantile_names(c: dict) -> str:
    return "、".join({0.25: "Q1", 0.5: "Q2", 0.75: "Q3"}.get(v, f"P{v * 100:g}") for v in c["quantiles"])


def render_summary(rp: RunPaths, cfg: dict, data: dict, cut_info: dict) -> str:
    """同 reporter/summary.py 的實驗比較頁，編號寫成 F1、F2…，實驗名稱改成分層的中文名稱，並列出各分層的切點。"""
    from feel_trainer.evaluation.compare import tag_label
    from reporter import pages, summary as rsum
    from reporter.paths import exp_prefix

    cuts = cut_info["cuts"]
    for e in data["experiments"]:
        e["label"] = f"{_split_title(e['split'], cuts)}／{tag_label(e['tags'])}"
    html = rsum.render_summary(data, cfg["leaf_eval"], lambda split, tags: f"{rp.stem(split, tags)}.html",
                              no_prefix=exp_prefix(cfg, fast=True))
    html = (html.replace("；value 只含低／中／高三群", "；快層分層涵蓋全部決策點")
                .replace("依 model.yaml 的 experiments_fast_slow", "依 model.yaml 的 experiments_fast"))
    rows, units = [], set()
    for name, c in cuts.items():
        u = c.get("unit", "php")                          # 沒記單位的舊輸出 = ÷100（PHP）
        if c["money"]:
            units.add(u)
        f = lambda v: tiers.fmt(v, c["money"], u)          # noqa: E731
        if tiers.is_rolling(c):                            # 浮動：顯示中位數，範圍放在滑鼠提示
            s = list(c["rolling_summary"].values())
            cut_txt = "、".join(f(v["median"]) for v in s)
            tip = "；".join(f"{qn} {f(v['min'])}～{f(v['max'])}" for qn, v in zip(_quantile_names(c).split("、"), s))
            cut_cell = f'<td title="{pages.esc("浮動範圍：" + tip)}">約 {pages.esc(cut_txt)}</td>'
        else:
            cut_cell = f"<td>{pages.esc('、'.join(f(v) for v in c['quantile_values']))}</td>"
        levels = tiers.LEVELS.get(len(c["labels"]) - 1, c["labels"])
        lv = dict(zip(c["labels"], levels))
        shares = "｜".join(f"{lv.get(r['群'], r['群'])} {r['佔比']:.0%}（{r['流失率']:.1%}）" for r in cut_info["valid"][name])
        rows.append(f"<tr><td>{pages.esc(_split_title(name, cuts))}</td>{cut_cell}<td>{pages.esc(shares)}</td></tr>")
    unit_txt = {"raw": "金額為原始值（×100）。", "php": "金額已 ÷100（PHP）。"}
    block = ("<h2>快層分層（fast_tags）</h2>"
             "<p>2 層用 Q2、3 層用 Q1／Q3 切，各層各建一棵樹。固定＝訓練期間的分位數；浮動＝當手往前 24 小時全體玩家的分位數，"
             f"每 10 分鐘更新。{''.join(unit_txt[x] for x in sorted(units))}</p>"
             "<table><thead><tr><th>分層</th><th>切點</th><th>驗證期間：各層佔比（流失率）</th></tr></thead><tbody>"
             + "".join(rows) + "</tbody></table>")
    i = html.find("<h2>總覽")                    # 放在頁首說明之後、總覽之前；找不到就放最後
    return html[:i] + block + html[i:] if i >= 0 else html + block


def cmd_pages(args) -> int:
    from reporter.experiment import render_experiment

    cfg, mcfg, ft, rp = _setup(args)
    if not rp.summary_json.exists():
        log.error("沒有 %s，請先執行 python -m fast_tagger.cli run", rel(rp.summary_json))
        return 1
    cut_info = json.loads((rp.output_dir / CUTS_FILE).read_text(encoding="utf-8"))
    rp.result_dir.mkdir(parents=True, exist_ok=True)
    for old in [rp.result_dir / "summary.html", *sorted(rp.result_dir.glob("*_tag_*.html"))]:   # 只清本程式產生的頁面
        if old.exists():
            old.unlink()
    written = [rp.result_dir / "summary.html"]
    written[0].write_text(render_summary(rp, cfg, json.loads(rp.summary_json.read_text(encoding="utf-8")), cut_info),
                          encoding="utf-8")
    for e in ft["experiments"]:
        model_dir = rp.model_dir(e["split"], e["tags"])
        bundle, pred = model_dir / "evaluation" / "evaluation.json", model_dir / "valid_predictions.parquet"
        if not (bundle.exists() and pred.exists() and bundle.stat().st_mtime >= pred.stat().st_mtime):
            log.warning("%s 還沒 evaluate（或評估結果比預測舊），不產生頁面", rel(model_dir))
            continue
        path = rp.result_dir / f"{rp.stem(e['split'], e['tags'])}.html"
        path.write_text(render_experiment(model_dir, "summary.html"), encoding="utf-8")
        written.append(path)
    log.info("頁面 %d 個 → %s", len(written), rel(rp.result_dir))
    return 0


def cmd_deliver(args) -> int:
    """交付檔（需先 run、evaluate；只限固定切點的分層）：格式同 reporter.cli deliver，放 result/train_…/deliver/（與快＋慢層共用同一個資料夾）：
    V2實驗FN_{split}_tag_{tags}/ = 一個合成的規則檔（根節點判斷分層欄位）、每層一張樹圖、報告；
    共用的 pick_arm.py 與特徵計算說明放同一個資料夾（與快＋慢層共用；不放週標籤的訓練資料：快層分層不用週標籤，tag_data 由 reporter.cli deliver 產生）。"""
    from feel_trainer.cli import _run_days
    from feel_trainer.evaluation.evaluate import prepare_evaluation
    from feel_trainer.modeling.model import apply_regroup
    from feel_trainer.pipeline import store as st
    from reporter.cli import load_report_config
    from reporter.deliver.build import (DeliverError, deliver_experiment, parse_experiments, previous_dir, write_feature_doc,
                                      write_pick_arm)
    from reporter.deliver.report import GROUP_INFO
    from reporter.paths import deliver_dir, exp_prefix

    cfg, mcfg, ft, rp = _setup(args)
    cfg = {**cfg, "deliver": load_report_config().get("deliver") or {}}
    try:
        exps = parse_experiments(args.exp.split(",") if args.exp else [])
        cuts = json.loads((rp.output_dir / CUTS_FILE).read_text(encoding="utf-8"))["cuts"]
        specs = {split: tiers.deliver_spec(cuts[split]) for split, _ in exps}
    except (DeliverError, tiers.FastTagError, KeyError, FileNotFoundError):
        log.exception("要交付的實驗不合法（--exp split/tags，split 要是固定切點的分層；需先 run）")
        return 1
    if not exps:
        log.error("沒有要產生的實驗：--exp split/tags（例：bet_q2/none）")
        return 1
    train, valid_days = _run_days(cfg)
    problems = st.check_days(cfg, rp.store, [*train, *valid_days])
    if problems:
        for p in problems:
            log.error(p)
        return 1
    V = apply_regroup(st.load_dataset(rp.store, valid_days).to_pandas(), cfg.get("regroup"))
    V = tiers.attach(V, {split: cuts[split] for split in specs})
    V, ps, _ = prepare_evaluation(V, cfg, mcfg)
    spins_total = sum(int(m["stats"]["spins"]) for m in st.day_metas(rp.store, valid_days).values())
    signature = st.dataset_signature(rp.store, [*train, *valid_days])
    written = []
    for split, tag_name in exps:
        merge, GROUP_INFO[split] = specs[split]
        try:
            written += deliver_experiment(rp, cfg, mcfg, split, tag_name, V=V, ps=ps, spins_total=spins_total,
                                          valid_days=len(valid_days), dataset_signature=signature, merge=merge,
                                          prefix=exp_prefix(cfg, fast=True))
        except DeliverError:
            log.exception("實驗 %s／%s 沒有產生交付檔", split, tag_name)
            return 1
    out = deliver_dir(rp)
    written.append(write_pick_arm(out))
    written.append(write_feature_doc(out, mcfg, cfg["labels"]["session_gap_minutes"], cfg["data"],
                                     previous_dir(cfg["deliver"])))
    log.info("交付檔 %d 個 → %s", len(written), rel(out))
    return 0


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    p = argparse.ArgumentParser(prog="python -m fast_tagger.cli", description="快層分層的決策樹比較（設定：model.yaml 的 fast_splits、experiments_fast）")
    p.add_argument("command", choices=["run", "evaluate", "pages", "all", "deliver"])
    p.add_argument("--exp", help="deliver 用：split/tags，可逗號分隔（例：bet_q2/none；只限固定切點的分層）")
    p.add_argument("--config", type=Path, default=CONFIG_PATH)
    p.add_argument("--model-config", type=Path, default=MODEL_CONFIG_PATH)
    p.add_argument("--money", choices=list(tiers.UNITS), default="raw",
                   help="群名與頁面上金額的寫法：raw = 原始值（實際金額 ×100，預設）、php = ÷100；在 run 決定，pages 照 run 時的單位")
    args = p.parse_args(argv)
    steps = {"run": [cmd_run], "evaluate": [cmd_evaluate], "pages": [cmd_pages], "all": [cmd_run, cmd_evaluate, cmd_pages],
             "deliver": [cmd_deliver]}
    for step in steps[args.command]:
        rc = step(args)
        if rc:
            return rc
    return 0


if __name__ == "__main__":
    sys.exit(main())
