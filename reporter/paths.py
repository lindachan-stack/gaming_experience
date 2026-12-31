# -*- coding: utf-8 -*-
"""
報告與交付檔的路徑（reporter/；演算法的輸出路徑見 feel_trainer/paths.py）：

  result/train_…/fast_slow/summary.html                 實驗比較（AUC ＋ 信心），讀 output/{run}/summary.json
  result/train_…/fast_slow/{split}_tag_{tags}.html      每個實驗一頁，讀 output/{run}/model/{split}/tag_{tags}/evaluation/
  result/train_…/deliver/                               交付檔（reporter.cli deliver、fast_tagger.cli deliver 共用）：
                                                        每個實驗一個資料夾「V2實驗{編號}_{split}_tag_{tags}」，加上與實驗無關的共用檔
                                                        （pick_arm.py、tag_data、特徵計算說明）
"""
from __future__ import annotations

from pathlib import Path

from feel_trainer.paths import RunPaths

REPORT_DIR = Path(__file__).resolve().parent
REPORT_CONFIG_PATH = REPORT_DIR / "config.yaml"
TEMPLATES_DIR = REPORT_DIR / "templates"


def exp_prefix(cfg: dict, fast: bool = False) -> str:
    """實驗代號的前綴：config.yaml 的 experiment_code（沒寫 = V2）；快層＋慢層 V2_1、快層分層 V2_F1。"""
    return f"{cfg.get('experiment_code') or 'V2'}_{'F' if fast else ''}"


def experiment_html(rp: RunPaths, split: str, tags: str) -> Path:
    """實驗的頁面。"""
    return rp.result_dir / f"{rp.stem(split, tags)}.html"


def summary_html(rp: RunPaths) -> Path:
    return rp.result_dir / "summary.html"


def deliver_dir(rp: RunPaths) -> Path:
    """交付檔：result/train_…/deliver/，快層與快＋慢層共用（reporter.cli pages 清的是 result/train_…/fast_slow/ 底下的 *_tag_*.html 與 summary.html，不會清到這裡）。"""
    return rp.result_run_dir / "deliver"
