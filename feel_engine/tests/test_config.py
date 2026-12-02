# -*- coding: utf-8 -*-
"""設定與路徑：訓練日／驗證日、快取與輸出資料夾、變體路徑（合成資料）。"""
from __future__ import annotations

import pytest
import yaml

from feel_engine import paths
from feel_engine.paths import CONFIG_PATH
from feel_engine.pipeline.data import load_config


def test_config_requires_train_period_before_valid_day_and_matching_codes(tmp_path):
    from feel_engine.pipeline.data import run_name, train_valid_days

    base = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    path = tmp_path / "c.yaml"

    def load(**data):
        cfg = {**base, "data": {**base["data"], **data}}
        path.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
        return load_config(path)

    cfg = load(train_start="2026-08-25", train_end="2026-08-28", valid_start="2026-08-29", valid_end="2026-08-29")
    assert train_valid_days(cfg) == (["2026-08-25", "2026-08-26", "2026-08-27", "2026-08-28"], ["2026-08-29"])
    assert run_name(cfg) == "TCG_PHP_22071/train_20260825-20260828_valid_20260829"          # 驗證一天：只寫一個日期
    cfg = load(train_start="2026-08-25", train_end="2026-08-28", valid_start="2026-08-29", valid_end="2026-08-30")
    assert train_valid_days(cfg)[1] == ["2026-08-29", "2026-08-30"]
    assert run_name(cfg) == "TCG_PHP_22071/train_20260825-20260828_valid_20260829-20260830"
    for start, end, vs, ve in (("2026-08-25", "2026-08-29", "2026-08-29", "2026-08-29"),
                               ("2026-08-28", "2026-08-25", "2026-08-29", "2026-08-29"),
                               ("2026-08-25", "2026-08-28", "2026-08-30", "2026-08-29")):
        with pytest.raises(ValueError, match="train_end"):
            load(train_start=start, train_end=end, valid_start=vs, valid_end=ve)
    from feel_engine.paths import bet_records_dir, run_paths, tag_dir
    cfg = load(currency="USD", game_id="99999")                            # 快取與輸出資料夾由代號決定，不含日期
    assert run_name(cfg).startswith("TCG_USD_99999/") and run_paths(run_name(cfg)).store.key == "TCG_USD_99999"
    assert bet_records_dir("TCG", "22071").name == "bet_records_TCG_22071_tz+0"
    assert tag_dir("TCG", "PHP", "22071").name == "dwt_player_game_tag_wi_test_TCG_PHP_22071_lag1w_asof"
    with pytest.raises(ValueError, match="bet_records_dir"):
        load(bet_records_dir="bet_records_TCG_22071_20260801_20260926_tz+0")   # 舊設定：資料夾名稱含日期
    with pytest.raises(ValueError, match="tag_dir"):
        load(tag_dir="dwt_player_game_tag_wi_test_TCG_PHP_22071_20260511_20260926_lag1w_asof")
    with pytest.raises(ValueError, match="agent_code"):
        load(merchant="TCG")                                               # 舊鍵名：改用資料來源的 agent_code／game_id
    with pytest.raises(ValueError, match="game_id"):
        load(game="22071")
    with pytest.raises(ValueError, match="train_start"):
        load(train_date="2026-08-28")                                      # 舊設定
    with pytest.raises(ValueError, match="valid_start"):
        load(valid_date="2026-08-29")


def test_variant_paths_keep_official_results_apart():
    rp = paths.run_paths("TCG_PHP_22071/train_a_valid_b")
    vp = paths.VariantPaths(rp.name, variant="new")
    assert vp.stem("lifecycle", "none") == "lifecycle_tag_none_new"
    assert vp.model_predictions("lifecycle", "none").parent == rp.output_dir / "variants" / "lifecycle_tag_none_new"
    assert vp.five_feelings("lifecycle", "none").parent.parent.name == "variants" and vp.store == rp.store
    assert vp.evaluation_dir("lifecycle", "none") == rp.output_dir / "variants" / "lifecycle_tag_none_new" / "evaluation"
    assert rp.stem("lifecycle", "none") == "lifecycle_tag_none"                       # 正式實驗不受影響
    assert rp.evaluation_dir("lifecycle", "none") == rp.model_dir("lifecycle", "none") / "evaluation"
