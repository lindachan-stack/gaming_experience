# -*- coding: utf-8 -*-
"""fast_tagger/tiers.py：切點、分層、設定檢查、登記成 split 後照 feel_trainer 的 fit_split 各層各建一棵樹。"""
import numpy as np
import pandas as pd
import pytest

from fast_tagger import tiers
from feel_trainer.modeling import model as fm
from feel_trainer.paths import MODEL_CONFIG_PATH


def test_weighted_quantiles_land_on_values_and_respect_weights():
    x = np.array([1.0, 2.0, 3.0, 4.0])
    assert tiers.weighted_quantiles(x, np.ones(4), [0.25, 0.5, 0.75]) == [1.0, 2.0, 3.0]
    # 第一個值的權重佔一半以上 → Q1、Q2 都落在它
    assert tiers.weighted_quantiles(x, np.array([6.0, 1.0, 1.0, 2.0]), [0.25, 0.5, 0.75]) == [1.0, 1.0, 3.0]
    assert tiers.weighted_quantiles(np.array([1.0, np.nan, 3.0]), np.ones(3), [0.5]) == [1.0]   # 缺值不計


def test_duplicate_cuts_are_merged_and_labels_follow_cuts():
    df = pd.DataFrame({"SY_bet": [180.0] * 6 + [300.0, 600.0], "w_cap": 1.0})
    cuts, tables = tiers.compute_cuts(df, {"b": {"column": "SY_bet", "quantiles": [0.25, 0.5], "label": "注額",
                                                  "window_hours": None, "update_minutes": None}})
    c = cuts["b"]
    assert tables == {}
    assert c["quantile_values"] == [180.0, 180.0] and c["cuts"] == [180.0] and c["merged_duplicates"]
    assert c["labels"] == ["注額≤180", "注額>180"] and c["unit"] == "raw"   # 預設：金額用原始值（×100）
    php, _ = tiers.compute_cuts(df, {"b": {"column": "SY_bet", "quantiles": [0.25, 0.5], "label": "注額",
                                           "window_hours": None, "update_minutes": None}}, unit="php")
    assert php["b"]["labels"] == ["注額≤1.8", "注額>1.8"] and php["b"]["cuts"] == [180.0]   # ÷100 只改寫法，切點仍存原始值
    with pytest.raises(tiers.FastTagError, match="金額單位"):
        tiers.compute_cuts(df, {"b": {"column": "SY_bet", "quantiles": [0.5], "label": "注額",
                                      "window_hours": None, "update_minutes": None}}, unit="元")


def test_assign_is_right_closed_and_missing_is_its_own_group():
    spec = {"column": "SY_bet", "cuts": [180.0, 600.0], "labels": ["注額≤1.8", "注額1.8–6", "注額>6"]}
    df = pd.DataFrame({"SY_bet": [120.0, 180.0, 200.0, 600.0, 800.0, np.nan]})
    assert tiers.assign(df, spec).tolist() == ["注額≤1.8", "注額≤1.8", "注額1.8–6", "注額1.8–6", "注額>6", tiers.MISSING]


def _mcfg(splits=None, experiments=None):
    return {"fast": ["SY_bet", "SY_balance", "GP_a"], "tags": {"none": []},
            "fast_splits": splits, "experiments_fast": experiments}


def test_parse_rejects_bad_settings():
    with pytest.raises(tiers.FastTagError, match="不是 model.yaml fast"):
        tiers.parse(_mcfg(splits={"x": {"column": "TAG_value_combined", "quantiles": [0.5]}},
                          experiments=[{"split": "x", "tags": "none"}]))
    with pytest.raises(tiers.FastTagError, match="quantiles"):
        tiers.parse(_mcfg(splits={"x": {"column": "SY_bet", "quantiles": [0.75, 0.25]}},
                          experiments=[{"split": "x", "tags": "none"}]))
    with pytest.raises(tiers.FastTagError, match="同名"):
        tiers.parse(_mcfg(splits={"value": {"column": "SY_bet", "quantiles": [0.5]}},
                          experiments=[{"split": "value", "tags": "none"}]))
    with pytest.raises(tiers.FastTagError, match="split 只能是"):
        tiers.parse(_mcfg(splits={}, experiments=[{"split": "lifecycle", "tags": "none"}]))


def test_shipped_model_yaml_fast_tags():
    """model.yaml 的 fast_splits：注額、起始餘額、當手餘額 × 固定／浮動（過去 24 小時）× 兩層（Q2）／三層（Q1、Q3），加等級（固定，另有 Q1、Q2、Q3 四層）；
    experiments_fast：全部 ＋ 固定切點的注額、起始餘額、當手餘額、等級 × 兩層／三層 ＋ 等級四層，共 10 組；都不加慢層標籤；feel_trainer 原本的實驗清單不受影響。"""
    mcfg = fm.load_model_config(MODEL_CONFIG_PATH)
    ft = tiers.parse(mcfg)
    cols = {"bet": "SY_bet", "fbal": "SY_first_balance", "bal": "SY_balance"}
    expect = {}
    for suffix, window in [("", None), ("_24h", 24.0)]:
        for key, col in cols.items():
            expect[f"{key}_q2{suffix}"] = (col, [0.5], window)
            expect[f"{key}_q13{suffix}"] = (col, [0.25, 0.75], window)
    expect |= {"lvl_q2": ("SY_slotLevel", [0.5], None), "lvl_q13": ("SY_slotLevel", [0.25, 0.75], None),   # 等級：固定切點
               "lvl_q123": ("SY_slotLevel", [0.25, 0.5, 0.75], None)}
    assert {k: (v["column"], v["quantiles"], v["window_hours"]) for k, v in ft["splits"].items()} == expect
    assert all(v["update_minutes"] == 10 for v in ft["splits"].values() if v["window_hours"])
    fixed = [f"{k}_{q}" for k in ("bet", "fbal", "bal", "lvl") for q in ("q2", "q13")] + ["lvl_q123"]   # 清單只有固定切點
    assert [e["split"] for e in ft["experiments"]] == ["all", *fixed] and {e["tags"] for e in ft["experiments"]} == {"none"}
    assert len(mcfg["experiments"]) == 8 and all(e["split"] in ("all", "lifecycle", "value") for e in mcfg["experiments"])


def test_parse_rejects_bad_rolling_settings():
    with pytest.raises(tiers.FastTagError, match="window_hours"):
        tiers.parse(_mcfg(splits={"x": {"column": "SY_bet", "quantiles": [0.5], "window_hours": 24, "update_minutes": 7}},
                          experiments=[{"split": "x", "tags": "none"}]))


def _hist(times, values):
    return pd.DataFrame({"spin_ts": pd.DatetimeIndex(times, tz="UTC").tz_convert("America/New_York"), "SY_bet": values})


def test_rolling_cut_uses_only_the_window_before_each_time_point():
    # 00:00–00:50 下注額 100、01:00 之後 900；窗口 1 小時、每 30 分鐘
    times = pd.date_range("2026-10-01 00:00", periods=12, freq="10min", tz="UTC")
    hist = _hist(times, [100.0] * 6 + [900.0] * 6)
    t = tiers.rolling_table(hist, "SY_bet", [0.5], 1, 30, times[0], times[-1])
    assert t.loc[pd.Timestamp("2026-10-01 00:00", tz="UTC"), "n"] == 0             # 窗口內還沒有資料
    assert t.loc[pd.Timestamp("2026-10-01 01:00", tz="UTC"), "q0.5"] == 100.0       # 只看 00:00～00:59，不含 01:00 當下
    assert t.loc[pd.Timestamp("2026-10-01 01:30", tz="UTC"), "q0.5"] == 100.0       # 00:30～01:29：100×3、900×3 → 中位 100
    assert t.loc[pd.Timestamp("2026-10-01 01:30", tz="UTC"), "n"] == 6


def test_rolling_assign_uses_bucket_start_and_missing_without_history():
    times = pd.date_range("2026-10-01 00:00", periods=12, freq="10min", tz="UTC")
    hist = _hist(times, [100.0] * 6 + [900.0] * 6)
    spec = {"column": "SY_bet", "quantiles": [0.5], "label": "注額", "window_hours": 1.0, "update_minutes": 30}
    cuts, tables = tiers.compute_cuts(hist, {"r": spec}, hist, (times[0], times[-1]))
    assert cuts["r"]["labels"] == ["注額低", "注額高"]
    df = _hist(["2026-10-01 00:05", "2026-10-01 01:10", "2026-10-01 01:10", "2026-10-01 01:40"], [500.0, 100.0, 500.0, 100.0])
    # 00:05 → 00:00 的窗口沒資料；01:10 → 01:00 的切點 100；01:40 → 01:30 的切點 100
    assert tiers.assign(df, cuts["r"], tables["r"]).tolist() == [tiers.MISSING, "注額低", "注額高", "注額低"]


def test_registered_split_builds_one_tree_per_tier():
    rng = np.random.default_rng(0)
    n = 3000
    bet = rng.choice([120.0, 300.0, 1000.0], n)
    gp = rng.uniform(0, 10, n)
    churn = np.where(bet <= 120, gp <= 7, gp <= 3).astype(int)      # 小注與大注的流失規則不同
    df = pd.DataFrame({"member_account": [f"p{i % 300}" for i in range(n)],
                       "spin_ts": pd.date_range("2026-10-01", periods=n, freq="min"),
                       "SY_bet": bet, "GP_a": gp, "churnNext20": churn, "w_cap": 1.0})
    splits = {"t_bet": {"column": "SY_bet", "quantiles": [0.5], "label": "注額", "window_hours": None, "update_minutes": None}}
    tiers.register(splits)
    try:
        cuts, tables = tiers.compute_cuts(df, splits)
        df = tiers.attach(df, cuts, tables)
        cfg = {"tree": {"max_depth": 2, "min_samples_leaf": 50, "min_impurity_decrease": 0.0},
               "splits": {"min_segment_train_n": 100, "groups": {"t_bet": cuts["t_bet"]["labels"]}}, "seed": 42,
               "data": {k: "x" for k in ("agent_code", "currency", "game_id", "train_start", "train_end", "valid_start", "valid_end")}}
        mcfg = {"fast": ["SY_bet", "GP_a"], "tags": {"none": []}, "labels": {}, "categories": {},
                "missing": {"fill": -1, "add_isna": False}}
        res = fm.fit_split(df, df, "t_bet", "none", cfg, mcfg)
        assert set(res.trees) == set(cuts["t_bet"]["labels"])            # 每一層一棵樹
        assert len(res.predictions) == n                                  # 每個決策點都有預測
        assert "SY_bet" in res.features                                   # 分層欄位仍是 X 的候選欄位
        low = cuts["t_bet"]["labels"][0]                                  # 低層有 120、300 兩種注額 → 不是常數，留在 X
        assert "SY_bet" in res.trees[low].encoder.columns                 # 高層只有 1000 → 群內常數，照原本規則移除
    finally:
        fm.SPLIT_SEGMENTS.pop("t_bet", None)
        fm.SEG_TO_TAG.pop(tiers.SEG_PREFIX + "t_bet", None)


def test_fast_results_go_to_result_run_fast():
    """output 照原本的 output/{key}/fast_tags/train_…/；頁面放 result/train_…/fast/（原本的實驗在 fast_slow/）。"""
    from fast_tagger.cli import FastRunPaths
    from feel_trainer.paths import OUTPUT_ROOT, RESULT_ROOT

    rp = FastRunPaths("TCG_PHP_22071/fast_tags/train_a_valid_b")
    assert rp.output_dir == OUTPUT_ROOT / "TCG_PHP_22071" / "fast_tags" / "train_a_valid_b"
    assert rp.result_run_dir == RESULT_ROOT / "train_a_valid_b"
    assert rp.result_dir == RESULT_ROOT / "train_a_valid_b" / "fast"
    assert rp.store.key == "TCG_PHP_22071"


def test_deliver_spec_merges_fixed_tiers_and_describes_groups():
    """交付：固定切點的分層 → 合成規則檔的設定（根節點判斷分層欄位）＋報告的分群說明；浮動切點不能合成。"""
    c = {"column": "SY_bet", "quantiles": [0.25, 0.75], "label": "注額", "window_hours": None, "update_minutes": None,
         "cuts": [180.0, 600.0], "labels": ["注額≤180", "注額180–600", "注額>600"], "money": True, "unit": "raw"}
    merge, info = tiers.deliver_spec(c)
    assert merge == {"column": "SY_bet", "cuts": [180.0, 600.0], "labels": ["注額≤180", "注額180–600", "注額>600"],
                     "name": "注額分層"}
    assert info["word"] == "當手下注額" and info["how"] == "依當手下注額分 3 群（注額≤180、注額180–600、注額>600），各長一棵樹"
    assert info["rows"] == [["注額≤180", "SY_bet ≤ 180", "建模"], ["注額180–600", "180 < SY_bet ≤ 600", "建模"],
                            ["注額>600", "SY_bet > 600", "建模"]]
    assert "Q1、Q3" in info["note"] and "×100" in info["note"] and info["flow_extra"] == "並依當手下注額分層"
    with pytest.raises(tiers.FastTagError, match="浮動"):
        tiers.deliver_spec({**c, "window_hours": 24.0, "update_minutes": 10})
