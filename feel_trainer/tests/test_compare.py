# -*- coding: utf-8 -*-
"""實驗比較（只比 AUC）：加權 AUC、bootstrap、共同樣本、與基準差。"""
from __future__ import annotations

import numpy as np
import pytest
import pandas as pd
from sklearn.metrics import roc_auc_score

from feel_trainer.evaluation.compare import bucket_auc, compare_auc, verdict


def test_bucket_auc_matches_sklearn_with_ties_and_weights():
    rng = np.random.default_rng(0)
    n = 2000
    score = rng.choice([0.1, 0.2, 0.35, 0.6], size=n)                 # 決策樹預測值只有少數幾種 → 大量同分
    y = (rng.uniform(size=n) < score).astype(float)
    w = rng.uniform(0.2, 1.0, size=n)
    player = rng.integers(0, 300, size=n)
    got = bucket_auc(score, y, w, player, np.ones((300, 1)))[0]
    assert abs(got - roc_auc_score(y, score, sample_weight=w)) < 1e-12


def test_bootstrap_reweights_players():
    score, y, w = np.array([0.1, 0.9, 0.2, 0.8]), np.array([0.0, 1.0, 1.0, 0.0]), np.ones(4)
    player = np.array([0, 0, 1, 1])
    reps = np.array([[1.0, 1.0, 0.0], [1.0, 0.0, 1.0]])                 # 第 2 次只留玩家 0、第 3 次只留玩家 1
    # 全部：正例 0.9、0.2 對負例 0.1、0.8 → 4 組中贏 3 組 = 0.75
    assert np.allclose(bucket_auc(score, y, w, player, reps), [0.75, 1.0, 0.0])


def test_verdict():
    assert (verdict(0.01, 0.02), verdict(-0.02, -0.01), verdict(-0.01, 0.01)) == ("較佳", "較差", "無顯著差異")


def frame(n, seed, p_shift=0.0, keep=None):
    rng = np.random.default_rng(seed)
    base = rng.uniform(size=n)
    df = pd.DataFrame({"member_account": [f"p{i % 50}" for i in range(n)],
                       "spin_ts": pd.date_range("2026-08-29", periods=n, freq="min", tz="America/New_York"),
                       "y": (np.random.default_rng(99).uniform(size=n) < base).astype(int),
                       "w": 1.0, "p": np.clip(base + p_shift, 0, 1), "樹": "all"})
    df["_listed"] = True
    return df if keep is None else df.iloc[keep]


def test_compare_uses_common_rows_and_identical_models_have_zero_diff():
    full = frame(400, 1)
    subset = frame(400, 1, keep=slice(0, 200))                           # 例如 value 只建模部分群
    preds = {("all", "none"): full, ("all", "value"): frame(400, 1, p_shift=0.3), ("value", "none"): subset}
    res = compare_auc(preds, n_reps=50, seed=0)
    m = res["metrics"].set_index(["split", "tags"])
    assert res["n_common"] == 200
    assert m.loc[("all", "none"), "判定"] == "基準" and np.isnan(m.loc[("all", "none"), "− 基準"])
    assert m.loc[("value", "none"), "− 基準"] == 0 and m.loc[("value", "none"), "判定"] == "無顯著差異"
    assert m.loc[("all", "none"), "AUC_lo"] <= m.loc[("all", "none"), "AUC"] <= m.loc[("all", "none"), "AUC_hi"]


def test_load_predictions_follows_experiment_order(tmp_path):
    from feel_trainer.evaluation.compare import load_predictions
    from feel_trainer.paths import RunPaths

    class Fake(RunPaths):
        @property
        def output_dir(self):
            return tmp_path

    rp = Fake("2026-08-29")
    for split, tags in [("value", "none"), ("all", "none"), ("all", "extra")]:
        path = rp.model_predictions(split, tags)
        path.parent.mkdir(parents=True)
        frame(10, 0).to_parquet(path)
    got = load_predictions(rp, [("all", "none"), ("value", "none")])
    assert list(got) == [("all", "none"), ("value", "none"), ("all", "extra")]   # 清單外的附在最後
    assert bool(got[("all", "extra")]["_listed"].iloc[0]) is False


def test_confidence_summary_is_share_of_medium_or_high_leaves_after_similar_merge():
    """信心 = 合併相近建議後（simple），信心中或高的葉子片數 ÷ 全部葉子片數；每片葉子一樣重，不看原始或只合併無法比較的葉子。"""
    from feel_trainer.evaluation.compare import confidence_summary

    conf = {"orig": {f"t/L{i}": "低" for i in range(1, 6)},
            "merged": {f"t/L{i}": "低" for i in range(1, 6)},
            "simple": {"t/L1": "高", "t/L2–L3": "中", "t/L4": "低", "t/L5": "無法比較", "u/L1": "中"}}
    got = confidence_summary(conf)
    assert got["n_leaves"] == 5
    assert got["counts"] == {"高": 1, "中": 2, "低": 1, "無法比較": 1, "維持現狀": 0}
    assert got["ratio"] == pytest.approx(3 / 5)


def test_keep_current_leaves_count_in_total_but_not_as_medium_or_high():
    from feel_trainer.evaluation.compare import confidence_summary

    got = confidence_summary({"simple": {"t/L1": "高", "t/L2": "維持現狀_22071_1.0.0_0"}})
    assert got["counts"] == {"高": 1, "中": 0, "低": 0, "無法比較": 0, "維持現狀": 1} and got["ratio"] == pytest.approx(0.5)
    assert confidence_summary({"simple": {}})["ratio"] is None                      # 沒有葉子 → 不給比例
