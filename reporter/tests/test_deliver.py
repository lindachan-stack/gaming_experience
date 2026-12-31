# -*- coding: utf-8 -*-
"""deliver：規則檔（JSON）＋固定的走樹函式（pick_arm.py）＋報告（合成資料，不讀快取）。"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from reporter.deliver import pick_arm as pa
from reporter.deliver.rules import build_rule_file, split_by_tree, walk_rules


def split(column: str, threshold: float, kind: str = "numeric", source: str | None = None, category: str = "") -> dict:
    return {"column": column, "kind": kind, "source": source or column, "category": category, "threshold": threshold}


def tree_rules() -> dict:
    """活躍：根 = 餘額÷下注額 ≤ 13.7…，右邊整片合併成「活躍/L2–L4」；回流：生命週期 = 活躍？（one-hot）；
    新手沿用 all；無紀錄不建模。"""
    leaf = lambda i, name: {"id": i, "left": -1, "right": -1, "leaf": name}      # noqa: E731
    return {
        "split": "lifecycle", "tags": "lifecycle", "agent_code": "TCG", "currency": "PHP", "game_id": "22071",
        "train_start": "2026-09-28", "train_end": "2026-10-11", "valid_start": "2026-10-12", "valid_end": "2026-10-18",
        "auc_valid": 0.81, "run_at": "2026-11-30 10:00:00", "model_config_sha": "abc12345", "dataset_signature": "sig",
        "regroup": {"TAG_lifecycle": {"流失": "回流"}},
        "features": ["SY_balanceToBet", "GP_x", "TAG_lifecycle"],
        "labels": {"SY_balanceToBet": "當手下注前餘額÷當手下注額", "GP_x": "測試特徵", "TAG_lifecycle": "生命週期"},
        "params": {"max_depth": 4, "min_samples_leaf": 1000, "min_impurity_decrease": 5e-05, "seed": 42, "categories": {}},
        "missing": {"fill": -1, "add_isna": False},
        "groups": [{"群": "活躍", "策略": "自建樹", "樹": "活躍"}, {"群": "回流", "策略": "自建樹", "樹": "回流"},
                   {"群": "新手", "策略": "沿用 all", "樹": "all"}, {"群": "無紀錄", "策略": "不建模", "樹": "—"}],
        "trees": {
            "活躍": {"nodes": [
                {"id": 0, "left": 1, "right": 2, "split": split("SY_balanceToBet", 13.72516679763794)},
                leaf(1, "活躍/L1"),
                {"id": 2, "left": 3, "right": 4, "split": split("GP_x", 0.3)},
                leaf(3, "活躍/L2"),
                {"id": 4, "left": 5, "right": 6, "split": split("GP_x", 0.7)},
                leaf(5, "活躍/L3"), leaf(6, "活躍/L4")]},
            "回流": {"nodes": [
                {"id": 0, "left": 1, "right": 2,
                 "split": split("TAG_lifecycle=活躍", 0.5, "onehot", "TAG_lifecycle", "活躍")},
                leaf(1, "回流/L1"), leaf(2, "回流/L2")]},
            "all": {"nodes": [leaf(0, "all/L1")]},
        },
    }


def leaf_conf() -> dict:
    return {"simple_nodes": {"活躍": {"1": "活躍/L1", "2": "活躍/L2–L4"}, "回流": {"1": "回流/L1", "2": "回流/L2"},
                             "all": {"0": "all/L1"}},
            "simple_best": {"活躍/L1": {"arm": "g_0"}, "活躍/L2–L4": {"arm": "g_2"}, "回流/L1": {"arm": "g_5"},
                            "回流/L2": {"arm": "g_0"}, "all/L1": {"arm": None}}}


def five() -> dict:
    """活躍/L2–L4 先補 g_3（GP_x > 0.5），在其餘部分再補 g_1（餘額÷下注額 ≤ 100）。"""
    return {"placed": [
        {"version": "g_1", "tree": "活躍", "leaf": "活躍/L2–L4", "after": ["g_3"],
         "rules": [{"feature": "SY_balanceToBet", "op": "<=", "threshold": 100.0}]},
        {"version": "g_3", "tree": "活躍", "leaf": "活躍/L2–L4",
         "rules": [{"feature": "GP_x", "op": ">", "threshold": 0.5}]},
    ]}


def build():
    return build_rule_file(tree_rules(), leaf_conf(), five(), exp_no=6, fill_label="五個體感2")


def test_rule_file_leaves_carry_only_version_codes():
    rf, _ = build()
    for t in rf["trees"].values():
        for n in t["nodes"]:
            if "arm" in n:
                assert set(n) == {"id", "arm"}


def test_rule_file_collapses_merged_leaves_and_chains_fills_in_order():
    rf, info = build()
    nodes = rf["trees"]["活躍"]["nodes"]
    assert [n["id"] for n in nodes] == list(range(len(nodes)))
    assert nodes[0] == {"id": 0, "feature": "SY_balanceToBet", "op": "<=", "threshold": 13.72516679763794, "yes": 1, "no": 2}
    assert nodes[1] == {"id": 1, "arm": "g_0"}
    assert nodes[2] == {"id": 2, "all": [{"feature": "GP_x", "op": ">", "threshold": 0.5}], "yes": 3, "no": 4}  # 先補的 g_3
    assert nodes[3] == {"id": 3, "arm": "g_3"}
    assert nodes[4]["all"] == [{"feature": "SY_balanceToBet", "op": "<=", "threshold": 100.0}]
    assert [nodes[4]["yes"], nodes[4]["no"]] == [5, 6] and nodes[5]["arm"] == "g_1" and nodes[6]["arm"] == "g_2"
    assert info["leaf_of"]["活躍"] == {1: "活躍/L1", 3: "活躍/L2–L4", 5: "活躍/L2–L4", 6: "活躍/L2–L4"}
    assert info["fill_of"]["活躍"] == {3: 1, 5: 0}                       # 節點 → five["placed"] 的第幾筆


def test_rule_file_maps_one_hot_split_groups_and_features():
    rf, _ = build()
    assert rf["trees"]["回流"]["nodes"][0] == {"id": 0, "feature": "TAG_lifecycle", "op": "!=", "value": "活躍",
                                              "yes": 1, "no": 2}
    assert rf["trees"]["all"]["nodes"] == [{"id": 0, "arm": None}]
    g = rf["group"]
    assert g["column"] == "SEG_lifecycle" and g["regroup"] == {"流失": "回流"}
    assert g["trees"] == {"活躍": "活躍", "回流": "回流", "新手": "all"} and g["not_modeled"] == ["無紀錄"]
    assert rf["category_regroup"] == {"TAG_lifecycle": {"流失": "回流"}}
    assert {f: v["type"] for f, v in rf["features"].items()} == {"SY_balanceToBet": "numeric", "GP_x": "numeric",
                                                                  "TAG_lifecycle": "category"}
    assert rf["missing"]["fill"] == -1 and rf["experiment"] == {"no": 6, "split": "lifecycle", "tags": "lifecycle"}
    assert (rf["agent_code"], rf["currency"], rf["game_id"]) == ("TCG", "PHP", "22071")      # 同標籤表的欄位名稱
    assert "merchant" not in rf and "game" not in rf


def test_pick_arm_handles_missing_regroup_unmodeled_and_categories():
    rf, _ = build()
    assert pa.pick_arm(rf, "活躍", {"SY_balanceToBet": 5.0}) == "g_0"
    assert pa.pick_arm(rf, "活躍", {"SY_balanceToBet": None}) == "g_0"              # 缺值 → -1 ≤ 13.7
    assert pa.pick_arm(rf, "活躍", {"SY_balanceToBet": float("nan")}) == "g_0"
    assert pa.pick_arm(rf, "活躍", {"SY_balanceToBet": 50.0, "GP_x": 0.9}) == "g_3"
    assert pa.pick_arm(rf, "活躍", {"SY_balanceToBet": 50.0, "GP_x": 0.1}) == "g_1"
    assert pa.pick_arm(rf, "活躍", {"SY_balanceToBet": 500.0, "GP_x": None}) == "g_2"
    assert pa.pick_arm(rf, "回流", {"TAG_lifecycle": "活躍"}) == "g_0"
    assert pa.pick_arm(rf, "流失", {"TAG_lifecycle": "流失"}) == "g_5"              # 群與類別都先併：流失 → 回流
    assert pa.pick_arm(rf, "新手", {}) is None                                         # all 樹的葉子無建議
    assert pa.pick_arm(rf, "無紀錄", {}) is None and pa.pick_arm(rf, "沒看過的群", {}) is None


def random_frame(n: int = 3000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    bal = rng.uniform(0, 200, n)
    bal[rng.uniform(size=n) < 0.05] = np.nan
    x = rng.uniform(0, 1, n)
    x[rng.uniform(size=n) < 0.05] = np.nan
    return pd.DataFrame({"SEG_lifecycle": rng.choice(["活躍", "回流", "流失", "新手", "無紀錄"], n),
                         "SY_balanceToBet": bal, "GP_x": x,
                         "TAG_lifecycle": rng.choice(["活躍", "回流", "流失", "一般"], n)})


def test_vectorized_walk_matches_pick_arm_row_by_row():
    rf, _ = build()
    df = random_frame()
    walked = walk_rules(rf, df)
    rows = df.to_dict(orient="records")
    expect = [pa.pick_arm(rf, r["SEG_lifecycle"], r) for r in rows]
    assert walked["arm"].tolist() == expect
    assert (walked["node"] >= 0).sum() == df["SEG_lifecycle"].isin(["活躍", "回流", "流失", "新手"]).sum()


def test_split_by_tree_keeps_one_tree_its_groups_and_features():
    rf, _ = build()
    per = split_by_tree(rf)
    assert list(per) == ["活躍", "回流", "all"]
    act, back, rest = per["活躍"], per["回流"], per["all"]
    assert list(act["trees"]) == ["活躍"] and act["trees"]["活躍"] == rf["trees"]["活躍"] and act["tree"] == "活躍"
    assert act["group"]["trees"] == {"活躍": "活躍"} and act["group"]["regroup"] == {}
    assert back["group"]["trees"] == {"回流": "回流"} and back["group"]["regroup"] == {"流失": "回流"}
    assert rest["group"]["trees"] == {"新手": "all"}
    assert set(act["features"]) == {"SY_balanceToBet", "GP_x"} and set(back["features"]) == {"TAG_lifecycle"}
    assert act["versions"] == ["g_0", "g_1", "g_2", "g_3"] and back["category_regroup"] == {"TAG_lifecycle": {"流失": "回流"}}


def test_pick_arm_with_several_rule_files_matches_the_combined_rules():
    rf, _ = build()
    files = list(split_by_tree(rf).values())
    df = random_frame()
    rows = df.to_dict(orient="records")
    assert [pa.pick_arm(files, r["SEG_lifecycle"], r) for r in rows] == [pa.pick_arm(rf, r["SEG_lifecycle"], r) for r in rows]
    assert pa.pick_arm(files, "流失", {"TAG_lifecycle": "流失"}) == "g_5" and pa.pick_arm(files, "無紀錄", {}) is None


def tiered(x: float, cuts: list[float], labels: list[str]) -> str:
    """快層分層：x ≤ 切點1 → 第一層 …，x > 最後一個切點 → 最後一層。"""
    return next((lab for c, lab in zip(cuts, labels) if x <= c), labels[-1])


@pytest.mark.parametrize("cuts, labels", [([100.0], ["活躍", "回流"]), ([60.0, 140.0], ["活躍", "回流", "新手"])])
def test_merged_tier_rule_file_walks_like_tier_then_tree_without_group(cuts, labels):
    """快層分層的規則檔合成一棵：根節點直接判斷分層欄位（SY_bet ≤ 切點），後端不用傳群。"""
    from reporter.deliver.rules import merge_tiers

    rf, _ = build()
    merged = merge_tiers(rf, column="SY_bet", cuts=cuts, labels=labels, name="注額分層")
    assert merged["group"] == {"column": None, "default_tree": "注額分層"} and list(merged["trees"]) == ["注額分層"]
    nodes = merged["trees"]["注額分層"]["nodes"]
    assert [n["id"] for n in nodes] == list(range(len(nodes)))
    assert {k: nodes[0][k] for k in ("feature", "op", "threshold")} == {"feature": "SY_bet", "op": "<=", "threshold": cuts[0]}
    assert merged["features"]["SY_bet"]["type"] == "numeric" and merged["features"]["SY_bet"]["名稱"] == "當手下注額"
    df = random_frame().assign(SY_bet=np.random.default_rng(1).uniform(0, 200, 3000))
    rows = df.to_dict(orient="records")
    expect = [pa.pick_arm(rf, tiered(r["SY_bet"], cuts, labels), r) for r in rows]
    assert [pa.pick_arm(merged, None, r) for r in rows] == expect
    assert walk_rules(merged, df)["arm"].tolist() == expect
    assert merged["versions"] == sorted({a for a in expect if a})


def test_experiment_prefix_names_rule_set_files_and_title():
    from reporter.deliver.build import exp_names

    rf, _ = build_rule_file(tree_rules(), leaf_conf(), five(), exp_no=2, fill_label="五個體感2", prefix="F")
    assert rf["rule_set_id"].startswith("F2_lifecycle_") and rf["experiment"]["no"] == "F2"
    assert build()[0]["rule_set_id"].startswith("exp6_") and build()[0]["experiment"]["no"] == 6
    assert exp_names(2, "F") == ("F2", "F2") and exp_names(5, None) == ("實驗5", "實驗 5")


def test_safe_file_name_avoids_characters_windows_rejects():
    from reporter.deliver.build import safe_name

    assert safe_name("注額>300") == "注額超過300" and safe_name("注額≤300") == "注額≤300"
    assert safe_name("注額180–600") == "注額180–600" and safe_name("活躍") == "活躍"


def test_group_meta_uses_registered_tier_description():
    from reporter.deliver.report import GROUP_INFO, _group_meta

    GROUP_INFO["bet_q2_test"] = {"word": "當手下注額", "how": "依當手下注額分 2 群", "note": "切點 300",
                                 "head": ["本報告的群", "判斷方式", "規則"],
                                 "rows": [["注額≤300", "SY_bet ≤ 300", "建模"]], "flow_extra": "並依當手下注額分層"}
    try:
        gm = _group_meta("bet_q2_test", ["注額≤300", "注額>300"], [], {}, 2)
    finally:
        GROUP_INFO.pop("bet_q2_test")
    assert gm["group_word"] == "當手下注額" and gm["how"] == "依當手下注額分 2 群" and gm["group_note"] == "切點 300"
    assert gm["group_rows"] == [["注額≤300", "SY_bet ≤ 300", "建模"]] and gm["flow_extra"] == "並依當手下注額分層"
    assert gm["group_titles"] == {"注額≤300": "注額≤300的玩家", "注額>300": "注額>300的玩家"}
    assert _group_meta("lifecycle", ["活躍"], [], {}, 1)["flow_extra"] == "和上週的生命週期標籤"


def test_tag_table_has_one_row_per_player_with_source_and_apply_week():
    from reporter.deliver.build import tag_table

    frame = pd.DataFrame({"member_account": ["p1", "p1", "p2", "p3"], "week_index": [202641] * 4,
                          "TAG_week_index": [202640, 202640, 202638, np.nan],
                          "TAG_lifecycle": ["流失", "流失", "活躍", "新手"], "TAG_value_combined": ["高", "高", "低", "無紀錄"]})
    out = tag_table(frame, "TCG", "PHP", "22071", lifecycle_regroup={"流失": "回流"})
    assert list(out.columns) == ["start_date", "end_date", "apply_week_start", "apply_week_end", "agent_code", "currency",
                                 "game_id", "member_account", "lifecycle_tag", "value_combined_tag"]
    same = {"apply_week_start": "2026-10-05", "apply_week_end": "2026-10-11", "agent_code": "TCG", "currency": "PHP",
            "game_id": "22071"}
    assert out.to_dict(orient="records") == [
        {"start_date": "2026-09-28", "end_date": "2026-10-04", **same, "member_account": "p1", "lifecycle_tag": "回流",
         "value_combined_tag": "高"},
        {"start_date": "2026-09-14", "end_date": "2026-09-20", **same, "member_account": "p2", "lifecycle_tag": "活躍",
         "value_combined_tag": "低"},
        {"start_date": "", "end_date": "", **same, "member_account": "p3", "lifecycle_tag": "新手",
         "value_combined_tag": "無紀錄"}]


# ---------------------------------------------------------------------------
# 報告的口語條件（寫法與實驗 5 報告相同）
# ---------------------------------------------------------------------------
LABELS = {"GP_dailyRtp": "今日RTP", "GP_x": "測試特徵"}


@pytest.mark.parametrize("feature, lo, hi, text", [
    ("SY_balanceToBet", None, 13.72516679763794, "餘額只夠下 13.7 注以內"),
    ("SY_balanceToBet", 13.72516679763794, None, "餘額夠下超過 13.7 注"),
    ("SY_balanceToBet", 12.642250061035156, 17.650833129882812, "餘額夠下 12.6–17.7 注"),
    ("SY_balance", None, 959.5, "餘額 959 以下"),
    ("SY_balance", 959.5, 2124.5, "餘額 959–2,124"),
    ("SY_balance", 2124.5, None, "餘額超過 2,124"),
    ("NGP_dailyTotalWinToBet", None, 352.7166748046875, "今天累計贏分在單注 353 倍以內"),
    ("NGP_dailyTotalWinToBet", 352.7166748046875, 1457.2722778320312, "今天累計贏分為單注 353–1,457 倍"),
    ("GP_dailyRate_BIG_WIN", None, 0.0007965056574903429, "今天幾乎沒中過 30 倍大獎（含剛開始玩）"),
    ("GP_dailyRate_BIG_WIN", 0.0007965056574903429, None, "今天中過 30 倍大獎"),
    ("GP_dailyRtp", None, 0.7827790975570679, "今天贏回不到下注的 78%（含剛開始玩）"),
    ("GP_dailyRtp", 0.7827790975570679, None, "今天贏回超過下注的 78%"),
    ("GP_dailySpinCount", None, 342.5, "今天玩 342 局以內"),
    ("GP_x", None, 0.25, "測試特徵 0.25 以下"),
])
def test_interval_phrases_read_like_the_report(feature, lo, hi, text):
    from reporter.deliver.text import interval_phrase

    assert interval_phrase(feature, lo, hi, LABELS) == text


def test_fill_phrase_joins_conditions_and_reads_categories():
    from reporter.deliver.text import fill_phrase

    assert fill_phrase([{"feature": "SY_bet", "op": ">", "threshold": 2500.0},
                        {"feature": "GP_dailySpinCount", "op": ">", "threshold": 172.5}], LABELS) \
        == "單注超過 2,500，且今天玩超過 172 局"
    assert fill_phrase([{"feature": "NGP_dailyTotalWinToBet", "op": ">", "threshold": 66.0883},
                        {"feature": "SY_balanceToBet", "op": "<=", "threshold": 158.595}], LABELS) \
        == "今天累計贏分超過單注 66 倍，且餘額夠下 158.6 注以內"
    assert fill_phrase([{"feature": "GP_dailyRate_BIG_WIN", "op": "<=", "threshold": 0.00205761},
                        {"feature": "GP_dailySpinCount", "op": ">", "threshold": 28.5}], LABELS) \
        == "今天幾乎沒中過 30 倍大獎，且今天玩超過 28 局"
    assert fill_phrase([{"feature": "TAG_lifecycle", "op": "!=", "value": "活躍"}], LABELS) == "上週不是活躍玩家"


# ---------------------------------------------------------------------------
# 報告的數字
# ---------------------------------------------------------------------------
def test_spin_up_converts_retention_gain_to_extra_spins():
    from reporter.deliver.report import spin_up

    assert spin_up(0.9, 0.92) == pytest.approx(0.1 / 0.08 - 1)
    assert spin_up(0.9, 0.9) == 0.0


def test_gain_rows_recover_a_known_lift():
    """一片葉子、兩個版本各半；結果模型正確 → 換成建議版本 0（留存 0.9）的提升 = 0.9 − 現況 0.85。"""
    from reporter.deliver.report import gain_rows

    n = 1000
    a = np.repeat([0, 1], n // 2)
    y = np.concatenate([np.r_[np.ones(450), np.zeros(50)], np.r_[np.ones(400), np.zeros(100)]])
    w = np.ones(n)
    M = np.tile([0.9, 0.8], (n, 1))
    leaf = np.zeros(n, dtype=int)
    rec = np.array([0])
    W = w / 0.5
    g = gain_rows(leaf, rec, a, w, y, M, W, in_cmp=np.ones(n, dtype=bool))
    assert (w * y).sum() / w.sum() == pytest.approx(0.85)
    assert ((w * y).sum() + g.sum()) / w.sum() == pytest.approx(0.90)
    assert np.all(gain_rows(np.full(n, -1), rec, a, w, y, M, W, np.ones(n, dtype=bool)) == 0)   # 不套用規則 → 0


def test_bootstrap_first_column_is_the_point_estimate():
    from reporter.deliver.report import gain_rows, scope_totals

    rng = np.random.default_rng(0)
    n = 600
    player = rng.integers(0, 50, n)
    a = rng.integers(0, 2, n)
    y = (rng.uniform(size=n) < np.where(a == 0, 0.9, 0.8)).astype(float)
    w, M, leaf = np.ones(n), np.tile([0.88, 0.82], (n, 1)), rng.integers(0, 2, n)
    rec, W, in_cmp = np.array([0, 1]), np.full(n, 2.0), np.ones(n, dtype=bool)
    scope = rng.integers(0, 3, n)
    R = np.column_stack([np.ones(50), rng.poisson(1.0, (50, 20))])
    T, Y, G = scope_totals(player, scope, 3, leaf, rec, a, w, y, M, W, in_cmp, R)
    g = gain_rows(leaf, rec, a, w, y, M, W, in_cmp)
    for s in range(3):
        m = scope == s
        assert T[s, 0] == pytest.approx(w[m].sum()) and Y[s, 0] == pytest.approx((w * y)[m].sum())
        assert G[s, 0] == pytest.approx(g[m].sum())
    assert T.shape == (3, 21) and not np.allclose(T[:, 1], T[:, 0])


def test_importance_ranks_features_by_weighted_gini_decrease():
    from reporter.deliver.report import importance

    nodes = [{"id": 0, "left": 1, "right": 2, "w": 100.0, "churn": 0.5, "split": split("SY_balanceToBet", 13.0)},
             {"id": 1, "left": 3, "right": 4, "w": 50.0, "churn": 0.9, "split": split("GP_x", 0.3)},
             {"id": 2, "left": -1, "right": -1, "w": 50.0, "churn": 0.1, "leaf": "t/L3"},
             {"id": 3, "left": -1, "right": -1, "w": 25.0, "churn": 1.0, "leaf": "t/L1"},
             {"id": 4, "left": -1, "right": -1, "w": 25.0, "churn": 0.8, "leaf": "t/L2"}]
    imp = importance({"trees": {"t": {"nodes": nodes}}}, LABELS)
    assert [r[0] for r in imp] == ["餘額還夠下幾注（餘額 ÷ 單注）", "測試特徵"] and imp[0][2] is True
    assert sum(r[1] for r in imp) == pytest.approx(100, abs=0.11) and imp[0][1] > imp[1][1]


def test_balance_buckets_follow_the_report_edges():
    from reporter.deliver.report import balance_bucket

    x = np.array([np.nan, -1, 5, 5.01, 10, 13, 13.01, 20, 40, 80, 160, 161])
    assert balance_bucket(x).tolist() == [0, 0, 0, 1, 1, 2, 3, 3, 4, 5, 6, 7]


def test_plain_trees_write_conditions_fills_and_question_boxes():
    from reporter.deliver.report import plain_trees

    rf, info = build()
    trees, qt = plain_trees(rf, info, tree_rules(), five(), LABELS)
    act = next(t for t in trees if t["g"] == "活躍")
    assert act["kids"][0] == {"c": "餘額只夠下 13.7 注以內", "f": [["當手下注前餘額÷當手下注額", "SY_balanceToBet"]],
                              "leaf": "活躍/L1"}
    right = act["kids"][1]
    assert right["c"] == "餘額夠下超過 13.7 注"
    first, other = right["kids"]
    assert first["c"] == "測試特徵 超過 0.5" and first["leaf"] == "活躍/L2–L4 補位_3"
    assert other["c"] == "其他" and [k.get("leaf") for k in other["kids"]] == ["活躍/L2–L4 補位_1", "活躍/L2–L4"]
    assert other["kids"][0]["c"] == "餘額夠下 100.0 注以內"
    assert qt["活躍"]["q"][0] == "當手下注前餘額÷當手下注額" and qt["活躍"]["yes"] == {"leaf": "活躍/L1"}
    fill_q = qt["活躍"]["no"]                                            # 補位的問題方塊一律以「(補)」開頭
    assert fill_q["q"][0].startswith("(補) ") and fill_q["yes"] == {"leaf": "活躍/L2–L4 補位_3"}
    assert fill_q["no"]["q"][0].startswith("(補) ") and fill_q["no"]["yes"] == {"leaf": "活躍/L2–L4 補位_1"}
    back = qt["回流"]                                                   # one-hot：問「= 活躍？」，答是走 sklearn 的右邊
    assert back["q"] == ["生命週期", "= 活躍？"] and back["yes"] == {"leaf": "回流/L2"} and back["no"] == {"leaf": "回流/L1"}
    assert next(t for t in trees if t["g"] == "all")["kids"] == [{"c": "全部", "f": [], "leaf": "all/L1"}]


# ---------------------------------------------------------------------------
# 交付流程與報告輸出
# ---------------------------------------------------------------------------
def test_parse_experiments_reads_split_slash_tags():
    from reporter.deliver.build import DeliverError, parse_experiments

    assert parse_experiments(["lifecycle/none", "value/lifecycle"]) == [("lifecycle", "none"), ("value", "lifecycle")]
    with pytest.raises(DeliverError):
        parse_experiments(["lifecycle"])


def test_render_report_embeds_data_and_escapes_script_end():
    from reporter.deliver.report import render_report

    html = render_report({"meta": {"title": "實驗 6 體感決策樹"}, "x": "</script>", "bad": float("nan")})
    assert "<title>實驗 6 體感決策樹</title>" in html and "__DATA__" not in html and "__TITLE__" not in html
    assert '"x": "<\\/script>"' in html and '"bad": null' in html


def test_full_report_template_is_unchanged_and_simple_report_drops_expected_effects():
    """模板的 full／simple 區塊：完整報告不含任何標記行（同加標記前）、有預期效果；簡易報告沒有預期效果的分頁、
    表格與引用估計值的程式。"""
    from reporter.deliver.report import TEMPLATE, select_blocks

    raw = TEMPLATE.read_text(encoding="utf-8")
    full, simple = select_blocks(raw, False), select_blocks(raw, True)
    assert "full:start" not in full and "simple:start" not in full and "full:start" not in simple
    assert 'id="tab-impact"' in full and "D.est" in full and "scenTbl" in full and "fillTree" in full
    for word in ("預期效果", 'id="tab-impact"', "D.est", "spin_up", "局數提升", "scenTbl", "fillTree", "phaseTbl", "保守"):
        assert word not in simple, word
    assert "fillTbl" in simple and "D.coverage" in simple                     # 每一條補位的留存差異、規則涵蓋的決策點保留
    fit = "#flow,#tiles{grid-template-columns:repeat(auto-fit"                # 簡易報告流程與重點方塊各 3 格：排滿頁寬
    assert fit in simple and fit not in full


def test_simple_report_data_has_no_estimates_even_in_the_source():
    from reporter.deliver.report import render_report, simple_report_data

    est = {"all": {"dp_share": 0.42, "cur": 0.9242, "pi": 0.9265, "d": 0.00229, "spin_up": 0.0271}, "生命週期": {"spin_up": 0.05}}
    D = {"est": est, "spins": {"all": 123}, "leaves": {}, "meta": {
        "title": "實驗5 體感決策樹",
        "lead": "葉子就是要發的版本代號。以下用驗證期資料回推預期效果，實際效果以 A/B 測試為準。",
        "flow": [["整理資料", "x"], ["估效果", "回推整體留存"]],
        "limits": ["只有 7 天驗證資料。", "預期效果是用歷史資料回推，沒有計入玩家行為改變。",
                   "新手不建模；這些決策點已計入「全部玩家」的現況與照規則。"],
        "source": "資料來源：a.html；預期效果與版本變化以驗證期資料回推。"}}
    S = simple_report_data(D)
    assert S["simple"] and "est" not in S and "spins" not in S and S["coverage"] == 0.42
    assert "est" in D and D["meta"]["flow"][-1][0] == "估效果"                 # 原資料不被改動
    m = S["meta"]
    assert m["title"] == "實驗5 簡易體感決策樹" and "預期效果" not in m["lead"] and [f[0] for f in m["flow"]] == ["整理資料"]
    assert m["limits"] == ["只有 7 天驗證資料。", "新手不建模。"] and m["source"] == "資料來源：a.html；版本變化以驗證期資料回推。"
    html = render_report(S)
    assert "<title>實驗5 簡易體感決策樹</title>" in html and "預期效果" not in html
    assert "0.9265" not in html and "0.0271" not in html and '"coverage": 0.42' in html


def test_gain_only_counts_the_common_range():
    """共同範圍外維持現況（不外推結果模型）：範圍外的列增量 = 0；範圍內與只算範圍內時相同。"""
    from reporter.deliver.report import gain_rows

    n = 1000
    a = np.repeat([0, 1], n // 2)
    y = np.r_[np.ones(450), np.zeros(50), np.ones(400), np.zeros(100)]
    w, M, leaf, rec = np.ones(n), np.tile([0.9, 0.8], (n, 1)), np.zeros(n, dtype=int), np.array([0])
    S = np.arange(n) % 2 == 0
    g = gain_rows(leaf, rec, a, w, y, M, w / 0.5, S, S)
    assert np.all(g[~S] == 0) and g[S].sum() == pytest.approx((w * (0.9 - y))[S].sum() + 0.0, abs=1e-9)


def test_fill_impact_is_a_retention_change_with_the_opposite_sign_of_impact_pp():
    """five_feelings 的 impact_pp = 原建議 − 補位（正 = 留存損失）；預期效果與報告的補位影響是留存變化（正 = 補位較高）。"""
    from reporter.deliver.report import estimates

    n = 400
    player = np.arange(n) % 40
    scope = np.zeros(n, dtype=int)
    w, y = np.ones(n), np.ones(n) * 0.9
    fill_rows = np.where(np.arange(n) < 100, 0, -1)
    est = estimates(player=player, scope=scope, scope_names=["g"], modeled=["g"], leaf=np.zeros(n, dtype=int),
                    rec=np.array([-1]), cmp_sets=[()], keep_rec=np.array([True]), a=np.zeros(n, dtype=int), w=w, y=y,
                    M=np.ones((n, 1)) * 0.9, W=np.zeros(n), in_cmp=np.zeros(n, dtype=bool), S=np.zeros(n, dtype=bool),
                    fill_rows=fill_rows, fills=[{"impact_pp": 0.5, "impact_ci": [0.3, 0.7]}],
                    rule_mask=np.ones(n, dtype=bool), rules_per_scope={}, spins={"g": 1}, boot_reps=10, boot_seed=0,
                    cf_reps=1, cf_seed=0)
    assert est["all"]["fill"] == pytest.approx(-0.005) and est["all"]["d"] == pytest.approx(-0.005)


def test_value_backfill_takes_the_latest_valid_tag_within_n_weeks():
    """價值標籤是本週無下注／手數過低 → 從來源週往前最多 n 週找最近的低／中／高補上，並註記；其他列不變。"""
    from reporter.deliver.build import backfill_value, tag_table

    frame = pd.DataFrame({"member_account": ["p1", "p2", "p3", "p4"], "week_index": [202641] * 4,
                          "TAG_week_index": [202640, 202640, 202640, np.nan],
                          "TAG_lifecycle": ["流失", "下滑", "活躍", "新手"],
                          "TAG_value_combined": ["本週無下注", "手數過低", "高", "無紀錄"]})
    history = pd.DataFrame({"member_account": ["p1", "p1", "p1", "p2", "p3"],
                            "week_index": [202639, 202638, 202637, 202635, 202639],
                            "value_combined_tag": ["本週無下注", "中", "高", "高", "低"]})
    out = backfill_value(tag_table(frame, "TCG", "PHP", "22071"), history, weeks=4)
    assert list(out.columns)[-3:] == ["value_combined_tag", "tag_filled", "value_combined_tag_raw"]
    rows = out.set_index("member_account")[["value_combined_tag", "tag_filled", "value_combined_tag_raw"]]
    assert rows.loc["p1"].tolist() == ["中", 1, "本週無下注"]              # 202639 也是無下注 → 再往前到 202638
    assert rows.loc["p2"].tolist() == ["手數過低", 0, "手數過低"]          # 5 週前才有 → 不補
    assert rows.loc["p3"].tolist() == ["高", 0, "高"]
    assert rows.loc["p4"].tolist() == ["無紀錄", 0, "無紀錄"]
    assert out["lifecycle_tag"].tolist() == ["流失", "下滑", "活躍", "新手"]                       # 生命週期不動


def test_value_history_weeks_cover_n_weeks_before_each_source_week():
    from reporter.deliver.build import history_weeks

    assert history_weeks(["2026-09-28", "2026-09-21", ""], weeks=2) == ["2026-09-07", "2026-09-14", "2026-09-21"]


def test_pick_arm_is_written_once_at_the_deliver_root(tmp_path):
    """pick_arm.py 只放一份（所有實驗共用；位置見 deliver_dir），內容同 reporter/deliver/pick_arm.py。"""
    from pathlib import Path

    from reporter.deliver.build import write_pick_arm

    path = write_pick_arm(tmp_path / "deliver")
    assert path == tmp_path / "deliver" / "pick_arm.py"
    assert path.read_bytes() == Path(pa.__file__).read_bytes()


def _one_player_table():
    return pd.DataFrame([{"start_date": "2026-09-28", "end_date": "2026-10-04", "apply_week_start": "2026-10-05",
                          "apply_week_end": "2026-10-11", "agent_code": "TCG", "currency": "PHP", "game_id": "22071",
                          "member_account": "p1", "lifecycle_tag": "活躍", "value_combined_tag": "中",
                          "tag_filled": 1, "value_combined_tag_raw": "本週無下注", "SY_slotLevel": 26}])


def test_training_data_md_explains_every_column():
    """訓練資料的欄位說明（所有實驗共用一份）：每個欄位都有說明；不寫分群欄位（使用者 12-01 決定）。"""
    from reporter.deliver.build import FILL_COLUMNS, LEVEL_COLUMN, TAG_COLUMNS, training_data_md

    md = training_data_md(_one_player_table(), weeks=4)
    assert md.startswith("# 訓練資料欄位說明") and "實驗" not in md
    assert all(f"`{c}`" in md for c in [*TAG_COLUMNS, *FILL_COLUMNS, LEVEL_COLUMN])
    assert "SEG_" not in md and "分群欄位" not in md
    assert "2026-10-05～2026-10-11" in md and "4 週" in md
    assert "日期與週都以美東時間" in md and md.count("待確認") == 1             # 一律寫美東；標籤表換週時區只註記待確認
    assert not any("UTC" in x for x in md.splitlines() if x.startswith("| "))
    assert "回流（含流失）" in md and len(md) < 1500                      # 給應用者：流失已併入回流、文字簡短


def test_training_data_is_written_once_at_the_deliver_root(tmp_path):
    """訓練資料 CSV 與欄位說明 md 只放一份（所有實驗共用，內容與實驗無關；位置見 deliver_dir）；
    CSV 檔名 = tag_data_{agent_code}_{currency}_{game_id}_for_{應用週起}_{應用週迄}.csv。"""
    from reporter.deliver.build import FILL_COLUMNS, LEVEL_COLUMN, TAG_COLUMNS, write_training_data

    paths = write_training_data(tmp_path / "deliver", _one_player_table(), weeks=4)
    assert paths == [tmp_path / "deliver" / "tag_data_TCG_PHP_22071_for_20261005_20261011.csv",
                     tmp_path / "deliver" / "tag_data_欄位說明.md"]
    back = pd.read_csv(paths[0], encoding="utf-8-sig", dtype=str)
    assert list(back.columns) == [*TAG_COLUMNS, *FILL_COLUMNS, LEVEL_COLUMN] and back.loc[0, "member_account"] == "p1"
    assert paths[1].read_text(encoding="utf-8").startswith("# 訓練資料欄位說明")


DATA = {"agent_code": "TCG", "currency": "PHP", "game_id": "22071"}


def _candidates(mcfg):
    return [*mcfg["fast"], *dict.fromkeys(t for ts in mcfg["tags"].values() for t in ts)]


def test_feature_md_gives_a_source_column_formula_for_every_model_candidate():
    """決策樹規則檔特徵計算說明：model.yaml 的每個候選特徵（fast ＋ tags）各一列、依 model.yaml 順序；
    公式用下注紀錄 bet_records 的欄名；session 間隔、缺值代入值取自設定。"""
    from reporter.deliver.build import feature_md
    from feel_trainer.modeling.model import load_model_config

    mcfg = load_model_config()
    md = feature_md(mcfg, session_gap_minutes=30, data=DATA)
    rows = [line for line in md.splitlines() if line.startswith("| `")]
    assert md.startswith("# 決策樹規則檔特徵計算說明")
    assert [r.split("`")[1] for r in rows] == _candidates(mcfg) and len(rows) == 31
    assert all(f"`{c}`" in md for c in ("create_at", "bet_points", "prize", "points", "game_mode"))
    assert "30 分鐘" in md and f"以 {mcfg['missing']['fill']} 代入" in md
    for row in ("| `GP_dailyRate_FREE_GAME` | 今日FreeGame比例 | `create_at`、`bet_points`、`game_mode` | "
                "今日 當`game_mode` 含 2 的手數 ÷ n |",                                       # 使用者 12-02 手改的寫法
                "| `SY_isBuyFeature` | 當手購買特色 | `game_mode` | 當手 `game_mode` 含 16 |",
                "| `SY_balance` | 當手下注前餘額 | `points` | 當手 `points` |",
                "| `TAG_lifecycle` | 生命週期 | `create_at`（決定是哪一週；標籤取自週標籤表） | "
                "上週標籤的 `lifecycle_tag`；新手、一般、活躍、下滑、回流；無紀錄 = 新手 |",
                "| `TAG_value_combined` | 價值等級 | `create_at`（決定是哪一週；標籤取自週標籤表） | "
                "上週標籤的 `value_combined_tag`；低／中／高 |"):
        assert row in md
    assert "`agent_code` = TCG、`currency` = PHP、`game_id` = 22071" in md                  # 資料範圍
    assert "都是DB原始值（沒有除以 100）" in md and "門檻 989.5 = 9.895 PHP" in md            # 金額單位（使用者手寫的寫法）
    assert "`create_at` 是 UTC、精確到秒" in md and "America/New_York" in md                # 時間單位


def test_feature_md_refuses_a_feature_without_a_formula():
    from reporter.deliver.build import DeliverError, feature_md

    with pytest.raises(DeliverError, match="GP_new"):
        feature_md({"fast": ["SY_bet", "GP_new"], "tags": {"none": []}, "labels": {}, "missing": {"fill": -1}}, 30, DATA)


def test_feature_doc_is_written_once_at_the_deliver_root(tmp_path):
    from reporter.deliver.build import write_feature_doc
    from feel_trainer.modeling.model import load_model_config

    path = write_feature_doc(tmp_path / "deliver", load_model_config(), session_gap_minutes=30, data=DATA)
    assert path == tmp_path / "deliver" / "決策樹規則檔_特徵計算說明.md"
    assert path.read_text(encoding="utf-8").startswith("# 決策樹規則檔特徵計算說明")


def test_tree_svg_escapes_tree_names_inside_attributes():
    """樹名含 >（例如「注額>300」）時，SVG 屬性裡要跳脫，否則轉 PNG 時找 <svg …> 標籤會在屬性中間截斷、整張圖壞掉。"""
    import re

    from reporter.deliver.report import TEMPLATE

    js = TEMPLATE.read_text(encoding="utf-8")
    assert not re.search(r'="\$\{t\.title\}', js)                         # 屬性裡不直接放樹名
    assert "escA = s =>" in js and "replace(/>/g, '&gt;')" in js and "replace(/\"/g, '&quot;')" in js


def test_deliver_dir_is_result_run_deliver_for_both_run_kinds():
    """交付檔（各實驗資料夾與共用的 pick_arm.py、tag_data、特徵計算說明）都放 result/train_…/deliver/，快層與快＋慢層共用同一個。"""
    from fast_tagger.cli import FastRunPaths
    from feel_trainer.paths import RESULT_ROOT, run_paths
    from reporter.paths import deliver_dir

    name = "TCG_PHP_22071/train_20260928-20261011_valid_20261012-20261018"
    slow, fast = run_paths(name), FastRunPaths(name)
    want = RESULT_ROOT / "train_20260928-20261011_valid_20261012-20261018" / "deliver"
    assert deliver_dir(slow) == deliver_dir(fast) == want


def test_deliver_file_and_folder_names_put_experiment_after_the_version():
    """交付的資料夾與檔名開頭：V2_F10 → V2實驗F10、V2_3 → V2實驗3；沒有版本的代號加「實驗」，已是「實驗5」不重複。"""
    from reporter.deliver.build import experiment_dir_name, file_code

    assert [file_code(x) for x in ("V2_F10", "V2_3", "F2", "實驗5")] == ["V2實驗F10", "V2實驗3", "實驗F2", "實驗5"]
    assert [file_code(x) for x in ("V2b_F10", "V2b_3")] == ["V2b實驗F10", "V2b實驗3"]
    assert experiment_dir_name("V2_F10", "lvl_q123", "none") == "V2實驗F10_lvl_q123_tag_none"
    assert experiment_dir_name("實驗5", "lifecycle", "none") == "實驗5_lifecycle_tag_none"


def test_add_last_level_uses_each_players_source_week_and_fills_from_level_table(tmp_path):
    """SY_slotLevel = 每位玩家自己的 start_date～end_date（美東）最後一手付費下注時的等級；那一週沒有付費手 → 等級表到 end_date
    為止的最後一個等級（不看更早的下注、也不看 end_date 之後才出現的等級）；無紀錄或等級表到 end_date 還沒有的玩家留空；其他欄位與列序不變。"""
    import polars as pl

    from reporter.deliver.build import DeliverError, add_last_level, last_paid_spins

    rows = [("p1", "2026-10-03 12:00:00", 100), ("p1", "2026-10-05 03:59:59", 100),       # 後者 = 美東 10-04 23:59:59，算在內
            ("p1", "2026-10-05 04:00:00", 100),                                             # 美東 10-05 0 點 > end_date，不看
            ("p2", "2026-09-26 12:00:00", 100), ("p2", "2026-10-01 00:00:00", 0),         # 來源週只有免費手 → 用等級表
            ("p3", "2026-09-26 12:00:00", 100), ("p3", "2026-10-01 12:00:00", 100),       # 自己的 end_date = 09-27，10-01 不看
            ("p4", "2026-10-01 12:00:00", 100), ("p5", "2026-10-05 12:00:00", 100)]        # p4 無紀錄；p5 只在 end_date 之後下注
    raw = pl.DataFrame(rows, schema=["member_account", "create_at", "bet_points"], orient="row").with_columns(
        pl.col("create_at").str.to_datetime())
    for d in pd.date_range("2026-09-26", "2026-10-05"):
        raw.filter(pl.col("create_at").dt.date() == d.date()).write_parquet(tmp_path / f"{d.date()}.parquet")
    table = pd.DataFrame({"start_date": ["2026-09-28", "2026-09-28", "2026-09-21", "", "2026-09-28"],
                          "end_date": ["2026-10-04", "2026-10-04", "2026-09-27", "", "2026-10-04"],
                          "member_account": ["p2", "p1", "p3", "p4", "p5"]})
    last = last_paid_spins(tmp_path, table)
    assert sorted(last["member_account"]) == ["p1", "p3"]
    t = lambda x: pd.Timestamp(x).to_pydatetime()                                           # noqa: E731
    levels = pl.DataFrame({"member_account": ["p1", "p1", "p2", "p2", "p2", "p3", "p3", "p4", "p5"],
                           "level": [9, 15, 7, 8, 10, 3, 4, 5, 6],
                           "first_utc": [t("2026-09-01"), t("2026-10-04 01:00"), t("2026-09-01"), t("2026-10-02"), t("2026-10-05 04:00"),
                                         t("2026-09-01"), t("2026-09-30 01:00"), t("2026-09-01"), t("2026-10-05 12:00")],
                           "last_utc": [t("2026-10-04 00:00"), t("2026-10-05 03:59:59"), t("2026-09-26 12:00"),
                                        t("2026-10-03"), t("2026-10-09"), t("2026-09-30"), t("2026-10-09"), t("2026-10-09"), t("2026-10-09")]})
    out = add_last_level(table, last, levels)
    assert out.to_csv(index=False).splitlines() == [
        "start_date,end_date,member_account,SY_slotLevel", "2026-09-28,2026-10-04,p2,8", "2026-09-28,2026-10-04,p1,15",
        "2026-09-21,2026-09-27,p3,3", ",,p4,", "2026-09-28,2026-10-04,p5,"]    # 整數，不寫成 15.0

    (tmp_path / "2026-10-02.parquet").unlink()
    with pytest.raises(DeliverError, match="2026-10-02"):
        last_paid_spins(tmp_path, table)


def test_mark_new_rows_flags_names_missing_from_the_previous_version(tmp_path):
    """說明表最後加「與上一版相比」：上一版的同名檔沒有的列標「新增」，有的留空；表格以外的文字不變。沒設定上一版就不加這一欄。"""
    from reporter.deliver.build import DeliverError, mark_new_rows

    prev = tmp_path / "說明.md"
    prev.write_text("| 欄位 | 意思 |\n|---|---|\n| `a` | 舊說法 |\n", encoding="utf-8")
    md = "# 標題\n\n文字 `b`\n\n| 欄位 | 意思 |\n|---|---|\n| `a` | 甲 |\n| `b` | 乙 |\n"
    assert mark_new_rows(md, prev) == ("# 標題\n\n文字 `b`\n\n| 欄位 | 意思 | 與上一版相比 |\n|---|---|---|\n"
                                       "| `a` | 甲 |  |\n| `b` | 乙 | 新增 |\n")
    assert mark_new_rows(md, None) == md
    with pytest.raises(DeliverError, match="上一版"):
        mark_new_rows(md, tmp_path / "沒有.md")


def test_docs_are_written_with_the_new_column_when_previous_dir_is_given(tmp_path):
    from feel_trainer.modeling.model import load_model_config
    from reporter.deliver.build import write_feature_doc, write_training_data

    prev, out = tmp_path / "prev", tmp_path / "deliver"
    prev.mkdir()
    (prev / "tag_data_欄位說明.md").write_text("| `member_account` | 玩家帳號 | x |\n", encoding="utf-8")
    (prev / "決策樹規則檔_特徵計算說明.md").write_text("| `SY_bet` | 當手下注額 | x | x |\n", encoding="utf-8")
    tag_md = write_training_data(out, _one_player_table(), weeks=4, previous=prev)[1].read_text(encoding="utf-8")
    feat_md = write_feature_doc(out, load_model_config(), 30, DATA, previous=prev).read_text(encoding="utf-8")
    line = lambda md, c: next(x for x in md.splitlines() if x.startswith(f"| `{c}` |"))  # noqa: E731
    assert line(tag_md, "SY_slotLevel").endswith("| 新增 |") and line(tag_md, "member_account").endswith("|  |")
    assert line(feat_md, "SY_slotLevel").endswith("| 新增 |") and line(feat_md, "SY_bet").endswith("|  |")


def test_feature_doc_omits_new_tags_with_a_note_unless_a_rule_file_uses_them(tmp_path):
    """有上一版時，上一版沒有的 TAG_ 特徵不列、表格下方註記；交付的規則檔用到其中一個 → 報錯，不寫檔。"""
    from feel_trainer.modeling.model import load_model_config
    from reporter.deliver.build import DeliverError, write_feature_doc

    prev, out = tmp_path / "prev", tmp_path / "deliver"
    prev.mkdir()
    (prev / "決策樹規則檔_特徵計算說明.md").write_text("| `TAG_lifecycle` | x |\n| `TAG_value_combined` | x |\n", encoding="utf-8")
    md = write_feature_doc(out, load_model_config(), 30, DATA, previous=prev).read_text(encoding="utf-8")
    names = [x.split("`")[1] for x in md.splitlines() if x.startswith("| `")]
    assert [n for n in names if n.startswith("TAG_")] == ["TAG_lifecycle", "TAG_value_combined"] and "SY_slotLevel" in names
    assert "註：上週標籤（`TAG_`）只列上一版就有的" in md and "TAG_bet_points" not in md
    (out / "實驗X").mkdir()
    (out / "實驗X" / "X_決策樹規則檔.json").write_text('{"feature": "TAG_bet_points"}', encoding="utf-8")
    with pytest.raises(DeliverError, match="TAG_bet_points"):
        write_feature_doc(out, load_model_config(), 30, DATA, previous=prev)
