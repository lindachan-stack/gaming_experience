# -*- coding: utf-8 -*-
"""實驗比較 result/train_…/fast_slow/summary.html：讀 output/{run}/summary.json（feel_trainer/evaluation/compare.py）。"""
from __future__ import annotations

from reporter import pages


def render_summary(data: dict, le: dict, href, no_prefix: str = "#") -> str:
    """data：summary.json；le：config.yaml 的 leaf_eval（評分依據的文字）；href(split, tags)：實驗頁的檔名；
    no_prefix：實驗代號的前綴（reporter.cli 用 V2_ → V2_5；fast_tagger 用 V2_F → V2_F2）。"""
    rows = [{"label": f"{no_prefix}{e['no']} {e['label']}" + ("" if e["listed"] else "（清單外）"),
             "href": href(e["split"], e["tags"]),
             "auc": e["auc"], "lo": e["auc_lo"], "hi": e["auc_hi"], "diff": e["diff"],
             "diff_lo": e["diff_lo"], "diff_hi": e["diff_hi"], "verdict": e["verdict"], "conf": e["conf"]}
            for e in data["experiments"]]
    missing = data["missing"]
    extra = [e["label"] for e in data["experiments"] if not e["listed"]]
    dates = data.get("run") or {}
    meta = [
        *([f"⚠️ 實驗清單中尚未跑：{pages.esc('、'.join(missing))}"] if missing else []),
        *([f"⚠️ 不在實驗清單、但已跑過（附在最後）：{pages.esc('、'.join(extra))}"] if extra else []),
    ]
    facts = [
        f"商戶／幣別／遊戲：{pages.esc(dates.get('agent_code', '—'))}／{pages.esc(dates.get('currency', '—'))}／"
        f"{pages.esc(dates.get('game_id', '—'))}",
        f"訓練期間：美東 {pages.esc(dates.get('train_start', '—'))}～{pages.esc(dates.get('train_end', '—'))}（用來長決策樹）",
        f"驗證期間：{pages.esc(pages.period(dates.get('valid_start', '—'), dates.get('valid_end', '—')))}（用來算 AUC 與信心）",
        f"共同樣本：{data['n_common']:,} 個決策點、{data['n_players']:,} 位玩家（每個實驗都有預測；value 只含低／中／高三群）",
        "實驗順序：依 model.yaml 的 experiments_fast_slow",
    ]
    auc_notes = [
        "<b>AUC</b>：預測 20 手內離場（churnNext20）的排序能力，0.5 = 亂猜、1 = 完美（w_cap 加權）。",
        "<b>判定</b>：與 all／無 的差距，95% 區間不含 0 才算較佳／較差。",
    ]
    conf_notes = [
        "<b>中高葉子佔比</b> = 信心中或高的葉子片數 ÷ 全部葉子片數（含低、無法比較、維持現狀）；每片葉子一樣重，不看決策點多寡。",
        f"<b>信心</b>：高 = 最佳版本平衡，且顯著勝過次佳；中 = 平衡但不顯著；低 = 未平衡，或共同範圍不到葉子 "
        f"{float(le['min_overlap_share']):.0%}；無法比較 = 樣本足夠的版本不到兩個；"
        f"維持現狀_X = 同一版本佔葉子超過 {float(le.get('dominant_share', 0.8)):.0%}。",
        "信心以合併相近建議後的葉子計算（同實驗頁的「合併相近建議」分頁，不含補位）：無法比較的葉子併回上一層，"
        "再合併建議相同的相鄰葉子，每次合併後重算。",
    ]
    return pages.summary_page("決策樹實驗比較（AUC ＋ 信心）", meta, rows, data["baseline_auc"], auc_notes, conf_notes,
                              facts=facts)
