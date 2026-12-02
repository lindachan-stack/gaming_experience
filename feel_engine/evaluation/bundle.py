# -*- coding: utf-8 -*-
"""
evaluate 的評估結果（給頁面程式讀取；演算法不寫 HTML）：{model_dir}/evaluation/

  evaluation.json        標題、實驗、驗證期間決策點數、版本、評估設定（leaf_eval）、每棵樹兩次合併的節點、
                         補位（每個分頁的設定與 FiveResult 全部欄位）、變體的比較資料
  {view}_best.parquet    三種葉子（orig = 原始、merged = 合併無法比較、simple = 合併相近建議）的 best_arms
  {view}_stats.parquet   葉子 × arm 統計
  {view}_cis.parquet     葉子 × arm 加權留存率的 95% 區間（葉子, arm, lo, hi）
"""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np
import pandas as pd

from feel_engine.evaluation.five import FiveResult

VIEWS = ("orig", "merged", "simple")


def _plain(o):
    """JSON 不認得的 numpy 型別 → Python 型別。"""
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"無法寫入 JSON：{type(o).__name__}")


def _nodes(nodes: dict) -> dict[str, str]:
    return {str(k): v for k, v in nodes.items()}


def write_bundle(folder: Path, *, info: dict, tables: dict[str, tuple[pd.DataFrame, pd.DataFrame, dict]],
                 merged: dict[str, tuple[set[int], dict[int, str]]], simple: dict[str, tuple[set[int], dict[int, str]]],
                 fives: list[tuple[str, str, dict, FiveResult]]) -> Path:
    """info：title、split、tags、n_decision_points、arms、le、five_settings、variant；tables：VIEWS → (best, stats, cis)；
    merged／simple：樹 → (合併後當成葉子的節點, 節點 → 葉子名稱)；fives：[(分頁鍵, 分頁名稱, 補位設定, 補位結果)]。"""
    folder.mkdir(parents=True, exist_ok=True)
    for view, (best, stats, cis) in tables.items():
        best.reset_index(drop=True).to_parquet(folder / f"{view}_best.parquet", index=False)
        stats.reset_index(drop=True).to_parquet(folder / f"{view}_stats.parquet", index=False)
        pd.DataFrame([{"葉子": k[0], "arm": k[1], "lo": v[0], "hi": v[1]} for k, v in cis.items()],
                     columns=["葉子", "arm", "lo", "hi"]).to_parquet(folder / f"{view}_cis.parquet", index=False)
    doc = {**info,
           "trees": {name: {"merged_collapsed": sorted(merged[name][0]), "merged_names": _nodes(merged[name][1]),
                            "simple_collapsed": sorted(simple[name][0]), "simple_names": _nodes(simple[name][1])}
                     for name in merged},
           "fives": [{"key": key, "label": label, "config": f, "result": dataclasses.asdict(res)}
                     for key, label, f, res in fives]}
    path = folder / "evaluation.json"
    path.write_text(json.dumps(doc, ensure_ascii=False, indent=1, default=_plain), encoding="utf-8")
    return path


def read_bundle(folder: Path) -> dict:
    """write_bundle 的內容：JSON 的欄位，加上 tables（VIEWS → (best, stats, cis)）；
    trees 的節點轉回整數，fives 的 result 轉回 FiveResult。"""
    doc = json.loads((folder / "evaluation.json").read_text(encoding="utf-8"))
    tables = {}
    for view in VIEWS:
        cis = pd.read_parquet(folder / f"{view}_cis.parquet")
        tables[view] = (pd.read_parquet(folder / f"{view}_best.parquet"), pd.read_parquet(folder / f"{view}_stats.parquet"),
                        {(r["葉子"], r["arm"]): (r["lo"], r["hi"]) for r in cis.to_dict(orient="records")})
    as_nodes = lambda d: {int(k): v for k, v in d.items()}           # noqa: E731
    trees = {name: {"merged": (set(t["merged_collapsed"]), as_nodes(t["merged_names"])),
                    "simple": (set(t["simple_collapsed"]), as_nodes(t["simple_names"]))}
             for name, t in doc["trees"].items()}
    fives = [{**f, "result": FiveResult(**f["result"])} for f in doc["fives"]]
    return {**doc, "tables": tables, "trees": trees, "fives": fives}
