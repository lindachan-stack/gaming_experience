# -*- coding: utf-8 -*-
"""
deliver 報告的口語條件：把決策樹與補位的條件寫成「餘額只夠下 13.7 注以內」這類句子。

數值條件依「從根到這裡」累積的區間寫（同一特徵有上下界時寫成 a–b）；整數特徵的門檻 x.5 取整數部分
（≤ 959.5 = 959 以下、> 959.5 = 超過 959）。今日比率類特徵在今日首手是缺值（以 −1 代入、落在 ≤ 那一側），
問題節點的那一側加註「（含剛開始玩）」。沒列在 PHRASES 的特徵用「中文名稱 ≤ 門檻」的寫法。
"""
from __future__ import annotations

import math

INTEGER_FEATURES = {"SY_balance", "SY_bet", "SY_first_balance", "GP_dailySpinCount", "SY_isBuyFeature",
                    "GP_noWinStreak", "GP_lastSpinGapSec", "GP_lastBet", "GP_dailyPeakBalance", "GP_dailyLowBalance",
                    "GP_dailyBetMax", "GP_dailyBetUpCount", "GP_dailyBetDownCount", "SY_slotLevel"}
MISSING_AT_DAY_START = ("GP_dailyRate_", "GP_dailyRtp", "GP_dailyNoWin_x_spins",   # 今日首手 0 ÷ 0 → 缺值
                        "GP_dailyPeakBalance", "GP_dailyLowBalance", "GP_dailyMaxMultiplier",   # 今日首手缺值
                        "GP_dailyBetMax",                                            # 今日還沒有非 BUY 手時缺值
                        "GP_lastBet")                                                # session 第一手缺值
ALMOST_NONE = 0.0025                                  # 30 倍大獎比例門檻低於此值 → 「幾乎沒中過」


def _int(v: float) -> str:
    return f"{math.floor(v + 1e-9):,}"


def _dec1(v: float) -> str:
    return f"{v:,.1f}"


def _times(v: float) -> str:
    return f"{round(v):,}"


def _pct0(v: float) -> str:
    return f"{v * 100:.0f}%"


def _pct(v: float) -> str:
    return f"{v * 100:.3g}%"


def _g(v: float) -> str:
    return f"{v:,.4g}"


def _rate(name: str) -> tuple[str, str, str]:
    return (f"今天{name}在 {{hi}} 以下", f"今天{name}超過 {{lo}}", f"今天{name}為 {{lo}}–{{hi}}")


# 特徵 → (≤ 的寫法, > 的寫法, 區間的寫法, 數字格式)；{hi}、{lo} 代入格式化後的門檻
PHRASES = {
    "SY_balanceToBet": ("餘額只夠下 {hi} 注以內", "餘額夠下超過 {lo} 注", "餘額夠下 {lo}–{hi} 注", _dec1),
    "SY_balance": ("餘額 {hi} 以下", "餘額超過 {lo}", "餘額 {lo}–{hi}", _int),
    "SY_first_balance": ("開局餘額 {hi} 以下", "開局餘額超過 {lo}", "開局餘額 {lo}–{hi}", _int),
    "SY_bet": ("單注 {hi} 以下", "單注超過 {lo}", "單注 {lo}–{hi}", _int),
    "NGP_dailyTotalWinToBet": ("今天累計贏分在單注 {hi} 倍以內", "今天累計贏分超過單注 {lo} 倍", "今天累計贏分為單注 {lo}–{hi} 倍",
                               _times),
    "GP_dailySpinCount": ("今天玩 {hi} 局以內", "今天玩超過 {lo} 局", "今天玩 {lo}–{hi} 局", _int),
    "GP_dailyRtp": ("今天贏回不到下注的 {hi}", "今天贏回超過下注的 {lo}", "今天贏回下注的 {lo}–{hi}", _pct0),
    "GP_dailyRate_BIG_WIN": (*_rate("中 30 倍以上的比例"), _pct),
    "GP_dailyRate_MEDIUM_WIN": (*_rate("中 7–30 倍的比例"), _pct),
    "GP_dailyRate_SMALL_WIN": (*_rate("中 1–7 倍的比例"), _pct),
    "GP_dailyRate_TINY_WIN": (*_rate("中不到 1 倍的比例"), _pct),
    "GP_dailyRate_NO_WIN": (*_rate("沒中的比例"), _pct),
    "GP_dailyRate_FREE_GAME": (*_rate("進 FreeGame 的比例"), _pct),
    "GP_dailyNoWin_x_spins": ("今天沒中比例 × log(局數) {hi} 以下", "今天沒中比例 × log(局數) 超過 {lo}",
                              "今天沒中比例 × log(局數) 為 {lo}–{hi}", _g),
}
# 重要度圖的特徵名稱與「是否餘額相關」（藍色）
SHORT = {
    "SY_balanceToBet": ("餘額還夠下幾注（餘額 ÷ 單注）", True), "SY_balance": ("下注前餘額", True),
    "SY_first_balance": ("開局餘額", True), "SY_bet": ("單注", False), "SY_isBuyFeature": ("這手是否買特色", False),
    "GP_dailyRate_BIG_WIN": ("今天中 30 倍以上大獎的比例", False), "GP_dailyRtp": ("今天 RTP", False),
    "NGP_dailyTotalWinToBet": ("今天累計贏分 ÷ 單注", False), "GP_dailySpinCount": ("今天已玩局數", False),
    "GP_dailyRate_MEDIUM_WIN": ("今天中 7–30 倍的比例", False),
    "GP_dailyRate_SMALL_WIN": ("今天中 1–7 倍的比例", False), "GP_dailyRate_TINY_WIN": ("今天中不到 1 倍的比例", False),
    "GP_dailyRate_NO_WIN": ("今天沒中的比例", False), "GP_dailyRate_FREE_GAME": ("今天進 FreeGame 的比例", False),
    "GP_dailyNoWin_x_spins": ("今天沒中比例 × log(局數)", False), "TAG_lifecycle": ("上週生命週期", False),
    "TAG_value_combined": ("上週價值等級", False),
}


def short_label(feature: str, labels: dict) -> tuple[str, bool]:
    return SHORT.get(feature, (labels.get(feature, feature), False))


def interval_phrase(feature: str, lo: float | None, hi: float | None, labels: dict, *, fill: float = -1.0,
                    question: bool = True, in_fill_rule: bool = False) -> str:
    """數值特徵落在 (lo, hi] 的口語寫法；lo／hi 為 None = 沒有該側界線。"""
    if feature == "SY_isBuyFeature":
        return "這手沒買特色" if hi is not None and hi < 1 else "這手買特色"
    if feature == "GP_dailyRate_BIG_WIN" and lo is None and hi is not None and hi < ALMOST_NONE:
        text = "今天幾乎沒中過 30 倍大獎"
    elif feature == "GP_dailyRate_BIG_WIN" and hi is None and lo is not None and lo < ALMOST_NONE:
        text = "今天中過 30 倍大獎"
    else:
        le, gt, rng, fmt = PHRASES.get(feature, (f"{labels.get(feature, feature)} {{hi}} 以下",
                                                 f"{labels.get(feature, feature)} 超過 {{lo}}",
                                                 f"{labels.get(feature, feature)} {{lo}}–{{hi}}", _g))
        if feature == "SY_balanceToBet" and in_fill_rule:
            le = "餘額夠下 {hi} 注以內"
        if lo is not None and hi is not None:
            text = rng.format(lo=fmt(lo), hi=fmt(hi))
        elif hi is not None:
            text = le.format(hi=fmt(hi))
        else:
            text = gt.format(lo=fmt(lo))
    with_missing = (question and feature.startswith(MISSING_AT_DAY_START) and (lo is None or lo < fill)
                    and hi is not None and hi >= fill)
    return text + ("（含剛開始玩）" if with_missing else "")


def category_phrase(feature: str, op: str, value: str, labels: dict) -> str:
    yes = op == "=="
    if feature == "TAG_lifecycle":
        return f"上週{'是' if yes else '不是'}{value}玩家"
    if feature == "TAG_value_combined":
        return f"上週價值等級{'為' if yes else '不是'}{value}"
    return f"{labels.get(feature, feature)}{'是' if yes else '不是'}{value}"


def cond_phrase(cond: dict, labels: dict, *, fill: float = -1.0, in_fill_rule: bool = True) -> str:
    """單一條件（規則檔格式）的口語寫法；補位子規則用（不累積區間、不加「含剛開始玩」）。"""
    op = cond["op"]
    if op in ("==", "!="):
        return category_phrase(cond["feature"], op, cond["value"], labels)
    if op in ("is_null", "not_null"):
        return f"{labels.get(cond['feature'], cond['feature'])}{'缺值' if op == 'is_null' else '非缺值'}"
    lo, hi = (None, cond["threshold"]) if op == "<=" else (cond["threshold"], None)
    return interval_phrase(cond["feature"], lo, hi, labels, fill=fill, question=False, in_fill_rule=in_fill_rule)


def fill_phrase(conds: list[dict], labels: dict, fill: float = -1.0) -> str:
    """補位子規則（全部條件都成立）：同一特徵的上下界合成區間，以「，且」串接。"""
    bounds: dict[str, list] = {}
    parts: list[tuple[str, str]] = []
    for c in conds:
        if c["op"] in ("<=", ">"):
            if c["feature"] not in bounds:
                bounds[c["feature"]] = [None, None]
                parts.append(("num", c["feature"]))
            bounds[c["feature"]][0 if c["op"] == ">" else 1] = c["threshold"]
        else:
            parts.append(("cond", c))
    out = [interval_phrase(p, *bounds[p], labels, fill=fill, question=False, in_fill_rule=True) if kind == "num"
           else cond_phrase(p, labels, fill=fill) for kind, p in parts]
    return "，且".join(out)
