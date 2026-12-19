"""Strategy registry: id -> specification (function, parameter grid, timeframes)."""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Callable

from goldlab.strategies import library as lib

ALL_TF = ("M5", "M15", "M30", "H1", "H4", "D1")
INTRADAY_TF = ("M5", "M15", "M30", "H1")


@dataclass(frozen=True)
class StrategySpec:
    id: str
    name_en: str
    name_ar: str
    func: Callable
    grid: dict
    timeframes: tuple = ALL_TF
    description_ar: str = ""
    family: str = "trend"

    def combos(self) -> list[dict]:
        keys = list(self.grid)
        return [dict(zip(keys, vals)) for vals in itertools.product(*(self.grid[k] for k in keys))]

    def signals(self, bars, params: dict):
        return self.func(bars, **params)


STRATEGIES: dict[str, StrategySpec] = {}


def _reg(spec: StrategySpec):
    STRATEGIES[spec.id] = spec


_reg(StrategySpec(
    "donchian", "Donchian Breakout", "اختراق قناة دونشيان", lib.donchian_breakout,
    {"entry_n": [20, 40, 80], "exit_ratio": [0.5], "atr_mult": [2.0, 3.0], "side": ["both", "long"]},
    description_ar="شراء عند إغلاق فوق أعلى قمة لآخر N شمعة وبيع عند إغلاق تحت أدنى قاع، والخروج عند كسر قناة أقصر (N/2) أو وقف خسارة ATR.",
))
_reg(StrategySpec(
    "failed_breakout", "Failed Breakout", "الاختراق الفاشل", lib.failed_breakout,
    {"n": [20, 50], "atr_mult": [1.0, 2.0], "tp_r": [1.0, 2.0], "max_bars": [24]},
    description_ar="عندما يخترق السعر قمة/قاع آخر N شمعة ثم يُغلق داخل النطاق، ندخل عكس الاختراق مع وقف ATR وهدف بنسبة R ومهلة زمنية.",
    family="reversal",
))
_reg(StrategySpec(
    "ema_cross", "EMA Crossover", "تقاطع المتوسطات الأسية", lib.ema_crossover,
    {"fast": [10, 20, 50], "slow": [0], "atr_mult": [2.0, 3.0], "side": ["both", "long"]},
    description_ar="شراء عند تقاطع المتوسط الأسي السريع فوق البطيء وبيع عند العكس (البطيء = 2.5 × السريع للفترات 10/20، و200 للفترة 50).",
))
_reg(StrategySpec(
    "rsi_mr", "RSI Mean Reversion", "الارتداد إلى المتوسط بمؤشر RSI", lib.rsi_mean_reversion,
    {"period": [7, 14], "lower": [20, 30], "trend_filter": ["none", "sma200"], "atr_mult": [2.0, 3.0]},
    description_ar="شراء عند عودة RSI فوق مستوى التشبع البيعي وبيع عند عودته تحت التشبع الشرائي، والخروج عند 50 أو بعد مهلة، مع فلتر اتجاه اختياري SMA200.",
    family="mean_reversion",
))
_reg(StrategySpec(
    "bollinger", "Bollinger Bands", "بولينجر باندز", lib.bollinger_bands,
    {"n": [20, 50], "k": [2.0, 2.5], "mode": ["reversion", "breakout"], "atr_mult": [2.0, 3.0]},
    description_ar="نمطان: ارتداد (دخول عند العودة داخل النطاق والخروج عند المتوسط) أو اختراق (دخول عند الإغلاق خارج النطاق والخروج عند المتوسط).",
    family="mean_reversion",
))
_reg(StrategySpec(
    "atr_breakout", "ATR Breakout", "اختراق التذبذب ATR", lib.atr_breakout,
    {"n": [20, 50], "k": [1.5, 2.5], "atr_mult": [2.0, 3.0], "side": ["both", "long"]},
    description_ar="قناة كيلتنر: متوسط أسي ± k × ATR. شراء عند الإغلاق فوق الحد العلوي والخروج عند العودة تحت المتوسط.",
))
_reg(StrategySpec(
    "macd", "MACD", "ماكد MACD", lib.macd_strategy,
    {"preset": ["12-26-9", "8-17-9", "24-52-9"], "zero_filter": [False, True], "atr_mult": [2.0, 3.0],
     "side": ["both", "long"]},
    description_ar="تقاطع خط MACD مع خط الإشارة، مع فلتر اختياري لخط الصفر (شراء فقط فوق الصفر وبيع فقط تحته).",
))
_reg(StrategySpec(
    "adx_trend", "ADX Trend Following", "تتبع الاتجاه بمؤشر ADX", lib.adx_trend,
    {"threshold": [20, 25, 30], "atr_mult": [2.0, 3.0], "side": ["both", "long"]},
    description_ar="دخول عندما يكون ADX فوق العتبة مع تفوق +DI على -DI (أو العكس للبيع)، والخروج عند تقاطع DI المعاكس.",
))
_reg(StrategySpec(
    "london_breakout", "London Session Breakout", "اختراق جلسة لندن", lib.london_breakout,
    {"entry_end_hour": [11, 13], "stop_frac": [0.5, 1.0], "tp_r": [0.0, 1.5]},
    timeframes=INTRADAY_TF,
    description_ar="نطاق ما قبل لندن (00:00–08:00 بتوقيت لندن)، الدخول مع أول إغلاق خارج النطاق حتى ساعة محددة، والخروج الإجباري 16:00 لندن.",
    family="session",
))
_reg(StrategySpec(
    "ny_breakout", "New York Session Breakout", "اختراق جلسة نيويورك", lib.ny_breakout,
    {"range_minutes": [60, 120], "stop_frac": [0.5, 1.0], "tp_r": [0.0, 1.5]},
    timeframes=INTRADAY_TF,
    description_ar="نطاق الافتتاح من 08:00 بتوقيت نيويورك (60 أو 120 دقيقة)، الدخول مع أول إغلاق خارجه حتى 12:00، والخروج الإجباري 16:00 نيويورك.",
    family="session",
))


def expand_params(strategy_id: str, params: dict) -> dict:
    """Map compact grid values to function keyword arguments."""
    p = dict(params)
    if strategy_id == "ema_cross" and p.get("slow", 0) == 0:
        p["slow"] = 200 if p["fast"] >= 50 else int(round(p["fast"] * 2.5))
    if strategy_id == "macd" and "preset" in p:
        f, s, g = (int(x) for x in p.pop("preset").split("-"))
        p.update(fast=f, slow=s, signal=g)
    return p


def make_signals(strategy_id: str, bars, params: dict):
    spec = STRATEGIES[strategy_id]
    return spec.func(bars, **expand_params(strategy_id, params))


def params_label(params: dict) -> str:
    return ", ".join(f"{k}={v}" for k, v in params.items())
