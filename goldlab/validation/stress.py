"""Stress-test scenarios (costs and execution) and stress-period analysis."""
from __future__ import annotations

import numpy as np
import pandas as pd

# name -> (cost multipliers, execution delay in bars, Arabic label)
SCENARIOS = {
    "base": (dict(), 0, "الأساس"),
    "spread_x2": (dict(spread=2.0), 0, "سبريد ×2"),
    "spread_x3": (dict(spread=3.0), 0, "سبريد ×3"),
    "slippage_x3": (dict(slippage=3.0), 0, "انزلاق ×3"),
    "commission_x2": (dict(commission=2.0), 0, "عمولة ×2"),
    "swap_x2": (dict(swap=2.0), 0, "تبييت ×2"),
    "delay_1bar": (dict(), 1, "تأخير التنفيذ شمعة واحدة"),
    "combined": (dict(spread=2.0, slippage=2.0, commission=1.5, swap=2.0), 1, "سيناريو مركّب قاسٍ"),
}


def most_volatile_months(daily_close: pd.Series, k: int = 6) -> list[str]:
    """Data-driven stress periods: the k calendar months with the highest
    realised volatility of daily returns (no hand-picked narratives)."""
    r = daily_close.pct_change().dropna()
    if r.empty:
        return []
    idx = pd.DatetimeIndex(r.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    r.index = idx
    vol = r.groupby(r.index.to_period("M")).std() * np.sqrt(252)
    return [str(p) for p in vol.sort_values(ascending=False).head(k).index]


def period_performance(equity: pd.Series, months: list[str]) -> dict:
    """Return (%) of an equity curve inside each listed month (YYYY-MM)."""
    out = {}
    if len(equity) == 0:
        return out
    idx = equity.index.tz_localize(None) if equity.index.tz is not None else equity.index
    e = pd.Series(equity.to_numpy(), index=idx)
    for m in months:
        p = pd.Period(m, "M")
        before = e[e.index < p.start_time]
        inside = e[(e.index >= p.start_time) & (e.index <= p.end_time)]
        if inside.empty:
            continue
        start = before.iloc[-1] if len(before) else inside.iloc[0]
        out[m] = float((inside.iloc[-1] / start - 1) * 100)
    return out
