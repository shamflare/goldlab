"""SYNTHETIC price generator - for engine validation ONLY.

Nothing produced here is market data. Every frame carries
`df.attrs["synthetic"] = True` and results computed on it are written to
results/synthetic/, never mixed with real performance results.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from goldlab.data.resample import to_server_time

SYNTHETIC_FLAG = "synthetic"


def trading_minutes(start: str, end: str) -> pd.DatetimeIndex:
    """UTC minutes during which a typical broker quotes gold.

    Server time (NY+7h): Monday 01:00 .. Friday 23:59, with a daily
    pause 00:00-01:00 server time.
    """
    idx = pd.date_range(start, end, freq="1min", tz="UTC", inclusive="left")
    st = to_server_time(idx)
    mask = (st.dayofweek <= 4) & (st.hour >= 1)
    return idx[mask]


def generate_m1(start: str = "2020-01-01", end: str = "2023-01-01", s0: float = 1500.0,
                annual_vol: float = 0.15, drift_annual: float = 0.0, seed: int = 7,
                substeps: int = 4, base_spread: float = 0.25) -> pd.DataFrame:
    """Random walk with GARCH-like volatility clustering and intraday seasonality."""
    rng = np.random.default_rng(seed)
    idx = trading_minutes(start, end)
    n = len(idx)
    minutes_per_year = 252 * 23 * 60
    sigma_min = annual_vol / np.sqrt(minutes_per_year)
    hour = idx.hour.to_numpy()
    season = np.ones(n)
    season[(hour >= 7) & (hour < 11)] = 1.4   # London
    season[(hour >= 12) & (hour < 17)] = 1.7  # New York
    season[(hour >= 21) | (hour < 1)] = 0.6
    season /= np.sqrt(np.mean(season ** 2))
    # volatility regime: slowly varying log-vol AR(1) per day
    days = (idx.as_unit("ns").asi8 // (86_400 * 10**9))
    _, day_id = np.unique(days, return_inverse=True)
    nd = day_id.max() + 1
    lv = np.zeros(nd)
    for i in range(1, nd):
        lv[i] = 0.97 * lv[i - 1] + 0.12 * rng.standard_normal()
    regime = np.exp(lv - lv.var() / 2)[day_id]
    sig = sigma_min * season * regime
    mu = drift_annual / minutes_per_year
    z = rng.standard_normal((n, substeps)) / np.sqrt(substeps)
    steps = (mu / substeps) - 0.5 * (sig[:, None] ** 2) / substeps + sig[:, None] * z
    path = np.cumsum(steps.ravel())
    logp = np.log(s0) + path.reshape(n, substeps)
    open_ = np.empty(n)
    open_[0] = s0
    open_[1:] = np.exp(logp[:-1, -1])
    sub = np.exp(logp)
    high = np.maximum(open_, sub.max(axis=1))
    low = np.minimum(open_, sub.min(axis=1))
    close = sub[:, -1]
    spread = base_spread * (1 + 0.5 * (season < 0.8)) * (1 + 0.3 * rng.random(n))
    df = pd.DataFrame({
        "open": np.round(open_, 2), "high": np.round(high, 2), "low": np.round(low, 2),
        "close": np.round(close, 2), "volume": 1.0,
        "spread_open": np.round(spread, 3), "spread_close": np.round(spread, 3),
    }, index=pd.DatetimeIndex(idx, name="time"))
    df["high"] = df[["open", "high", "close"]].max(axis=1)
    df["low"] = df[["open", "low", "close"]].min(axis=1)
    df["ask_open"] = df["open"] + df["spread_open"]
    df["ask_close"] = df["close"] + df["spread_close"]
    df.attrs[SYNTHETIC_FLAG] = True
    return df


def is_synthetic(df: pd.DataFrame) -> bool:
    return bool(df.attrs.get(SYNTHETIC_FLAG, False))
