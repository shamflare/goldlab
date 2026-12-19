"""Timeframe construction from M1 bars.

Convention (identical to most MT5 brokers): "server time" = New York time + 7h
(GMT+2 in winter, GMT+3 during US daylight saving). A trading day therefore
starts at 17:00 New York (the gold daily re-open) and there are 5 daily bars
per week, without Sunday stubs. H4 bars are aligned to server time as well.
M5..H1 bars are identical in UTC and server time (whole-hour offsets).

The index of every bar is the bar OPEN time in UTC (tz-aware). A bar labelled
t contains the minutes [t, t + timeframe).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from goldlab.config import TF_MINUTES

NY_TZ = "America/New_York"
SERVER_SHIFT = pd.Timedelta(hours=7)
NS_PER_MIN = 60 * 1_000_000_000
NS_PER_DAY = 86_400 * 1_000_000_000


def to_server_time(idx: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """UTC (tz-aware) -> naive broker server time (NY + 7h)."""
    if idx.tz is None:
        raise ValueError("index must be tz-aware UTC")
    return idx.tz_convert(NY_TZ).tz_localize(None) + SERVER_SHIFT


def _ns(idx_naive) -> np.ndarray:
    return np.asarray(idx_naive, dtype="datetime64[ns]").astype(np.int64)


def resample_bars(m1: pd.DataFrame, tf: str) -> pd.DataFrame:
    """Aggregate M1 bars (BID OHLC + optional spread columns) to timeframe tf."""
    if tf == "M1":
        out = m1.copy()
        if "spread_open" in out:
            out["spread_avg"] = out["spread_close"] if "spread_close" in out else out["spread_open"]
            out["spread_max"] = out["spread_avg"]
        out["n_minutes"] = 1
        return out
    minutes = TF_MINUTES[tf]
    idx = m1.index
    st_ns = _ns(to_server_time(idx).values)
    utc_ns = _ns(idx.tz_convert("UTC").tz_localize(None).values)
    offset = st_ns - utc_ns
    step = NS_PER_DAY if tf == "D1" else np.int64(minutes) * NS_PER_MIN
    key = (st_ns // step) * step

    df = pd.DataFrame({
        "key": key,
        "open": m1["open"].to_numpy(),
        "high": m1["high"].to_numpy(),
        "low": m1["low"].to_numpy(),
        "close": m1["close"].to_numpy(),
        "volume": m1["volume"].to_numpy() if "volume" in m1 else np.ones(len(m1)),
        "offset": offset,
    })
    has_spread = "spread_open" in m1.columns
    if has_spread:
        df["spread_open"] = m1["spread_open"].to_numpy()
        sc = m1["spread_close"] if "spread_close" in m1 else m1["spread_open"]
        df["spread_close"] = sc.to_numpy()
    g = df.groupby("key", sort=True)
    named = dict(
        open=("open", "first"), high=("high", "max"), low=("low", "min"),
        close=("close", "last"), volume=("volume", "sum"), offset=("offset", "first"),
    )
    if has_spread:
        named.update(
            spread_open=("spread_open", "first"),
            spread_avg=("spread_close", "mean"),
            spread_max=("spread_close", "max"),
        )
    out = g.agg(**named)
    out["n_minutes"] = g.size().to_numpy()
    utc_open = out.index.to_numpy(np.int64) - out["offset"].to_numpy(np.int64)
    out.index = pd.DatetimeIndex(pd.to_datetime(utc_open, unit="ns"), name="time").tz_localize("UTC")
    return out.drop(columns=["offset"])


def add_time_features(bars: pd.DataFrame) -> pd.DataFrame:
    """Columns needed by the engine/strategies (all known at bar open)."""
    out = bars.copy()
    st = to_server_time(out.index)
    out["server_date"] = st.normalize()
    # A rollover happens when the server date changes between two consecutive
    # bars. Swap is charged 3x on the Wednesday->Thursday rollover.
    sd = out["server_date"].to_numpy()
    roll = np.zeros(len(out), dtype=np.float64)
    if len(out) > 1:
        changed = sd[1:] != sd[:-1]
        new_dow = pd.DatetimeIndex(sd[1:]).dayofweek.to_numpy()
        mult = np.where(new_dow == 3, 3.0, 1.0)
        roll[1:] = np.where(changed, mult, 0.0)
    out["rollover_mult"] = roll
    return out


def load_timeframe(m1: pd.DataFrame, tf: str) -> pd.DataFrame:
    return add_time_features(resample_bars(m1, tf))
