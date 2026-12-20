"""The ten research strategies.

Rules for every strategy (enforced by tests):
  * signals at index t use only bars <= t (decision at the bar CLOSE);
  * the engine fills at the next bar OPEN;
  * every entry carries a protective stop distance (ATR or range based);
  * a single position at a time - no grid, no martingale, no averaging.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from goldlab import indicators as ind
from goldlab.config import TF_MINUTES
from goldlab.engine.backtest import Signals


def _arrays(bars: pd.DataFrame):
    return (bars["open"].to_numpy(float), bars["high"].to_numpy(float),
            bars["low"].to_numpy(float), bars["close"].to_numpy(float))


def _finish(el, es, xl, xs, stop, tp=None, side="both", max_bars=0) -> Signals:
    el = np.asarray(el, bool).copy()
    es = np.asarray(es, bool).copy()
    stop = np.asarray(stop, float)
    ok = np.isfinite(stop) & (stop > 0)
    el &= ok
    es &= ok
    if side == "long":
        es[:] = False
    elif side == "short":
        el[:] = False
    tp = np.full(len(el), np.nan) if tp is None else np.asarray(tp, float)
    return Signals(el, es, np.asarray(xl, bool), np.asarray(xs, bool), stop, tp, int(max_bars))


# ---------------------------------------------------------------- 1. Donchian
def donchian_breakout(bars, entry_n=20, exit_ratio=0.5, atr_mult=2.0, side="both", atr_n=14):
    _, h, l, c = _arrays(bars)
    up, lo = ind.donchian(h, l, entry_n)
    exit_n = max(2, int(round(entry_n * exit_ratio)))
    xup, xlo = ind.donchian(h, l, exit_n)
    atr = ind.atr(h, l, c, atr_n)
    el = ind.cross_above(c, up)   # first close above the previous n-bar high
    es = ind.cross_below(c, lo)   # first close below the previous n-bar low
    xl = c < xlo
    xs = c > xup
    return _finish(el, es, xl, xs, atr_mult * atr, side=side)


# ---------------------------------------------------------- 2. Failed breakout
def failed_breakout(bars, n=20, atr_mult=1.5, tp_r=1.5, max_bars=24, side="both", atr_n=14):
    """Fade a breakout of the previous n-bar extreme that closes back inside."""
    _, h, l, c = _arrays(bars)
    up, lo = ind.donchian(h, l, n)
    atr = ind.atr(h, l, c, atr_n)
    es = (h > up) & (c < up)   # poked above the n-bar high, closed back below
    el = (l < lo) & (c > lo)   # poked below the n-bar low, closed back above
    both = el & es
    el &= ~both
    es &= ~both
    stop = atr_mult * atr
    nofx = np.zeros(len(c), bool)
    return _finish(el, es, nofx, nofx, stop, tp_r * stop, side=side, max_bars=max_bars)


# ------------------------------------------------------------- 3. EMA cross
def ema_crossover(bars, fast=20, slow=50, atr_mult=2.0, side="both", atr_n=14):
    _, h, l, c = _arrays(bars)
    f = ind.ema(c, fast)
    s = ind.ema(c, slow)
    atr = ind.atr(h, l, c, atr_n)
    up = ind.cross_above(f, s)
    dn = ind.cross_below(f, s)
    return _finish(up, dn, dn, up, atr_mult * atr, side=side)


# ------------------------------------------------------ 4. RSI mean reversion
def rsi_mean_reversion(bars, period=14, lower=30, upper=70, trend_filter="none", atr_mult=2.5,
                       max_bars=48, atr_n=14):
    _, h, l, c = _arrays(bars)
    r = ind.rsi(c, period)
    atr = ind.atr(h, l, c, atr_n)
    el = ind.cross_above(r, lower)
    es = ind.cross_below(r, upper)
    if trend_filter == "sma200":
        trend = ind.sma(c, 200)
        el &= c > trend
        es &= c < trend
    xl = r >= 50
    xs = r <= 50
    return _finish(el, es, xl, xs, atr_mult * atr, max_bars=max_bars)


# ------------------------------------------------------------ 5. Bollinger
def bollinger_bands(bars, n=20, k=2.0, mode="reversion", atr_mult=2.0, side="both", atr_n=14):
    _, h, l, c = _arrays(bars)
    lo, mid, up = ind.bollinger(c, n, k)
    atr = ind.atr(h, l, c, atr_n)
    if mode == "reversion":
        el = ind.cross_above(c, lo)   # closes back inside from below
        es = ind.cross_below(c, up)   # closes back inside from above
        xl = c >= mid
        xs = c <= mid
    else:  # breakout
        el = ind.cross_above(c, up)
        es = ind.cross_below(c, lo)
        xl = c < mid
        xs = c > mid
    return _finish(el, es, xl, xs, atr_mult * atr, side=side)


# ---------------------------------------------------------- 6. ATR breakout
def atr_breakout(bars, n=20, k=2.0, atr_mult=2.0, side="both", atr_n=14):
    """Volatility (Keltner) channel breakout: EMA(n) +/- k*ATR(n)."""
    _, h, l, c = _arrays(bars)
    mid = ind.ema(c, n)
    a_n = ind.atr(h, l, c, n)
    up = mid + k * a_n
    lo = mid - k * a_n
    atr = ind.atr(h, l, c, atr_n)
    el = ind.cross_above(c, up)
    es = ind.cross_below(c, lo)
    xl = c < mid
    xs = c > mid
    return _finish(el, es, xl, xs, atr_mult * atr, side=side)


# ------------------------------------------------------------------ 7. MACD
def macd_strategy(bars, fast=12, slow=26, signal=9, zero_filter=False, atr_mult=2.0, side="both",
                  atr_n=14):
    _, h, l, c = _arrays(bars)
    line, sig, _ = ind.macd(c, fast, slow, signal)
    atr = ind.atr(h, l, c, atr_n)
    up = ind.cross_above(line, sig)
    dn = ind.cross_below(line, sig)
    el, es = up.copy(), dn.copy()
    if zero_filter:
        el &= line > 0
        es &= line < 0
    return _finish(el, es, dn, up, atr_mult * atr, side=side)


# ------------------------------------------------------ 8. ADX trend follow
def adx_trend(bars, n=14, threshold=25, atr_mult=2.5, side="both", atr_n=14):
    _, h, l, c = _arrays(bars)
    a, pdi, mdi = ind.adx(h, l, c, n)
    atr = ind.atr(h, l, c, atr_n)
    long_cond = (a > threshold) & (pdi > mdi)
    short_cond = (a > threshold) & (mdi > pdi)
    prev_l = np.concatenate([[False], long_cond[:-1]])
    prev_s = np.concatenate([[False], short_cond[:-1]])
    el = long_cond & ~prev_l
    es = short_cond & ~prev_s
    xl = ind.cross_below(pdi, mdi)
    xs = ind.cross_above(pdi, mdi)
    return _finish(el, es, xl, xs, atr_mult * atr, side=side)


# ---------------------------------------------------- session helpers (9,10)
def _local_minutes(idx: pd.DatetimeIndex, tz: str):
    loc = idx.tz_convert(tz)
    mins = (loc.hour * 60 + loc.minute).to_numpy()
    date = loc.tz_localize(None).normalize().to_numpy()
    return mins, date


def _session_breakout(bars, tf_min, tz, range_start, range_end, entry_end, exit_time, stop_frac,
                      tp_r, min_range_cover=0.7, atr_n=14, side="both"):
    """Generic opening-range breakout on local session clock (minutes of day).

    Range = high/low of bars fully inside [range_start, range_end).
    Entry = first CLOSE beyond the range at a bar ending in (range_end, entry_end].
    Exit  = at exit_time (flat every day), stop, or target.
    """
    _, h, l, c = _arrays(bars)
    mins, date = _local_minutes(bars.index, tz)
    close_min = mins + tf_min
    in_range = (mins >= range_start) & (close_min <= range_end)
    key = pd.Series(date)
    # expanding (causal) range high/low/count within each local day
    rh = pd.Series(np.where(in_range, h, np.nan)).groupby(key).cummax()
    rh = rh.groupby(key).ffill().to_numpy(dtype=float)
    rl = pd.Series(np.where(in_range, l, np.nan)).groupby(key).cummin()
    rl = rl.groupby(key).ffill().to_numpy(dtype=float)
    cnt = pd.Series(in_range.astype(int)).groupby(key).cumsum().to_numpy()
    expected = max(1, (range_end - range_start) // tf_min)
    valid_range = cnt >= min_range_cover * expected
    in_entry = (mins >= range_end) & (close_min <= entry_end) & valid_range
    up_break = in_entry & (c > rh)
    dn_break = in_entry & (c < rl)
    event = up_break | dn_break
    # only the first breakout of the day
    ev_cum = pd.Series(event.astype(int)).groupby(key).cumsum().to_numpy()
    first = event & (ev_cum == 1)
    el = first & up_break
    es = first & dn_break
    width = rh - rl
    atr = ind.atr(h, l, c, atr_n)
    stop = np.maximum(stop_frac * width, atr)
    tp = tp_r * stop if tp_r and tp_r > 0 else None
    flat = (close_min >= exit_time) | (mins < range_end)
    return _finish(el, es, flat, flat, stop, tp, side=side)


# ------------------------------------------------- 9. London session breakout
def london_breakout(bars, entry_end_hour=11, stop_frac=0.5, tp_r=0.0, exit_hour=16, side="both"):
    """Asian/pre-London range [00:00, 08:00) London time, breakout after 08:00."""
    tf_min = _tf_minutes(bars)
    return _session_breakout(bars, tf_min, "Europe/London", 0, 8 * 60, entry_end_hour * 60,
                             exit_hour * 60, stop_frac, tp_r, side=side)


# --------------------------------------------- 10. New York session breakout
def ny_breakout(bars, range_minutes=60, entry_end_hour=12, stop_frac=0.5, tp_r=0.0, exit_hour=16,
                side="both"):
    """Opening range [08:00, 08:00+range) New York time (COMEX open / US data)."""
    tf_min = _tf_minutes(bars)
    return _session_breakout(bars, tf_min, "America/New_York", 8 * 60, 8 * 60 + range_minutes,
                             entry_end_hour * 60, exit_hour * 60, stop_frac, tp_r, side=side)


def _tf_minutes(bars: pd.DataFrame) -> int:
    tf = bars.attrs.get("tf")
    if tf:
        return TF_MINUTES[tf]
    d = np.diff(bars.index.as_unit("ns").asi8[:2000]) / 6e10
    return int(np.median(d)) if len(d) else 60


# =====================================================================
# Round 2 (designed after round 1, BEFORE running them): fewer, longer
# trades so that costs are a smaller share of each trade. Exits are mostly
# trailing stops (chandelier) or slow signals instead of tight targets.
# =====================================================================
def _bars_per_day(bars: pd.DataFrame) -> int:
    """Approximate bars per trading day (gold trades ~23 h a day)."""
    return max(1, int(round(23 * 60 / _tf_minutes(bars))))


# ------------------------------------------------ 11. Time-series momentum
def ts_momentum(bars, lookback_days=90, atr_mult=4.0, side="both", atr_n=20):
    """Be long while the return over the last `lookback_days` is positive,
    short while it is negative (classic time-series momentum). Exit when the
    sign flips; wide ATR protective stop. After a stop the position is
    re-opened at the next bar if the momentum sign still holds."""
    _, h, l, c = _arrays(bars)
    n = int(lookback_days * _bars_per_day(bars))
    mom = np.full(len(c), np.nan)
    if n < len(c):
        mom[n:] = c[n:] / c[:-n] - 1.0
    with np.errstate(invalid="ignore"):
        up = mom > 0
        dn = mom < 0
    atr = ind.atr(h, l, c, atr_n)
    return _finish(up, dn, ~up, ~dn, atr_mult * atr, side=side)


# ------------------------------------- 12. Donchian trend with trailing stop
def donchian_trail(bars, entry_n=55, trail_mult=3.0, trend="none", side="both", atr_n=20):
    """Turtle-style breakout of the previous `entry_n`-bar high/low, optional
    EMA(200) direction filter, exit ONLY by a chandelier trailing stop of
    `trail_mult` x ATR (or by an opposite breakout)."""
    _, h, l, c = _arrays(bars)
    up, lo = ind.donchian(h, l, entry_n)
    atr = ind.atr(h, l, c, atr_n)
    el = ind.cross_above(c, up)
    es = ind.cross_below(c, lo)
    if trend == "ema200":
        e = ind.ema(c, 200)
        with np.errstate(invalid="ignore"):
            el &= c > e
            es &= c < e
    z = np.zeros(len(c), bool)
    sig = _finish(el, es, z, z, trail_mult * atr, side=side)
    sig.trail_dist = trail_mult * atr
    return sig


# ------------------------------------------------ 13. Pullback in a trend
def trend_pullback(bars, rsi_lo=10, atr_mult=2.5, side="both", rsi_n=2, max_bars=10, atr_n=14):
    """Buy a short-term dip (RSI(2) falls below `rsi_lo`) only inside an
    established up-trend (close > SMA200 and SMA50 > SMA200); mirror for
    shorts. Exit when RSI(2) recovers above 70 (below 30 for shorts), after
    `max_bars`, or at the ATR stop."""
    _, h, l, c = _arrays(bars)
    s50, s200 = ind.sma(c, 50), ind.sma(c, 200)
    r = ind.rsi(c, rsi_n)
    with np.errstate(invalid="ignore"):
        up_trend = (c > s200) & (s50 > s200)
        dn_trend = (c < s200) & (s50 < s200)
        el = up_trend & ind.cross_below(r, rsi_lo)
        es = dn_trend & ind.cross_above(r, 100 - rsi_lo)
        xl = r > 70
        xs = r < 30
    atr = ind.atr(h, l, c, atr_n)
    return _finish(el, es, xl, xs, atr_mult * atr, side=side, max_bars=max_bars)


# --------------------------------------- 14. Volatility squeeze breakout
def squeeze_breakout(bars, lookback=120, trail_mult=3.0, side="both", n=20, k=2.0, recent=10,
                     atr_n=14):
    """Bollinger bandwidth at (or within 5% of) its lowest level of the last
    `lookback` bars marks a volatility squeeze; a close outside the bands
    within `recent` bars of a squeeze is entered in the breakout direction.
    Exit by chandelier trailing stop (`trail_mult` x ATR)."""
    _, h, l, c = _arrays(bars)
    lo, mid, up = ind.bollinger(c, n, k)
    with np.errstate(invalid="ignore", divide="ignore"):
        bw = (up - lo) / mid
    bw_s = pd.Series(bw)
    bw_min = bw_s.rolling(lookback, min_periods=lookback).min().to_numpy()
    with np.errstate(invalid="ignore"):
        sq = bw <= bw_min * 1.05
    sq_recent = pd.Series(sq.astype(float)).rolling(recent, min_periods=1).max().to_numpy() > 0
    el = sq_recent & ind.cross_above(c, up)
    es = sq_recent & ind.cross_below(c, lo)
    atr = ind.atr(h, l, c, atr_n)
    z = np.zeros(len(c), bool)
    sig = _finish(el, es, z, z, trail_mult * atr, side=side)
    sig.trail_dist = trail_mult * atr
    return sig
