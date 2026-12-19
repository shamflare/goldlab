"""Causal technical indicators.

Every value at index t depends only on data at indices <= t (verified by
tests/test_no_lookahead.py). Warm-up periods are NaN.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from numba import njit


def _s(x) -> pd.Series:
    return x if isinstance(x, pd.Series) else pd.Series(np.asarray(x, dtype=float))


def sma(x, n: int) -> np.ndarray:
    return _s(x).rolling(n, min_periods=n).mean().to_numpy(copy=True)


def ema(x, n: int) -> np.ndarray:
    s = _s(x)
    out = s.ewm(span=n, adjust=False).mean().to_numpy(copy=True)
    out[: n - 1] = np.nan  # warm-up
    return out


@njit(cache=True)
def _wilder_core(a, n):
    out = np.full(a.shape[0], np.nan)
    start = -1
    for i in range(a.shape[0]):
        if not np.isnan(a[i]):
            start = i
            break
    if start < 0 or start + n > a.shape[0]:
        return out
    acc = 0.0
    cnt = 0
    for i in range(start, start + n):
        if not np.isnan(a[i]):
            acc += a[i]
            cnt += 1
    prev = acc / cnt
    out[start + n - 1] = prev
    for i in range(start + n, a.shape[0]):
        v = a[i]
        if not np.isnan(v):
            prev = prev + (v - prev) / n
        out[i] = prev
    return out


def wilder(x, n: int) -> np.ndarray:
    """Wilder smoothing (RMA), seeded with the SMA of the first n valid values."""
    return _wilder_core(np.ascontiguousarray(np.asarray(x, dtype=np.float64)), int(n))


def true_range(high, low, close) -> np.ndarray:
    h, l, c = (np.asarray(v, dtype=float) for v in (high, low, close))
    prev_c = np.empty_like(c)
    prev_c[0] = np.nan
    prev_c[1:] = c[:-1]
    tr = np.maximum(h - l, np.maximum(np.abs(h - prev_c), np.abs(l - prev_c)))
    tr[0] = h[0] - l[0]
    return tr


def atr(high, low, close, n: int = 14) -> np.ndarray:
    return wilder(true_range(high, low, close), n)


def rsi(close, n: int = 14) -> np.ndarray:
    c = np.asarray(close, dtype=float)
    d = np.diff(c, prepend=np.nan)
    up = np.where(d > 0, d, 0.0)
    dn = np.where(d < 0, -d, 0.0)
    up[0] = np.nan
    dn[0] = np.nan
    au = wilder(up, n)
    ad = wilder(dn, n)
    with np.errstate(divide="ignore", invalid="ignore"):
        rs = au / ad
        out = 100.0 - 100.0 / (1.0 + rs)
    out = np.where((ad == 0) & (au > 0), 100.0, out)
    out = np.where((ad == 0) & (au == 0), 50.0, out)
    out[np.isnan(au) | np.isnan(ad)] = np.nan
    return out


def bollinger(close, n: int = 20, k: float = 2.0):
    s = _s(close)
    mid = s.rolling(n, min_periods=n).mean()
    sd = s.rolling(n, min_periods=n).std(ddof=0)
    return (mid - k * sd).to_numpy(), mid.to_numpy(), (mid + k * sd).to_numpy()


def macd(close, fast: int = 12, slow: int = 26, signal: int = 9):
    line = ema(close, fast) - ema(close, slow)
    sig = np.full(line.shape, np.nan)
    valid = ~np.isnan(line)
    if valid.sum() >= signal:
        first = np.argmax(valid)
        sig[first:] = ema(line[first:], signal)
    return line, sig, line - sig


def adx(high, low, close, n: int = 14):
    """Wilder's ADX, +DI, -DI."""
    h, l, c = (np.asarray(v, dtype=float) for v in (high, low, close))
    up = np.diff(h, prepend=np.nan)
    dn = -np.diff(l, prepend=np.nan)
    plus_dm = np.where((up > dn) & (up > 0), up, 0.0)
    minus_dm = np.where((dn > up) & (dn > 0), dn, 0.0)
    plus_dm[0] = minus_dm[0] = np.nan
    tr = true_range(h, l, c)
    tr[0] = np.nan
    atr_ = wilder(tr, n)
    pdi = 100.0 * wilder(plus_dm, n) / atr_
    mdi = 100.0 * wilder(minus_dm, n) / atr_
    with np.errstate(divide="ignore", invalid="ignore"):
        dx = 100.0 * np.abs(pdi - mdi) / (pdi + mdi)
    dx = np.where((pdi + mdi) == 0, 0.0, dx)
    dx[np.isnan(pdi) | np.isnan(mdi)] = np.nan
    return wilder(dx, n), pdi, mdi


def donchian(high, low, n: int):
    """Channel of the PREVIOUS n bars (excludes the current bar)."""
    hs, ls = _s(high), _s(low)
    upper = hs.rolling(n, min_periods=n).max().shift(1).to_numpy()
    lower = ls.rolling(n, min_periods=n).min().shift(1).to_numpy()
    return upper, lower


def cross_above(a, b) -> np.ndarray:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float) if np.ndim(b) else np.full(a.shape, float(b))
    out = np.zeros(a.shape, dtype=bool)
    out[1:] = (a[1:] > b[1:]) & (a[:-1] <= b[:-1])
    return out


def cross_below(a, b) -> np.ndarray:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float) if np.ndim(b) else np.full(a.shape, float(b))
    out = np.zeros(a.shape, dtype=bool)
    out[1:] = (a[1:] < b[1:]) & (a[:-1] >= b[:-1])
    return out
