"""Indicators checked against straightforward reference implementations."""
import numpy as np
import pytest

from goldlab import indicators as ind

RNG = np.random.default_rng(42)
C = 1800 + np.cumsum(RNG.normal(0, 2, 400))
H = C + RNG.uniform(0, 3, 400)
L = C - RNG.uniform(0, 3, 400)


def ref_wilder(x, n):
    out = np.full(len(x), np.nan)
    out[n - 1] = np.mean(x[:n])
    for i in range(n, len(x)):
        out[i] = out[i - 1] + (x[i] - out[i - 1]) / n
    return out


def test_sma_and_ema():
    np.testing.assert_allclose(ind.sma(C, 10)[9:], np.convolve(C, np.ones(10) / 10, "valid"))
    e = ind.ema(C, 10)
    a = 2 / 11
    ref = np.empty(len(C))
    ref[0] = C[0]
    for i in range(1, len(C)):
        ref[i] = a * C[i] + (1 - a) * ref[i - 1]
    assert np.isnan(e[:9]).all()
    np.testing.assert_allclose(e[9:], ref[9:])


def test_wilder_and_atr():
    np.testing.assert_allclose(ind.wilder(C, 14), ref_wilder(C, 14), equal_nan=True)
    tr = np.maximum(H - L, np.maximum(np.abs(H - np.r_[np.nan, C[:-1]]), np.abs(L - np.r_[np.nan, C[:-1]])))
    tr[0] = H[0] - L[0]
    np.testing.assert_allclose(ind.atr(H, L, C, 14), ref_wilder(tr, 14), equal_nan=True)


def test_rsi_reference_and_bounds():
    r = ind.rsi(C, 14)
    d = np.diff(C)
    up, dn = np.maximum(d, 0), np.maximum(-d, 0)
    au, ad = ref_wilder(up, 14), ref_wilder(dn, 14)
    ref = 100 - 100 / (1 + au / ad)
    np.testing.assert_allclose(r[1:], ref, equal_nan=True)
    v = r[~np.isnan(r)]
    assert (v >= 0).all() and (v <= 100).all()
    assert ind.rsi(np.arange(1.0, 40.0), 14)[-1] == pytest.approx(100.0)
    assert ind.rsi(np.full(40, 5.0), 14)[-1] == pytest.approx(50.0)


def test_bollinger():
    lo, mid, up = ind.bollinger(C, 20, 2.0)
    i = 100
    w = C[i - 19:i + 1]
    assert mid[i] == pytest.approx(w.mean())
    assert up[i] == pytest.approx(w.mean() + 2 * w.std())
    assert lo[i] == pytest.approx(w.mean() - 2 * w.std())


def test_macd():
    line, sig, hist = ind.macd(C, 12, 26, 9)
    np.testing.assert_allclose(line, ind.ema(C, 12) - ind.ema(C, 26), equal_nan=True)
    np.testing.assert_allclose(hist, line - sig, equal_nan=True)
    first = np.argmax(~np.isnan(line))
    np.testing.assert_allclose(sig[first:], ind.ema(line[first:], 9), equal_nan=True)


def test_adx_reference():
    a, p, m = ind.adx(H, L, C, 14)
    up = np.diff(H)
    dn = -np.diff(L)
    pdm = np.where((up > dn) & (up > 0), up, 0.0)
    mdm = np.where((dn > up) & (dn > 0), dn, 0.0)
    tr = np.maximum(H[1:] - L[1:], np.maximum(np.abs(H[1:] - C[:-1]), np.abs(L[1:] - C[:-1])))
    atr = ref_wilder(tr, 14)
    pdi = 100 * ref_wilder(pdm, 14) / atr
    mdi = 100 * ref_wilder(mdm, 14) / atr
    dx = 100 * np.abs(pdi - mdi) / (pdi + mdi)
    valid = ~np.isnan(dx)
    adx_ref = np.full(len(dx), np.nan)
    adx_ref[valid] = ref_wilder(dx[valid], 14)
    np.testing.assert_allclose(p[1:], pdi, equal_nan=True)
    np.testing.assert_allclose(m[1:], mdi, equal_nan=True)
    np.testing.assert_allclose(a[1:], adx_ref, equal_nan=True)


def test_donchian_excludes_current_bar():
    up, lo = ind.donchian(H, L, 20)
    assert up[25] == pytest.approx(H[5:25].max())
    assert lo[25] == pytest.approx(L[5:25].min())
    assert np.isnan(up[19]) and not np.isnan(up[20])


def test_cross_helpers():
    a = np.array([1, 2, 3, 2, 1.0])
    assert list(ind.cross_above(a, 2.5)) == [False, False, True, False, False]
    assert list(ind.cross_below(a, 1.5)) == [False, False, False, False, True]
