"""Round 2: broker cost profile (Equiti published costs), typical-spread
mode, swap credits under stress, and the trailing stop."""
import numpy as np
import pandas as pd
import pytest

from goldlab.brokers import (EQUITI_SC_STANDARD, EQUITI_SWAP_REFERENCE_PRICE, LAB_ESTIMATE,
                             swap_points_to_annual_pct)
from goldlab.config import AccountConfig, CostModel
from goldlab.engine.backtest import Signals, effective_spreads, run_backtest, swap_daily_rate
from tests.conftest import make_bars


# ------------------------------------------------------------ broker profile
def test_swap_points_conversion():
    # -67.766 points x 0.01 x 100 oz = -67.766 USD per lot per night
    # / (100 oz x 4015.831) x 360 days = -6.075 % per year
    assert swap_points_to_annual_pct(-67.766, 4015.831) == pytest.approx(-6.0748, abs=1e-3)
    assert swap_points_to_annual_pct(26.734, 4015.831) == pytest.approx(2.3966, abs=1e-3)


def test_equiti_profile_matches_published_values():
    c = EQUITI_SC_STANDARD.costs
    assert c.typical_spread == 0.28
    assert c.commission_per_lot_side == 0.0
    assert c.spread_mode == "typical_profile"
    assert EQUITI_SC_STANDARD.leverage == 500.0
    assert EQUITI_SC_STANDARD.published["xauusd_swap_long_points"] == -67.766
    assert EQUITI_SC_STANDARD.published["xauusd_swap_short_points"] == 26.734
    # one night long, 1 lot at the reference price = -67.766 USD
    nightly = 100 * EQUITI_SWAP_REFERENCE_PRICE * swap_daily_rate(c.swap_long_annual_pct)
    assert nightly == pytest.approx(-67.766, abs=0.01)
    assert LAB_ESTIMATE.costs == CostModel()  # round 1 unchanged


# ------------------------------------------------------- typical spread mode
def _bars_with_spread(values, start="2024-01-08 00:00"):
    b = make_bars([[2000, 2001, 1999, 2000]] * len(values), start=start)
    b["spread_open"] = values
    b["spread_avg"] = values
    return b


def test_typical_profile_scales_real_shape_to_published_typical():
    b = _bars_with_spread([0.5, 0.5, 1.0, 0.25])
    c = CostModel(spread_mode="typical_profile", typical_spread=0.28, typical_reference=((2024, 0.5),))
    so, sa = effective_spreads(b, c)
    assert so == pytest.approx([0.28, 0.28, 0.56, 0.14])
    assert sa == pytest.approx(so)
    # multiplier (stress) still applies
    so2, _ = effective_spreads(b, c.scaled(spread=2.0))
    assert so2 == pytest.approx([0.56, 0.56, 1.12, 0.28])


def test_typical_profile_nearest_year_and_no_data_fallback():
    b = _bars_with_spread([0.4, 0.8], start="2026-03-02 00:00")
    c = CostModel(spread_mode="typical_profile", typical_spread=0.3,
                  typical_reference=((2024, 0.2), (2025, 0.4)))
    so, _ = effective_spreads(b, c)
    assert so == pytest.approx([0.3, 0.6])  # 2026 -> nearest year 2025
    so3, _ = effective_spreads(b, CostModel(spread_mode="typical_profile", typical_spread=0.3,
                                            use_data_spread=False))
    assert so3 == pytest.approx([0.3, 0.3])


def test_unknown_spread_mode_rejected():
    with pytest.raises(ValueError):
        effective_spreads(_bars_with_spread([0.3]), CostModel(spread_mode="oops"))


# ------------------------------------------------------------- swap credits
def test_swap_stress_makes_charges_bigger_and_credits_smaller():
    assert swap_daily_rate(-3.6, 2.0) == pytest.approx(-3.6 / 100 / 360 * 2)
    assert swap_daily_rate(3.6, 2.0) == pytest.approx(3.6 / 100 / 360 / 2)
    assert swap_daily_rate(3.6, 1.0) == pytest.approx(3.6 / 100 / 360)


def test_short_position_earns_positive_swap(account):
    # 4 hourly bars across the 21:00 UTC rollover (server midnight)
    ohlc = [[2000, 2001, 1999, 2000]] * 4
    b = make_bars(ohlc, start="2024-01-08 20:00")  # Monday 20:00 UTC
    assert b["rollover_mult"].sum() == 1.0
    n = len(b)
    z = np.zeros(n, bool)
    es = z.copy()
    es[0] = True
    s = Signals(z, es, z, z, np.full(n, 10.0))
    base = dict(spread_floor=0.0, use_data_spread=False, commission_per_lot_side=0.0,
                slippage_market=0.0, slippage_stop=0.0, swap_long_annual_pct=-6.0)
    credit = CostModel(**base, swap_short_annual_pct=3.6)
    r = run_backtest(b, s, credit, account)
    t = r.trades.iloc[0]
    expected = t.lots * 100 * 2000 * 3.6 / 100 / 360
    assert t.swap == pytest.approx(expected)
    assert t.swap > 0
    r2 = run_backtest(b, s, credit.scaled(swap=2.0), account)
    assert r2.trades.iloc[0].swap == pytest.approx(expected / 2)


# ---------------------------------------------------------- trailing stop
def _trail_signals(n, trail, stop=10.0):
    z = np.zeros(n, bool)
    el = z.copy()
    el[0] = True
    return Signals(el, z, z, z, np.full(n, stop), None, 0, np.full(n, trail))


def test_trailing_stop_follows_highest_high_and_exits(exact_costs, account):
    # entry at open of bar 1 (2000.3 incl. spread 0.2 + slip 0.1)
    ohlc = [[2000, 2000, 2000, 2000],
            [2000, 2010, 1999, 2009],   # high 2010 -> stop -> 2010 - 5 = 2005
            [2009, 2020, 2008, 2019],   # high 2020 -> stop -> 2015
            [2019, 2019, 2016, 2017],   # low 2016 > 2015: still open; stop unchanged
            [2017, 2018, 2012, 2013]]   # low 2012 <= 2015 -> stopped at 2015 - 0.3
    b = make_bars(ohlc)
    r = run_backtest(b, _trail_signals(len(ohlc), 5.0), exact_costs, account)
    t = r.trades.iloc[0]
    assert t.entry_price == pytest.approx(2000.3)
    assert t.exit_reason == "stop_loss"
    assert t.exit_time == b.index[4]
    assert t.exit_price == pytest.approx(2015 - 0.3)
    assert t.stop_price == pytest.approx(2015)


def test_trailing_stop_never_loosens_and_is_not_used_same_bar(exact_costs, account):
    ohlc = [[2000, 2000, 2000, 2000],
            [2000, 2003, 1999, 2002],   # trail 50 -> 1953 < initial stop 1990.3: keep 1990.3
            [2002, 2004, 1995, 2003],
            [2003, 2004, 2001, 2002]]
    b = make_bars(ohlc)
    r = run_backtest(b, _trail_signals(len(ohlc), 50.0), exact_costs, account)
    t = r.trades.iloc[0]
    assert t.exit_reason == "end_of_test"
    assert t.stop_price == pytest.approx(2000.3 - 10)
    # a huge intrabar high on the entry bar must not stop the trade on that same bar
    ohlc2 = [[2000, 2000, 2000, 2000],
             [2000, 2050, 1995, 2001],  # high 2050, trail 5 -> stop 2045 from NEXT bar
             [2001, 2002, 2000, 2001]]  # low 2000 <= 2045 -> gap through stop at open 2001
    r2 = run_backtest(make_bars(ohlc2), _trail_signals(3, 5.0), exact_costs, account)
    t2 = r2.trades.iloc[0]
    assert t2.exit_time == make_bars(ohlc2).index[2]
    assert t2.exit_price == pytest.approx(2001 - 0.3)  # gap fill at the open


def test_short_trailing_stop(exact_costs, account):
    ohlc = [[2000, 2000, 2000, 2000],
            [2000, 2001, 1990, 1991],   # entry short 1999.9; low 1990 -> stop 1995 (bid)
            [1991, 1996, 1989, 1995]]   # ask high 1996.2 >= 1995 -> stopped
    b = make_bars(ohlc)
    n = len(ohlc)
    z = np.zeros(n, bool)
    es = z.copy()
    es[0] = True
    s = Signals(z, es, z, z, np.full(n, 10.0), None, 0, np.full(n, 5.0))
    t = run_backtest(b, s, exact_costs, account).trades.iloc[0]
    assert t.entry_price == pytest.approx(1999.9)
    assert t.exit_reason == "stop_loss"
    assert t.exit_price == pytest.approx(1995 + 0.3)


def test_delayed_and_sliced_signals_keep_trailing():
    s = _trail_signals(6, 4.0)
    assert np.allclose(s.slice(2, 5).trail_dist, 4.0)
    d = s.delayed(1)
    assert np.isnan(d.trail_dist[0]) and np.allclose(d.trail_dist[1:], 4.0)
    with pytest.raises(ValueError):
        Signals(np.zeros(3, bool), np.zeros(3, bool), np.zeros(3, bool), np.zeros(3, bool),
                np.ones(3), None, 0, np.ones(2))
