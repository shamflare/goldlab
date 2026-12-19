"""Exact, hand-computed checks of the execution and cost model."""
import numpy as np
import pandas as pd
import pytest

from goldlab.config import AccountConfig, CostModel
from goldlab.engine.backtest import Signals, run_backtest
from tests.conftest import make_bars


def sig(n, el=(), es=(), xl=(), xs=(), stop=10.0, tp=None, max_bars=0):
    a = np.zeros(n, bool)
    E_L, E_S, X_L, X_S = a.copy(), a.copy(), a.copy(), a.copy()
    E_L[list(el)] = True
    E_S[list(es)] = True
    X_L[list(xl)] = True
    X_S[list(xs)] = True
    tpa = None if tp is None else np.full(n, float(tp))
    return Signals(E_L, E_S, X_L, X_S, np.full(n, float(stop)), tpa, max_bars)


BASE = [[2000, 2001, 1999, 2000], [2001, 2005, 2000, 2004], [2006, 2007, 2005, 2006],
        [2006, 2007, 2005, 2006]]


def test_long_trade_exact(exact_costs, account):
    bars = make_bars(BASE)
    r = run_backtest(bars, sig(4, el=[0], xl=[1]), exact_costs, account)
    t = r.trades.iloc[0]
    # fill at next open + spread + slippage
    assert t.entry_price == pytest.approx(2001.0 + 0.2 + 0.1)
    assert t.stop_price == pytest.approx(2001.3 - 10)
    # 1% of 500 = $5 < min-lot risk ($10 = 2%) <= 3% cap -> min lot 0.01
    assert t.lots == pytest.approx(0.01)
    assert t.exit_price == pytest.approx(2006.0 - 0.1)
    assert t.commission == pytest.approx(0.07)
    assert t.pnl == pytest.approx((2005.9 - 2001.3) * 1.0 - 0.07)
    assert r.final_equity == pytest.approx(500 + 4.6 - 0.07)
    assert t.entry_time == bars.index[1] and t.exit_time == bars.index[2]


def test_short_trade_pays_spread_on_exit(exact_costs, account):
    bars = make_bars([[2000, 2001, 1999, 2000], [2000, 2001, 1995, 1996], [1990, 1992, 1989, 1991],
                      [1990, 1992, 1989, 1991]])
    r = run_backtest(bars, sig(4, es=[0], xs=[1]), exact_costs, account)
    t = r.trades.iloc[0]
    assert t.entry_price == pytest.approx(2000 - 0.1)
    assert t.exit_price == pytest.approx(1990 + 0.2 + 0.1)
    assert t.pnl == pytest.approx((1999.9 - 1990.3) * 1.0 - 0.07)


def test_position_sizing_rounds_down(exact_costs):
    acc = AccountConfig(initial_balance=500, risk_per_trade=0.05, max_risk_per_trade=0.1)
    r = run_backtest(make_bars(BASE), sig(4, el=[0], xl=[1]), exact_costs, acc)
    # 25 / (10 * 100) = 0.025 -> 0.02 lots (never rounded up)
    assert r.trades.iloc[0].lots == pytest.approx(0.02)


def test_min_lot_trade_skipped_when_too_risky(exact_costs):
    acc = AccountConfig(initial_balance=500, risk_per_trade=0.01, max_risk_per_trade=0.03)
    # stop 20 -> min lot risk = $20 = 4% > 3% cap -> skipped
    r = run_backtest(make_bars(BASE), sig(4, el=[0], xl=[1], stop=20.0), exact_costs, acc)
    assert len(r.trades) == 0
    assert r.skipped_trades == 1
    assert r.final_equity == pytest.approx(500)


def test_fractional_mode_uses_exact_size(exact_costs):
    acc = AccountConfig(initial_balance=500, risk_per_trade=0.01, fractional_lots=True)
    r = run_backtest(make_bars(BASE), sig(4, el=[0], xl=[1]), exact_costs, acc)
    assert r.trades.iloc[0].lots == pytest.approx(0.005)
    assert r.trades.iloc[0].risk_amount == pytest.approx(5.0)


def test_stop_loss_intrabar_with_slippage(exact_costs, account):
    bars = make_bars([[2000, 2001, 1999, 2000], [2001, 2005, 2000, 2004], [2000, 2003, 1990, 1995],
                      [1995, 1996, 1994, 1995]])
    r = run_backtest(bars, sig(4, el=[0]), exact_costs, account)
    t = r.trades.iloc[0]
    assert t.exit_reason == "stop_loss"
    assert t.exit_price == pytest.approx(1991.3 - 0.3)
    assert t.pnl == pytest.approx((1991.0 - 2001.3) - 0.07)


def test_stop_assumed_before_target_in_same_bar(exact_costs, account):
    bars = make_bars([[2000, 2001, 1999, 2000], [2001, 2005, 2000, 2004], [2004, 2010, 1990, 2008],
                      [2008, 2009, 2007, 2008]])
    r = run_backtest(bars, sig(4, el=[0], tp=5.0), exact_costs, account)
    assert r.trades.iloc[0].exit_reason == "stop_loss"


def test_take_profit(exact_costs, account):
    bars = make_bars([[2000, 2001, 1999, 2000], [2001, 2005, 2000, 2004], [2004, 2007, 1999, 2005],
                      [2005, 2006, 2004, 2005]])
    r = run_backtest(bars, sig(4, el=[0], tp=5.0), exact_costs, account)
    t = r.trades.iloc[0]
    assert t.exit_reason == "take_profit"
    assert t.exit_price == pytest.approx(2006.3)
    assert t.pnl == pytest.approx(5.0 - 0.07)


def test_gap_through_stop_fills_at_open(exact_costs, account):
    bars = make_bars([[2000, 2001, 1999, 2000], [2001, 2005, 2000, 2004], [1985, 1987, 1980, 1986],
                      [1986, 1987, 1985, 1986]])
    r = run_backtest(bars, sig(4, el=[0]), exact_costs, account)
    t = r.trades.iloc[0]
    assert t.exit_reason == "stop_loss"
    assert t.exit_price == pytest.approx(1985 - 0.3)  # worse than the stop price


def test_short_stop_triggers_on_ask(exact_costs, account):
    # short filled at 1999.9, stop at 2009.9; bid high 2009.8 + spread 0.2 = ask 2010 >= stop
    bars = make_bars([[2000, 2001, 1999, 2000], [2000, 2001, 1998, 2000], [2000, 2009.8, 1999, 2005],
                      [2005, 2006, 2004, 2005]])
    r = run_backtest(bars, sig(4, es=[0]), exact_costs, account)
    t = r.trades.iloc[0]
    assert t.exit_reason == "stop_loss"
    assert t.exit_price == pytest.approx(2009.9 + 0.3)


@pytest.mark.parametrize("start,mult", [("2024-01-08 20:00", 1.0), ("2024-01-10 20:00", 3.0)])
def test_swap_charged_on_rollover(start, mult, account):
    costs = CostModel(spread_floor=0.2, use_data_spread=False, commission_per_lot_side=0.0,
                      slippage_market=0.0, slippage_stop=0.0, swap_long_annual_pct=-3.6,
                      swap_short_annual_pct=0.0)
    # 20:00, 21:00 UTC then 23:00 UTC (winter: server midnight = 22:00 UTC)
    idx = pd.DatetimeIndex([pd.Timestamp(start, tz="UTC") + pd.Timedelta(hours=h) for h in (0, 1, 3, 4)])
    from goldlab.data.resample import add_time_features
    df = pd.DataFrame([[2000, 2001, 1999, 2000]] * 4, columns=["open", "high", "low", "close"], index=idx)
    bars = add_time_features(df)
    assert list(bars["rollover_mult"]) == [0, 0, mult, 0]
    r = run_backtest(bars, sig(4, el=[0], xl=[2]), costs, account)
    t = r.trades.iloc[0]
    expected = 0.01 * 100 * 2000 * (-0.036 / 360) * mult
    assert t.swap == pytest.approx(expected)
    assert r.final_equity == pytest.approx(500 + (2000 - 2000.2) * 1 + expected)


def test_single_position_no_pyramiding(exact_costs, account):
    bars = make_bars(BASE * 3)
    n = len(bars)
    r = run_backtest(bars, sig(n, el=range(n), stop=5.0), exact_costs, account)
    assert len(r.trades) == 1  # repeated buy signals never add to the position
    assert set(np.unique(r.equity["position"])) <= {0, 1}


def test_reversal_closes_then_opens(exact_costs, account):
    bars = make_bars(BASE)
    r = run_backtest(bars, sig(4, el=[0], es=[1], stop=5.0), exact_costs, account)
    assert list(r.trades["direction"]) == [1, -1]
    assert r.trades.iloc[0].exit_bar == r.trades.iloc[1].entry_bar == 2


def test_time_exit(exact_costs, account):
    bars = make_bars(BASE * 2)
    r = run_backtest(bars, sig(8, el=[0], max_bars=2, stop=20.0),
                     exact_costs, AccountConfig(max_risk_per_trade=0.05))
    t = r.trades.iloc[0]
    assert t.exit_reason == "time" and t.bars_held == 2


def test_pnl_reconciles_with_equity(synth_h1):
    rng = np.random.default_rng(0)
    n = len(synth_h1)
    s = Signals(rng.random(n) < 0.03, rng.random(n) < 0.03, rng.random(n) < 0.02,
                rng.random(n) < 0.02, np.full(n, 8.0), np.full(n, 12.0), 30)
    r = run_backtest(synth_h1, s)
    assert r.trades["pnl"].sum() == pytest.approx(r.final_equity - r.initial_balance, abs=1e-6)
    assert len(r.trades) > 20


def test_no_martingale_size_never_exceeds_risk_budget(synth_h1):
    """Risk per trade is bounded by the fixed fraction of CURRENT equity; it
    never grows to recover losses."""
    rng = np.random.default_rng(1)
    n = len(synth_h1)
    stops = rng.uniform(2, 12, n)
    s = Signals(rng.random(n) < 0.05, rng.random(n) < 0.05, np.zeros(n, bool), np.zeros(n, bool),
                stops, None, 20)
    acc = AccountConfig(initial_balance=500, risk_per_trade=0.01, max_risk_per_trade=0.03)
    r = run_backtest(synth_h1, s, account=acc)
    t = r.trades
    assert len(t) > 20
    assert (t["risk_amount"] <= t["equity_at_entry"] * acc.max_risk_per_trade + 1e-9).all()
    over_budget = t["risk_amount"] > t["equity_at_entry"] * acc.risk_per_trade + 1e-9
    assert (t.loc[over_budget, "lots"] == 0.01).all()  # only the unavoidable minimum lot
    # after a losing trade the next size is not larger unless equity grew
    for prev, cur in zip(t.iloc[:-1].itertuples(), t.iloc[1:].itertuples()):
        if prev.pnl < 0 and cur.equity_at_entry <= prev.equity_at_entry:
            assert cur.risk_amount <= max(prev.equity_at_entry * acc.risk_per_trade,
                                          cur.equity_at_entry * acc.max_risk_per_trade) + 1e-9


def test_delayed_signals_shift():
    s = sig(5, el=[1], stop=3.0)
    d = s.delayed(1)
    assert list(np.where(d.entry_long)[0]) == [2]
    assert np.isnan(d.stop_dist[0]) and d.stop_dist[2] == 3.0


def test_stop_out_before_far_stop_loss():
    costs = CostModel(spread_floor=0.0, use_data_spread=False, commission_per_lot_side=0,
                      slippage_market=0, slippage_stop=0, swap_long_annual_pct=0, swap_short_annual_pct=0)
    # risking 100% with fractional lots: 500 / (50 * 100) = 0.1 lot, margin = $200
    acc = AccountConfig(initial_balance=500, leverage=100, risk_per_trade=1.0, max_risk_per_trade=1.0,
                        stop_out_level=0.5, fractional_lots=True)
    bars = make_bars([[2000, 2000, 2000, 2000], [2000, 2000, 2000, 2000], [2000, 2000, 1800, 1850],
                      [1850, 1850, 1850, 1850]])
    r = run_backtest(bars, sig(4, el=[0], stop=50.0), costs, acc)
    t = r.trades.iloc[0]
    # equity hits 50% of margin ($100) at 2000 - (500 - 100) / 10 = 1960, before the 1950 stop
    assert t.exit_reason == "stop_out"
    assert t.exit_price == pytest.approx(1960.0)
    assert r.final_equity == pytest.approx(100.0)


def test_trade_buffer_handles_one_trade_per_bar(exact_costs):
    """Regression: a strategy reversing on every bar must not overflow the trade buffer."""
    bars = make_bars(BASE * 50)
    n = len(bars)
    acc = AccountConfig(max_risk_per_trade=0.05)
    r = run_backtest(bars, sig(n, el=range(0, n, 2), es=range(1, n, 2), stop=5.0), exact_costs, acc)
    assert len(r.trades) >= n - 3
    assert r.trades["pnl"].sum() == pytest.approx(r.final_equity - 500)
