import math

import numpy as np
import pandas as pd
import pytest

from goldlab.metrics import (compute_metrics, longest_losing_streak, max_drawdown, period_returns,
                             sharpe_sortino)


def test_max_drawdown_simple():
    eq = np.array([100, 120, 90, 130, 104.0])
    dd, usd = max_drawdown(eq)
    assert dd == pytest.approx(0.25)  # 120 -> 90
    assert usd == pytest.approx(30)


def test_max_drawdown_uses_intrabar_low():
    eq = np.array([100, 110, 105.0])
    low = np.array([100, 99, 88.0])  # intrabar dip after the 110 peak
    dd, _ = max_drawdown(eq, low)
    assert dd == pytest.approx((110 - 88) / 110)


def test_longest_losing_streak():
    assert longest_losing_streak(np.array([1, -1, -2, 3, -1, -1, -1, 0, -5])) == 3
    assert longest_losing_streak(np.array([1, 2])) == 0


def test_sharpe_sortino_known_values():
    r = np.array([0.01, -0.005, 0.02, -0.01, 0.0])
    s, so = sharpe_sortino(r)
    assert s == pytest.approx(r.mean() / r.std(ddof=1) * math.sqrt(252))
    assert so == pytest.approx(r.mean() / np.sqrt(np.mean(np.minimum(r, 0) ** 2)) * math.sqrt(252))


def test_period_returns_compound():
    idx = pd.to_datetime(["2020-06-30", "2020-12-31", "2021-06-30", "2021-12-31"])
    eq = pd.Series([110, 121, 100, 96.8], index=idx)
    yr = period_returns(eq, 100, "YE")
    assert yr.iloc[0] == pytest.approx(0.21)
    assert yr.iloc[1] == pytest.approx(96.8 / 121 - 1)


def test_compute_metrics_trade_stats():
    idx = pd.date_range("2024-01-02 10:00", periods=6, freq="1D", tz="UTC")
    equity = pd.DataFrame({"equity": [500, 510, 505, 495, 520, 515.0],
                           "equity_low": [500, 505, 500, 490, 495, 515.0],
                           "position": [0, 1, 1, 0, 1, 0]}, index=idx)
    trades = pd.DataFrame({"pnl": [10.0, -5.0, -10.0, 25.0, -5.0],
                           "r_multiple": [1.0, -0.5, -1.0, 2.5, -0.5],
                           "direction": [1, -1, 1, 1, -1], "bars_held": [1, 2, 1, 3, 1],
                           "commission": 0.07, "swap": 0.0, "spread_cost": 0.3,
                           "slippage_cost": 0.1, "exit_reason": "signal"})
    m = compute_metrics(equity, trades, 500.0)
    assert m["trades"] == 5
    assert m["win_rate_pct"] == pytest.approx(40)
    assert m["profit_factor"] == pytest.approx(35 / 20)
    assert m["net_profit"] == pytest.approx(15)
    assert m["longest_losing_streak"] == 2
    assert m["expectancy_r"] == pytest.approx(0.3)
    assert m["long_trades"] == 3 and m["short_trades"] == 2
    assert m["max_drawdown_pct"] == pytest.approx((510 - 490) / 510 * 100)
