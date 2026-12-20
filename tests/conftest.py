import numpy as np
import pandas as pd
import pytest

from goldlab.config import AccountConfig, CostModel
from goldlab.data.resample import add_time_features, load_timeframe
from goldlab.data.synthetic import generate_m1


def make_bars(ohlc, start="2024-01-08 10:00", freq="1h", spread=0.2):
    """Small hand-made bar frame (UTC) for exact engine tests."""
    ohlc = np.asarray(ohlc, dtype=float)
    idx = pd.date_range(start, periods=len(ohlc), freq=freq, tz="UTC", name="time")
    df = pd.DataFrame(ohlc, columns=["open", "high", "low", "close"], index=idx)
    df["spread_open"] = spread
    df["spread_avg"] = spread
    return add_time_features(df)


@pytest.fixture
def exact_costs():
    return CostModel(spread_floor=0.2, use_data_spread=False, commission_per_lot_side=3.5,
                     slippage_market=0.1, slippage_stop=0.3, swap_long_annual_pct=0.0,
                     swap_short_annual_pct=0.0)


@pytest.fixture
def account():
    return AccountConfig(initial_balance=500.0, risk_per_trade=0.01, max_risk_per_trade=0.03)


@pytest.fixture(scope="session")
def synth_m1():
    return generate_m1("2020-01-01", "2020-07-01", s0=1500.0, annual_vol=0.2, seed=3)


@pytest.fixture(scope="session")
def synth_h1(synth_m1):
    b = load_timeframe(synth_m1, "H1")
    b.attrs["tf"] = "H1"
    return b


@pytest.fixture(scope="session")
def synth_m15(synth_m1):
    b = load_timeframe(synth_m1, "M15")
    b.attrs["tf"] = "M15"
    return b
