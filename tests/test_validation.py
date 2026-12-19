import numpy as np
import pandas as pd
import pytest

from goldlab.config import (DEFAULT_CONFIG, REAL_RESULTS_DIR, SYNTHETIC_RESULTS_DIR, ResearchConfig)
from goldlab.data.store import m1_path, tf_path
from goldlab.validation.montecarlo import monte_carlo
from goldlab.validation.splits import final_selection_window, walk_forward_windows
from goldlab.validation.stress import SCENARIOS, most_volatile_months, period_performance


def test_walk_forward_windows_are_disjoint_and_before_holdout():
    rc = DEFAULT_CONFIG.research
    ws = walk_forward_windows(rc)
    dev_end = pd.Timestamp(rc.dev_end, tz="UTC")
    assert len(ws) == 6
    for w in ws:
        assert w.is_end == w.oos_start  # OOS immediately follows IS
        assert w.oos_end <= dev_end  # hold-out never touched
        assert (w.is_end - w.is_start).days >= 365 * rc.is_years - 1
    for a, b in zip(ws[:-1], ws[1:]):
        assert a.oos_end == b.oos_start  # contiguous OOS chain
    f = final_selection_window(rc)
    assert f.is_end == dev_end and f.oos_start is None


def test_monte_carlo_basic_properties():
    rng = np.random.default_rng(0)
    r = rng.normal(0.002, 0.01, 200)
    a = monte_carlo(r, n_sims=500, seed=1)
    b = monte_carlo(r, n_sims=500, seed=1)
    assert a["bootstrap"]["max_dd_pct"] == b["bootstrap"]["max_dd_pct"]  # reproducible
    assert 0 <= a["risk_of_ruin"] <= 1
    # shuffling keeps the final equity (same trades, other order)
    vals = a["shuffle"]["final_equity"]
    assert max(vals.values()) == pytest.approx(min(vals.values()))
    winners = monte_carlo(np.full(50, 0.01), n_sims=200)
    assert winners["risk_of_ruin"] == 0 and winners["bootstrap"]["prob_loss"] == 0
    losers = monte_carlo(np.full(80, -0.01), n_sims=200)
    assert losers["bootstrap"]["prob_loss"] == 1 and losers["risk_of_ruin"] == 1


def test_monte_carlo_needs_trades():
    assert "note" in monte_carlo([0.01, 0.02])


def test_stress_helpers():
    assert "combined" in SCENARIOS and SCENARIOS["delay_1bar"][1] == 1
    idx = pd.bdate_range("2020-01-01", "2020-12-31")
    rng = np.random.default_rng(2)
    vol = np.where(idx.month == 3, 0.05, 0.005)
    close = pd.Series(1500 * np.exp(np.cumsum(rng.normal(0, vol))), index=idx)
    assert most_volatile_months(close, 1) == ["2020-03"]
    eq = pd.Series(np.linspace(100, 200, len(idx)), index=idx.tz_localize("UTC"))
    perf = period_performance(eq, ["2020-06"])
    assert perf["2020-06"] > 0


def test_real_and_synthetic_storage_are_separate():
    assert m1_path(True) != m1_path(False)
    assert tf_path("H1", True).parent != tf_path("H1", False).parent
    assert REAL_RESULTS_DIR != SYNTHETIC_RESULTS_DIR
    assert "synthetic" in str(SYNTHETIC_RESULTS_DIR)


def test_deflated_sharpe_penalises_many_trials():
    from goldlab.validation.multiple_testing import deflated_sharpe, expected_max_sharpe, probabilistic_sharpe
    sr, T = 0.76 / np.sqrt(252), 1500  # annual Sharpe 0.76 over ~6 years of daily data
    psr = probabilistic_sharpe(sr, T, 0.0, 3.0)
    assert psr > 0.95  # looks significant as a single test
    assert deflated_sharpe(sr, T, 0.0, 3.0, 56) < 0.5  # but not after 56 trials
    assert expected_max_sharpe(1, T) == 0.0
    assert expected_max_sharpe(100, T) > expected_max_sharpe(10, T) > 0
    strong = 2.5 / np.sqrt(252)
    assert deflated_sharpe(strong, T, 0.0, 3.0, 56) > 0.95
