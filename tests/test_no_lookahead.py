"""Look-ahead / data-leakage guards.

1. Truncation test: signals computed on bars[:k] must equal the first k
   signals computed on the full history, for every strategy and several
   parameter sets. Any use of future data breaks this equality.
2. The checker itself is validated on a deliberately leaky strategy.
3. Walk-forward grid results must not change when the hold-out data change.
"""
import numpy as np
import pandas as pd
import pytest

from goldlab.config import DEFAULT_CONFIG, LabConfig, ResearchConfig
from goldlab.engine.backtest import Signals
from goldlab.strategies import STRATEGIES, make_signals


def _same(a: Signals, b: Signals, k: int) -> bool:
    for name in ("entry_long", "entry_short", "exit_long", "exit_short"):
        if not np.array_equal(getattr(a, name)[:k], getattr(b, name)[:k]):
            return False
    for name in ("stop_dist", "tp_dist", "trail_dist"):
        x, y = getattr(a, name)[:k], getattr(b, name)[:k]
        if not np.allclose(x, y, equal_nan=True, rtol=1e-9, atol=1e-9):
            return False
    return True


def no_lookahead(fn, bars, cuts) -> bool:
    full = fn(bars)
    for k in cuts:
        part = bars.iloc[:k].copy()
        part.attrs = dict(bars.attrs)
        if not _same(fn(part), full, k):
            return False
    return True


CASES = []
for sid, spec in STRATEGIES.items():
    combos = spec.combos()
    for params in (combos[0], combos[-1], combos[len(combos) // 2]):
        CASES.append((sid, params))


@pytest.mark.parametrize("sid,params", CASES, ids=[f"{s}-{i % 3}" for i, (s, _) in enumerate(CASES)])
def test_strategy_has_no_lookahead(sid, params, synth_m15, synth_h1):
    bars = synth_m15 if "breakout" in sid and sid in ("london_breakout", "ny_breakout") else synth_h1
    n = len(bars)
    cuts = [n // 3, n // 2 + 7, (2 * n) // 3 + 13, n - 5]
    assert no_lookahead(lambda b: make_signals(sid, b, params), bars, cuts)


def test_checker_detects_a_leaky_strategy(synth_h1):
    def leaky(bars):
        c = bars["close"].to_numpy()
        nxt = np.r_[c[1:], np.nan]  # peeks at the NEXT close
        el = nxt > c
        es = nxt < c
        z = np.zeros(len(c), bool)
        return Signals(el, es, z, z, np.full(len(c), 5.0))
    n = len(synth_h1)
    assert not no_lookahead(leaky, synth_h1, [n // 2, n - 3])


def test_grid_ignores_holdout_data(synth_h1):
    """Corrupting every bar of the hold-out must leave walk-forward results unchanged."""
    from goldlab.research.pipeline import StrategyResearch
    rc = ResearchConfig(data_start="2020-01-01", dev_end="2020-05-01")
    cfg = LabConfig(research=rc)  # windows are replaced below by short hand-made ones
    bars = synth_h1
    corrupted = bars.copy()
    hold = corrupted.index >= pd.Timestamp("2020-05-01", tz="UTC")
    corrupted.loc[hold, ["open", "high", "low", "close"]] *= 3.0

    from goldlab.validation.splits import Window
    w = [Window("A", pd.Timestamp("2020-01-01", tz="UTC"), pd.Timestamp("2020-03-01", tz="UTC"),
                pd.Timestamp("2020-03-01", tz="UTC"), pd.Timestamp("2020-05-01", tz="UTC"))]
    fw = Window("FINAL", pd.Timestamp("2020-02-01", tz="UTC"), pd.Timestamp("2020-05-01", tz="UTC"), None, None)
    grids = []
    for b in (bars, corrupted):
        sr = StrategyResearch("ema_cross", "H1", b, cfg)
        sr.windows, sr.final_window = w, fw
        sr.combos = sr.combos[:4]
        grids.append(sr.evaluate_grid().drop(columns=["params"]))
    pd.testing.assert_frame_equal(grids[0], grids[1])
    assert len(grids[0]) > 0
