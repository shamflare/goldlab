"""Engine validation experiments on SYNTHETIC data (no market data involved).

Writes results/synthetic/engine_validation.json. These numbers say whether
the ENGINE behaves correctly; they say nothing about gold or any strategy's
real performance.
"""
from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from goldlab.config import DEFAULT_CONFIG, SYNTHETIC_RESULTS_DIR  # noqa: E402
from goldlab.data.resample import load_timeframe  # noqa: E402
from goldlab.data.synthetic import generate_m1  # noqa: E402
from goldlab.engine.backtest import Signals, run_backtest  # noqa: E402
from goldlab.metrics import result_metrics  # noqa: E402
from goldlab.research.pipeline import _clean  # noqa: E402
from goldlab.strategies import make_signals  # noqa: E402


def cost_drag_experiment(bars):
    """Random entries on a driftless random walk: the average result per trade
    must equal minus the average cost per trade (within statistical error)."""
    n = len(bars)
    rng = np.random.default_rng(123)
    el = rng.random(n) < 0.02
    es = (rng.random(n) < 0.02) & ~el
    z = np.zeros(n, bool)
    stop = np.full(n, 10.0)
    sig = Signals(el, es, z, z, stop, np.full(n, 10.0), 48)
    acct = replace(DEFAULT_CONFIG.account, fractional_lots=True)
    r = run_backtest(bars, sig, DEFAULT_CONFIG.costs, acct)
    t = r.trades
    cost = (t["spread_cost"] + t["slippage_cost"] + t["commission"] - t["swap"]) / t["risk_amount"]
    gross_r = t["r_multiple"] + cost
    se = gross_r.std(ddof=1) / np.sqrt(len(t))
    return {
        "trades": int(len(t)),
        "mean_net_r": float(t["r_multiple"].mean()),
        "mean_cost_r": float(cost.mean()),
        "mean_gross_r": float(gross_r.mean()),
        "gross_r_std_error": float(se),
        "gross_r_within_3se_of_zero": bool(abs(gross_r.mean()) <= 3 * se),
        "interpretation": "On a driftless random walk the gross edge is ~0 and the net result equals minus costs.",
    }


def positive_control():
    """A real (injected) trend must be detected: +40%/yr drift."""
    m1 = generate_m1("2018-01-01", "2021-01-01", s0=1300, annual_vol=0.15, drift_annual=0.40, seed=99)
    out = {}
    for tf in ("H1", "H4"):
        b = load_timeframe(m1, tf)
        b.attrs["tf"] = tf
        for sid, p in [("ema_cross", dict(fast=20, slow=0, atr_mult=3.0, side="long")),
                       ("donchian", dict(entry_n=40, exit_ratio=0.5, atr_mult=3.0, side="long"))]:
            acct = replace(DEFAULT_CONFIG.account, fractional_lots=True)
            r = run_backtest(b, make_signals(sid, b, p), DEFAULT_CONFIG.costs, acct)
            m = result_metrics(r)
            out[f"{sid}_{tf}"] = {k: m[k] for k in ("net_profit_pct", "profit_factor", "trades")}
    out["interpretation"] = "With a strong injected uptrend, trend-following longs must be profitable."
    return out


def lookahead_demo(bars):
    c = bars["close"].to_numpy()
    nxt = np.r_[c[1:], c[-1]]
    n = len(c)
    z = np.zeros(n, bool)
    leaky = Signals(nxt > c + 0.5, nxt < c - 0.5, z, z, np.full(n, 10.0), None, 1)
    acct = replace(DEFAULT_CONFIG.account, fractional_lots=True)
    m = result_metrics(run_backtest(bars, leaky, DEFAULT_CONFIG.costs, acct))
    from tests.test_no_lookahead import no_lookahead  # same checker as the unit tests
    detected = not no_lookahead(lambda b: _leaky(b), bars, [n // 2, n - 3])
    return {"leaky_net_profit_pct": m["net_profit_pct"], "leaky_win_rate_pct": m["win_rate_pct"],
            "detected_by_truncation_test": detected,
            "interpretation": "A strategy that peeks one bar ahead looks spectacular; the truncation test flags it."}


def _leaky(b):
    c = b["close"].to_numpy()
    nxt = np.r_[c[1:], np.nan]
    z = np.zeros(len(c), bool)
    return Signals(nxt > c, nxt < c, z, z, np.full(len(c), 10.0))


def protocol_false_positive_rate():
    p = SYNTHETIC_RESULTS_DIR / "leaderboard.parquet"
    if not p.exists():
        return {"note": "run scripts/run_research.py --source synthetic first"}
    lb = pd.read_parquet(p)
    out = {"pairs_tested": int(len(lb))}
    for prefix, name in (("", "account"), ("frac_", "fractional")):
        st = lb[f"{prefix}status"].value_counts().to_dict()
        out[name] = {
            "status_counts": {str(k): int(v) for k, v in st.items()},
            "candidates_on_pure_noise": int(st.get("candidate", 0)),
            "dev_pass_on_pure_noise": int(lb[f"{prefix}dev_pass"].sum()),
            "mean_oos_net_pct": float(lb[f"{prefix}oos_net_pct"].mean()),
        }
    out["interpretation"] = ("Every strategy/timeframe was put through the full protocol on random-walk data "
                             "with no edge. Any 'candidate' here would be a false positive.")
    return out


def main():
    m1 = generate_m1("2019-01-01", "2022-01-01", s0=1500, annual_vol=0.16, drift_annual=0.0, seed=5)
    h1 = load_timeframe(m1, "H1")
    h1.attrs["tf"] = "H1"
    res = {
        "WARNING": "SYNTHETIC DATA - engine validation only, not trading performance",
        "cost_drag_random_walk": cost_drag_experiment(h1),
        "positive_control_injected_trend": positive_control(),
        "lookahead_demo": lookahead_demo(h1),
        "protocol_false_positive_rate": protocol_false_positive_rate(),
    }
    SYNTHETIC_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    p = SYNTHETIC_RESULTS_DIR / "engine_validation.json"
    p.write_text(json.dumps(_clean(res), ensure_ascii=False, indent=1))
    print(json.dumps(_clean(res), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
