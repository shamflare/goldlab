"""Monte Carlo analysis on a sequence of trade returns (fraction of equity).

Because position size is a fixed fraction of current equity, a trade's
return relative to the equity at entry is (approximately) independent of the
account size, so paths can be rebuilt by compounding resampled returns.
"""
from __future__ import annotations

import numpy as np


def _paths_stats(rets: np.ndarray, initial: float, ruin_dd: float) -> dict:
    """rets: (n_sims, n_trades) matrix of per-trade returns."""
    eq = initial * np.cumprod(1.0 + rets, axis=1)
    eq = np.concatenate([np.full((eq.shape[0], 1), initial), eq], axis=1)
    peak = np.maximum.accumulate(eq, axis=1)
    dd = 1.0 - eq / peak
    max_dd = dd.max(axis=1)
    final = eq[:, -1]
    q = [5, 25, 50, 75, 95]
    return {
        "n_sims": int(rets.shape[0]),
        "n_trades": int(rets.shape[1]),
        "final_equity": {str(p): float(v) for p, v in zip(q, np.percentile(final, q))},
        "net_return_pct": {str(p): float(v) for p, v in zip(q, (np.percentile(final, q) / initial - 1) * 100)},
        "max_dd_pct": {str(p): float(v) for p, v in zip(q, np.percentile(max_dd * 100, q))},
        "prob_loss": float(np.mean(final < initial)),
        "risk_of_ruin": float(np.mean(max_dd >= ruin_dd)),
        "prob_dd_over_20": float(np.mean(max_dd >= 0.20)),
        "prob_dd_over_30": float(np.mean(max_dd >= 0.30)),
        "hist_final_return_pct": _hist((final / initial - 1) * 100),
        "hist_max_dd_pct": _hist(max_dd * 100),
    }


def _hist(x: np.ndarray, bins: int = 40) -> dict:
    lo, hi = float(np.min(x)), float(np.max(x))
    if hi - lo < 1e-6:
        lo, hi = lo - 0.5, hi + 0.5
    counts, edges = np.histogram(x, bins=bins, range=(lo, hi))
    return {"counts": counts.tolist(), "edges": [float(e) for e in edges]}


def monte_carlo(trade_returns, initial: float = 500.0, n_sims: int = 3000, seed: int = 0,
                ruin_dd: float = 0.5, horizon: int | None = None) -> dict:
    """Three experiments:
    bootstrap - resample trades with replacement (uncertainty of the edge);
    shuffle   - random order of the same trades (sequence / drawdown risk);
    skip10    - bootstrap after randomly missing 10% of the trades
                (execution failures / missed signals).
    """
    r = np.asarray(trade_returns, dtype=float)
    r = r[np.isfinite(r)]
    out = {"input_trades": int(r.size)}
    if r.size < 5:
        out["note"] = "not enough trades for Monte Carlo"
        return out
    rng = np.random.default_rng(seed)
    n = horizon or r.size
    boot = r[rng.integers(0, r.size, size=(n_sims, n))]
    out["bootstrap"] = _paths_stats(boot, initial, ruin_dd)
    shuf = np.stack([rng.permutation(r) for _ in range(min(n_sims, 2000))])
    out["shuffle"] = _paths_stats(shuf, initial, ruin_dd)
    keep = rng.random((n_sims, n)) >= 0.10
    skip = np.where(keep, boot, 0.0)
    out["skip10"] = _paths_stats(skip, initial, ruin_dd)
    out["risk_of_ruin"] = out["bootstrap"]["risk_of_ruin"]
    out["ruin_definition"] = f"max drawdown >= {ruin_dd:.0%} within {n} trades"
    return out
