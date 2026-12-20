"""Pre-defined diagnostic: equal-weight basket of ALL trend-family strategies
per timeframe (no performance-based selection), fractional mode, built from
their walk-forward OOS daily equity curves (2019-2024). Each basket counts as
one more trial in the Deflated Sharpe ratio.

    python scripts/ensemble_check.py results/real_equiti [results/synthetic_equiti ...]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from goldlab.metrics import sharpe_sortino  # noqa: E402
from goldlab.research.pipeline import _clean  # noqa: E402
from goldlab.strategies import STRATEGIES  # noqa: E402
from goldlab.validation.multiple_testing import deflated_sharpe  # noqa: E402
from scipy.stats import kurtosis, skew  # noqa: E402

TREND = [s for s, sp in STRATEGIES.items() if sp.family == "trend"]


def basket(run_dir: Path, tf: str, mode: str = "fractional"):
    rets = {}
    for sid in TREND:
        f = run_dir / "runs" / f"{sid}__{tf}" / f"equity_oos_{mode}.parquet"
        if f.exists():
            e = pd.read_parquet(f)["equity"]
            rets[sid] = e.pct_change().fillna(e.iloc[0] / 500.0 - 1)
    if not rets:
        return None
    r = pd.DataFrame(rets).fillna(0.0).mean(axis=1)  # equal weight, rebalanced daily
    eq = 500 * (1 + r).cumprod()
    dd = float((1 - eq / eq.cummax()).max() * 100)
    sr, so = sharpe_sortino(r.to_numpy())
    years = eq.groupby(eq.index.year).last()
    prev = np.r_[500.0, years.to_numpy()[:-1]]
    yr = dict(zip(years.index.astype(str), np.round((years.to_numpy() / prev - 1) * 100, 2)))
    return {"members": list(rets), "net_pct": float((eq.iloc[-1] / 500 - 1) * 100), "max_dd_pct": dd,
            "sharpe": sr, "sortino": so, "yearly_pct": yr,
            "daily": {"sr": float(r.mean() / r.std()) if r.std() > 0 else np.nan, "T": int(len(r)),
                      "skew": float(skew(r)), "kurt": float(kurtosis(r, fisher=False))}}


def main():
    for arg in sys.argv[1:]:
        d = Path(arg)
        n_pairs = len(pd.read_parquet(d / "leaderboard.parquet"))
        out = {}
        tfs = ["H1", "H4", "D1"]
        n_trials = n_pairs + len(tfs)
        for tf in tfs:
            b = basket(d, tf)
            if b is None:
                continue
            st = b["daily"]
            b["deflated_sharpe"] = deflated_sharpe(st["sr"], st["T"], st["skew"], st["kurt"], n_trials)
            b["n_trials"] = n_trials
            out[tf] = b
            print(f"{d.name:18s} {tf}: members={len(b['members'])} net={b['net_pct']:+.1f}% "
                  f"DD={b['max_dd_pct']:.1f}% Sharpe={b['sharpe']:.2f} DSR={b['deflated_sharpe']:.3f} "
                  f"years={b['yearly_pct']}")
        (d / "ensemble_check.json").write_text(json.dumps(_clean(out), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
