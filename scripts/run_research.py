"""Run the research protocol.

    python scripts/run_research.py --source real                       # round 1 (lab cost estimate)
    python scripts/run_research.py --source real --broker equiti_sc_standard
    python scripts/run_research.py --source synthetic --broker equiti_sc_standard
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from goldlab.brokers import PROFILES  # noqa: E402
from goldlab.config import DEFAULT_CONFIG, RESULTS_DIR  # noqa: E402
from goldlab.data.store import spread_reference  # noqa: E402
from goldlab.research.runner import run_all  # noqa: E402
from goldlab.strategies import STRATEGIES  # noqa: E402

OUT_SUFFIX = {"lab_estimate": "", "equiti_sc_standard": "_equiti"}


def build_config(broker_id: str, synthetic: bool):
    prof = PROFILES[broker_id]
    if broker_id == "lab_estimate":
        return DEFAULT_CONFIG, prof
    cfg = replace(DEFAULT_CONFIG, costs=prof.cost_model(spread_reference(synthetic)),
                  account=prof.account(DEFAULT_CONFIG.account))
    return cfg, prof


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["real", "synthetic"], required=True)
    ap.add_argument("--broker", choices=list(PROFILES), default="lab_estimate")
    ap.add_argument("--strategies", nargs="*", default=None)
    ap.add_argument("--tfs", nargs="*", default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    synthetic = args.source == "synthetic"
    cfg, prof = build_config(args.broker, synthetic)
    out = Path(args.out) if args.out else RESULTS_DIR / f"{args.source}{OUT_SUFFIX.get(args.broker, '_' + args.broker)}"
    strategies = args.strategies or list(STRATEGIES)
    extra = {
        "broker": prof.to_dict(),
        "research_round": 1 if args.broker == "lab_estimate" else 2,
        "strategies_by_round": {str(r): [s for s in strategies if STRATEGIES[s].round == r] for r in (1, 2)},
    }
    lb, meta = run_all(synthetic, strategies, args.tfs, args.workers, cfg, out, extra)
    print(f"done: {meta['completed']}/{meta['jobs']} jobs in {meta['runtime_sec']}s -> {out}, "
          f"errors={list(meta['errors'])}")
    if len(lb):
        cols = ["strategy", "timeframe", "oos_net_profit", "oos_pf", "oos_max_dd_pct", "oos_trades",
                "frac_oos_net_pct", "frac_oos_pf", "frac_dsr", "status", "frac_status"]
        print(lb[cols].to_string())


if __name__ == "__main__":
    main()
