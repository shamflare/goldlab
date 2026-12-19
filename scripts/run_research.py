"""Run the research protocol.

    python scripts/run_research.py --source real
    python scripts/run_research.py --source synthetic --tfs M15 H1 H4 D1
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from goldlab.config import DEFAULT_CONFIG  # noqa: E402
from goldlab.research.runner import run_all  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["real", "synthetic"], required=True)
    ap.add_argument("--strategies", nargs="*", default=None)
    ap.add_argument("--tfs", nargs="*", default=None)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    lb, meta = run_all(args.source == "synthetic", args.strategies, args.tfs, args.workers, DEFAULT_CONFIG)
    print(f"done: {meta['completed']}/{meta['jobs']} jobs in {meta['runtime_sec']}s, errors={list(meta['errors'])}")
    if len(lb):
        cols = ["strategy", "timeframe", "oos_net_profit", "oos_pf", "oos_max_dd_pct", "oos_trades",
                "hold_net_profit", "status"]
        print(lb[cols].to_string())


if __name__ == "__main__":
    main()
