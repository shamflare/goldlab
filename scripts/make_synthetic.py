"""Generate SYNTHETIC data (engine validation only - never performance results)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from goldlab.config import TIMEFRAMES  # noqa: E402
from goldlab.data.store import build_all_timeframes, save_m1  # noqa: E402
from goldlab.data.synthetic import generate_m1  # noqa: E402


def main():
    m1 = generate_m1("2016-01-01", "2026-12-01", s0=1100.0, annual_vol=0.16, drift_annual=0.0, seed=2016)
    save_m1(m1, synthetic=True)
    build_all_timeframes(m1, TIMEFRAMES, synthetic=True)
    print(f"synthetic M1 rows: {len(m1):,} saved under data/synthetic/")


if __name__ == "__main__":
    main()
