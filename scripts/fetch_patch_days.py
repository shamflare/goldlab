"""Fetch Dukascopy BID minute files for the days on which HistData lacks
hours that Dukascopy has (list produced by build_data.py), most-affected first."""
from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from goldlab.config import RAW_DIR, REAL_RESULTS_DIR  # noqa: E402
from goldlab.data import dukascopy as dk  # noqa: E402


def main():
    rep = json.loads((REAL_RESULTS_DIR / "data_quality.json").read_text())
    days = rep["patch"]["days_missing_hours"]  # {date: n_missing_hours}
    order = sorted(days, key=lambda d: (-days[d], d))
    jobs = [(dk.day_url("XAUUSD", dt.date.fromisoformat(d), "BID"),
             dk.raw_path(RAW_DIR, "XAUUSD", dt.date.fromisoformat(d), "BID")) for d in order]
    print(f"patch days: {len(jobs)}", flush=True)
    print(dk.download_jobs(jobs, workers=1, min_interval=3), flush=True)


if __name__ == "__main__":
    main()
