"""Resumable, rate-limit-friendly fetch of Dukascopy raw files.

    python scripts/fetch_dukascopy.py --what hourly   # BID+ASK hourly candles, one file per month
    python scripts/fetch_dukascopy.py --what minute   # BID minute candles, one file per day
Re-running continues where it stopped (files already on disk are skipped).
"""
from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from goldlab.config import RAW_DIR  # noqa: E402
from goldlab.data import dukascopy as dk  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--what", choices=["hourly", "minute", "minute_ask_recent"], required=True)
    ap.add_argument("--start", default="2016-01-01")
    ap.add_argument("--end", default=None)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--interval", type=float, default=2.0)
    a = ap.parse_args()
    start = dt.date.fromisoformat(a.start)
    end = dt.date.fromisoformat(a.end) if a.end else dt.datetime.now(dt.timezone.utc).date() - dt.timedelta(days=1)
    if a.what == "hourly":
        jobs = dk.hourly_jobs("XAUUSD", start, end, RAW_DIR)
    elif a.what == "minute":
        jobs = dk.minute_jobs("XAUUSD", start, end, RAW_DIR, sides=("BID",))
    else:  # ASK minutes for the current (incomplete) month, not yet in an hourly file
        jobs = dk.minute_jobs("XAUUSD", end.replace(day=1), end, RAW_DIR, sides=("BID", "ASK"))
    print(f"{a.what}: {len(jobs)} files in plan", flush=True)
    for attempt in range(3):
        st = dk.download_jobs(jobs, workers=a.workers, min_interval=a.interval)
        print(st, flush=True)
        if st["failed"] == 0:
            break


if __name__ == "__main__":
    main()
