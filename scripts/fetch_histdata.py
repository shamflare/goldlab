"""Fetch HistData.com XAUUSD 1-minute ASCII files: yearly zips for complete
years, monthly zips for the current year. Resumable (existing zips skipped)."""
from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from goldlab.config import RAW_DIR  # noqa: E402
from goldlab.data import histdata as hd  # noqa: E402


def main(start_year: int = 2016):
    import requests

    s = requests.Session()
    today = dt.datetime.now(dt.timezone.utc).date()
    for y in range(start_year, today.year):
        p = hd.download("XAUUSD", y, None, RAW_DIR, s)
        print(y, p.name if p else "not available", flush=True)
    for m in range(1, today.month + 1):
        p = hd.download("XAUUSD", today.year, m, RAW_DIR, s)
        print(f"{today.year}-{m:02d}", p.name if p else "not available", flush=True)


if __name__ == "__main__":
    main()
