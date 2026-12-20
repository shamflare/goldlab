"""Download XAUUSD minute data from Dukascopy's free public datafeed, build all
timeframes and write a data-quality report.

Usage:
    python scripts/download_data.py --start 2016-01-01 [--end YYYY-MM-DD] [--workers 8]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from goldlab.config import RAW_DIR, REAL_RESULTS_DIR, TIMEFRAMES  # noqa: E402
from goldlab.data import dukascopy as dk  # noqa: E402
from goldlab.data.quality import quality_report  # noqa: E402
from goldlab.data.store import build_all_timeframes, save_m1  # noqa: E402
from goldlab.research.pipeline import _clean  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2016-01-01")
    ap.add_argument("--end", default=None, help="inclusive UTC date; default = yesterday")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--interval", type=float, default=0.5, help="min seconds between requests")
    ap.add_argument("--skip-download", action="store_true")
    args = ap.parse_args()
    start = dt.date.fromisoformat(args.start)
    end = dt.date.fromisoformat(args.end) if args.end else dt.datetime.now(dt.timezone.utc).date() - dt.timedelta(days=1)
    t0 = time.time()
    stats = {}
    if not args.skip_download:
        print(f"Downloading Dukascopy XAUUSD M1 BID+ASK {start} -> {end}")
        stats = dk.download_range("XAUUSD", start, end, RAW_DIR, workers=args.workers, min_interval=args.interval)
        print("download stats:", stats, f"{time.time() - t0:.0f}s")
    print("Decoding and merging ...")
    m1 = dk.build_m1("XAUUSD", start, end, RAW_DIR)
    print(f"M1 rows: {len(m1):,}  {m1.index[0]} -> {m1.index[-1]}")
    save_m1(m1)
    rep = quality_report(m1, tf_minutes=1)
    print("Building timeframes ...")
    bars = build_all_timeframes(m1, TIMEFRAMES)
    tf_reports = {}
    for tf, b in bars.items():
        tf_reports[tf] = {"bars": int(len(b)), "start": str(b.index[0]), "end": str(b.index[-1]),
                          "median_spread_open": float(b["spread_open"].median()),
                          "median_range": float((b["high"] - b["low"]).median())}
    out = {
        "source": {
            "name": "Dukascopy Bank SA - public historical datafeed (free, no account)",
            "url_pattern": "https://datafeed.dukascopy.com/datafeed/XAUUSD/YYYY/MM(0-based)/DD/{BID,ASK}_candles_min_1.bi5",
            "instrument": "XAUUSD spot (CFD reference price), BID and ASK 1-minute candles, UTC",
            "requested_range": [str(start), str(end)],
            "download_stats": stats,
            "downloaded_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        },
        "m1_quality": rep,
        "timeframes": tf_reports,
    }
    REAL_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    p = REAL_RESULTS_DIR / "data_quality.json"
    p.write_text(json.dumps(_clean(out), ensure_ascii=False, indent=1))
    print(f"quality ok={rep['ok']}  report -> {p}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
