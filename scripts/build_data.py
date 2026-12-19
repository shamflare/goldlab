"""Build research bars from the raw Dukascopy files and write the data-quality report.

Sources per timeframe (both Dukascopy, same price feed):
  * H1, H4, D1  <- hourly BID+ASK candles (monthly files) + minute files for
                   the current month (no hourly file exists until it ends)
  * M5, M15, M30 <- HistData.com 1-minute BID bars (Dukascopy minute files are
                   throttled to a few per minute); spread from the real Dukascopy
                   hourly BID/ASK spread model (median by year x UTC hour)

    python scripts/build_data.py [--intraday]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from goldlab.config import DATA_DIR, RAW_DIR, REAL_RESULTS_DIR  # noqa: E402
from goldlab.data import dukascopy as dk  # noqa: E402
from goldlab.data.quality import cross_check_daily, quality_report  # noqa: E402
from goldlab.data.resample import load_timeframe, resample_bars  # noqa: E402
from goldlab.data.store import save_m1, tf_path  # noqa: E402
from goldlab.research.pipeline import _clean  # noqa: E402

START = dt.date(2016, 1, 1)


def save_tf(bars: pd.DataFrame, tf: str):
    p = tf_path(tf)
    p.parent.mkdir(parents=True, exist_ok=True)
    bars.to_parquet(p)
    return {"bars": int(len(bars)), "start": str(bars.index[0]), "end": str(bars.index[-1]),
            "median_spread_open": float(bars["spread_open"].median()),
            "median_range": float((bars["high"] - bars["low"]).median())}


def coverage(raw_glob: str) -> dict:
    files = list(RAW_DIR.glob(raw_glob))
    return {"files": len([f for f in files if f.suffix == ".bi5"]),
            "not_found_404": len([f for f in files if f.suffix == ".404"])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--intraday", action="store_true", help="also build M5/M15/M30 from HistData minute files")
    ap.add_argument("--end", default=None)
    a = ap.parse_args()
    end = dt.date.fromisoformat(a.end) if a.end else dt.datetime.now(dt.timezone.utc).date() - dt.timedelta(days=1)
    rep = REAL_RESULTS_DIR / "data_quality.json"
    out = json.loads(rep.read_text()) if rep.exists() else {}
    out["source"] = {
        "name": "Dukascopy Bank SA - public historical datafeed (free, no account, no key)",
        "url_pattern": "https://datafeed.dukascopy.com/datafeed/XAUUSD/{YYYY}/{MM-1}/[{DD}/]{BID|ASK}_candles_{min_1|hour_1}.bi5",
        "instrument": "XAUUSD spot reference price (BID and ASK candles, UTC)",
        "built_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "requested_range": [str(START), str(end)],
        "raw_coverage": {"hourly_files": coverage("XAUUSD/hourly/*"), "minute_files": coverage("XAUUSD/20*/*/*")},
    }
    out.setdefault("timeframes", {})

    # ---------------- hourly -> H1 / H4 / D1
    h1 = dk.build_h1("XAUUSD", START, end, RAW_DIR)
    last_full = h1.index[-1] if len(h1) else pd.Timestamp(START, tz="UTC")
    # current month: hourly file not published yet -> aggregate minute BID+ASK files
    month_start = end.replace(day=1)
    m_recent = dk.build_m1("XAUUSD", month_start, end, RAW_DIR)
    cols = ["open", "high", "low", "close", "volume", "spread_open", "spread_close"]
    h1 = h1[cols]
    if len(m_recent):
        m_recent = m_recent[m_recent.index > last_full]
        if len(m_recent):
            rec = resample_bars(m_recent, "H1")
            rec = rec.assign(spread_close=rec["spread_avg"])[cols]
            h1 = pd.concat([h1, rec]).sort_index()
    h1 = h1[~h1.index.duplicated(keep="first")]
    out["h1_quality"] = quality_report(h1, tf_minutes=60)
    for tf in ("H1", "H4", "D1"):
        out["timeframes"][tf] = save_tf(load_timeframe(h1, tf), tf)
    model = dk.spread_model(h1)
    out["spread_model_median_by_year"] = {int(y): float(v) for y, v in model.groupby(level=0).median().items()}

    # ---------------- independent cross-check (COMEX futures, Yahoo)
    ref_p = DATA_DIR / "reference" / "yahoo_GC=F_daily.csv"
    if ref_p.exists():
        ref = pd.read_csv(ref_p, index_col=0, parse_dates=True)["close"]
        d1 = load_timeframe(h1, "D1")
        ours = d1["close"].copy()
        # D1 bars are labelled by their 17:00 New York open; the close belongs to the next NY date
        ours.index = (ours.index.tz_convert("America/New_York") + pd.Timedelta(hours=8)).normalize().tz_localize(None)
        ref.index = pd.DatetimeIndex(ref.index).tz_convert("America/New_York").normalize().tz_localize(None)
        out["cross_check"] = {"reference": "Yahoo Finance GC=F (COMEX gold futures, front month) daily close",
                              "note": "futures trade at a premium to spot (carry) and settle at a different time; "
                                      "the level gap and return correlation are what matter",
                              **cross_check_daily(ours, ref)}

    # ---------------- minute (HistData) -> M5 / M15 / M30
    if a.intraday:
        from goldlab.data import histdata as hd
        m1 = hd.load_all(RAW_DIR)
        m1 = m1[(m1.index >= pd.Timestamp(START, tz="UTC"))]
        out["intraday_source"] = {
            "name": "HistData.com free 1-minute ASCII bars (BID), XAUUSD",
            "timezone": "EST without daylight saving (fixed UTC-5) -> converted to UTC",
            "spread": "median observed Dukascopy spread by (year, UTC hour) - see spread_model_median_by_year",
            "files": sorted(p.name for p in (RAW_DIR / "histdata").glob("*.zip")),
        }
        out["intraday_vs_dukascopy_h1"] = hd.compare_with_reference(m1, h1)
        m1 = dk.apply_spread_model(m1, model)
        save_m1(m1)
        out["m1_quality"] = quality_report(m1, tf_minutes=1)
        for tf in ("M5", "M15", "M30"):
            out["timeframes"][tf] = save_tf(load_timeframe(m1, tf), tf)
    REAL_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    rep.write_text(json.dumps(_clean(out), ensure_ascii=False, indent=1))
    print(json.dumps({k: out[k] for k in ("timeframes",)}, indent=1, default=str))
    print("h1 ok:", out["h1_quality"]["ok"], "cross:", out.get("cross_check"))


if __name__ == "__main__":
    main()
