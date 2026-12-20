"""Build research bars from the raw files and write the data-quality report.

Data plan (see docs/METHODOLOGY_AR.md §1):
  * PRICES (all timeframes M5..D1) <- HistData.com 1-minute BID bars, XAUUSD.
    One consistent feed for every timeframe.
  * SPREAD <- real Dukascopy BID/ASK hourly candles: median spread by
    (year, UTC hour); the engine then applies max(spread, floor).
  * PATCH <- hours missing in HistData (mostly Mar-Jul 2023) are filled from
    Dukascopy: minute files where downloaded (M5..M30) and hourly bars (H1..D1).
  * CROSS-CHECKS <- (1) Dukascopy hourly bars (independent feed, UTC):
    hourly-return correlation, price gaps, time-zone alignment by lag;
    (2) Yahoo Finance GC=F daily closes (COMEX futures).

    python scripts/build_data.py
"""
from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from goldlab.config import DATA_DIR, RAW_DIR, REAL_RESULTS_DIR, TIMEFRAMES  # noqa: E402
from goldlab.data import dukascopy as dk  # noqa: E402
from goldlab.data import histdata as hd  # noqa: E402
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


def main():
    today = dt.datetime.now(dt.timezone.utc).date()
    out: dict = {"built_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}

    # ---------------- prices: HistData M1
    m1 = hd.load_all(RAW_DIR)
    m1 = m1[m1.index >= pd.Timestamp(START, tz="UTC")]
    files = sorted(p.name for p in (RAW_DIR / "histdata").glob("*.zip"))
    out["source"] = {
        "name": "HistData.com - free 1-minute ASCII bars (BID), XAUUSD",
        "url_pattern": "https://www.histdata.com/download-free-forex-historical-data/?/ascii/1-minute-bar-quotes/xauusd/{YYYY}[/{M}]",
        "instrument": "XAUUSD spot, 1-minute BID bars; time stamps verified to be New York local time (with DST)",
        "files": files,
        "built_utc": out["built_utc"],
        "note": "Dukascopy (datafeed.dukascopy.com) was the first choice but throttles requests to a few files per "
                "minute (~16 h for the minute history); it is used for real BID/ASK spreads and as an independent check.",
    }

    # ---------------- spreads + independent check: Dukascopy hourly
    h1_duk = dk.build_h1("XAUUSD", START, today, RAW_DIR)
    months_avail = sorted({(t.year, t.month) for t in h1_duk.index})
    out["dukascopy"] = {
        "url_pattern": "https://datafeed.dukascopy.com/datafeed/XAUUSD/{YYYY}/{MM-1}/{BID|ASK}_candles_hour_1.bi5",
        "months_available": len(months_avail),
        "first": str(h1_duk.index[0]), "last": str(h1_duk.index[-1]),
        "months_per_year": pd.Series([y for y, _ in months_avail]).value_counts().sort_index().to_dict(),
    }
    out["h1_quality"] = quality_report(h1_duk, tf_minutes=60)
    model = dk.spread_model(h1_duk)
    out["spread_model_median_by_year"] = {int(y): float(v) for y, v in model.groupby(level=0).median().items()}
    out["spread_model_by_utc_hour"] = {int(h): float(v) for h, v in model.groupby(level=1).median().items()}
    out["intraday_vs_dukascopy_h1"] = hd.compare_with_reference(m1, h1_duk)

    # ---------------- patch hours HistData lacks (same feed as Dukascopy since 2019)
    h_hd = resample_bars(m1, "H1")
    missing = h1_duk.index.difference(h_hd.index)
    miss_s = pd.Series(1, index=missing)
    out["patch"] = {
        "missing_hours_in_histdata": int(len(missing)),
        "by_year": {int(k): int(v) for k, v in miss_s.groupby(missing.year).sum().items()},
        "days_missing_hours": {str(k.date()): int(v) for k, v in miss_s.groupby(missing.normalize()).sum().items()},
    }
    # minute level: Dukascopy BID minute files downloaded for those days (if present)
    patch_parts = []
    for d in out["patch"]["days_missing_hours"]:
        day = dt.date.fromisoformat(d)
        p = dk.raw_path(RAW_DIR, "XAUUSD", day, "BID")
        if p.exists():
            x = dk.decode_candles(p.read_bytes(), day, dk.PRICE_SCALE["XAUUSD"])
            patch_parts.append(x[x["volume"] > 0])
    if patch_parts:
        dm = pd.concat(patch_parts)
        dm = dm[dm.index.floor("h").isin(missing)]  # only hours HistData does not have
        m1 = pd.concat([m1, dm[["open", "high", "low", "close", "volume"]]]).sort_index()
        m1 = m1[~m1.index.duplicated(keep="first")]
        out["patch"]["minutes_added_from_dukascopy"] = int(len(dm))
        out["patch"]["hours_patched_at_minute_level"] = int(dm.index.floor("h").nunique())
    m1 = dk.apply_spread_model(m1, model)
    save_m1(m1)
    out["m1_quality"] = quality_report(m1, tf_minutes=1)
    # hour level: any hour still missing is taken from the Dukascopy hourly bar
    h1 = resample_bars(m1, "H1")
    still = h1_duk.index.difference(h1.index)
    add = h1_duk.loc[still, ["open", "high", "low", "close", "volume", "spread_open", "spread_close"]]
    add = add.assign(spread_avg=add["spread_close"], spread_max=add["spread_close"], n_minutes=60)
    h1 = pd.concat([h1, add[h1.columns]]).sort_index()
    out["patch"]["hours_patched_from_dukascopy_hourly"] = int(len(still))
    h1_src = h1.rename(columns={"spread_avg": "spread_close"})[
        ["open", "high", "low", "close", "volume", "spread_open", "spread_close"]]
    out["timeframes"] = {}
    bars = {}
    for tf in TIMEFRAMES:
        src = m1 if tf in ("M5", "M15", "M30") else h1_src
        bars[tf] = load_timeframe(src, tf)
        out["timeframes"][tf] = save_tf(bars[tf], tf)

    # ---------------- independent daily check: COMEX futures (Yahoo GC=F)
    ref_p = DATA_DIR / "reference" / "yahoo_GC=F_daily.csv"
    if ref_p.exists():
        ref = pd.read_csv(ref_p, index_col=0, parse_dates=True)["close"]
        ours = bars["D1"]["close"].copy()
        # a D1 bar opens 17:00 New York; its close belongs to the next New York date
        ours.index = (ours.index.tz_convert("America/New_York") + pd.Timedelta(hours=8)).normalize().tz_localize(None)
        ref.index = pd.DatetimeIndex(ref.index).tz_convert("America/New_York").normalize().tz_localize(None)
        out["cross_check"] = {"reference": "Yahoo Finance GC=F (COMEX gold futures, front month) daily close",
                              "note": "futures trade at a premium to spot (carry) and settle at a different time",
                              **cross_check_daily(ours, ref)}
    REAL_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (REAL_RESULTS_DIR / "data_quality.json").write_text(json.dumps(_clean(out), ensure_ascii=False, indent=1))
    print(json.dumps(_clean({k: out[k] for k in ("timeframes", "intraday_vs_dukascopy_h1",
                                                  "spread_model_median_by_year")}), indent=1))
    print("m1 ok:", out["m1_quality"]["ok"], " cross:", {k: out.get("cross_check", {}).get(k) for k in
                                                         ("daily_return_corr", "weekly_return_corr",
                                                          "median_abs_level_diff_pct")})


if __name__ == "__main__":
    main()
