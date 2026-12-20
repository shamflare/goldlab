"""HistData.com free 1-minute bars (ASCII) - used for the intraday timeframes.

* One zip per year (per month for the current year), BID prices.
* Time stamps: HistData documents "EST without daylight saving" (fixed UTC-5),
  which does NOT match the XAUUSD files. Measured against Dukascopy UTC bars
  (hourly-return correlation over consecutive common hours, and share of
  identical hourly closes), two conventions are used:
    - files <= 2018: New York local time with US DST         (corr 0.996-0.998)
    - files >= 2019: UTC-5 / UTC-4 switching on the EUROPEAN DST dates,
      i.e. Central European time minus 6 h                   (corr >= 0.9997,
      99.6-100 % identical closes -> same underlying feed as Dukascopy)
  The alignment is re-verified in every build (compare_with_reference).
* Line format: "YYYYMMDD HHMMSS;open;high;low;close;volume".
The free download is a plain form POST that the website itself performs.
"""
from __future__ import annotations

import io
import re
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

BASE = "https://www.histdata.com"
PAGE = BASE + "/download-free-forex-historical-data/?/ascii/1-minute-bar-quotes/{pair}/{period}"
SOURCE_TZ = "America/New_York"


def convention_for_year(year: int) -> str:
    return "new_york" if year <= 2018 else "cet_minus_6h"


def to_utc(naive: pd.DatetimeIndex, convention: str) -> pd.DatetimeIndex:
    """Convert HistData naive stamps to UTC (ambiguous/nonexistent -> NaT)."""
    if convention == "new_york":
        t = naive.tz_localize(SOURCE_TZ, ambiguous="NaT", nonexistent="NaT")
    elif convention == "cet_minus_6h":
        t = (naive + pd.Timedelta(hours=6)).tz_localize("Europe/Berlin", ambiguous="NaT", nonexistent="NaT")
    else:
        raise ValueError(convention)
    return t.tz_convert("UTC")


def zip_path(raw_dir: Path, pair: str, year: int, month: int | None = None) -> Path:
    tag = f"{year}" if month is None else f"{year}{month:02d}"
    return raw_dir / "histdata" / f"HISTDATA_ASCII_{pair.upper()}_M1_{tag}.zip"


def _form_fields(html: str) -> dict:
    m = re.search(r'<form id="file_down".*?</form>', html, flags=re.S)
    if not m:
        raise ValueError("download form not found")
    fields = dict(re.findall(r'<input type="hidden" name="(\w+)" id="\w+" value="([^"]*)"', m.group(0)))
    for k in ("tk", "date", "datemonth", "platform", "timeframe", "fxpair"):
        if k not in fields:
            raise ValueError(f"missing form field {k}")
    return fields


def download(pair: str, year: int, month: int | None, raw_dir: Path, session=None, pause: float = 3.0) -> Path | None:
    import requests

    out = zip_path(raw_dir, pair, year, month)
    if out.exists():
        return out
    s = session or requests.Session()
    s.headers.setdefault("User-Agent", "Mozilla/5.0 (goldlab-research)")
    period = f"{year}" if month is None else f"{year}/{month}"
    url = PAGE.format(pair=pair.lower(), period=period)
    r = s.get(url, timeout=60)
    r.raise_for_status()
    try:
        fields = _form_fields(r.text)
    except ValueError:
        return None  # period not offered
    time.sleep(pause)
    z = s.post(BASE + "/get.php", data=fields, headers={"Referer": url}, timeout=180)
    z.raise_for_status()
    if not z.content.startswith(b"PK"):
        return None
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".part")
    tmp.write_bytes(z.content)
    tmp.replace(out)
    time.sleep(pause)
    return out


def parse_zip(path: Path) -> pd.DataFrame:
    with zipfile.ZipFile(path) as zf:
        names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
        if not names:
            raise ValueError(f"no csv in {path}")
        raw = zf.read(names[0])
    df = pd.read_csv(io.BytesIO(raw), sep=";", header=None,
                     names=["ts", "open", "high", "low", "close", "volume"],
                     dtype={"ts": str, "open": float, "high": float, "low": float, "close": float, "volume": float})
    t = pd.DatetimeIndex(pd.to_datetime(df["ts"], format="%Y%m%d %H%M%S"))
    year = int(re.search(r"_M1_(\d{4})", path.name).group(1))
    # ambiguous stamps at a DST change are dropped (at most 1 h per year, mostly weekend)
    df.index = pd.DatetimeIndex(to_utc(t, convention_for_year(year)), name="time")
    df = df[df.index.notna()].drop(columns=["ts"])
    df["volume"] = 1.0  # HistData volume is always 0; every row is a real quote minute
    return df


def load_all(raw_dir: Path, pair: str = "XAUUSD") -> pd.DataFrame:
    files = sorted((raw_dir / "histdata").glob(f"HISTDATA_ASCII_{pair.upper()}_M1_*.zip"))
    parts = [parse_zip(f) for f in files]
    if not parts:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
    out = pd.concat(parts).sort_index()
    out = out[~out.index.duplicated(keep="first")]
    return out


def compare_with_reference(m1: pd.DataFrame, h1_ref: pd.DataFrame) -> dict:
    """Agreement between H1 bars built from HistData minutes and Dukascopy H1 bars."""
    from goldlab.data.resample import resample_bars

    h = resample_bars(m1, "H1")
    j = h[["close"]].join(h1_ref[["close"]], rsuffix="_ref", how="inner")
    if j.empty:
        return {"overlap_hours": 0}
    d = (j["close"] - j["close_ref"]).abs()

    def ret_corr(frame, lag_hours=0):
        """Correlation of 1-hour returns measured only over consecutive hours
        present in BOTH sources (gaps would otherwise distort it)."""
        a = h["close"].copy()
        if lag_hours:
            a.index = a.index + pd.Timedelta(hours=lag_hours)
        jj = a.to_frame("a").join(h1_ref[["close"]], how="inner")
        jj = jj[jj.index.isin(frame.index)]
        t = jj.index.as_unit("ns").asi8
        cons = np.r_[False, np.diff(t) == 3_600_000_000_000]
        ra = np.log(jj["a"]).diff()[cons]
        rb = np.log(jj["close"]).diff()[cons]
        return float(ra.corr(rb)) if cons.sum() > 30 else float("nan")

    return {
        "overlap_hours": int(len(j)),
        "first": str(j.index[0]), "last": str(j.index[-1]),
        "median_abs_close_diff_usd": float(d.median()),
        "p99_abs_close_diff_usd": float(d.quantile(0.99)),
        "share_hours_identical_close": float((d < 0.01).mean()),
        "share_hours_close_within_0.5usd": float((d <= 0.5).mean()),
        "hourly_return_corr": ret_corr(j),
        # a time-zone error would move the best correlation away from lag 0
        "return_corr_by_lag_hours": {str(k): ret_corr(j, k) for k in (-1, 0, 1)},
        "by_year": {int(y): {"hours": int(len(g)), "return_corr": ret_corr(g),
                             "identical_close": float(((g["close"] - g["close_ref"]).abs() < 0.01).mean()),
                             "convention": convention_for_year(int(y))}
                    for y, g in j.groupby(j.index.year)},
        "hours_only_in_dukascopy": int(len(h1_ref.index.difference(h.index))),
    }
