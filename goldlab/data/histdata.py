"""HistData.com free 1-minute bars (ASCII) - used for the intraday timeframes.

* One zip per year (per month for the current year), BID prices.
* Time stamps: HistData documents "EST without daylight saving" (fixed UTC-5),
  but for XAUUSD the data follow New York LOCAL time WITH daylight saving:
  against Dukascopy UTC bars the hourly-return correlation peaks at a 1-hour
  lag in summer under the documented rule, and at lag 0 when the stamps are
  treated as America/New_York. We therefore localise to America/New_York and
  re-verify the alignment in every data build (compare_with_reference).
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
    # the repeated hour at the autumn DST change is ambiguous -> dropped (<= 1 h/yr)
    t = t.tz_localize(SOURCE_TZ, ambiguous="NaT", nonexistent="NaT")
    df.index = pd.DatetimeIndex(t, name="time")
    df = df[df.index.notna()].drop(columns=["ts"])
    df.index = df.index.tz_convert("UTC")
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
    j = h[["open", "high", "low", "close"]].join(h1_ref[["open", "high", "low", "close"]], rsuffix="_ref",
                                                how="inner")
    if j.empty:
        return {"overlap_hours": 0}
    d = (j["close"] - j["close_ref"]).abs()
    rel = d / j["close_ref"]
    ra = np.log(j["close"]).diff()
    rb = np.log(j["close_ref"]).diff()
    ok = ra.notna() & rb.notna()
    return {
        "overlap_hours": int(len(j)),
        "first": str(j.index[0]), "last": str(j.index[-1]),
        "median_abs_close_diff_usd": float(d.median()),
        "p99_abs_close_diff_usd": float(d.quantile(0.99)),
        "median_rel_close_diff_pct": float(rel.median() * 100),
        "hourly_return_corr": float(np.corrcoef(ra[ok], rb[ok])[0, 1]),
        "share_hours_close_within_0.5usd": float((d <= 0.5).mean()),
        # a time-zone error would move the best correlation away from lag 0
        "return_corr_by_lag_hours": {str(k): float(pd.Series(np.log(h["close"]).diff()).shift(k)
                                                   .reindex(h1_ref.index).corr(np.log(h1_ref["close"]).diff()))
                                     for k in (-1, 0, 1)},
        "hourly_return_corr_by_year": {int(y): float(g["a"].corr(g["b"])) for y, g in
                                       pd.DataFrame({"a": ra, "b": rb})[ok].groupby(j.index[ok].year)},
        "hours_only_in_dukascopy": int(len(h1_ref.index.difference(h.index))),
        "hours_only_in_histdata": int(len(h.index.difference(h1_ref.index))),
    }
