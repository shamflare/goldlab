"""Downloader / decoder for Dukascopy's free public historical datafeed.

Source: https://datafeed.dukascopy.com/datafeed/{SYMBOL}/{YYYY}/{MM0}/{DD}/{SIDE}_candles_min_1.bi5
  * MM0 is the zero-based month (January = 00).
  * Each file holds one UTC day of 1-minute candles, LZMA compressed.
  * Record (big endian, 24 bytes): uint32 seconds-from-midnight, int32 open,
    int32 close, int32 low, int32 high, float32 volume.
  * Prices are integers scaled by a per-instrument factor (XAUUSD: 1000).
  * Minutes without ticks are present as flat candles with volume 0; we drop
    them (they are not real trades).

Times are UTC. No account, key or paid service is needed. Nothing here
connects to any trading account.
"""
from __future__ import annotations

import datetime as dt
import lzma
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

BASE_URL = "https://datafeed.dukascopy.com/datafeed"
PRICE_SCALE = {"XAUUSD": 1000.0}
CANDLE_DTYPE = np.dtype([
    ("t", ">u4"), ("o", ">i4"), ("c", ">i4"), ("l", ">i4"), ("h", ">i4"), ("v", ">f4"),
])


def day_url(symbol: str, day: dt.date, side: str) -> str:
    return f"{BASE_URL}/{symbol}/{day.year:04d}/{day.month - 1:02d}/{day.day:02d}/{side}_candles_min_1.bi5"


def raw_path(raw_dir: Path, symbol: str, day: dt.date, side: str) -> Path:
    return raw_dir / symbol / f"{day.year:04d}" / f"{day.month:02d}" / f"{day.day:02d}_{side}.bi5"


def decode_candles(blob: bytes, day: dt.date, scale: float) -> pd.DataFrame:
    """Decode one daily .bi5 minute-candle file into a DataFrame (UTC index)."""
    if not blob:
        return _empty()
    raw = lzma.decompress(blob)
    if len(raw) % CANDLE_DTYPE.itemsize != 0:
        raise ValueError(f"corrupt candle file for {day}: {len(raw)} bytes")
    arr = np.frombuffer(raw, dtype=CANDLE_DTYPE)
    if arr.size == 0:
        return _empty()
    base = pd.Timestamp(day, tz="UTC")
    idx = base + pd.to_timedelta(arr["t"].astype(np.int64), unit="s")
    df = pd.DataFrame(
        {
            "open": arr["o"].astype(np.float64) / scale,
            "high": arr["h"].astype(np.float64) / scale,
            "low": arr["l"].astype(np.float64) / scale,
            "close": arr["c"].astype(np.float64) / scale,
            "volume": arr["v"].astype(np.float64),
        },
        index=pd.DatetimeIndex(idx, name="time"),
    )
    return df


def encode_candles(df: pd.DataFrame, day: dt.date, scale: float) -> bytes:
    """Inverse of decode_candles (used by unit tests)."""
    base = pd.Timestamp(day, tz="UTC")
    arr = np.zeros(len(df), dtype=CANDLE_DTYPE)
    arr["t"] = ((df.index - base).total_seconds()).astype(np.int64)
    arr["o"] = np.round(df["open"].to_numpy() * scale).astype(np.int64)
    arr["c"] = np.round(df["close"].to_numpy() * scale).astype(np.int64)
    arr["l"] = np.round(df["low"].to_numpy() * scale).astype(np.int64)
    arr["h"] = np.round(df["high"].to_numpy() * scale).astype(np.int64)
    arr["v"] = df["volume"].to_numpy()
    return lzma.compress(arr.tobytes(), format=lzma.FORMAT_ALONE)


def _empty() -> pd.DataFrame:
    return pd.DataFrame(
        {c: pd.Series(dtype=float) for c in ["open", "high", "low", "close", "volume"]},
        index=pd.DatetimeIndex([], tz="UTC", name="time"),
    )


class RateLimiter:
    """Global minimum spacing between requests (shared by all threads)."""

    def __init__(self, min_interval: float):
        import threading
        self.min_interval = min_interval
        self._lock = threading.Lock()
        self._next = 0.0

    def wait(self):
        with self._lock:
            now = time.monotonic()
            t = max(now, self._next)
            self._next = t + self.min_interval
        if t > now:
            time.sleep(t - now)

    def penalize(self, seconds: float):
        """After a 429 everybody pauses."""
        with self._lock:
            self._next = max(self._next, time.monotonic() + seconds)


def _fetch(session, url: str, limiter: RateLimiter | None = None, retries: int = 12,
           timeout: float = 40.0) -> bytes | None:
    """Return bytes (possibly b'' for an empty day) or None for 404.

    The public datafeed answers HTTP 429 when requests come too fast; we back
    off (honouring Retry-After) instead of hammering it.
    """
    delay = 5.0
    for attempt in range(retries):
        if limiter:
            limiter.wait()
        try:
            r = session.get(url, timeout=timeout)
            if r.status_code == 200:
                return r.content
            if r.status_code == 404:
                return None
            if r.status_code in (429, 503):
                ra = r.headers.get("Retry-After")
                pause = float(ra) if ra and ra.isdigit() else delay
                if limiter:
                    limiter.penalize(pause)
                time.sleep(pause)
                delay = min(delay * 2, 300)
                continue
        except Exception:  # network hiccup -> retry
            pass
        time.sleep(min(delay, 60))
        delay = min(delay * 2, 300)
    raise RuntimeError(f"failed to download {url} after {retries} attempts")


def trading_days(start: dt.date, end: dt.date):
    """All calendar days except Saturday (gold does not trade on Saturday UTC)."""
    d = start
    while d <= end:
        if d.weekday() != 5:
            yield d
        d += dt.timedelta(days=1)


def download_range(symbol: str, start: dt.date, end: dt.date, raw_dir: Path,
                   sides=("BID", "ASK"), workers: int = 2, min_interval: float = 0.5,
                   progress: bool = True) -> dict:
    """Download daily minute-candle files into raw_dir (idempotent cache)."""
    import requests

    session = requests.Session()
    session.headers["User-Agent"] = "goldlab-research/1.0"
    jobs = []
    for day in trading_days(start, end):
        for side in sides:
            p = raw_path(raw_dir, symbol, day, side)
            if p.exists() or p.with_suffix(".404").exists():
                continue
            jobs.append((day, side, p))
    stats = {"requested": len(jobs), "downloaded": 0, "missing": 0, "failed": 0}
    limiter = RateLimiter(min_interval)
    t0 = time.time()

    def work(job):
        day, side, p = job
        try:
            blob = _fetch(session, day_url(symbol, day, side), limiter)
        except RuntimeError:
            return "failed"
        p.parent.mkdir(parents=True, exist_ok=True)
        if blob is None:
            p.with_suffix(".404").write_bytes(b"")
            return "missing"
        tmp = p.with_suffix(".part")
        tmp.write_bytes(blob)
        tmp.replace(p)
        return "downloaded"

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(work, j) for j in jobs]
        for k, f in enumerate(as_completed(futs), 1):
            stats[f.result()] += 1
            if progress and k % 100 == 0:
                print(f"  {k}/{len(jobs)} files ({time.time() - t0:.0f}s)", flush=True)
    return stats


def load_side(symbol: str, start: dt.date, end: dt.date, raw_dir: Path, side: str) -> pd.DataFrame:
    scale = PRICE_SCALE[symbol]
    parts = []
    for day in trading_days(start, end):
        p = raw_path(raw_dir, symbol, day, side)
        if not p.exists():
            continue
        df = decode_candles(p.read_bytes(), day, scale)
        if len(df):
            parts.append(df)
    if not parts:
        return _empty()
    out = pd.concat(parts)
    return out


def build_m1(symbol: str, start: dt.date, end: dt.date, raw_dir: Path) -> pd.DataFrame:
    """Combine BID and ASK minute candles into one M1 frame.

    Columns: open, high, low, close (BID prices, like MT5 charts), volume,
    ask_open, ask_close, spread_open (= ask_open - bid_open),
    spread_close (= ask_close - bid_close).
    Zero-volume (no tick) minutes are removed.
    """
    bid = load_side(symbol, start, end, raw_dir, "BID")
    ask = load_side(symbol, start, end, raw_dir, "ASK")
    return merge_sides(bid, ask)


# ---------------------------------------------------------------------------
# Hourly candles: one file per MONTH (record time = seconds from month start).
# ~270 requests cover 2016-2026 for both sides, versus ~6,900 for minutes.
# ---------------------------------------------------------------------------
def month_url(symbol: str, year: int, month: int, side: str) -> str:
    return f"{BASE_URL}/{symbol}/{year:04d}/{month - 1:02d}/{side}_candles_hour_1.bi5"


def raw_month_path(raw_dir: Path, symbol: str, year: int, month: int, side: str) -> Path:
    return raw_dir / symbol / "hourly" / f"{year:04d}_{month:02d}_{side}.bi5"


def months(start: dt.date, end: dt.date):
    y, m = start.year, start.month
    while (y, m) <= (end.year, end.month):
        yield y, m
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)


def download_jobs(jobs, workers: int = 1, min_interval: float = 1.0, progress: bool = True) -> dict:
    """jobs: iterable of (url, path). Idempotent: existing files are skipped."""
    import requests

    session = requests.Session()
    session.headers["User-Agent"] = "goldlab-research/1.0"
    todo = [(u, p) for u, p in jobs if not (p.exists() or p.with_suffix(".404").exists())]
    stats = {"requested": len(todo), "downloaded": 0, "missing": 0, "failed": 0}
    limiter = RateLimiter(min_interval)
    t0 = time.time()

    def work(job):
        url, p = job
        try:
            blob = _fetch(session, url, limiter)
        except RuntimeError:
            return "failed"
        p.parent.mkdir(parents=True, exist_ok=True)
        if blob is None:
            p.with_suffix(".404").write_bytes(b"")
            return "missing"
        tmp = p.with_suffix(".part")
        tmp.write_bytes(blob)
        tmp.replace(p)
        return "downloaded"

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(work, j) for j in todo]
        for k, f in enumerate(as_completed(futs), 1):
            stats[f.result()] += 1
            if progress and k % 50 == 0:
                print(f"  {k}/{len(todo)} files ({time.time() - t0:.0f}s)", flush=True)
    return stats


def hourly_jobs(symbol: str, start: dt.date, end: dt.date, raw_dir: Path, sides=("BID", "ASK")):
    return [(month_url(symbol, y, m, side), raw_month_path(raw_dir, symbol, y, m, side))
            for y, m in months(start, end) for side in sides]


def minute_jobs(symbol: str, start: dt.date, end: dt.date, raw_dir: Path, sides=("BID",)):
    return [(day_url(symbol, d, side), raw_path(raw_dir, symbol, d, side))
            for d in trading_days(start, end) for side in sides]


def load_hourly_side(symbol: str, start: dt.date, end: dt.date, raw_dir: Path, side: str) -> pd.DataFrame:
    scale = PRICE_SCALE[symbol]
    parts = []
    for y, m in months(start, end):
        p = raw_month_path(raw_dir, symbol, y, m, side)
        if p.exists():
            df = decode_candles(p.read_bytes(), dt.date(y, m, 1), scale)
            if len(df):
                parts.append(df)
    return pd.concat(parts) if parts else _empty()


def merge_sides(bid: pd.DataFrame, ask: pd.DataFrame) -> pd.DataFrame:
    """BID OHLC + ASK open/close -> frame with spread columns (zero-volume rows dropped)."""
    bid = bid[bid["volume"] > 0]
    ask = ask[["open", "close", "volume"]].rename(
        columns={"open": "ask_open", "close": "ask_close", "volume": "ask_volume"})
    out = bid.join(ask, how="left")
    out = out[~out.index.duplicated(keep="first")].sort_index()
    out["spread_open"] = out["ask_open"] - out["open"]
    out["spread_close"] = out["ask_close"] - out["close"]
    return out


def build_h1(symbol: str, start: dt.date, end: dt.date, raw_dir: Path) -> pd.DataFrame:
    return merge_sides(load_hourly_side(symbol, start, end, raw_dir, "BID"),
                       load_hourly_side(symbol, start, end, raw_dir, "ASK"))


def spread_model(h1: pd.DataFrame) -> pd.Series:
    """Median observed spread by (year, UTC hour) - used for minute bars
    whose ASK side was not downloaded."""
    sp = h1["spread_close"].where(h1["spread_close"] > 0)
    return sp.groupby([h1.index.year, h1.index.hour]).median()


def apply_spread_model(m1: pd.DataFrame, model: pd.Series) -> pd.DataFrame:
    """Fill missing spreads with the observed median for (year, UTC hour).

    A year without observations uses the NEAREST observed year (spreads
    trend with the gold price, so an all-years median would understate
    recent costs); a missing hour uses the year's median.
    """
    out = m1.copy()
    tab = model.unstack(level=1)  # years x hours
    years = range(min(int(out.index.year.min()), int(tab.index.min())),
                  max(int(out.index.year.max()), int(tab.index.max())) + 1)
    tab = tab.reindex(index=list(years), columns=range(24))
    tab = tab.T.fillna(tab.median(axis=1)).T  # missing hour -> that year's median
    tab = tab.ffill().bfill()                   # missing year -> nearest year
    vals = tab.to_numpy()[out.index.year.to_numpy() - tab.index[0], out.index.hour.to_numpy()]
    for c in ("spread_open", "spread_close"):
        if c not in out:
            out[c] = np.nan
        out[c] = out[c].fillna(pd.Series(vals, index=out.index))
    out["spread_modelled"] = out["ask_open"].isna() if "ask_open" in out else True
    return out
