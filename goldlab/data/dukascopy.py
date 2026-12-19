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


def _fetch(session, url: str, retries: int = 5, timeout: float = 30.0) -> bytes | None:
    """Return bytes, b'' for an existing-but-empty file, or None for 404."""
    delay = 1.0
    for attempt in range(retries):
        try:
            r = session.get(url, timeout=timeout)
            if r.status_code == 200:
                return r.content
            if r.status_code == 404:
                return None
        except Exception:  # network hiccup -> retry
            pass
        time.sleep(delay)
        delay *= 2
    raise RuntimeError(f"failed to download {url} after {retries} attempts")


def trading_days(start: dt.date, end: dt.date):
    """All calendar days except Saturday (gold does not trade on Saturday UTC)."""
    d = start
    while d <= end:
        if d.weekday() != 5:
            yield d
        d += dt.timedelta(days=1)


def download_range(symbol: str, start: dt.date, end: dt.date, raw_dir: Path,
                   sides=("BID", "ASK"), workers: int = 8, progress: bool = True) -> dict:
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
    stats = {"requested": len(jobs), "downloaded": 0, "missing": 0}
    t0 = time.time()

    def work(job):
        day, side, p = job
        blob = _fetch(session, day_url(symbol, day, side))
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
            if progress and k % 250 == 0:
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
    bid = bid[bid["volume"] > 0]
    ask = ask[["open", "close", "volume"]].rename(
        columns={"open": "ask_open", "close": "ask_close", "volume": "ask_volume"})
    m1 = bid.join(ask, how="left")
    m1 = m1[~m1.index.duplicated(keep="first")].sort_index()
    m1["spread_open"] = m1["ask_open"] - m1["open"]
    m1["spread_close"] = m1["ask_close"] - m1["close"]
    return m1
