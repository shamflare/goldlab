"""Local storage of processed bars (parquet)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from goldlab.config import PROCESSED_DIR, SYNTHETIC_DATA_DIR
from goldlab.data.resample import load_timeframe
from goldlab.data.synthetic import SYNTHETIC_FLAG

M1_FILE = "XAUUSD_M1.parquet"


def m1_path(synthetic: bool = False) -> Path:
    return (SYNTHETIC_DATA_DIR if synthetic else PROCESSED_DIR) / M1_FILE


def tf_path(tf: str, synthetic: bool = False) -> Path:
    return (SYNTHETIC_DATA_DIR if synthetic else PROCESSED_DIR) / f"XAUUSD_{tf}.parquet"


def save_m1(m1: pd.DataFrame, synthetic: bool = False) -> Path:
    p = m1_path(synthetic)
    p.parent.mkdir(parents=True, exist_ok=True)
    m1.to_parquet(p)
    return p


def load_m1(synthetic: bool = False) -> pd.DataFrame:
    df = pd.read_parquet(m1_path(synthetic))
    df.attrs[SYNTHETIC_FLAG] = synthetic
    return df


def build_all_timeframes(m1: pd.DataFrame, timeframes, synthetic: bool = False) -> dict:
    out = {}
    for tf in timeframes:
        bars = load_timeframe(m1, tf)
        bars.attrs[SYNTHETIC_FLAG] = synthetic
        p = tf_path(tf, synthetic)
        p.parent.mkdir(parents=True, exist_ok=True)
        bars.to_parquet(p)
        out[tf] = bars
    return out


def load_bars(tf: str, synthetic: bool = False) -> pd.DataFrame:
    df = pd.read_parquet(tf_path(tf, synthetic))
    df.attrs[SYNTHETIC_FLAG] = synthetic
    return df


def spread_reference(synthetic: bool = False) -> tuple:
    """Median hourly spread of each calendar year (H1 bars) -> ((year, median), ...).

    Normaliser for CostModel.spread_mode="typical_profile" (same for every
    timeframe, so wide rollover-hour fills on D1/H4 stay wide)."""
    h = load_bars("H1", synthetic)
    if "spread_open" not in h:
        return ()
    s = h["spread_open"].groupby(h.index.year).median()
    return tuple((int(y), float(v)) for y, v in s.items() if np.isfinite(v) and v > 0)
