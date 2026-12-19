"""Fetch an INDEPENDENT daily reference series for data cross-checking:
Yahoo Finance GC=F (COMEX gold futures, front month). Stored locally only
(data/reference/, not committed). Used only for quality checks, never for
trading results.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "reference" / "yahoo_GC=F_daily.csv"


def main():
    p2 = int(time.time())
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/GC=F?interval=1d&period1=1451606400&period2={p2}"
    r = requests.get(url, timeout=30, headers={"User-Agent": "Mozilla/5.0"})
    r.raise_for_status()
    res = json.loads(r.text)["chart"]["result"][0]
    q = res["indicators"]["quote"][0]
    df = pd.DataFrame({k: q[k] for k in ["open", "high", "low", "close", "volume"]},
                      index=pd.to_datetime(res["timestamp"], unit="s", utc=True)).dropna(subset=["close"])
    df.index.name = "time"
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT)
    print(f"{len(df)} rows {df.index[0].date()} -> {df.index[-1].date()} saved to {OUT}")


if __name__ == "__main__":
    sys.exit(main())
