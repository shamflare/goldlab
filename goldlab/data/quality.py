"""Data quality checks for OHLC bar data (works on M1 and higher)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from goldlab.data.resample import to_server_time


def quality_report(df: pd.DataFrame, tf_minutes: int = 1, spike_threshold_pct: float = 0.5,
                   max_reasonable_spread: float = 5.0) -> dict:
    """Return a JSON-serialisable dict describing the quality of `df`.

    Expected columns: open, high, low, close [, spread_open, spread_close].
    """
    rep: dict = {}
    n = len(df)
    rep["rows"] = int(n)
    if n == 0:
        rep["ok"] = False
        return rep
    idx = df.index
    rep["start"] = str(idx[0])
    rep["end"] = str(idx[-1])
    rep["is_sorted"] = bool(idx.is_monotonic_increasing)
    rep["duplicate_timestamps"] = int(idx.duplicated().sum())
    px = df[["open", "high", "low", "close"]]
    rep["nan_values"] = int(px.isna().sum().sum())
    rep["non_positive_prices"] = int((px <= 0).sum().sum())
    o, h, l, c = (df[k].to_numpy() for k in ["open", "high", "low", "close"])
    bad_ohlc = (l > np.minimum(o, c) + 1e-9) | (h < np.maximum(o, c) - 1e-9) | (l > h + 1e-9)
    rep["ohlc_inconsistent"] = int(bad_ohlc.sum())

    # --- returns / bad ticks ---
    lr = np.diff(np.log(c))
    rep["max_abs_return_pct"] = float(np.max(np.abs(lr)) * 100)
    rep["moves_over_1pct"] = int((np.abs(lr) > 0.01).sum())
    # bad-tick signature: a large move that is (mostly) reversed on the next bar
    # threshold scales with sqrt(bar length): 0.5% for M1 bars ~ 3.9% for H1 bars
    thr = spike_threshold_pct / 100.0 * np.sqrt(tf_minutes)
    big = np.abs(lr[:-1]) > thr
    reverts = (lr[:-1] * lr[1:] < 0) & (np.abs(lr[1:]) >= 0.8 * np.abs(lr[:-1]))
    spikes = np.where(big & reverts)[0]
    rep["return_spikes"] = int(spikes.size)
    rep["return_spike_definition"] = f"|move| > {thr * 100:.2f}% reversed >= 80% on the next bar"
    rep["return_spike_examples"] = [str(idx[i + 1]) for i in spikes[:10]]
    top = np.argsort(-np.abs(lr))[:10]
    rep["largest_moves"] = [
        {"time": str(idx[i + 1]), "return_pct": round(float(lr[i] * 100), 3),
         "close_before": float(c[i]), "close_after": float(c[i + 1])}
        for i in top
    ]
    # --- gaps (exclude weekend and daily maintenance break) ---
    dt_min = np.diff(idx.as_unit("ns").asi8) / 6e10  # resolution-safe (pandas 3 may use us)
    st = to_server_time(idx)
    gap_mask = dt_min > tf_minutes * 1.5
    gaps = pd.DataFrame({
        "from": idx[:-1][gap_mask], "to": idx[1:][gap_mask], "minutes": dt_min[gap_mask],
        "from_server": st[:-1][gap_mask],
    })
    if len(gaps):
        # Weekend: Friday close (server ~23:5x) to Sunday/Monday open.
        fs = pd.DatetimeIndex(gaps["from_server"])
        weekend = (gaps["minutes"] >= 24 * 60) & (fs.dayofweek >= 4)
        # Daily break: around server midnight (gold pauses ~1h).
        daily_break = (fs.hour >= 23) & (gaps["minutes"] <= 120)
        holiday = gaps["minutes"] >= 12 * 60
        unexpected = gaps[~weekend & ~daily_break]
        rep["gaps_total"] = int(len(gaps))
        rep["gaps_unexpected"] = int(len(unexpected))
        rep["gaps_unexpected_over_60min"] = int((unexpected["minutes"] > 60).sum())
        rep["gaps_long_holiday_like"] = int((holiday & ~weekend).sum())
        big = unexpected.sort_values("minutes", ascending=False).head(15)
        rep["largest_unexpected_gaps"] = [
            {"from": str(r["from"]), "to": str(r["to"]), "minutes": float(r["minutes"])}
            for _, r in big.iterrows()
        ]
    else:
        rep["gaps_total"] = rep["gaps_unexpected"] = rep["gaps_unexpected_over_60min"] = 0
        rep["largest_unexpected_gaps"] = []
    # --- coverage per year / missing weekdays ---
    years = pd.Series(1, index=idx).groupby(idx.year).sum()
    rep["rows_per_year"] = {int(k): int(v) for k, v in years.items()}
    sdates = pd.DatetimeIndex(st.normalize().unique())
    all_wd = pd.bdate_range(sdates.min(), sdates.max())
    missing = all_wd.difference(sdates)
    rep["missing_weekdays"] = int(len(missing))
    rep["missing_weekdays_list"] = [str(d.date()) for d in missing[:60]]
    # --- spread ---
    if "spread_close" in df.columns:
        sp = df["spread_close"].to_numpy()
        valid = ~np.isnan(sp)
        rep["spread_available_ratio"] = float(valid.mean())
        sp = sp[valid]
        if sp.size:
            rep["spread_negative"] = int((sp < 0).sum())
            rep["spread_above_limit"] = int((sp > max_reasonable_spread).sum())
            rep["spread_quantiles"] = {
                str(q): float(np.quantile(sp, q)) for q in [0.05, 0.25, 0.5, 0.75, 0.95, 0.99]
            }
            sp_year = df["spread_close"].groupby(idx.year).median()
            rep["spread_median_per_year"] = {int(k): round(float(v), 4) for k, v in sp_year.items()}
            hour = df["spread_close"].groupby(idx.hour).median()
            rep["spread_median_per_utc_hour"] = {int(k): round(float(v), 4) for k, v in hour.items()}
    rep["ok"] = bool(
        rep["is_sorted"] and rep["duplicate_timestamps"] == 0 and rep["nan_values"] == 0
        and rep["non_positive_prices"] == 0 and rep["ohlc_inconsistent"] == 0
    )
    return rep


def cross_check_daily(ours: pd.Series, ref: pd.Series) -> dict:
    """Compare two daily close series (index = date) from different sources.

    Different sources close the day at different times, so we compare
    daily *returns* (correlation) and the relative level difference.
    """
    a = ours.copy()
    b = ref.copy()
    a.index = pd.DatetimeIndex(a.index).tz_localize(None).normalize()
    b.index = pd.DatetimeIndex(b.index).tz_localize(None).normalize()
    j = pd.concat([a.rename("ours"), b.rename("ref")], axis=1, join="inner").dropna()
    if len(j) < 20:
        return {"overlap_days": int(len(j)), "ok": False}
    rel = (j["ours"] / j["ref"] - 1.0)
    ra = j["ours"].pct_change().dropna()
    rb = j["ref"].pct_change().dropna()
    # weekly returns are robust to different daily cut-off times
    wa = j["ours"].resample("W-FRI").last().pct_change().dropna()
    wb = j["ref"].resample("W-FRI").last().pct_change().dropna()
    return {
        "overlap_days": int(len(j)),
        "first": str(j.index[0].date()),
        "last": str(j.index[-1].date()),
        "median_abs_level_diff_pct": float(rel.abs().median() * 100),
        "p99_abs_level_diff_pct": float(rel.abs().quantile(0.99) * 100),
        "daily_return_corr": float(np.corrcoef(ra, rb)[0, 1]),
        "weekly_return_corr": float(np.corrcoef(wa, wb)[0, 1]),
        "ok": bool(rel.abs().median() < 0.02),
    }
