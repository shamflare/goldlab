"""Time splits: rolling walk-forward windows inside the development period and
an untouched final hold-out period."""
from __future__ import annotations

from dataclasses import dataclass, asdict

import pandas as pd

from goldlab.config import ResearchConfig


@dataclass(frozen=True)
class Window:
    name: str
    is_start: pd.Timestamp
    is_end: pd.Timestamp  # exclusive
    oos_start: pd.Timestamp | None
    oos_end: pd.Timestamp | None  # exclusive

    def to_dict(self):
        return {k: (str(v.date()) if isinstance(v, pd.Timestamp) else v) for k, v in asdict(self).items()}


def _ts(s) -> pd.Timestamp:
    t = pd.Timestamp(s)
    return t.tz_localize("UTC") if t.tz is None else t.tz_convert("UTC")


def walk_forward_windows(cfg: ResearchConfig) -> list[Window]:
    """Rolling windows: IS = `is_years` years, OOS = the following `oos_years`.

    All OOS windows end on or before cfg.dev_end, so the hold-out is never
    touched during walk-forward optimisation.
    """
    if cfg.oos_years <= 0 or cfg.is_years <= 0:
        raise ValueError("is_years and oos_years must be positive")
    dev_end = _ts(cfg.dev_end)
    out = []
    y = cfg.first_oos_year
    while True:
        oos_s = _ts(f"{y}-01-01")
        oos_e = _ts(f"{y + cfg.oos_years}-01-01")
        if oos_e > dev_end:
            break
        is_s = _ts(f"{y - cfg.is_years}-01-01")
        out.append(Window(f"WF{len(out) + 1}:{y}", is_s, oos_s, oos_s, oos_e))
        y += cfg.oos_years
    return out


def final_selection_window(cfg: ResearchConfig) -> Window:
    """Parameters for the hold-out are chosen on the last `is_years` of the
    development period - exactly the next step of the walk-forward."""
    dev_end = _ts(cfg.dev_end)
    is_s = _ts(f"{dev_end.year - cfg.is_years}-01-01")
    return Window("FINAL", is_s, dev_end, None, None)


def holdout_range(cfg: ResearchConfig, data_end: pd.Timestamp) -> tuple[pd.Timestamp, pd.Timestamp]:
    return _ts(cfg.dev_end), data_end


def slice_bounds(index: pd.DatetimeIndex, start, end) -> tuple[int, int]:
    """Integer positions [a, b) of bars whose time is in [start, end).

    If `index` is naive it is interpreted as broker SERVER time, and the
    window dates are taken as server dates (a trading day belongs to the
    year/month it is dated in, like on an MT5 chart).
    """
    def conv(t):
        t = _ts(t)
        return t.tz_localize(None) if index.tz is None else t
    a = int(index.searchsorted(conv(start), side="left"))
    b = int(index.searchsorted(conv(end), side="left")) if end is not None else len(index)
    return a, b
