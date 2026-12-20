"""Performance metrics computed from an equity curve and a trade list."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from goldlab.data.resample import to_server_time

TRADING_DAYS = 252


def daily_equity(equity: pd.Series) -> pd.Series:
    """Equity at the end of each broker (server) trading day."""
    if len(equity) == 0:
        return equity
    sd = to_server_time(equity.index).normalize()
    return equity.groupby(sd).last()


def max_drawdown(eq_close: np.ndarray, eq_low: np.ndarray | None = None) -> tuple[float, float]:
    """Max drawdown (fraction, USD) from running peak of closing equity to the
    worst intrabar equity (pessimistic equity drawdown)."""
    if len(eq_close) == 0:
        return 0.0, 0.0
    eq_low = eq_close if eq_low is None else np.minimum(eq_low, eq_close)
    peak = np.maximum.accumulate(eq_close)
    # the intrabar low of bar t happens before its close -> compare with the
    # peak reached up to the previous close
    prev_peak = np.concatenate([[max(eq_close[0], eq_low[0])], peak[:-1]])
    prev_peak = np.maximum(prev_peak, np.concatenate([[eq_close[0]], peak[:-1]]))
    dd_usd = np.maximum(prev_peak - eq_low, peak - eq_close)
    ref = np.where(prev_peak - eq_low >= peak - eq_close, prev_peak, peak)
    with np.errstate(divide="ignore", invalid="ignore"):
        dd_pct = np.where(ref > 0, dd_usd / ref, 0.0)
    return float(np.max(dd_pct)), float(np.max(dd_usd))


def longest_losing_streak(pnl: np.ndarray) -> int:
    best = cur = 0
    for p in pnl:
        if p < 0:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return int(best)


def sharpe_sortino(daily_ret: np.ndarray) -> tuple[float, float]:
    r = np.asarray(daily_ret, dtype=float)
    r = r[~np.isnan(r)]
    if r.size < 2:
        return float("nan"), float("nan")
    mu = r.mean()
    sd = r.std(ddof=1)
    sharpe = mu / sd * math.sqrt(TRADING_DAYS) if sd > 0 else float("nan")
    downside = np.sqrt(np.mean(np.minimum(r, 0.0) ** 2))
    sortino = mu / downside * math.sqrt(TRADING_DAYS) if downside > 0 else float("nan")
    return float(sharpe), float(sortino)


def period_returns(eq_daily: pd.Series, initial: float, freq: str) -> pd.Series:
    """Compounded returns per calendar period ('YE' yearly, 'ME' monthly)."""
    if len(eq_daily) == 0:
        return pd.Series(dtype=float)
    end = eq_daily.resample(freq).last().dropna()
    prev = end.shift(1)
    prev.iloc[0] = initial
    return end / prev - 1.0


def daily_return_stats(equity: pd.Series, initial: float) -> dict:
    """Moments of daily returns (inputs of the (deflated) Sharpe ratio)."""
    deq = daily_equity(equity)
    prev = np.concatenate([[initial], deq.to_numpy()[:-1]])
    r = deq.to_numpy() / prev - 1.0
    r = r[np.isfinite(r)]
    if r.size < 3 or r.std() == 0:
        return {"T": int(r.size), "sr": float("nan"), "skew": float("nan"), "kurt": float("nan")}
    mu, sd = r.mean(), r.std(ddof=1)
    z = (r - mu) / r.std()
    return {"T": int(r.size), "sr": float(mu / sd), "skew": float(np.mean(z ** 3)),
            "kurt": float(np.mean(z ** 4))}


def compute_metrics(equity: pd.DataFrame, trades: pd.DataFrame, initial: float,
                    skipped: int = 0) -> dict:
    """All headline metrics. `equity` has columns equity, equity_low (UTC index)."""
    m: dict = {"initial_balance": float(initial)}
    if len(equity) == 0:
        m.update({"trades": 0, "net_profit": 0.0, "final_equity": float(initial)})
        return m
    eq = equity["equity"].to_numpy(dtype=float)
    eql = equity["equity_low"].to_numpy(dtype=float) if "equity_low" in equity else eq
    final = float(eq[-1])
    m["final_equity"] = final
    m["net_profit"] = final - initial
    m["net_profit_pct"] = (final / initial - 1.0) * 100
    dd_pct, dd_usd = max_drawdown(eq, eql)
    m["max_drawdown_pct"] = dd_pct * 100
    m["max_drawdown_usd"] = dd_usd
    days = (equity.index[-1] - equity.index[0]).total_seconds() / 86400.0
    years = max(days / 365.25, 1e-9)
    m["years"] = years
    m["cagr_pct"] = ((final / initial) ** (1.0 / years) - 1.0) * 100 if final > 0 and years > 0.05 else float("nan")
    deq = daily_equity(equity["equity"])
    dret = deq.pct_change().to_numpy()[1:]
    if len(deq):
        dret = np.concatenate([[deq.iloc[0] / initial - 1.0], dret])
    m["sharpe"], m["sortino"] = sharpe_sortino(dret)
    m["calmar"] = (m["cagr_pct"] / m["max_drawdown_pct"]) if m["max_drawdown_pct"] > 0 and not math.isnan(m["cagr_pct"]) else float("nan")
    m["exposure_pct"] = float((equity["position"] != 0).mean() * 100) if "position" in equity else float("nan")
    nt = int(len(trades))
    m["trades"] = nt
    m["skipped_trades"] = int(skipped)
    if nt:
        pnl = trades["pnl"].to_numpy(dtype=float)
        wins = pnl[pnl > 0]
        losses = pnl[pnl < 0]
        gp, gl = wins.sum(), -losses.sum()
        m["gross_profit"] = float(gp)
        m["gross_loss"] = float(gl)
        m["profit_factor"] = float(gp / gl) if gl > 0 else (float("inf") if gp > 0 else float("nan"))
        m["win_rate_pct"] = float(len(wins) / nt * 100)
        m["avg_win"] = float(wins.mean()) if len(wins) else 0.0
        m["avg_loss"] = float(losses.mean()) if len(losses) else 0.0
        m["payoff_ratio"] = float(m["avg_win"] / -m["avg_loss"]) if len(losses) and len(wins) else float("nan")
        m["expectancy_usd"] = float(pnl.mean())
        r = trades["r_multiple"].to_numpy(dtype=float) if "r_multiple" in trades else np.array([np.nan])
        m["expectancy_r"] = float(np.nanmean(r)) if np.isfinite(r).any() else float("nan")
        m["longest_losing_streak"] = longest_losing_streak(pnl)
        m["longest_winning_streak"] = longest_losing_streak(-pnl)
        m["avg_bars_held"] = float(trades["bars_held"].mean()) if "bars_held" in trades else float("nan")
        m["long_trades"] = int((trades["direction"] > 0).sum())
        m["short_trades"] = int((trades["direction"] < 0).sum())
        m["total_commission"] = float(trades["commission"].sum())
        m["total_swap"] = float(trades["swap"].sum())
        m["total_spread_cost"] = float(trades["spread_cost"].sum())
        m["total_slippage_cost"] = float(trades["slippage_cost"].sum())
        m["trades_per_year"] = nt / years
        m["recovery_factor"] = float(m["net_profit"] / dd_usd) if dd_usd > 0 else float("nan")
        reasons = trades["exit_reason"].value_counts()
        m["exit_reasons"] = {str(k): int(v) for k, v in reasons.items()}
    else:
        for k in ["gross_profit", "gross_loss", "avg_win", "avg_loss", "expectancy_usd",
                  "total_commission", "total_swap", "total_spread_cost", "total_slippage_cost"]:
            m[k] = 0.0
        for k in ["profit_factor", "win_rate_pct", "payoff_ratio", "expectancy_r", "avg_bars_held",
                  "recovery_factor"]:
            m[k] = float("nan")
        m["longest_losing_streak"] = m["longest_winning_streak"] = 0
        m["long_trades"] = m["short_trades"] = 0
        m["trades_per_year"] = 0.0
        m["exit_reasons"] = {}
    yr = period_returns(deq, initial, "YE")
    m["annual_returns_pct"] = {str(k.year): float(v * 100) for k, v in yr.items()}
    m["positive_years"] = int((yr > 0).sum())
    m["n_years"] = int(len(yr))
    mo = period_returns(deq, initial, "ME")
    m["monthly_returns_pct"] = {k.strftime("%Y-%m"): float(v * 100) for k, v in mo.items()}
    m["positive_months_pct"] = float((mo > 0).mean() * 100) if len(mo) else float("nan")
    return m


def result_metrics(res) -> dict:
    return compute_metrics(res.equity, res.trades, res.initial_balance, res.skipped_trades)
