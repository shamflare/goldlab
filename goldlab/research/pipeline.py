"""Walk-forward research pipeline for one (strategy, timeframe) pair.

Protocol (fixed in advance):
 1. Signals for walk-forward are computed on DEVELOPMENT bars only (< dev_end);
    the hold-out bars are never loaded into that computation.
 2. Every parameter combination is backtested on every IS and OOS window
    (each window starts with a fresh account) -> grid table.
 3. For each window the parameters are chosen using IS results ONLY:
    highest daily Sharpe among combos with >= min_is_trades, net > 0 and
    PF > 1. If no combo qualifies the strategy stays flat in that OOS window
    (capital protection).
 4. OOS windows are chained with compounding -> walk-forward OOS equity.
 5. Monte Carlo + stress tests run on the walk-forward OOS result.
 6. Final parameters = the same selection on the last IS window
    (last `is_years` of development). They are applied ONCE to the hold-out.
Two sizing modes are evaluated: 'account' (real $500 account, min lot 0.01,
lot step 0.01, trades skipped if the min lot would risk > max_risk) and
'fractional' (same 1% risk, fractional lots allowed) which measures the raw
edge independently of the account size.
"""
from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from goldlab.config import LabConfig
from goldlab.data.resample import to_server_time
from goldlab.engine.backtest import (PreparedBars, Signals, kernel_to_result, simulate_arrays)
from goldlab.metrics import compute_metrics, daily_return_stats, max_drawdown, sharpe_sortino
from goldlab.strategies import STRATEGIES, make_signals, params_label
from goldlab.validation.montecarlo import monte_carlo
from goldlab.validation.splits import (_ts, final_selection_window, slice_bounds,
                                       walk_forward_windows)
from goldlab.validation.stress import SCENARIOS, period_performance

MODES = ("account", "fractional")


def fast_metrics(out, day_end: np.ndarray, initial: float, years: float) -> dict:
    eq_c, eq_l, _pos, skipped = out[0], out[1], out[2], out[3]
    pnl, risk = out[11], out[15]
    final = float(eq_c[-1])
    dd, _ = max_drawdown(eq_c, eq_l)
    de = day_end.copy()
    de[-1] = True
    d_eq = eq_c[de]
    prev = np.concatenate([[initial], d_eq[:-1]])
    sharpe, sortino = sharpe_sortino(d_eq / prev - 1.0)
    nt = len(pnl)
    gp = pnl[pnl > 0].sum()
    gl = -pnl[pnl < 0].sum()
    pf = gp / gl if gl > 0 else (math.inf if gp > 0 else math.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(risk > 0, pnl / risk, np.nan)
    return {
        "net_profit_pct": (final / initial - 1) * 100,
        "cagr_pct": ((final / initial) ** (1 / years) - 1) * 100 if final > 0 and years > 0 else -100.0,
        "max_drawdown_pct": dd * 100,
        "sharpe": sharpe,
        "sortino": sortino,
        "profit_factor": pf,
        "trades": nt,
        "win_rate_pct": float((pnl > 0).mean() * 100) if nt else math.nan,
        "expectancy_r": float(np.nanmean(r)) if nt else math.nan,
        "skipped_trades": int(skipped),
    }


class StrategyResearch:
    def __init__(self, strategy_id: str, tf: str, bars_full: pd.DataFrame, cfg: LabConfig):
        self.sid = strategy_id
        self.spec = STRATEGIES[strategy_id]
        self.tf = tf
        self.cfg = cfg
        rc = cfg.research
        sidx = to_server_time(bars_full.index)
        keep = sidx >= pd.Timestamp(rc.data_start)
        bars_full = bars_full[keep]
        bars_full.attrs["tf"] = tf
        self.bars_full = bars_full
        self.sidx_full = sidx[keep]  # naive broker server time, used for all slicing
        self.dev_end = _ts(rc.dev_end)
        nd, _ = slice_bounds(self.sidx_full, self.dev_end, None)
        self.sidx_dev = self.sidx_full[:nd]
        self.bars_dev = bars_full.iloc[:nd]
        self.bars_dev.attrs["tf"] = tf
        self.windows = walk_forward_windows(rc)
        self.final_window = final_selection_window(rc)
        self.combos = self.spec.combos()
        self.accounts = {"account": cfg.account,
                         "fractional": replace(cfg.account, fractional_lots=True)}
        self.pb_dev = PreparedBars(self.bars_dev, cfg.costs)
        self._sig_cache: dict[int, Signals] = {}
        self._sig_full_cache: dict[int, Signals] = {}

    # ------------------------------------------------------------ helpers
    def signals_dev(self, cid: int) -> Signals:
        if cid not in self._sig_cache:
            self._sig_cache[cid] = make_signals(self.sid, self.bars_dev, self.combos[cid])
        return self._sig_cache[cid]

    def _years(self, a: int, b: int, index) -> float:
        if b <= a:
            return 0.0
        return max((index[b - 1] - index[a]).total_seconds() / 86400 / 365.25, 1e-6)

    # ------------------------------------------------------------ pass 1
    def evaluate_grid(self) -> pd.DataFrame:
        rows = []
        idx = self.bars_dev.index
        sidx = self.sidx_dev
        segs = []
        for w in self.windows + [self.final_window]:
            segs.append((w.name, "IS", *slice_bounds(sidx, w.is_start, w.is_end)))
            if w.oos_start is not None:
                segs.append((w.name, "OOS", *slice_bounds(sidx, w.oos_start, w.oos_end)))
        init = self.cfg.account.initial_balance
        for cid, params in enumerate(self.combos):
            sig = make_signals(self.sid, self.bars_dev, params)
            for wname, seg, a, b in segs:
                if b - a < 30:
                    continue
                yrs = self._years(a, b, idx)
                for mode, acct in self.accounts.items():
                    out = simulate_arrays(self.pb_dev, sig, a, b, self.cfg.costs, acct,
                                          self.cfg.instrument, init)
                    fm = fast_metrics(out, self.pb_dev.day_end[a:b], init, yrs)
                    rows.append({"combo_id": cid, "params": params_label(params), "window": wname,
                                 "segment": seg, "mode": mode, **fm})
        self.grid = pd.DataFrame(rows)
        return self.grid

    def select(self, window: str, mode: str) -> int | None:
        g = self.grid
        g = g[(g["window"] == window) & (g["segment"] == "IS") & (g["mode"] == mode)]
        ok = g[(g["trades"] >= self.cfg.research.min_is_trades) & (g["net_profit_pct"] > 0)
               & (g["profit_factor"] > 1.0)]
        if ok.empty:
            return None
        return int(ok.sort_values(["sharpe", "net_profit_pct"], ascending=False).iloc[0]["combo_id"])

    def best_is_any(self, window: str, mode: str) -> int | None:
        g = self.grid
        g = g[(g["window"] == window) & (g["segment"] == "IS") & (g["mode"] == mode) & (g["trades"] > 0)]
        if g.empty:
            return None
        return int(g.sort_values(["sharpe", "net_profit_pct"], ascending=False).iloc[0]["combo_id"])

    # ------------------------------------------------------------ pass 2
    def chain_oos(self, selection: dict, mode: str, costs=None, delay: int = 0):
        costs = costs or self.cfg.costs
        acct = self.accounts[mode]
        init = self.cfg.account.initial_balance
        bal = init
        eqs, trs, skipped = [], [], 0
        idx = self.bars_dev.index
        for w in self.windows:
            a, b = slice_bounds(self.sidx_dev, w.oos_start, w.oos_end)
            if b <= a:
                continue
            cid = selection.get(w.name)
            if cid is None:
                eqs.append(pd.DataFrame({"equity": bal, "equity_low": bal, "position": 0}, index=idx[a:b]))
                continue
            sig = self.signals_dev(cid)
            if delay:
                sig = sig.delayed(delay)
            out = simulate_arrays(self.pb_dev, sig, a, b, costs, acct, self.cfg.instrument, bal)
            res = kernel_to_result(out, idx[a:b], bal)
            res.trades["window"] = w.name
            res.trades["params"] = params_label(self.combos[cid])
            eqs.append(res.equity)
            trs.append(res.trades)
            skipped += res.skipped_trades
            bal = res.final_equity
        equity = pd.concat(eqs) if eqs else pd.DataFrame(columns=["equity", "equity_low", "position"])
        trades = pd.concat(trs, ignore_index=True) if trs else pd.DataFrame()
        if trades.empty:
            trades = pd.DataFrame(columns=["pnl", "return_pct", "r_multiple", "direction"])
        return equity, trades, skipped

    def run_holdout(self, cid: int | None, mode: str, costs=None, delay: int = 0):
        costs = costs or self.cfg.costs
        acct = self.accounts[mode]
        init = self.cfg.account.initial_balance
        a, b = slice_bounds(self.sidx_full, self.dev_end, None)
        if b <= a or cid is None:
            return None
        if cid not in self._sig_full_cache:
            self._sig_full_cache[cid] = make_signals(self.sid, self.bars_full, self.combos[cid])
        sig = self._sig_full_cache[cid]
        if delay:
            sig = sig.delayed(delay)
        pb = PreparedBars(self.bars_full.iloc[a:b], self.cfg.costs)
        sig = sig.slice(a, b)
        out = simulate_arrays(pb, sig, 0, b - a, costs, acct, self.cfg.instrument, init)
        return kernel_to_result(out, self.bars_full.index[a:b], init)

    # ------------------------------------------------------------ diagnostics
    def is_oos_correlation(self, mode: str) -> float:
        g = self.grid[self.grid["mode"] == mode]
        cors = []
        for w in self.windows:
            gi = g[(g["window"] == w.name) & (g["segment"] == "IS")].set_index("combo_id")["sharpe"]
            go = g[(g["window"] == w.name) & (g["segment"] == "OOS")].set_index("combo_id")["sharpe"]
            j = pd.concat([gi, go], axis=1, join="inner").replace([np.inf, -np.inf], np.nan).dropna()
            if len(j) >= 4 and j.iloc[:, 0].std() > 0 and j.iloc[:, 1].std() > 0:
                cors.append(j.iloc[:, 0].rank().corr(j.iloc[:, 1].rank()))
        return float(np.mean(cors)) if cors else float("nan")

    # ------------------------------------------------------------ main
    def run(self, stress_months: list[str] | None = None) -> dict:
        rc, crit = self.cfg.research, self.cfg.criteria
        self.evaluate_grid()
        summary = {
            "strategy": self.sid, "name_en": self.spec.name_en, "name_ar": self.spec.name_ar,
            "family": self.spec.family, "timeframe": self.tf, "n_combos": len(self.combos),
            "windows": [w.to_dict() for w in self.windows],
            "final_window": self.final_window.to_dict(),
            "holdout_start": str(self.dev_end.date()),
            "data_end": str(self.bars_full.index[-1]),
            "modes": {},
        }
        frames = {"grid": self.grid}
        for mode in MODES:
            sel = {w.name: self.select(w.name, mode) for w in self.windows}
            eq, tr, skipped = self.chain_oos(sel, mode)
            m_oos = compute_metrics(eq, tr, self.cfg.account.initial_balance, skipped)
            # walk-forward efficiency: OOS CAGR vs average IS CAGR of the chosen params
            g = self.grid[(self.grid["mode"] == mode) & (self.grid["segment"] == "IS")]
            is_cagr = [g[(g["window"] == w) & (g["combo_id"] == c)]["cagr_pct"].iloc[0]
                       for w, c in sel.items() if c is not None]
            wfe = (m_oos.get("cagr_pct", float("nan")) / np.mean(is_cagr)
                   if is_cagr and np.mean(is_cagr) > 0 else float("nan"))
            mc = monte_carlo(tr["return_pct"].to_numpy() if len(tr) else [],
                             initial=self.cfg.account.initial_balance, n_sims=rc.mc_simulations,
                             seed=rc.mc_seed, ruin_dd=rc.ruin_drawdown)
            # stress on the walk-forward OOS chain
            stress = {}
            for name, (mult, delay, _label) in SCENARIOS.items():
                if name == "base":
                    sm = m_oos
                else:
                    e2, t2, s2 = self.chain_oos(sel, mode, self.cfg.costs.scaled(**mult), delay)
                    sm = compute_metrics(e2, t2, self.cfg.account.initial_balance, s2)
                stress[name] = _short(sm)
            # final parameter choice and hold-out
            final_cid = self.select(self.final_window.name, mode)
            info_cid = final_cid if final_cid is not None else self.best_is_any(self.final_window.name, mode)
            hold = self.run_holdout(info_cid, mode)
            m_hold = (compute_metrics(hold.equity, hold.trades, hold.initial_balance, hold.skipped_trades)
                      if hold is not None else None)
            hold_stress = {}
            if info_cid is not None:
                for name in ("spread_x2", "delay_1bar", "combined"):
                    mult, delay, _ = SCENARIOS[name]
                    h2 = self.run_holdout(info_cid, mode, self.cfg.costs.scaled(**mult), delay)
                    hold_stress[name] = _short(compute_metrics(h2.equity, h2.trades, h2.initial_balance,
                                                               h2.skipped_trades))
            verdict = evaluate_criteria(m_oos, mc, stress, crit, m_hold, final_cid is not None)
            summary["modes"][mode] = {
                "selection": {w: (params_label(self.combos[c]) if c is not None else None)
                              for w, c in sel.items()},
                "selection_ids": sel,
                "oos": m_oos,
                "oos_daily_stats": daily_return_stats(eq["equity"], self.cfg.account.initial_balance) if len(eq) else None,
                "wfe": wfe,
                "is_oos_rank_corr": self.is_oos_correlation(mode),
                "monte_carlo": mc,
                "stress": stress,
                "stress_months": period_performance(eq["equity"], stress_months or []) if len(eq) else {},
                "final_params": params_label(self.combos[final_cid]) if final_cid is not None else None,
                "final_params_dict": self.combos[final_cid] if final_cid is not None else None,
                "holdout_params_info": params_label(self.combos[info_cid]) if info_cid is not None else None,
                "holdout_traded": final_cid is not None,
                "holdout": m_hold,
                "holdout_stress": hold_stress,
                "verdict": verdict,
            }
            frames[f"equity_oos_{mode}"] = daily_curve(eq)
            frames[f"trades_oos_{mode}"] = tr
            if hold is not None:
                frames[f"equity_holdout_{mode}"] = daily_curve(hold.equity)
                frames[f"trades_holdout_{mode}"] = hold.trades
        return summary, frames


def _short(m: dict) -> dict:
    keys = ["net_profit", "net_profit_pct", "max_drawdown_pct", "profit_factor", "sharpe", "trades",
            "win_rate_pct", "cagr_pct", "skipped_trades"]
    return {k: m.get(k) for k in keys}


def daily_curve(equity: pd.DataFrame) -> pd.DataFrame:
    """Compress an intraday equity curve to one row per UTC day."""
    if equity is None or len(equity) == 0:
        return pd.DataFrame(columns=["equity", "equity_low"])
    e = equity[["equity", "equity_low"]].astype(float)
    day = to_server_time(e.index).normalize()  # broker trading day
    out = e.groupby(day).agg(equity=("equity", "last"), equity_low=("equity_low", "min"))
    out.index.name = "date"
    return out


def evaluate_criteria(m_oos: dict, mc: dict, stress: dict, crit, m_hold, selected_final: bool) -> dict:
    """Pass/fail on development (walk-forward OOS) data, then hold-out check."""
    checks = {}
    trades = m_oos.get("trades", 0) or 0
    pf = m_oos.get("profit_factor", float("nan"))
    checks["enough_trades"] = trades >= crit.min_oos_trades
    checks["net_profit_positive"] = (m_oos.get("net_profit", 0) or 0) > 0
    checks["profit_factor"] = bool(np.isfinite(pf) and pf >= crit.min_profit_factor) if pf is not None else False
    checks["max_drawdown"] = (m_oos.get("max_drawdown_pct", 100) or 0) <= crit.max_drawdown * 100
    ror = mc.get("risk_of_ruin")
    checks["risk_of_ruin"] = ror is not None and ror <= crit.max_risk_of_ruin
    ny = m_oos.get("n_years", 0) or 0
    checks["positive_years"] = ny > 0 and m_oos.get("positive_years", 0) / ny >= crit.min_positive_year_ratio
    comb = stress.get("combined", {})
    checks["survives_combined_stress"] = (comb.get("net_profit") or -1) > 0
    hold_pass = None
    if m_hold is not None and selected_final:
        hpf = m_hold.get("profit_factor", float("nan"))
        hold_pass = bool((m_hold.get("net_profit", 0) or 0) > 0 and hpf is not None and np.isfinite(hpf) and hpf >= 1.0)
    return finalize_verdict({k: bool(v) for k, v in checks.items()}, hold_pass)


def finalize_verdict(checks: dict, hold_pass) -> dict:
    dev_pass = all(checks.values())
    if not dev_pass:
        status = "rejected_dev"
    elif hold_pass:
        status = "candidate"
    else:
        status = "rejected_holdout"
    return {"checks": checks, "dev_pass": bool(dev_pass), "holdout_pass": hold_pass, "status": status}


def save_run(out_dir: Path, summary: dict, frames: dict):
    d = out_dir / "runs" / f"{summary['strategy']}__{summary['timeframe']}"
    d.mkdir(parents=True, exist_ok=True)
    for name, df in frames.items():
        if df is None:
            continue
        df = df.copy()
        for c in df.columns:
            if df[c].dtype == object:
                df[c] = df[c].astype(str)
        df.to_parquet(d / f"{name}.parquet")
    (d / "summary.json").write_text(json.dumps(_clean(summary), ensure_ascii=False, indent=1))
    return d


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        f = float(o)
        if math.isnan(f):
            return None
        if math.isinf(f):
            return 1e9 if f > 0 else -1e9
        return f
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, pd.Timestamp):
        return str(o)
    return o
