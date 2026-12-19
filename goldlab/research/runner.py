"""Run the full research protocol for many (strategy, timeframe) pairs."""
from __future__ import annotations

import json
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from goldlab.config import DEFAULT_CONFIG, LabConfig, REAL_RESULTS_DIR, SYNTHETIC_RESULTS_DIR
from goldlab.data.store import load_bars
from goldlab.research.pipeline import StrategyResearch, _clean, finalize_verdict, save_run
from goldlab.validation.multiple_testing import deflated_sharpe
from goldlab.strategies import STRATEGIES
from goldlab.validation.stress import most_volatile_months

_BARS_CACHE: dict = {}


def _bars(tf: str, synthetic: bool) -> pd.DataFrame:
    key = (tf, synthetic)
    if key not in _BARS_CACHE:
        _BARS_CACHE[key] = load_bars(tf, synthetic)
    return _BARS_CACHE[key]


def _job(sid: str, tf: str, synthetic: bool, out_dir: str, cfg: LabConfig, stress_months: list):
    t0 = time.time()
    try:
        bars = _bars(tf, synthetic)
        sr = StrategyResearch(sid, tf, bars, cfg)
        summary, frames = sr.run(stress_months)
        summary["synthetic_data"] = synthetic
        summary["runtime_sec"] = round(time.time() - t0, 1)
        save_run(Path(out_dir), summary, frames)
        return sid, tf, summary, None
    except Exception:  # keep the batch alive, report the failure
        return sid, tf, None, traceback.format_exc()


def apply_multiple_testing(summaries: list, cfg: LabConfig, out_dir: Path):
    """Deflated Sharpe ratio with N = number of strategy/timeframe pairs tested."""
    n_trials = max(len(summaries), 1)
    for s in summaries:
        for mode, md in s["modes"].items():
            st = md.get("oos_daily_stats") or {}
            dsr = deflated_sharpe(st.get("sr"), st.get("T"), st.get("skew"), st.get("kurt"), n_trials)
            md["deflated_sharpe"] = dsr
            md["n_trials"] = n_trials
            checks = dict(md["verdict"]["checks"])
            checks["deflated_sharpe"] = bool(dsr == dsr and dsr >= cfg.criteria.min_deflated_sharpe)
            md["verdict"] = finalize_verdict(checks, md["verdict"]["holdout_pass"])
        d = out_dir / "runs" / f"{s['strategy']}__{s['timeframe']}"
        (d / "summary.json").write_text(json.dumps(_clean(s), ensure_ascii=False, indent=1))


def leaderboard_row(s: dict) -> dict:
    row = {"strategy": s["strategy"], "name_ar": s["name_ar"], "name_en": s["name_en"],
           "family": s["family"], "timeframe": s["timeframe"], "n_combos": s["n_combos"]}
    for mode, md in s["modes"].items():
        p = "" if mode == "account" else "frac_"
        o = md["oos"]
        h = md.get("holdout") or {}
        row.update({
            f"{p}oos_net_profit": o.get("net_profit"), f"{p}oos_net_pct": o.get("net_profit_pct"),
            f"{p}oos_max_dd_pct": o.get("max_drawdown_pct"), f"{p}oos_pf": o.get("profit_factor"),
            f"{p}oos_sharpe": o.get("sharpe"), f"{p}oos_sortino": o.get("sortino"),
            f"{p}oos_win_rate": o.get("win_rate_pct"), f"{p}oos_trades": o.get("trades"),
            f"{p}oos_skipped": o.get("skipped_trades"), f"{p}oos_streak": o.get("longest_losing_streak"),
            f"{p}oos_cagr": o.get("cagr_pct"), f"{p}oos_expectancy_r": o.get("expectancy_r"),
            f"{p}ror": md["monte_carlo"].get("risk_of_ruin"),
            f"{p}dsr": md.get("deflated_sharpe"),
            f"{p}wfe": md.get("wfe"), f"{p}is_oos_corr": md.get("is_oos_rank_corr"),
            f"{p}stress_combined_net": md["stress"].get("combined", {}).get("net_profit"),
            f"{p}final_params": md.get("final_params"),
            f"{p}holdout_traded": md.get("holdout_traded"),
            f"{p}hold_net_profit": h.get("net_profit"), f"{p}hold_net_pct": h.get("net_profit_pct"),
            f"{p}hold_max_dd_pct": h.get("max_drawdown_pct"), f"{p}hold_pf": h.get("profit_factor"),
            f"{p}hold_sharpe": h.get("sharpe"), f"{p}hold_trades": h.get("trades"),
            f"{p}hold_win_rate": h.get("win_rate_pct"),
            f"{p}status": md["verdict"]["status"], f"{p}dev_pass": md["verdict"]["dev_pass"],
        })
    return row


def run_all(synthetic: bool, strategies=None, timeframes=None, workers: int = 4,
            cfg: LabConfig = DEFAULT_CONFIG, out_dir: Path | None = None, extra_meta: dict | None = None):
    out_dir = Path(out_dir or (SYNTHETIC_RESULTS_DIR if synthetic else REAL_RESULTS_DIR))
    out_dir.mkdir(parents=True, exist_ok=True)
    strategies = strategies or list(STRATEGIES)
    timeframes = timeframes or list(cfg.research.timeframes)
    d1 = load_bars("D1", synthetic)
    stress_months = most_volatile_months(d1["close"], k=6)
    jobs = [(s, tf) for s in strategies for tf in timeframes if tf in STRATEGIES[s].timeframes]
    # heavy timeframes first for better load balancing
    order = {"M5": 0, "M15": 1, "M30": 2, "H1": 3, "H4": 4, "D1": 5}
    jobs.sort(key=lambda j: order.get(j[1], 9))
    t0 = time.time()
    summaries, errors = [], {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_job, s, tf, synthetic, str(out_dir), cfg, stress_months) for s, tf in jobs]
        for k, f in enumerate(as_completed(futs), 1):
            sid, tf, summary, err = f.result()
            if err:
                errors[f"{sid}__{tf}"] = err
                print(f"[{k}/{len(jobs)}] {sid} {tf} FAILED", flush=True)
                continue
            summaries.append(summary)
            a = summary["modes"]["account"]
            print(f"[{k}/{len(jobs)}] {sid:16s} {tf:4s} oos_net={a['oos'].get('net_profit', 0):9.1f} "
                  f"trades={a['oos'].get('trades', 0):5d} status={a['verdict']['status']} "
                  f"({summary['runtime_sec']}s, total {time.time() - t0:.0f}s)", flush=True)
    apply_multiple_testing(summaries, cfg, out_dir)
    lb = pd.DataFrame([leaderboard_row(s) for s in summaries])
    if len(lb):
        lb = lb.sort_values(["strategy", "timeframe"]).reset_index(drop=True)
        lb.to_parquet(out_dir / "leaderboard.parquet")
        lb.to_csv(out_dir / "leaderboard.csv", index=False)
    meta = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "synthetic_data": synthetic,
        "config": cfg.to_dict(),
        "stress_months": stress_months,
        "jobs": len(jobs), "completed": len(summaries), "errors": errors,
        "runtime_sec": round(time.time() - t0, 1),
    }
    if extra_meta:
        meta.update(extra_meta)
    (out_dir / "meta.json").write_text(json.dumps(_clean(meta), ensure_ascii=False, indent=1))
    return lb, meta
