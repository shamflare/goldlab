"""Compare research rounds (cost per trade, failed checks, best results).

    python scripts/analyze_rounds.py results/real results/real_equiti results/synthetic_equiti
Writes <dir>/analysis.json for each results directory.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from goldlab.research.pipeline import _clean  # noqa: E402

TF_ORDER = ["M5", "M15", "M30", "H1", "H4", "D1"]


def cost_per_trade(run_dir: Path, mode: str = "fractional", part: str = "oos") -> dict:
    rows = []
    for d in sorted((run_dir / "runs").iterdir()):
        f = d / f"trades_{part}_{mode}.parquet"
        if not f.exists():
            continue
        t = pd.read_parquet(f)
        if t.empty or "risk_amount" not in t:
            continue
        t = t[t["risk_amount"] > 0]
        tf = d.name.split("__")[1]
        cost = t["spread_cost"] + t["commission"] + t["slippage_cost"] - t["swap"]
        rows.append(pd.DataFrame({"tf": tf, "cost_r": cost / t["risk_amount"],
                                  "net_r": t["pnl"] / t["risk_amount"],
                                  "swap_r": -t["swap"] / t["risk_amount"],
                                  "bars": t["bars_held"]}))
    if not rows:
        return {}
    a = pd.concat(rows)
    a["gross_r"] = a["net_r"] + a["cost_r"]
    g = a.groupby("tf").agg(trades=("net_r", "size"), cost_r=("cost_r", "mean"),
                            swap_r=("swap_r", "mean"), gross_r=("gross_r", "mean"),
                            net_r=("net_r", "mean"), median_bars=("bars", "median"))
    g = g.reindex([t for t in TF_ORDER if t in g.index])
    return {tf: {k: float(v) for k, v in r.items()} for tf, r in g.iterrows()}


def analyze(run_dir: Path) -> dict:
    lb = pd.read_parquet(run_dir / "leaderboard.parquet")
    meta = json.loads((run_dir / "meta.json").read_text())
    out = {"dir": str(run_dir), "pairs": len(lb), "synthetic": meta.get("synthetic_data"),
           "broker": (meta.get("broker") or {}).get("id", "lab_estimate")}
    for mode, p in (("account", ""), ("fractional", "frac_")):
        st = lb[f"{p}status"].value_counts().to_dict()
        fails = {}
        for d in sorted((run_dir / "runs").iterdir()):
            s = json.loads((d / "summary.json").read_text())
            for k, v in s["modes"][mode]["verdict"]["checks"].items():
                fails[k] = fails.get(k, 0) + (0 if v else 1)
        top = lb.sort_values(f"{p}dsr", ascending=False).head(5)
        out[mode] = {
            "status": st, "failed_checks": fails,
            "top_by_dsr": top[["strategy", "timeframe", f"{p}oos_net_pct", f"{p}oos_pf", f"{p}oos_sharpe",
                               f"{p}oos_max_dd_pct", f"{p}oos_trades", f"{p}dsr", f"{p}hold_net_pct",
                               f"{p}hold_trades"]].to_dict("records"),
            "cost_per_trade": cost_per_trade(run_dir, mode),
            "skip_share_oos": _skip_share(lb, p),
        }
    return out


def _skip_share(lb: pd.DataFrame, p: str) -> dict:
    res = {}
    for tf, g in lb.groupby("timeframe"):
        tr, sk = g[f"{p}oos_trades"].sum(), g[f"{p}oos_skipped"].sum()
        res[tf] = float(sk / (tr + sk) * 100) if (tr + sk) else None
    return res


def main():
    for arg in sys.argv[1:]:
        d = Path(arg)
        a = analyze(d)
        (d / "analysis.json").write_text(json.dumps(_clean(a), ensure_ascii=False, indent=1))
        print(f"== {d}  broker={a['broker']} pairs={a['pairs']}")
        for mode in ("account", "fractional"):
            m = a[mode]
            print(f"  [{mode}] status={m['status']}")
            print(f"  failed checks: {m['failed_checks']}")
            for tf, c in m["cost_per_trade"].items():
                print(f"    {tf:4s} trades={c['trades']:6.0f} cost_R={c['cost_r']:.3f} (swap {c['swap_r']:.3f}) "
                      f"gross_R={c['gross_r']:+.3f} net_R={c['net_r']:+.3f} hold_bars={c['median_bars']:.0f}")
            for r in m["top_by_dsr"][:3]:
                print("    top:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})


if __name__ == "__main__":
    main()
