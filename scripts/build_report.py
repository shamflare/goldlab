"""Generate docs/RESULTS_AR.md (tables) straight from results/real - no hand-typed numbers."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
REAL = ROOT / "results" / "real"
SYN = ROOT / "results" / "synthetic"
OUT = ROOT / "docs" / "RESULTS_AR.md"
TF_ORDER = ["M5", "M15", "M30", "H1", "H4", "D1"]
STATUS = {"candidate": "مرشّحة", "rejected_dev": "مرفوضة (تطوير)", "rejected_holdout": "مرفوضة (نهائي)"}
CHECKS = {"enough_trades": "صفقات≥60", "net_profit_positive": "ربح>0", "profit_factor": "PF≥1.15",
          "max_drawdown": "DD≤30%", "risk_of_ruin": "RoR≤5%", "positive_years": "سنوات رابحة",
          "survives_combined_stress": "ضغط مركّب", "deflated_sharpe": "DSR≥0.95"}


def f(x, d=2, suf=""):
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return "—"
    if abs(x) >= 1e8:
        return "∞"
    return f"{x:,.{d}f}{suf}"


def table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(v) for v in r.values) + " |")
    return "\n".join(lines)


def summaries():
    out = {}
    for d in sorted((REAL / "runs").glob("*__*")):
        s = json.loads((d / "summary.json").read_text())
        out[(s["strategy"], s["timeframe"])] = s
    return out


def main():
    global REAL, OUT
    if len(sys.argv) > 2:  # developer check: build_report.py <results_dir> <out.md>
        REAL, OUT = Path(sys.argv[1]), Path(sys.argv[2])
    lb = pd.read_parquet(REAL / "leaderboard.parquet")
    meta = json.loads((REAL / "meta.json").read_text())
    dq_path = REAL / "data_quality.json"
    if not dq_path.exists():  # the data are shared by all research rounds
        dq_path = ROOT / "results" / "real" / "data_quality.json"
    dq = json.loads(dq_path.read_text()) if dq_path.exists() else {}
    S = summaries()
    lb["tf_order"] = lb["timeframe"].map({t: i for i, t in enumerate(TF_ORDER)})
    lb = lb.sort_values(["strategy", "tf_order"])
    try:
        rel = REAL.resolve().relative_to(ROOT)
    except ValueError:
        rel = REAL
    broker = meta.get("broker") or {}
    md = [f"# نتائج GoldLab التفصيلية (مولَّدة آلياً من `{rel}`)", "",
          f"> وقت التوليد: {meta['generated_utc']} — بيانات حقيقية: {not meta['synthetic_data']} — "
          f"أزواج مكتملة: {meta['completed']}/{meta['jobs']}"
          + (f" — تكاليف: {broker.get('name_ar')}" if broker else ""), ""]
    # ---- data
    if dq:
        md += ["## البيانات", ""]
        rows = [{"الفريم": tf, "عدد الشموع": f(v["bars"], 0), "من": v["start"][:16], "إلى": v["end"][:16],
                 "وسيط السبريد $": f(v["median_spread_open"], 3), "وسيط مدى الشمعة $": f(v["median_range"], 2)}
                for tf, v in sorted(dq.get("timeframes", {}).items(), key=lambda kv: TF_ORDER.index(kv[0]))]
        md += [table(pd.DataFrame(rows)), ""]
        for key, name in (("m1_quality", "بيانات الأسعار M1 (HistData + سد الساعات الناقصة من Dukascopy)"),
                          ("h1_quality", "بيانات Dukascopy الساعية (للسبريد والتحقق فقط؛ كاملة حتى 2023/06 ثم عيّنة أشهر)")):
            q = dq.get(key)
            if q:
                md += [f"**جودة {name}:** صفوف {f(q['rows'], 0)}، تكرار {q['duplicate_timestamps']}، مفقود {q['nan_values']}، "
                       f"OHLC غير متسق {q['ohlc_inconsistent']}، قفزات شاذة {q['return_spikes']}، فجوات غير متوقعة "
                       f"{q.get('gaps_unexpected', 0)} (منها > 60 دقيقة: {q.get('gaps_unexpected_over_60min', 0)})، "
                       f"أيام عمل مفقودة {q['missing_weekdays']}، سليم: {'نعم' if q['ok'] else 'لا'}.", ""]
        pt = dq.get("patch")
        if pt:
            md += [f"**سد الفجوات:** {pt['missing_hours_in_histdata']} ساعة غائبة في HistData وموجودة في Dukascopy "
                   f"(حسب السنة: {pt['by_year']})؛ سُدّ منها {pt.get('hours_patched_at_minute_level', 0)} على مستوى الدقيقة "
                   f"و{pt.get('hours_patched_from_dukascopy_hourly', 0)} على مستوى الساعة.", ""]
        iv = dq.get("intraday_vs_dukascopy_h1")
        if iv and iv.get("overlap_hours"):
            lag = iv.get("return_corr_by_lag_hours", {})
            md += [f"**تطابق HistData مع Dukascopy (ساعياً):** {iv['overlap_hours']:,} ساعة مشتركة، ارتباط العوائد "
                   f"{f(iv.get('hourly_return_corr'), 4)} (بإزاحة −1/0/+1 ساعة: {f(lag.get('-1'), 3)} / {f(lag.get('0'), 4)} / {f(lag.get('1'), 3)})، "
                   f"إغلاقات متطابقة {f((iv.get('share_hours_identical_close') or 0) * 100, 1, '%')}.", ""]
            sp = dq.get("spread_model_median_by_year", {})
            md += ["**وسيط السبريد الحقيقي (Dukascopy) حسب السنة:** " + "، ".join(f"{y}: {f(v, 2)}$" for y, v in sp.items()), ""]
        cc = dq.get("cross_check")
        if cc and cc.get("overlap_days"):
            md += [f"**مقارنة مع مصدر مستقل ({cc['reference']}):** أيام مشتركة {cc['overlap_days']}، "
                   f"ارتباط العوائد اليومية {f(cc.get('daily_return_corr'), 4)}، الأسبوعية {f(cc.get('weekly_return_corr'), 4)}، "
                   f"وسيط فارق المستوى {f(cc.get('median_abs_level_diff_pct'), 3, '%')}.", ""]
    # ---- leaderboard
    for mode, pre, title in (("account", "", "حساب حقيقي 500$ (حد أدنى 0.01 لوت، تخطي الصفقة إذا تجاوزت المخاطرة 3%)"),
                             ("fractional", "frac_", "تحليل الحافة (لوتات كسرية، مخاطرة 1%)")):
        md += [f"## Walk-Forward خارج العينة 2019–2024 — {title}", ""]
        rows = []
        for r in lb.itertuples():
            g = lambda k: getattr(r, pre + k)
            rows.append({"الاستراتيجية": r.name_ar, "الفريم": r.timeframe, "صافي $": f(g("oos_net_profit")),
                         "صافي %": f(g("oos_net_pct"), 1), "DD %": f(g("oos_max_dd_pct"), 1), "PF": f(g("oos_pf")),
                         "شارب": f(g("oos_sharpe")), "سورتينو": f(g("oos_sortino")), "فوز %": f(g("oos_win_rate"), 1),
                         "صفقات": f(g("oos_trades"), 0), "متخطاة": f(g("oos_skipped"), 0),
                         "خسائر متتالية": f(g("oos_streak"), 0), "RoR": f(g("ror"), 3), "DSR": f(g("dsr")),
                         "ضغط مركّب $": f(g("stress_combined_net")), "الحكم": STATUS[g("status")]})
        md += [table(pd.DataFrame(rows)), ""]
        md += [f"### الاختبار النهائي المحجوز ({meta['config']['research']['dev_end'][:10]} → نهاية البيانات) — {title}", ""]
        rows = []
        for r in lb.itertuples():
            g = lambda k: getattr(r, pre + k)
            if g("hold_trades") is None or (isinstance(g("hold_trades"), float) and math.isnan(g("hold_trades"))):
                continue
            rows.append({"الاستراتيجية": r.name_ar, "الفريم": r.timeframe,
                         "مُختارة": "نعم" if g("holdout_traded") else "للاطلاع", "الإعدادات": g("final_params") or "—",
                         "صافي $": f(g("hold_net_profit")), "صافي %": f(g("hold_net_pct"), 1),
                         "DD %": f(g("hold_max_dd_pct"), 1), "PF": f(g("hold_pf")), "شارب": f(g("hold_sharpe")),
                         "صفقات": f(g("hold_trades"), 0), "فوز %": f(g("hold_win_rate"), 1)})
        md += [table(pd.DataFrame(rows)) if rows else "لا توجد صفقات.", ""]
        # checks matrix
        md += [f"### مصفوفة شروط القبول — {title}", ""]
        rows = []
        for (sid, tf), s in sorted(S.items(), key=lambda kv: (kv[0][0], TF_ORDER.index(kv[0][1]))):
            v = s["modes"][mode]["verdict"]
            row = {"الاستراتيجية": s["name_ar"], "الفريم": tf}
            row.update({CHECKS[k]: ("✅" if ok else "❌") for k, ok in v["checks"].items()})
            rows.append(row)
        md += [table(pd.DataFrame(rows)), ""]
    # ---- annual returns of every pair (account mode)
    md += ["## العائد السنوي % (Walk-Forward خارج العينة، حساب 500$)", ""]
    rows = []
    for (sid, tf), s in sorted(S.items(), key=lambda kv: (kv[0][0], TF_ORDER.index(kv[0][1]))):
        yr = s["modes"]["account"]["oos"].get("annual_returns_pct") or {}
        row = {"الاستراتيجية": s["name_ar"], "الفريم": tf}
        row.update({y: f(v, 1) for y, v in yr.items()})
        rows.append(row)
    md += [table(pd.DataFrame(rows).fillna("—")), ""]
    # ---- costs
    md += ["## التكاليف المدفوعة في Walk-Forward (حساب 500$)", ""]
    rows = []
    for (sid, tf), s in sorted(S.items(), key=lambda kv: (kv[0][0], TF_ORDER.index(kv[0][1]))):
        o = s["modes"]["account"]["oos"]
        if not o.get("trades"):
            continue
        rows.append({"الاستراتيجية": s["name_ar"], "الفريم": tf, "سبريد $": f(o.get("total_spread_cost")),
                     "انزلاق $": f(o.get("total_slippage_cost")), "عمولة $": f(o.get("total_commission")),
                     "تبييت $": f(o.get("total_swap")), "إجمالي الأرباح $": f(o.get("gross_profit")),
                     "إجمالي الخسائر $": f(o.get("gross_loss"))})
    md += [table(pd.DataFrame(rows)) if rows else "—", ""]
    # ---- stress months
    md += ["## أكثر الأشهر تذبذباً للذهب (مختارة آلياً)", "", ", ".join(meta.get("stress_months", [])), ""]
    OUT.write_text("\n".join(md), encoding="utf-8")
    print(f"written {OUT} ({len(md)} lines)")


if __name__ == "__main__":
    main()
