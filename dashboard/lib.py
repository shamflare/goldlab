"""Helpers for the GoldLab Streamlit dashboard: loading, styling, charts."""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

RESULTS = ROOT / "results"
# GOLDLAB_REAL_DIR is a developer override (UI testing). Whatever directory is
# used, results whose meta.json says synthetic_data=true get a loud banner.
REAL = Path(os.environ.get("GOLDLAB_REAL_DIR", RESULTS / "real"))
SYNTH = RESULTS / "synthetic"
# data-quality report and engine validation are produced once (round 1)
REAL_R1 = RESULTS / "real"
SYNTH_R1 = RESULTS / "synthetic"
# research rounds shown in the sidebar: (real results, random-price results, label)
ROUNDS = {
    "r2": (RESULTS / "real_equiti", RESULTS / "synthetic_equiti",
           "الجولة 2 — تكاليف Equiti المنشورة + 4 استراتيجيات جديدة"),
    "r1": (RESULTS / "real", RESULTS / "synthetic", "الجولة 1 — تكاليف تقديرية متحفظة"),
}

# ---- validated reference palette (dataviz skill) --------------------------
LIGHT = dict(surface="#ffffff", ink="#191919", ink2="#666666", grid="#e7e7e7", axis="#c2c2c2",
             s1="#257de0", s2="#f47230", s3="#00b894", s4="#f2a600", s8="#ec4647",
             mid="#efefef", good="#006c10")
DARK = dict(surface="#191919", ink="#efefef", ink2="#9c9c9c", grid="#303030", axis="#474747",
            s1="#338ced", s2="#e76624", s3="#00a888", s4="#d28e05", s8="#eb6263",
            mid="#383838", good="#53c556")
SERIES = ["s1", "s2", "s3", "s4"]

STATUS_AR = {
    "candidate": "✅ مرشّحة لمزيد من التطوير",
    "rejected_dev": "⛔ مرفوضة في فترة التطوير",
    "rejected_holdout": "⚠️ نجحت في التطوير وفشلت في الاختبار النهائي",
}
CHECK_AR = {
    "enough_trades": "عدد صفقات كافٍ (≥ 60) خارج العينة",
    "net_profit_positive": "ربح صافٍ موجب بعد كل التكاليف",
    "profit_factor": "عامل الربح ≥ 1.15",
    "max_drawdown": "أقصى تراجع للرصيد ≤ 30%",
    "risk_of_ruin": "خطر الإفلاس (تراجع 50%) ≤ 5% في مونت كارلو",
    "positive_years": "نصف السنوات على الأقل رابحة",
    "survives_combined_stress": "تبقى رابحة في سيناريو الضغط المركّب",
    "deflated_sharpe": "شارب المُصحَّح لتعدد الاختبارات (DSR) ≥ 0.95",
}
MODE_AR = {"account": "حساب حقيقي 500$ (حد أدنى 0.01 لوت)", "fractional": "تحليل الحافة (لوتات كسرية)"}
TF_ORDER = ["M5", "M15", "M30", "H1", "H4", "D1"]
SCENARIO_AR = {
    "base": "الأساس", "spread_x2": "سبريد ×2", "spread_x3": "سبريد ×3", "slippage_x3": "انزلاق ×3",
    "commission_x2": "عمولة ×2", "swap_x2": "تبييت ×2", "delay_1bar": "تأخير شمعة",
    "combined": "مركّب قاسٍ",
}
EXIT_AR = {"signal": "إشارة خروج", "stop_loss": "وقف خسارة", "take_profit": "جني ربح", "time": "مهلة زمنية",
           "stop_out": "إغلاق قسري للهامش", "end_of_test": "نهاية الفترة"}


def palette() -> dict:
    try:
        dark = st.context.theme.type == "dark"
    except Exception:
        dark = False
    return DARK if dark else LIGHT


# ---- CSS ------------------------------------------------------------------
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Tajawal:wght@400;500;700&display=swap');
html, body, [class*="css"], .stMarkdown, .stText, p, li, label, h1, h2, h3, h4, h5, h6,
[data-testid="stMetricLabel"], [data-testid="stMetricValue"], .stSelectbox, .stRadio, button {
  font-family: 'Tajawal', system-ui, -apple-system, 'Segoe UI', sans-serif !important;
}
.main .block-container, [data-testid="stMainBlockContainer"] { direction: rtl; text-align: right;
  padding-top: 1.2rem; max-width: 1200px; }
[data-testid="stSidebar"] { direction: rtl; text-align: right; }
.stPlotlyChart, .js-plotly-plot, [data-testid="stDataFrame"], [data-testid="stTable"], code, pre { direction: ltr; }
[data-testid="stMarkdownContainer"] ul, [data-testid="stMarkdownContainer"] ol { padding-right: 1.2rem; padding-left: 0; }
.gl-banner { border-radius: 10px; padding: .75rem 1rem; margin: .4rem 0 1rem 0; font-size: .95rem; line-height: 1.7; }
.gl-warn { background: rgba(236,70,71,.10); border: 1px solid rgba(236,70,71,.45); }
.gl-info { background: rgba(37,125,224,.08); border: 1px solid rgba(37,125,224,.35); }
.gl-synth { background: repeating-linear-gradient(135deg, rgba(242,166,0,.16) 0 10px, rgba(242,166,0,.06) 10px 20px);
  border: 2px dashed #d28e05; font-weight: 700; }
.gl-cards { display: flex; flex-wrap: wrap; gap: .6rem; margin: .4rem 0 1rem 0; }
.gl-card { flex: 1 1 150px; min-width: 140px; border: 1px solid rgba(128,128,128,.25); border-radius: 12px;
  padding: .6rem .8rem; background: rgba(128,128,128,.04); }
.gl-card .k { font-size: .8rem; opacity: .75; }
.gl-card .v { font-size: 1.35rem; font-weight: 700; direction: ltr; text-align: right; }
.gl-card .s { font-size: .75rem; opacity: .7; }
.gl-pos { color: #1f7a33; } .gl-neg { color: #c43031; }
.gl-hero { font-size: 1.05rem; line-height: 1.9; }
.gl-chip { display:inline-block; padding: .1rem .55rem; border-radius: 999px; border: 1px solid rgba(128,128,128,.35);
  margin: .1rem .15rem; font-size: .82rem; }
@media (max-width: 640px) {
  .gl-card { flex: 1 1 44%; min-width: 44%; }
  .gl-card .v { font-size: 1.1rem; }
  h1 { font-size: 1.5rem !important; }
}
</style>
"""


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def banner(text: str, kind: str = "info"):
    st.markdown(f'<div class="gl-banner gl-{kind}">{text}</div>', unsafe_allow_html=True)


def cards(items: list[tuple]):
    """items: (label, value_str, sub_str|None, sign|None)"""
    html = ['<div class="gl-cards">']
    for it in items:
        label, value = it[0], it[1]
        sub = it[2] if len(it) > 2 else None
        sign = it[3] if len(it) > 3 else None
        cls = "gl-pos" if sign == 1 else "gl-neg" if sign == -1 else ""
        html.append(f'<div class="gl-card"><div class="k">{label}</div>'
                    f'<div class="v {cls}">\u2066{value}\u2069</div>'
                    + (f'<div class="s">\u2068{sub}\u2069</div>' if sub else "") + "</div>")
    html.append("</div>")
    st.markdown("".join(html), unsafe_allow_html=True)


# ---- formatting -------------------------------------------------------------
def is_num(x) -> bool:
    return x is not None and isinstance(x, (int, float, np.integer, np.floating)) and math.isfinite(float(x))


def fmt(x, digits=2, suffix="", money=False):
    if not is_num(x):
        return "—"
    x = float(x)
    if abs(x) >= 1e8:
        return "∞"
    s = f"{abs(x):,.{digits}f}" if money else f"{x:,.{digits}f}"
    if money:
        s = ("-$" if x < 0 else "$") + s
    return s + suffix


def sign(x):
    return (1 if x > 0 else -1 if x < 0 else 0) if is_num(x) else None


# ---- loading ----------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_json(path: str):
    p = Path(path)
    return json.loads(p.read_text()) if p.exists() else None


@st.cache_data(show_spinner=False)
def load_parquet(path: str):
    p = Path(path)
    return pd.read_parquet(p) if p.exists() else None


def run_dir(base: Path, sid: str, tf: str) -> Path:
    return base / "runs" / f"{sid}__{tf}"


def near_misses(base: Path, mode: str) -> list[dict]:
    """Pairs that pass every development check except the multiple-testing one (DSR)."""
    out = []
    runs = base / "runs"
    if not runs.exists():
        return out
    for d in sorted(runs.iterdir()):
        s = load_json(str(d / "summary.json"))
        if not s:
            continue
        m = s["modes"][mode]
        bad = [k for k, v in m["verdict"]["checks"].items() if not v]
        if bad == ["deflated_sharpe"]:
            h = m.get("holdout") or {}
            out.append({"strategy": s["strategy"], "name_ar": s["name_ar"], "timeframe": s["timeframe"],
                        "oos_net_pct": m["oos"].get("net_profit_pct"), "oos_pf": m["oos"].get("profit_factor"),
                        "oos_max_dd_pct": m["oos"].get("max_drawdown_pct"), "trades": m["oos"].get("trades"),
                        "dsr": m.get("deflated_sharpe"), "hold_net_pct": h.get("net_profit_pct"),
                        "holdout_pass": m["verdict"].get("holdout_pass"), "final_params": m.get("final_params")})
    return out


def load_summary(base: Path, sid: str, tf: str):
    return load_json(str(run_dir(base, sid, tf) / "summary.json"))


def load_frame(base: Path, sid: str, tf: str, name: str):
    return load_parquet(str(run_dir(base, sid, tf) / f"{name}.parquet"))


# ---- charts -----------------------------------------------------------------
def base_layout(fig: go.Figure, title: str | None = None, height: int = 330, y_title: str | None = None,
                x_title: str | None = None, legend: bool = False):
    P = palette()
    fig.update_layout(
        height=height, margin=dict(l=8, r=8, t=40 if title else 12, b=8),
        title=dict(text=title, x=1, xanchor="right", font=dict(size=15, color=P["ink"])) if title else None,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Tajawal, system-ui, -apple-system, Segoe UI, sans-serif", color=P["ink2"], size=12),
        hoverlabel=dict(font=dict(family="Tajawal, system-ui, sans-serif")),
        showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_xaxes(showgrid=False, linecolor=P["axis"], ticks="outside", tickcolor=P["axis"],
                     title_text=x_title, zeroline=False)
    fig.update_yaxes(gridcolor=P["grid"], gridwidth=1, zeroline=False, linecolor=P["axis"], title_text=y_title)
    return fig


def equity_chart(curves: list[tuple[str, pd.DataFrame]], title: str, initial: float = 500.0,
                 vline=None, height=340):
    P = palette()
    fig = go.Figure()
    for k, (name, df) in enumerate(curves):
        if df is None or df.empty:
            continue
        col = P[SERIES[k % len(SERIES)]]
        fig.add_trace(go.Scatter(x=df.index, y=df["equity"], name=name, mode="lines",
                                 line=dict(color=col, width=2),
                                 hovertemplate="%{x|%Y-%m-%d}<br>$%{y:,.2f}<extra>" + name + "</extra>"))
    fig.add_hline(y=initial, line=dict(color=P["axis"], width=1, dash="dot"))
    if vline is not None:
        fig.add_vline(x=vline, line=dict(color=P["ink2"], width=1, dash="dash"))
    base_layout(fig, title, height, "الرصيد ($)", legend=len(curves) > 1)
    fig.update_layout(hovermode="x unified")
    return fig


def drawdown_chart(df: pd.DataFrame, title: str, height=220):
    P = palette()
    eq = df["equity"].to_numpy(float)
    low = df["equity_low"].to_numpy(float) if "equity_low" in df else eq
    peak = np.maximum.accumulate(eq)
    dd = (np.minimum(low, eq) / peak - 1) * 100
    fig = go.Figure(go.Scatter(x=df.index, y=dd, mode="lines", fill="tozeroy", name="التراجع",
                               line=dict(color=P["s8"], width=1.5), fillcolor="rgba(236,70,71,0.18)",
                               hovertemplate="%{x|%Y-%m-%d}<br>%{y:.2f}%<extra></extra>"))
    return base_layout(fig, title, height, "التراجع %")


def signed_bar(labels, values, title, height=300, y_title="%", horizontal=False, unit="%"):
    P = palette()
    vals = [v if is_num(v) else 0 for v in values]
    colors = [P["s1"] if v >= 0 else P["s8"] for v in vals]
    text = [fmt(v, 1, money=True) if unit == "$" else fmt(v, 1, unit) for v in vals]
    if horizontal:
        fig = go.Figure(go.Bar(y=labels, x=vals, orientation="h", marker=dict(color=colors, cornerradius=4),
                               text=text, textposition="outside", cliponaxis=False,
                               hovertemplate="%{y}: %{x:.2f}<extra></extra>"))
        base_layout(fig, title, height)
        fig.update_xaxes(title_text=y_title, gridcolor=P["grid"], showgrid=True)
        fig.update_yaxes(showgrid=False, autorange="reversed")
    else:
        fig = go.Figure(go.Bar(x=labels, y=vals, marker=dict(color=colors, cornerradius=4), text=text,
                               textposition="outside", cliponaxis=False,
                               hovertemplate="%{x}: %{y:.2f}<extra></extra>"))
        base_layout(fig, title, height, y_title)
        fig.update_xaxes(type="category")
    fig.update_layout(bargap=0.35)
    return fig


def diverging_heatmap(z, x, y, title, height=380, fmt_digits=1, suffix="%", zmid=0.0, colorbar_title=""):
    P = palette()
    scale = [[0.0, "#c43031"], [0.25, "#ec8a8b"], [0.5, P["mid"]], [0.75, "#84b9f3"], [1.0, "#1b64be"]]
    zz = np.array(z, dtype=float)
    finite = zz[np.isfinite(zz)]
    lim = float(np.nanmax(np.abs(finite - zmid))) if finite.size else 1.0
    lim = lim or 1.0
    text = [[("—" if not np.isfinite(v) else f"{v:.{fmt_digits}f}{suffix}") for v in row] for row in zz]
    fig = go.Figure(go.Heatmap(z=zz, x=x, y=y, colorscale=scale, zmid=zmid, zmin=zmid - lim, zmax=zmid + lim,
                               text=text, texttemplate="%{text}", textfont=dict(size=10),
                               xgap=2, ygap=2, colorbar=dict(title=colorbar_title, thickness=10),
                               hovertemplate="%{y} · %{x}<br>%{text}<extra></extra>"))
    base_layout(fig, title, height)
    fig.update_yaxes(autorange="reversed", showgrid=False, type="category")
    fig.update_xaxes(type="category")
    return fig


def histogram_chart(hist: dict, title: str, x_title: str, height=280, marker_x=None):
    P = palette()
    edges = np.array(hist["edges"])
    centers = (edges[:-1] + edges[1:]) / 2
    fig = go.Figure(go.Bar(x=centers, y=hist["counts"], marker=dict(color=P["s1"], cornerradius=3),
                           width=np.diff(edges) * 0.92,
                           hovertemplate="%{x:.1f}: %{y}<extra></extra>"))
    if marker_x is not None:
        fig.add_vline(x=marker_x, line=dict(color=P["s8"], width=2, dash="dash"))
    base_layout(fig, title, height, "عدد المحاكاة", x_title)
    return fig


def monthly_table(monthly: dict) -> pd.DataFrame | None:
    if not monthly:
        return None
    s = pd.Series(monthly)
    idx = pd.to_datetime(s.index + "-01")
    df = pd.DataFrame({"y": idx.year, "m": idx.month, "v": s.to_numpy()})
    return df.pivot(index="y", columns="m", values="v").reindex(columns=range(1, 13))


SHORT_AR = {"donchian": "دونشيان", "failed_breakout": "اختراق فاشل", "ema_cross": "تقاطع EMA",
            "rsi_mr": "RSI ارتداد", "bollinger": "بولينجر", "atr_breakout": "اختراق ATR", "macd": "MACD",
            "adx_trend": "ADX اتجاه", "london_breakout": "جلسة لندن", "ny_breakout": "جلسة نيويورك",
            "ts_momentum": "زخم زمني", "donchian_trail": "دونشيان + وقف متحرك",
            "trend_pullback": "تراجع ضمن اتجاه", "squeeze_breakout": "انضغاط ثم اختراق"}

PLOT_CFG = {"displayModeBar": False, "responsive": True}


def show(fig, container=None):
    (container or st).plotly_chart(fig, width="stretch", config=PLOT_CFG)


MONTHS_AR = ["يناير", "فبراير", "مارس", "أبريل", "مايو", "يونيو", "يوليو", "أغسطس", "سبتمبر", "أكتوبر",
             "نوفمبر", "ديسمبر"]
