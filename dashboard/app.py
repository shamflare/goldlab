"""GoldLab - Arabic research dashboard (Streamlit).

Run:  streamlit run dashboard/app.py
"""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import os

from lib import (CHECK_AR, EXIT_AR, MODE_AR, MONTHS_AR, REAL, REAL_R1, ROUNDS, SCENARIO_AR, SHORT_AR, STATUS_AR, SYNTH,
                 SYNTH_R1, TF_ORDER, near_misses, show,
                 banner, cards, diverging_heatmap, drawdown_chart, equity_chart, fmt, histogram_chart,
                 inject_css, is_num, load_frame, load_json, load_parquet, load_summary, monthly_table,
                 palette, sign, signed_bar, base_layout)

st.set_page_config(page_title="GoldLab | مختبر الذهب", page_icon="🥇", layout="wide",
                   initial_sidebar_state="auto")
inject_css()

# research round (sidebar). GOLDLAB_REAL_DIR (developer override) disables the choice.
if not os.environ.get("GOLDLAB_REAL_DIR"):
    _avail = [k for k, (r, _s, _l) in ROUNDS.items() if (r / "leaderboard.parquet").exists()]
    if _avail:
        _round = st.sidebar.radio("جولة البحث", _avail, format_func=lambda k: ROUNDS[k][2], key="round")
        REAL, SYNTH = ROUNDS[_round][0], ROUNDS[_round][1]


# ------------------------------------------------------------------ shared
def leaderboard(base):
    lb = load_parquet(str(base / "leaderboard.parquet"))
    meta = load_json(str(base / "meta.json"))
    if lb is not None and base == REAL and (meta or {}).get("synthetic_data"):
        banner("⚠️ تنبيه: النتائج المعروضة محسوبة على بيانات اصطناعية (اختبار للواجهة فقط) — ليست نتائج أداء.", "synth")
    return lb


def no_real_results():
    banner("لا توجد نتائج على بيانات حقيقية بعد. شغّل <code>python scripts/download_data.py</code> ثم "
           "<code>python scripts/run_research.py --source real</code>.", "warn")


def mode_picker(key: str) -> str:
    return st.radio("نمط الحجم", ["account", "fractional"], format_func=lambda m: MODE_AR[m],
                    horizontal=True, key=key)


def pair_picker(lb: pd.DataFrame, key: str):
    names = lb.drop_duplicates("strategy").set_index("strategy")["name_ar"].to_dict()
    c1, c2 = st.columns([2, 1])
    sid = c1.selectbox("الاستراتيجية", list(names), format_func=lambda s: names[s], key=f"{key}_s")
    tfs = [t for t in TF_ORDER if t in set(lb[lb.strategy == sid].timeframe)]
    tf = c2.selectbox("الفريم", tfs, index=min(3, len(tfs) - 1), key=f"{key}_tf")
    return sid, tf


def p(prefix, mode):
    return prefix if mode == "account" else f"frac_{prefix}"


# ------------------------------------------------------------------ pages
def page_overview():
    st.title("🥇 GoldLab — مختبر أبحاث تداول الذهب XAUUSD")
    banner("هذه لوحة <b>بحثية</b>: النتائج تاريخية مبنية على محاكاة (بتكاليف تقديرية أو منشورة من الوسيط حسب الجولة)، وليست توصية ولا ضماناً "
           "لأي أداء مستقبلي. لم يُتصل بأي حساب تداول ولم تُنفَّذ أي صفقة حقيقية.", "warn")
    lb = leaderboard(REAL)
    meta = load_json(str(REAL / "meta.json"))
    dq = load_json(str(REAL_R1 / "data_quality.json"))
    if lb is None or meta is None:
        no_real_results()
        return
    src = (dq or {}).get("source", {})
    q = (dq or {}).get("m1_quality") or (dq or {}).get("h1_quality") or {}
    rc = meta["config"]["research"]
    st.subheader("البيانات والمنهجية")
    cards([
        ("مصدر البيانات", "HistData + Dukascopy", "أسعار الدقيقة + سبريد BID/ASK حقيقي"),
        ("بداية البيانات", (q.get("start") or "—")[:10], None),
        ("نهاية البيانات", (q.get("end") or "—")[:10], None),
        ("عدد الشموع (المصدر)", fmt(q.get("rows"), 0), "دقيقة" if (dq or {}).get("m1_quality") else "ساعة"),
        ("فترة التطوير", f"{rc['data_start'][:4]} → {int(rc['dev_end'][:4]) - 1}", "Walk-Forward"),
        ("الاختبار النهائي", f"{rc['dev_end'][:10]} →", "لم يُستخدم في الاختيار"),
    ])
    broker = meta.get("broker") or {}
    if broker.get("id", "lab_estimate") != "lab_estimate":
        cost = meta["config"]["costs"]
        st.subheader("تكاليف الوسيط المستخدمة")
        cards([
            ("الوسيط", "Equiti (سيشل)", broker.get("account_type", "")),
            ("سبريد الذهب النموذجي", fmt(cost["typical_spread"], 2, money=True), "منشور — يتسع عند التبييت الليلي"),
            ("العمولة", fmt(cost["commission_per_lot_side"], 2, money=True), "الحساب القياسي بلا عمولة"),
            ("تبييت الشراء", fmt(cost["swap_long_annual_pct"], 2, "%"), "سنوياً (−67.766 نقطة/لوت/ليلة)", -1),
            ("تبييت البيع", fmt(cost["swap_short_annual_pct"], 2, "%"), "سنوياً (+26.734 نقطة/لوت/ليلة)", 1),
            ("الرافعة", f"1:{int(meta['config']['account']['leverage'])}", "منشورة للذهب"),
        ])
    st.subheader("الخلاصة")
    acc = lb["status"].value_counts()
    frac = lb["frac_status"].value_counts()
    if not acc.get("candidate", 0) and not frac.get("candidate", 0):
        banner(f"<b>الحكم: لم تجتز أي استراتيجية شروط القبول.</b> رُفضت الأزواج الـ {len(lb)} كلها في فترة التطوير "
               "(Walk-Forward 2019–2024) في النمطين. التفاصيل والأسباب في التقرير <code>docs/REPORT_AR.md</code>.", "warn")
    nm = near_misses(REAL, "fractional")
    if nm:
        nm_s = near_misses(SYNTH, "fractional")
        banner(f"<b>قريبة من النجاح:</b> {len(nm)} أزواج في نمط تحليل الحافة اجتازت كل الشروط <b>عدا</b> اختبار الحظ (DSR). "
               f"على الأسعار العشوائية ظهر {len(nm_s)} من هذا النوع أيضاً — لذلك لا تُعد دليلاً على حافة حقيقية.", "info")
        st.dataframe(pd.DataFrame({
            "الاستراتيجية": [r["name_ar"] for r in nm], "الفريم": [r["timeframe"] for r in nm],
            "صافي 2019–2024 %": [round(r["oos_net_pct"], 1) for r in nm],
            "PF": [round(r["oos_pf"], 2) for r in nm], "أقصى تراجع %": [round(r["oos_max_dd_pct"], 1) for r in nm],
            "الصفقات": [r["trades"] for r in nm], "DSR": [round(r["dsr"], 3) for r in nm],
            "النهائي 2025–2026 %": [None if r["hold_net_pct"] is None else round(r["hold_net_pct"], 1) for r in nm],
            "الإعدادات النهائية": [r["final_params"] for r in nm],
        }), hide_index=True)
    cards([
        ("أزواج (استراتيجية × فريم)", fmt(len(lb), 0), "مختبرة بالكامل"),
        ("مرشّحة — حساب 500$", fmt(acc.get("candidate", 0), 0), "اجتازت التطوير والاختبار النهائي",
         1 if acc.get("candidate", 0) else -1),
        ("اجتازت التطوير — حساب 500$", fmt(int(lb["dev_pass"].sum()), 0), None),
        ("مرشّحة — تحليل الحافة", fmt(frac.get("candidate", 0), 0), "لوتات كسرية",
         1 if frac.get("candidate", 0) else -1),
        ("اجتازت التطوير — تحليل الحافة", fmt(int(lb["frac_dev_pass"].sum()), 0), None),
    ])
    mode = mode_picker("ov_mode")
    metric = st.selectbox("المقياس في الخريطة الحرارية", [
        ("oos_net_pct", "صافي الربح % (Walk-Forward خارج العينة)"),
        ("oos_pf", "عامل الربح خارج العينة"), ("oos_sharpe", "شارب خارج العينة"),
        ("oos_max_dd_pct", "أقصى تراجع % خارج العينة"), ("hold_net_pct", "صافي الربح % في الاختبار النهائي"),
        ("dsr", "شارب المُصحَّح DSR")], format_func=lambda x: x[1])
    col = p(metric[0], mode)
    tcol = p("hold_trades" if metric[0].startswith("hold") else "oos_trades", mode)
    vals = lb[col].where(lb[tcol].fillna(0) > 0)  # no trades -> blank, not a fake 0
    piv = lb.assign(short=lb["strategy"].map(SHORT_AR), v=vals).pivot(index="short", columns="timeframe", values="v").reindex(columns=TF_ORDER)
    zmid = 1.0 if "pf" in metric[0] else 0.5 if metric[0] == "dsr" else 0.0
    suffix = "%" if "pct" in metric[0] else ""
    show(diverging_heatmap(piv.values, piv.columns.tolist(), piv.index.tolist(), metric[1],
                                      height=440, suffix=suffix, zmid=zmid, fmt_digits=2 if not suffix else 1))
    st.caption("الخانات الفارغة (—) تعني عدم وجود صفقات (لم يوجد إعداد رابح داخل العينة، أو تُخطيت كل الإشارات بسبب الحد الأدنى للوت)، "
               "أو أن الاستراتيجية غير مطبّقة على هذا الفريم (استراتيجيات الجلسات للفريمات اللحظية فقط).")
    st.subheader("أفضل النتائج خارج العينة (للمقارنة فقط)")
    top = lb.sort_values(p("oos_sharpe", mode), ascending=False).head(10)
    top_tbl = pd.DataFrame({
        "الاستراتيجية": top["name_ar"], "الفريم": top["timeframe"],
        "صافي %": top[p("oos_net_pct", mode)].round(1), "أقصى تراجع %": top[p("oos_max_dd_pct", mode)].round(1),
        "PF": top[p("oos_pf", mode)].round(2), "شارب": top[p("oos_sharpe", mode)].round(2),
        "DSR": top[p("dsr", mode)].round(2), "الصفقات": top[p("oos_trades", mode)],
        "النهائي صافي %": top[p("hold_net_pct", mode)].round(1),
        "الحكم": top[p("status", mode)].map(STATUS_AR),
    })
    st.dataframe(top_tbl, hide_index=True)


def page_leaderboard():
    st.title("📊 مقارنة الاستراتيجيات")
    lb = leaderboard(REAL)
    if lb is None:
        no_real_results()
        return
    mode = mode_picker("lb_mode")
    c1, c2 = st.columns(2)
    tfs = c1.multiselect("الفريمات", TF_ORDER, default=TF_ORDER)
    only_trades = c2.toggle("إخفاء الأزواج بلا صفقات", value=True)
    d = lb[lb.timeframe.isin(tfs)].copy()
    if only_trades:
        d = d[d[p("oos_trades", mode)].fillna(0) > 0]
    table = pd.DataFrame({
        "الاستراتيجية": d["name_ar"], "الفريم": d["timeframe"],
        "صافي $": d[p("oos_net_profit", mode)].round(2), "صافي %": d[p("oos_net_pct", mode)].round(1),
        "CAGR %": d[p("oos_cagr", mode)].round(1), "أقصى تراجع %": d[p("oos_max_dd_pct", mode)].round(1),
        "PF": d[p("oos_pf", mode)].round(2), "شارب": d[p("oos_sharpe", mode)].round(2),
        "سورتينو": d[p("oos_sortino", mode)].round(2), "نسبة الفوز %": d[p("oos_win_rate", mode)].round(1),
        "الصفقات": d[p("oos_trades", mode)], "متخطاة (حد اللوت)": d[p("oos_skipped", mode)],
        "أطول خسائر متتالية": d[p("oos_streak", mode)], "خطر الإفلاس": d[p("ror", mode)].round(3),
        "DSR": d[p("dsr", mode)].round(2), "WFE": d[p("wfe", mode)].round(2),
        "ضغط مركّب $": d[p("stress_combined_net", mode)].round(1),
        "النهائي $": d[p("hold_net_profit", mode)].round(2), "النهائي PF": d[p("hold_pf", mode)].round(2),
        "الحكم": d[p("status", mode)].map(STATUS_AR),
    })
    st.caption("كل الأرقام من سلسلة Walk-Forward خارج العينة (2019–2024) ما لم يُذكر «النهائي» "
               "(فترة الاختبار النهائي المحجوزة). الحساب يبدأ بـ 500$.")
    st.dataframe(table, hide_index=True, width="stretch", height=520)
    st.download_button("تنزيل الجدول CSV", table.to_csv(index=False).encode("utf-8-sig"),
                       "goldlab_leaderboard.csv", "text/csv")
    st.subheader("مقارنة منحنيات الرصيد (حتى 4)")
    opts = [f"{r.strategy}|{r.timeframe}" for r in d.itertuples()]
    labels = {f"{r.strategy}|{r.timeframe}": f"{r.name_ar} · {r.timeframe}" for r in d.itertuples()}
    best = d.sort_values(p("oos_sharpe", mode), ascending=False)
    default = [f"{r.strategy}|{r.timeframe}" for r in best.head(3).itertuples()]
    sel = st.multiselect("اختر أزواجاً", opts, default=default, format_func=lambda k: labels[k],
                         max_selections=4)
    curves = []
    for k in sel:
        sid, tf = k.split("|")
        curves.append((labels[k], load_frame(REAL, sid, tf, f"equity_oos_{mode}")))
    if curves:
        show(equity_chart(curves, "الرصيد في Walk-Forward خارج العينة"))


def page_detail():
    st.title("🔎 تفاصيل استراتيجية")
    lb = leaderboard(REAL)
    if lb is None:
        no_real_results()
        return
    sid, tf = pair_picker(lb, "dt")
    mode = mode_picker("dt_mode")
    s = load_summary(REAL, sid, tf)
    if not s:
        st.info("لا توجد نتائج لهذا الزوج.")
        return
    md = s["modes"][mode]
    o, v = md["oos"], md["verdict"]
    banner(f"<b>{s['name_ar']} · {tf}</b> — {STATUS_AR[v['status']]}", "info" if v["status"] == "candidate" else "warn")
    st.markdown("**نتائج Walk-Forward خارج العينة (2019–2024، بدءاً من 500$ مع إعادة الاستثمار):**")
    cards([
        ("صافي الربح", fmt(o.get("net_profit"), 2, money=True), fmt(o.get("net_profit_pct"), 1, "%"), sign(o.get("net_profit"))),
        ("أقصى تراجع للرصيد", fmt(o.get("max_drawdown_pct"), 1, "%"), fmt(o.get("max_drawdown_usd"), 2, money=True)),
        ("عامل الربح", fmt(o.get("profit_factor"), 2), None),
        ("نسبة شارب", fmt(o.get("sharpe")), "سنوية، من العوائد اليومية"),
        ("نسبة سورتينو", fmt(o.get("sortino")), "سنوية، المخاطر الهابطة فقط"),
        ("نسبة الفوز", fmt(o.get("win_rate_pct"), 1, "%"), f"{fmt(o.get('trades'), 0)} صفقة"),
        ("خطر الإفلاس", fmt(md["monte_carlo"].get("risk_of_ruin"), 3), "تراجع ≥ 50% (مونت كارلو)"),
        ("أطول سلسلة خسائر", fmt(o.get("longest_losing_streak"), 0), "صفقات متتالية"),
        ("DSR", fmt(md.get("deflated_sharpe"), 2), f"N = {md.get('n_trials')} زوج"),
        ("صفقات متخطاة", fmt(o.get("skipped_trades"), 0), "الحد الأدنى للوت يتجاوز 3% مخاطرة"),
        ("كفاءة WF", fmt(md.get("wfe"), 2), "CAGR خارج / داخل العينة"),
    ])
    eq = load_frame(REAL, sid, tf, f"equity_oos_{mode}")
    if eq is not None and len(eq):
        show(equity_chart([("خارج العينة", eq)], "منحنى الرصيد — Walk-Forward خارج العينة"))
        show(drawdown_chart(eq, "التراجع من القمة (يشمل أسوأ سعر داخل الشمعة)"))
    c1, c2 = st.columns(2)
    yr = o.get("annual_returns_pct") or {}
    if yr:
        show(container=c1, fig=signed_bar(list(yr), list(yr.values()), "العائد السنوي %"))
    costs = {"السبريد": o.get("total_spread_cost"), "الانزلاق": o.get("total_slippage_cost"),
             "العمولة": o.get("total_commission"), "التبييت": -(o.get("total_swap") or 0)}
    show(container=c2, fig=signed_bar(list(costs), [-(x or 0) for x in costs.values()], "التكاليف المدفوعة ($، سالب = تكلفة)",
                               y_title="$", unit="$"))
    mt = monthly_table(o.get("monthly_returns_pct"))
    if mt is not None:
        show(diverging_heatmap(mt.values, MONTHS_AR, [str(y) for y in mt.index], "العائد الشهري %",
                                          height=60 + 34 * len(mt)))
    st.subheader("شروط القبول")
    rows = [{"الشرط": CHECK_AR.get(k, k), "النتيجة": "✅" if ok else "❌"} for k, ok in v["checks"].items()]
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.subheader("الإعدادات المختارة في كل نافذة (اختيار على بيانات داخل العينة فقط)")
    sel = md.get("selection") or {}
    st.dataframe(pd.DataFrame({"النافذة": list(sel), "الإعدادات": [x or "لا تداول (لا إعداد رابح داخل العينة)"
                                                                     for x in sel.values()]}),
                 hide_index=True)
    st.markdown(f"**إعدادات الاختبار النهائي:** `{md.get('final_params') or 'لا شيء — لم تُختر (للاطلاع فقط: ' + str(md.get('holdout_params_info')) + ')'}`")
    tr = load_frame(REAL, sid, tf, f"trades_oos_{mode}")
    if tr is not None and len(tr):
        with st.expander(f"سجل الصفقات ({len(tr)})"):
            if "exit_reason" in tr:
                er = tr["exit_reason"].map(EXIT_AR).value_counts()
                st.markdown(" ".join(f'<span class="gl-chip">{k}: {v_}</span>' for k, v_ in er.items()),
                            unsafe_allow_html=True)
            cols = [c for c in ["entry_time", "exit_time", "direction", "lots", "entry_price", "exit_price",
                                "pnl", "r_multiple", "commission", "swap", "exit_reason", "window"] if c in tr]
            st.dataframe(tr[cols].round(3), hide_index=True, width="stretch", height=360)
    grid = load_frame(REAL, sid, tf, "grid")
    if grid is not None and len(grid):
        with st.expander("ثبات الإعدادات: شارب داخل العينة مقابل خارجها لكل الإعدادات"):
            g = grid[grid["mode"] == mode]
            gi = g[g.segment == "IS"][["combo_id", "window", "sharpe", "params"]]
            go_ = g[g.segment == "OOS"][["combo_id", "window", "sharpe"]]
            j = gi.merge(go_, on=["combo_id", "window"], suffixes=("_is", "_oos")).dropna()
            P = palette()
            fig = go.Figure(go.Scatter(x=j["sharpe_is"], y=j["sharpe_oos"], mode="markers",
                                       marker=dict(size=8, color=P["s1"], opacity=0.7,
                                                   line=dict(color=P["surface"], width=1)),
                                       text=j["window"] + "<br>" + j["params"],
                                       hovertemplate="%{text}<br>IS %{x:.2f} → OOS %{y:.2f}<extra></extra>"))
            base_layout(fig, f"ارتباط الرتب داخل/خارج العينة: {fmt(md.get('is_oos_rank_corr'))}", 360,
                        "شارب خارج العينة", "شارب داخل العينة")
            show(fig)
            st.caption("لو كانت الإعدادات الجيدة داخل العينة جيدة خارجها أيضاً لظهرت النقاط على خط صاعد. "
                       "التشتت أو الارتباط السالب علامة على الإفراط في التكييف (Overfitting).")


def page_holdout():
    st.title("🧪 الاختبار النهائي (فترة محجوزة)")
    lb = leaderboard(REAL)
    if lb is None:
        no_real_results()
        return
    meta = load_json(str(REAL / "meta.json"))
    banner("هذه الفترة لم تُستخدم إطلاقاً في اختيار الإعدادات أو الاستراتيجيات. الإعدادات اختيرت على آخر 3 سنوات "
           f"من فترة التطوير ثم طُبّقت مرة واحدة على الفترة من {meta['config']['research']['dev_end'][:10]} حتى آخر "
           "بيانات متاحة. إذا لم يوجد إعداد رابح داخل العينة تبقى الاستراتيجية بلا تداول؛ وتُعرض نتيجة أفضل إعداد "
           "«للاطلاع فقط».", "info")
    mode = mode_picker("ho_mode")
    d = lb[lb[p("hold_trades", mode)].notna()]
    table = pd.DataFrame({
        "الاستراتيجية": d["name_ar"], "الفريم": d["timeframe"],
        "مُختارة للتداول": d[p("holdout_traded", mode)].map({True: "نعم", False: "للاطلاع فقط"}),
        "صافي $": d[p("hold_net_profit", mode)].round(2), "صافي %": d[p("hold_net_pct", mode)].round(1),
        "أقصى تراجع %": d[p("hold_max_dd_pct", mode)].round(1), "PF": d[p("hold_pf", mode)].round(2),
        "شارب": d[p("hold_sharpe", mode)].round(2), "نسبة الفوز %": d[p("hold_win_rate", mode)].round(1),
        "الصفقات": d[p("hold_trades", mode)], "اجتازت التطوير": d[p("dev_pass", mode)].map({True: "✅", False: "—"}),
    })
    st.dataframe(table, hide_index=True, width="stretch", height=480)
    sid, tf = pair_picker(lb, "ho")
    s = load_summary(REAL, sid, tf)
    eq = load_frame(REAL, sid, tf, f"equity_holdout_{mode}")
    if s and eq is not None and len(eq):
        md = s["modes"][mode]
        h = md.get("holdout") or {}
        cards([
            ("صافي الربح", fmt(h.get("net_profit"), 2, money=True), fmt(h.get("net_profit_pct"), 1, "%"), sign(h.get("net_profit"))),
            ("أقصى تراجع", fmt(h.get("max_drawdown_pct"), 1, "%"), None),
            ("عامل الربح", fmt(h.get("profit_factor"), 2), None),
            ("الصفقات", fmt(h.get("trades"), 0), f"فوز {fmt(h.get('win_rate_pct'), 1, '%')}"),
        ])
        show(equity_chart([("الاختبار النهائي", eq)], f"الرصيد في الاختبار النهائي — {md.get('holdout_params_info')}"))
        hs = md.get("holdout_stress") or {}
        if hs:
            show(signed_bar([SCENARIO_AR.get(k, k) for k in hs], [x.get("net_profit_pct") for x in hs.values()],
                                       "الاختبار النهائي تحت الضغط (صافي %)"))


def page_montecarlo():
    st.title("🎲 محاكاة مونت كارلو")
    lb = leaderboard(REAL)
    if lb is None:
        no_real_results()
        return
    st.caption("تُعاد عيّنة صفقات Walk-Forward خارج العينة (كنسبة من الرصيد) 3000 مرة: سحب مع الإرجاع (Bootstrap)، "
               "إعادة ترتيب (Shuffle)، وتفويت 10% من الصفقات عشوائياً. «الإفلاس» = تراجع 50% من القمة.")
    sid, tf = pair_picker(lb, "mc")
    mode = mode_picker("mc_mode")
    s = load_summary(REAL, sid, tf)
    mc = (s or {}).get("modes", {}).get(mode, {}).get("monte_carlo", {})
    if not mc or "bootstrap" not in mc:
        st.info("صفقات غير كافية لمحاكاة مونت كارلو لهذا الزوج.")
        return
    rows = []
    for k, name in [("bootstrap", "سحب مع الإرجاع"), ("shuffle", "إعادة الترتيب"), ("skip10", "تفويت 10%")]:
        x = mc[k]
        rows.append({"التجربة": name, "احتمال الخسارة": round(x["prob_loss"], 3),
                     "خطر الإفلاس (50%)": round(x["risk_of_ruin"], 3),
                     "P(تراجع ≥ 30%)": round(x["prob_dd_over_30"], 3),
                     "العائد p5 %": round(x["net_return_pct"]["5"], 1), "العائد الوسيط %": round(x["net_return_pct"]["50"], 1),
                     "العائد p95 %": round(x["net_return_pct"]["95"], 1),
                     "التراجع الوسيط %": round(x["max_dd_pct"]["50"], 1), "التراجع p95 %": round(x["max_dd_pct"]["95"], 1)})
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    b = mc["bootstrap"]
    c1, c2 = st.columns(2)
    show(container=c1, fig=histogram_chart(b["hist_final_return_pct"], "توزيع العائد النهائي %", "العائد %", marker_x=0))
    show(container=c2, fig=histogram_chart(b["hist_max_dd_pct"], "توزيع أقصى تراجع %", "التراجع %", marker_x=50))


def page_stress():
    st.title("🌪️ اختبارات الضغط")
    lb = leaderboard(REAL)
    if lb is None:
        no_real_results()
        return
    st.caption("إعادة تشغيل سلسلة Walk-Forward نفسها بتكاليف أسوأ وتأخير في التنفيذ. السيناريو المركّب: "
               "سبريد ×2، انزلاق ×2، عمولة ×1.5، تبييت ×2، وتأخير شمعة.")
    mode = mode_picker("st_mode")
    d = lb[lb[p("oos_trades", mode)].fillna(0) > 0]
    piv = d.assign(short=d["strategy"].map(SHORT_AR)).pivot(index="short", columns="timeframe", values=p("stress_combined_net", mode)).reindex(columns=TF_ORDER)
    show(diverging_heatmap(piv.values, piv.columns.tolist(), piv.index.tolist(),
                                      "صافي الربح $ في السيناريو المركّب", suffix="", fmt_digits=0, height=420))
    sid, tf = pair_picker(lb, "st")
    s = load_summary(REAL, sid, tf)
    if not s:
        return
    md = s["modes"][mode]
    stv = md["stress"]
    show(signed_bar([SCENARIO_AR.get(k, k) for k in stv], [x.get("net_profit_pct") for x in stv.values()],
                               "صافي الربح % حسب السيناريو"))
    tbl = pd.DataFrame([{"السيناريو": SCENARIO_AR.get(k, k), "صافي $": x.get("net_profit"),
                         "أقصى تراجع %": x.get("max_drawdown_pct"), "PF": x.get("profit_factor"),
                         "الصفقات": x.get("trades")} for k, x in stv.items()]).round(2)
    st.dataframe(tbl, hide_index=True)
    sm = md.get("stress_months") or {}
    if sm:
        show(signed_bar(list(sm), list(sm.values()), "الأداء في أكثر الأشهر تذبذباً للذهب (مختارة آلياً من البيانات)"))


def page_data():
    st.title("🧾 جودة البيانات")
    dq = load_json(str(REAL_R1 / "data_quality.json"))
    if not dq:
        no_real_results()
        return
    src = dq["source"]
    st.markdown(f"**المصدر:** {src['name']}  \n**النمط:** `{src['url_pattern']}`  \n**الأداة:** {src['instrument']}  \n"
                f"**وقت البناء:** {src.get('built_utc') or src.get('downloaded_utc')}")
    rc = src.get("raw_coverage")
    if rc:
        st.caption(f"ملفات ساعية: {rc['hourly_files']['files']} (غير موجودة: {rc['hourly_files']['not_found_404']}) — "
                   f"ملفات دقيقة: {rc['minute_files']['files']} (غير موجودة: {rc['minute_files']['not_found_404']})")
    options = [(k, n) for k, n in (("h1_quality", "H1 — من الشموع الساعية (H1/H4/D1)"),
                                   ("m1_quality", "M1 — من شموع الدقيقة (M5/M15/M30)")) if dq.get(k)]
    key = st.radio("مجموعة البيانات", options, format_func=lambda x: x[1], horizontal=True)[0]
    q = dq[key]
    cards([
        ("عدد الشموع", fmt(q.get("rows"), 0), f"{(q.get('start') or '')[:10]} → {(q.get('end') or '')[:10]}"),
        ("تكرار في الطوابع", fmt(q.get("duplicate_timestamps"), 0), None),
        ("قيم مفقودة", fmt(q.get("nan_values"), 0), None), ("OHLC غير متسقة", fmt(q.get("ohlc_inconsistent"), 0), None),
        ("قفزات شاذة", fmt(q.get("return_spikes"), 0), "z > 12 (MAD)"),
        ("فجوات غير متوقعة > 60د", fmt(q.get("gaps_unexpected_over_60min"), 0), None),
        ("أيام عمل مفقودة", fmt(q.get("missing_weekdays"), 0), "غالباً عطلات"),
        ("سبريد سالب", fmt(q.get("spread_negative"), 0), None),
    ])
    c1, c2 = st.columns(2)
    hy = q.get("spread_median_per_year") or {}
    if hy:
        fig = go.Figure(go.Bar(x=list(hy), y=list(hy.values()), marker=dict(color=palette()["s1"], cornerradius=4),
                               hovertemplate="%{x}: $%{y:.3f}<extra></extra>"))
        show(container=c1, fig=base_layout(fig, "وسيط السبريد لكل سنة ($/أونصة)", 300, "$"))
    hh = q.get("spread_median_per_utc_hour") or {}
    if hh:
        fig = go.Figure(go.Bar(x=list(hh), y=list(hh.values()), marker=dict(color=palette()["s1"], cornerradius=4),
                               hovertemplate="%{x}:00 UTC: $%{y:.3f}<extra></extra>"))
        show(container=c2, fig=base_layout(fig, "وسيط السبريد حسب الساعة (UTC)", 300, "$", "الساعة"))
    with st.expander("أكبر الحركات والفجوات"):
        st.dataframe(pd.DataFrame(q.get("largest_moves", [])), hide_index=True)
        st.dataframe(pd.DataFrame(q.get("largest_unexpected_gaps", [])), hide_index=True)
    cc = dq.get("cross_check")
    if cc:
        st.subheader("مقارنة يومية مع مصدر مستقل (عقود COMEX الآجلة)")
        cards([("أيام مشتركة", fmt(cc.get("overlap_days"), 0)),
               ("ارتباط العوائد اليومية", fmt(cc.get("daily_return_corr"), 4)),
               ("ارتباط العوائد الأسبوعية", fmt(cc.get("weekly_return_corr"), 4)),
               ("وسيط فارق المستوى", fmt(cc.get("median_abs_level_diff_pct"), 3, "%"), "العقد الآجل أغلى (تكلفة الحمل)")])
    iv = dq.get("intraday_vs_dukascopy_h1")
    if iv and iv.get("overlap_hours"):
        st.subheader("مقارنة الساعات: HistData (للفريمات اللحظية) مقابل Dukascopy")
        lag = iv.get("return_corr_by_lag_hours", {})
        cards([("ساعات مشتركة", fmt(iv["overlap_hours"], 0)),
               ("ارتباط العوائد الساعية", fmt(iv.get("hourly_return_corr"), 3)),
               ("وسيط فرق الإغلاق", fmt(iv.get("median_abs_close_diff_usd"), 2, money=True)),
               ("ساعات ضمن 0.5$", fmt((iv.get("share_hours_close_within_0.5usd") or 0) * 100, 1, "%")),
               ("الارتباط بإزاحة −1/0/+1 ساعة", " / ".join(fmt(lag.get(k), 2) for k in ("-1", "0", "1")),
                "القمة عند 0 = التوقيت صحيح")])
        st.caption("وُجد أن توقيت HistData لذهب XAUUSD يتبع توقيت نيويورك المحلي مع التوقيت الصيفي (خلافاً لتوثيقه)، "
                   "وتم تصحيحه والتحقق منه بهذا الاختبار.")
    st.subheader("الفريمات المبنية")
    st.dataframe(pd.DataFrame(dq["timeframes"]).T)


def page_assumptions():
    st.title("⚙️ الافتراضات والقواعد")
    meta = load_json(str(REAL / "meta.json")) or load_json(str(SYNTH / "meta.json"))
    if not meta:
        no_real_results()
        return
    c = meta["config"]
    cost, acc, ins, crit = c["costs"], c["account"], c["instrument"], c["criteria"]
    st.markdown(f"""
**الحساب:** رصيد ابتدائي {acc['initial_balance']}$، رافعة 1:{int(acc['leverage'])}، إغلاق قسري عند مستوى هامش {int(acc['stop_out_level']*100)}%،
مخاطرة {acc['risk_per_trade']*100:.0f}% من الرصيد الحالي لكل صفقة (حجم ثابت النسبة — لا مضاعفة بعد الخسارة)،
وتُتخطى الصفقة إذا كان الحد الأدنى للوت سيخاطر بأكثر من {acc['max_risk_per_trade']*100:.0f}%.

**العقد:** {ins['contract_size']:.0f} أونصة للوت، أدنى حجم {ins['min_lot']} وخطوة {ins['lot_step']}.

{_costs_text(meta)}

**التنفيذ:** القرار عند إغلاق الشمعة والتنفيذ عند افتتاح الشمعة التالية؛ وقف الخسارة وجني الربح داخل الشمعة،
وإذا لُمسا معاً في الشمعة نفسها يُفترض أن الوقف ضُرب أولاً (تحفّظ). صفقة واحدة فقط في كل وقت: لا شبكات، لا مضاعفة، لا تعديل للمتوسط.

**شروط القبول (حُدّدت قبل رؤية النتائج الحقيقية):** صفقات ≥ {crit['min_oos_trades']}، عامل ربح ≥ {crit['min_profit_factor']}،
تراجع ≤ {crit['max_drawdown']*100:.0f}%، خطر إفلاس ≤ {crit['max_risk_of_ruin']*100:.0f}%، سنوات رابحة ≥ {crit['min_positive_year_ratio']*100:.0f}%،
ربح في سيناريو الضغط المركّب، وشارب مُصحَّح لتعدد الاختبارات (DSR) ≥ {crit['min_deflated_sharpe']}. ثم يجب أن تبقى رابحة (PF ≥ 1) في الاختبار النهائي.
""")
    broker = meta.get("broker") or {}
    if broker.get("sources"):
        st.subheader("مصادر تكاليف الوسيط")
        for src in broker["sources"]:
            st.markdown(f"- <span dir='ltr'>{src['url']}</span> — {src['what']}", unsafe_allow_html=True)
        st.caption(f"تاريخ الجمع: {broker.get('retrieved', '')}")
        for n in broker.get("notes_ar", []):
            st.markdown(f"- {n}")
        with st.expander("القيم المنشورة كما وردت"):
            st.json(broker.get("published", {}))
    st.json(c, expanded=False)


def _costs_text(meta: dict) -> str:
    cost = meta["config"]["costs"]
    if cost.get("spread_mode") == "typical_profile":
        return f"""**التكاليف — منشورة من Equiti Brokerage (Seychelles) Limited، الحساب القياسي:**
- السبريد: النموذجي المنشور للذهب {cost['typical_spread']}$ للأونصة، موزّعاً على ساعات اليوم بشكله الحقيقي من Dukascopy (يتسع عند التبييت الليلي)، بحيث يساوي وسيط كل سنة {cost['typical_spread']}$.
- العمولة: {cost['commission_per_lot_side']}$ (الحساب القياسي بلا عمولة).
- الانزلاق (لا ينشره أي وسيط — افتراض): {cost['slippage_market']}$ لأوامر السوق و{cost['slippage_stop']}$ لأوامر وقف الخسارة.
- التبييت: المنشور −67.766 نقطة للشراء و+26.734 للبيع لكل لوت لكل ليلة (آخر تحديث 26/10/2026)، حُوِّل بسعر الذهب يومها إلى {cost['swap_long_annual_pct']}% و+{cost['swap_short_annual_pct']}% سنوياً من القيمة الاسمية، ×3 ليلة الأربعاء.
"""
    return f"""**التكاليف (افتراضات في غياب بيانات وسيط):**
- السبريد: السبريد الفعلي من بيانات Dukascopy (ASK − BID) لكل شمعة، بحد أدنى {cost['spread_floor']}$ للأونصة.
- العمولة: {cost['commission_per_lot_side']}$ لكل لوت لكل جهة ({cost['commission_per_lot_side']*2}$ ذهاباً وإياباً).
- الانزلاق: {cost['slippage_market']}$ لأوامر السوق و{cost['slippage_stop']}$ لأوامر وقف الخسارة.
- التبييت: {cost['swap_long_annual_pct']}% سنوياً للشراء و{cost['swap_short_annual_pct']}% للبيع من القيمة الاسمية، ×3 ليلة الأربعاء.
"""


def page_synthetic():
    st.title("🧪 التحقق من صحة المحرك — بيانات اصطناعية")
    banner("⚠️ بيانات اصطناعية (مسار عشوائي مُولَّد) — هذه الصفحة تختبر صحة المحرك والمنهجية فقط، "
           "وليست نتائج أداء ولا علاقة لها بسعر الذهب الحقيقي.", "synth")
    ev = load_json(str(SYNTH_R1 / "engine_validation.json"))
    if not ev:
        st.info("شغّل scripts/engine_validation.py")
        return
    cd = ev["cost_drag_random_walk"]
    st.subheader("1) أثر التكاليف على مسار عشوائي بلا اتجاه")
    cards([("الصفقات", fmt(cd["trades"], 0)), ("متوسط R الصافي", fmt(cd["mean_net_r"], 3)),
           ("متوسط التكلفة بوحدة R", fmt(cd["mean_cost_r"], 3)), ("متوسط R الإجمالي", fmt(cd["mean_gross_r"], 3),
                                                              f"± {fmt(cd['gross_r_std_error'], 3)} (خطأ معياري)")])
    st.markdown("النتيجة المتوقعة: الحافة الإجمالية ≈ صفر، والصافي ≈ سالب التكاليف. "
                + ("✅ تحقق." if cd["gross_r_within_3se_of_zero"] else "❌ لم يتحقق."))
    st.subheader("2) ضبط إيجابي: اتجاه صاعد مصطنع يجب اكتشافه")
    pc = {k: v for k, v in ev["positive_control_injected_trend"].items() if isinstance(v, dict)}
    st.dataframe(pd.DataFrame(pc).T.round(2))
    st.subheader("3) كشف النظر إلى المستقبل (Look-ahead)")
    la = ev["lookahead_demo"]
    st.markdown(f"استراتيجية «غشاشة» تنظر شمعة واحدة للأمام تحقق نسبة فوز {fmt(la['leaky_win_rate_pct'], 1, '%')} "
                f"وربحاً خيالياً — واختبار الاقتطاع {'✅ كشفها' if la['detected_by_truncation_test'] else '❌ لم يكشفها'}. "
                "الاختبار نفسه يُطبّق على الاستراتيجيات العشر في الاختبارات البرمجية.")
    st.subheader("4) معدل الإيجابيات الكاذبة للمنهجية على ضجيج خالص")
    fp = ev["protocol_false_positive_rate"]
    if "account" in fp:
        cards([("أزواج مختبرة", fmt(fp["pairs_tested"], 0)),
               ("مرشّحة كذباً — حساب 500$", fmt(fp["account"]["candidates_on_pure_noise"], 0)),
               ("مرشّحة كذباً — لوتات كسرية", fmt(fp["fractional"]["candidates_on_pure_noise"], 0))])
        st.caption("قبل إضافة شرط DSR مرّت 4 من 56 زوجاً بشروط التطوير على الضجيج في نمط اللوتات الكسرية؛ "
                   "لذلك أُضيف التصحيح لتعدد الاختبارات قبل تشغيل البيانات الحقيقية.")
    lb = leaderboard(SYNTH)
    if lb is not None and SYNTH != SYNTH_R1:
        st.subheader("5) فحص الأسعار العشوائية لهذه الجولة")
        nm_s = near_misses(SYNTH, "fractional")
        cards([("أزواج مختبرة", fmt(len(lb), 0)),
               ("مرشّحة كذباً — حساب 500$", fmt(int((lb["status"] == "candidate").sum()), 0)),
               ("مرشّحة كذباً — لوتات كسرية", fmt(int((lb["frac_status"] == "candidate").sum()), 0)),
               ("اجتازت كل الشروط عدا DSR", fmt(len(nm_s), 0), "على أسعار عشوائية")])
    if lb is not None:
        with st.expander("نتائج الاستراتيجيات على البيانات الاصطناعية (للتحقق فقط)"):
            st.dataframe(lb[["strategy", "timeframe", "oos_net_pct", "oos_pf", "oos_trades", "status",
                             "frac_oos_net_pct", "frac_status"]].round(2), hide_index=True)


pages = [
    st.Page(page_overview, title="نظرة عامة", icon="🏠", default=True),
    st.Page(page_leaderboard, title="مقارنة الاستراتيجيات", icon="📊", url_path="compare"),
    st.Page(page_detail, title="تفاصيل استراتيجية", icon="🔎", url_path="detail"),
    st.Page(page_holdout, title="الاختبار النهائي", icon="🧪", url_path="holdout"),
    st.Page(page_montecarlo, title="مونت كارلو", icon="🎲", url_path="montecarlo"),
    st.Page(page_stress, title="اختبارات الضغط", icon="🌪️", url_path="stress"),
    st.Page(page_data, title="جودة البيانات", icon="🧾", url_path="data"),
    st.Page(page_assumptions, title="الافتراضات", icon="⚙️", url_path="assumptions"),
    st.Page(page_synthetic, title="تحقق المحرك (اصطناعي)", icon="🧬", url_path="synthetic"),
]
st.navigation(pages).run()
