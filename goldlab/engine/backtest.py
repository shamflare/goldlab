"""Bar-by-bar backtesting engine (numba compiled).

Execution model (designed to make look-ahead impossible):
  * Strategies decide at the CLOSE of bar t using data <= t.
  * Orders are filled at the OPEN of bar t+1 (market orders).
  * Prices in the data are BID prices (as on MT5 charts). Buys fill at
    ask = bid + spread, sells at bid. Long stops trigger on bid, short stops
    on ask.
  * Protective stop-loss / take-profit are checked intrabar on bar high/low.
    If both could have been hit inside the same bar the STOP is assumed to
    be hit first (pessimistic). A gap through the stop fills at the open.
  * Optional trailing stop (chandelier): at the close of each bar the stop
    is moved to (highest high since entry - trail) for longs / (lowest low
    since entry + trail) for shorts, only ever tightening, effective from the
    next bar. Uses bars <= t only.
  * One position at a time. No pyramiding, no grid, no averaging down, no
    martingale: size = fixed fraction of current equity / stop distance and
    never depends on previous wins/losses.
  * Costs: spread, commission per side, slippage (market and stop fills),
    overnight swap (3x on Wednesday rollover), minimum lot and lot step.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from numba import njit

from goldlab.config import AccountConfig, CostModel, InstrumentSpec

EXIT_SIGNAL, EXIT_SL, EXIT_TP, EXIT_TIME, EXIT_STOPOUT, EXIT_END = 1, 2, 3, 4, 5, 6
EXIT_NAMES = {1: "signal", 2: "stop_loss", 3: "take_profit", 4: "time", 5: "stop_out", 6: "end_of_test"}


@dataclass
class Signals:
    """Decisions taken at the close of each bar (arrays aligned with bars)."""

    entry_long: np.ndarray
    entry_short: np.ndarray
    exit_long: np.ndarray
    exit_short: np.ndarray
    stop_dist: np.ndarray  # protective stop distance in USD (price units); NaN/<=0 -> no entry
    tp_dist: np.ndarray | None = None  # take-profit distance; NaN -> none
    max_bars: int = 0  # time exit after N bars (0 = disabled)
    trail_dist: np.ndarray | None = None  # trailing-stop distance decided at each close; NaN -> none

    def __post_init__(self):
        n = len(self.entry_long)
        for name in ("entry_short", "exit_long", "exit_short", "stop_dist"):
            if len(getattr(self, name)) != n:
                raise ValueError(f"{name} length mismatch")
        if self.tp_dist is None:
            self.tp_dist = np.full(n, np.nan)
        if self.trail_dist is None:
            self.trail_dist = np.full(n, np.nan)
        elif len(self.trail_dist) != n:
            raise ValueError("trail_dist length mismatch")

    def slice(self, a: int, b: int) -> "Signals":
        return Signals(self.entry_long[a:b], self.entry_short[a:b], self.exit_long[a:b],
                       self.exit_short[a:b], self.stop_dist[a:b], self.tp_dist[a:b], self.max_bars,
                       self.trail_dist[a:b])

    def delayed(self, k: int = 1) -> "Signals":
        """Execution delay stress: every decision acted upon k bars later."""
        def sh(x, fill):
            out = np.empty_like(x)
            out[:k] = fill
            out[k:] = x[:-k]
            return out
        return Signals(sh(self.entry_long, False), sh(self.entry_short, False),
                       sh(self.exit_long, False), sh(self.exit_short, False),
                       sh(self.stop_dist, np.nan), sh(self.tp_dist, np.nan), self.max_bars,
                       sh(self.trail_dist, np.nan))


@njit(cache=True)
def _simulate(o, h, l, c, sp_open, sp_avg, roll_mult,
              el, es, xl, xs, stop_d, tp_d, max_bars, trail_d,
              init_bal, risk_frac, max_risk_frac, fractional,
              cs, min_lot, lot_step, max_lot,
              comm_side, slip_mkt, slip_stop, swap_long_daily, swap_short_daily,
              leverage, stop_out):
    n = o.shape[0]
    eq_close = np.empty(n)
    eq_low = np.empty(n)
    pos_arr = np.zeros(n, np.int8)
    # every trade needs its own entry signal -> hard upper bound on #trades
    cap = 1
    for k in range(n):
        if el[k] or es[k]:
            cap += 1
    t_ei = np.empty(cap, np.int64)
    t_xi = np.empty(cap, np.int64)
    t_dir = np.empty(cap, np.int8)
    t_lots = np.empty(cap)
    t_epx = np.empty(cap)
    t_xpx = np.empty(cap)
    t_sl = np.empty(cap)
    t_pnl = np.empty(cap)
    t_comm = np.empty(cap)
    t_swap = np.empty(cap)
    t_reason = np.empty(cap, np.int8)
    t_risk = np.empty(cap)
    t_eq = np.empty(cap)
    t_spread = np.empty(cap)
    t_slip = np.empty(cap)
    nt = 0
    skipped = 0

    balance = init_bal
    pos = 0
    lots = 0.0
    entry_px = 0.0
    sl = np.nan
    tp = np.nan
    entry_i = -1
    comm_acc = 0.0
    swap_acc = 0.0
    spread_acc = 0.0
    slip_acc = 0.0
    risk_amt = 0.0
    eq_at_entry = 0.0
    bars_held = 0
    ext = 0.0  # most favourable price since entry (trailing stop anchor)
    pend_entry = 0
    pend_exit = False
    pend_reason = EXIT_SIGNAL
    pend_stop = np.nan
    pend_tp = np.nan
    halted = False

    for i in range(n):
        exit_px = np.nan
        reason = 0
        # (a) overnight swap when a rollover happened before this bar's open
        if pos != 0 and i > 0 and roll_mult[i] > 0.0:
            rate = swap_long_daily if pos > 0 else swap_short_daily
            sw = lots * cs * c[i - 1] * rate * roll_mult[i]
            balance += sw
            swap_acc += sw
        # (b) gap through stop / target at the open
        if pos > 0:
            if o[i] <= sl:
                exit_px = o[i] - slip_stop
                reason = EXIT_SL
            elif (not np.isnan(tp)) and o[i] >= tp:
                exit_px = o[i]
                reason = EXIT_TP
        elif pos < 0:
            ask_o = o[i] + sp_open[i]
            if ask_o >= sl:
                exit_px = ask_o + slip_stop
                reason = EXIT_SL
            elif (not np.isnan(tp)) and ask_o <= tp:
                exit_px = ask_o
                reason = EXIT_TP
        # (c) pending exit decided at the previous close
        if reason == 0 and pend_exit and pos != 0:
            if pos > 0:
                exit_px = o[i] - slip_mkt
            else:
                exit_px = o[i] + sp_open[i] + slip_mkt
            reason = pend_reason
        if reason != 0:
            gross = (exit_px - entry_px) * pos * lots * cs
            comm = lots * comm_side
            balance += gross - comm
            comm_acc += comm
            slip_acc += lots * cs * (slip_mkt if reason == EXIT_SIGNAL or reason == EXIT_TIME else (slip_stop if reason == EXIT_SL else 0.0))
            if pos < 0:
                spread_acc += lots * cs * sp_open[i]
            t_ei[nt] = entry_i
            t_xi[nt] = i
            t_dir[nt] = pos
            t_lots[nt] = lots
            t_epx[nt] = entry_px
            t_xpx[nt] = exit_px
            t_sl[nt] = sl
            t_pnl[nt] = gross - comm_acc + swap_acc
            t_comm[nt] = comm_acc
            t_swap[nt] = swap_acc
            t_reason[nt] = reason
            t_risk[nt] = risk_amt
            t_eq[nt] = eq_at_entry
            t_spread[nt] = spread_acc
            t_slip[nt] = slip_acc
            nt += 1
            pos = 0
            lots = 0.0
        pend_exit = False
        # (d) pending entry
        if pend_entry != 0 and pos == 0 and not halted:
            equity = balance
            sd = pend_stop
            if sd > 0.0 and equity > 0.0:
                raw = equity * risk_frac / (sd * cs)
                if fractional:
                    sz = raw
                else:
                    sz = np.floor(raw / lot_step + 1e-9) * lot_step
                    if sz < min_lot - 1e-12:
                        if min_lot * sd * cs <= equity * max_risk_frac:
                            sz = min_lot
                        else:
                            sz = 0.0
                    if sz > max_lot:
                        sz = max_lot
                # margin: never commit more than 80% of equity as margin
                margin_per_lot = cs * o[i] / leverage
                max_by_margin = 0.8 * equity / margin_per_lot
                if sz > max_by_margin:
                    if fractional:
                        sz = max_by_margin
                    else:
                        sz = np.floor(max_by_margin / lot_step + 1e-9) * lot_step
                        if sz < min_lot - 1e-12:
                            sz = 0.0
                if sz > 0.0:
                    if pend_entry > 0:
                        fill = o[i] + sp_open[i] + slip_mkt
                        sl = fill - sd
                        tp = fill + pend_tp if pend_tp > 0.0 else np.nan
                        spread_acc = sz * cs * sp_open[i]
                    else:
                        fill = o[i] - slip_mkt
                        sl = fill + sd
                        tp = fill - pend_tp if pend_tp > 0.0 else np.nan
                        spread_acc = 0.0
                    pos = pend_entry
                    lots = sz
                    entry_px = fill
                    entry_i = i
                    comm = sz * comm_side
                    eq_at_entry = equity
                    balance -= comm
                    comm_acc = comm
                    swap_acc = 0.0
                    slip_acc = sz * cs * slip_mkt
                    risk_amt = sd * sz * cs
                    bars_held = 0
                    ext = o[i]
                else:
                    skipped += 1
        pend_entry = 0
        # (e) intrabar stop-loss / take-profit (stop first if both). The
        # broker stop-out price (margin level < stop_out) is checked too:
        # whichever adverse level is closer to the entry is hit first.
        reason = 0
        if pos > 0:
            margin = lots * cs * entry_px / leverage
            so_px = entry_px - (balance - stop_out * margin) / (lots * cs)
            if so_px > sl and l[i] <= so_px:
                exit_px = min(o[i], so_px)
                reason = EXIT_STOPOUT
            elif l[i] <= sl:
                exit_px = sl - slip_stop
                reason = EXIT_SL
            elif (not np.isnan(tp)) and h[i] >= tp:
                exit_px = tp
                reason = EXIT_TP
        elif pos < 0:
            margin = lots * cs * entry_px / leverage
            so_px = entry_px + (balance - stop_out * margin) / (lots * cs)
            if so_px < sl and h[i] + sp_avg[i] >= so_px:
                exit_px = max(o[i] + sp_open[i], so_px)
                reason = EXIT_STOPOUT
            elif h[i] + sp_avg[i] >= sl:
                exit_px = sl + slip_stop
                reason = EXIT_SL
            elif (not np.isnan(tp)) and l[i] + sp_avg[i] <= tp:
                exit_px = tp
                reason = EXIT_TP
        if reason != 0:
            gross = (exit_px - entry_px) * pos * lots * cs
            comm = lots * comm_side
            balance += gross - comm
            comm_acc += comm
            if reason == EXIT_SL:
                slip_acc += lots * cs * slip_stop
            if pos < 0:
                spread_acc += lots * cs * sp_avg[i]
            t_ei[nt] = entry_i
            t_xi[nt] = i
            t_dir[nt] = pos
            t_lots[nt] = lots
            t_epx[nt] = entry_px
            t_xpx[nt] = exit_px
            t_sl[nt] = sl
            t_pnl[nt] = gross - comm_acc + swap_acc
            t_comm[nt] = comm_acc
            t_swap[nt] = swap_acc
            t_reason[nt] = reason
            t_risk[nt] = risk_amt
            t_eq[nt] = eq_at_entry
            t_spread[nt] = spread_acc
            t_slip[nt] = slip_acc
            nt += 1
            pos = 0
            lots = 0.0
        # (f) mark to market (long at bid, short at ask)
        if pos > 0:
            unreal = (c[i] - entry_px) * lots * cs
            worst = (l[i] - entry_px) * lots * cs
        elif pos < 0:
            unreal = (entry_px - (c[i] + sp_avg[i])) * lots * cs
            worst = (entry_px - (h[i] + sp_avg[i])) * lots * cs
        else:
            unreal = 0.0
            worst = 0.0
        eq_close[i] = balance + unreal
        eq_low[i] = balance + min(worst, unreal)
        # trailing stop: decided at this close, effective from the next bar
        if pos > 0:
            if h[i] > ext:
                ext = h[i]
            if trail_d[i] > 0.0 and ext - trail_d[i] > sl:
                sl = ext - trail_d[i]
        elif pos < 0:
            if l[i] < ext:
                ext = l[i]
            if trail_d[i] > 0.0 and ext + trail_d[i] < sl:
                sl = ext + trail_d[i]
        if balance <= 0.0:
            halted = True
        pos_arr[i] = pos
        # (g) decisions at the close of bar i -> executed at open of i+1
        if i < n - 1:
            if pos > 0:
                bars_held += 1
                if xl[i] or es[i]:
                    pend_exit = True
                    pend_reason = EXIT_SIGNAL
                elif max_bars > 0 and bars_held >= max_bars:
                    pend_exit = True
                    pend_reason = EXIT_TIME
                if es[i] and not el[i]:
                    pend_entry = -1
            elif pos < 0:
                bars_held += 1
                if xs[i] or el[i]:
                    pend_exit = True
                    pend_reason = EXIT_SIGNAL
                elif max_bars > 0 and bars_held >= max_bars:
                    pend_exit = True
                    pend_reason = EXIT_TIME
                if el[i] and not es[i]:
                    pend_entry = 1
            else:
                if el[i] and not es[i]:
                    pend_entry = 1
                elif es[i] and not el[i]:
                    pend_entry = -1
            pend_stop = stop_d[i]
            pend_tp = tp_d[i]
    # (h) close any open position at the last close
    if pos != 0:
        i = n - 1
        if pos > 0:
            exit_px = c[i]
        else:
            exit_px = c[i] + sp_avg[i]
            spread_acc += lots * cs * sp_avg[i]
        gross = (exit_px - entry_px) * pos * lots * cs
        comm = lots * comm_side
        balance += gross - comm
        comm_acc += comm
        t_ei[nt] = entry_i
        t_xi[nt] = i
        t_dir[nt] = pos
        t_lots[nt] = lots
        t_epx[nt] = entry_px
        t_xpx[nt] = exit_px
        t_sl[nt] = sl
        t_pnl[nt] = gross - comm_acc + swap_acc
        t_comm[nt] = comm_acc
        t_swap[nt] = swap_acc
        t_reason[nt] = EXIT_END
        t_risk[nt] = risk_amt
        t_eq[nt] = eq_at_entry
        t_spread[nt] = spread_acc
        t_slip[nt] = slip_acc
        nt += 1
        eq_close[i] = balance
        eq_low[i] = min(eq_low[i], balance)
    return (eq_close, eq_low, pos_arr, skipped, t_ei[:nt], t_xi[:nt], t_dir[:nt], t_lots[:nt],
            t_epx[:nt], t_xpx[:nt], t_sl[:nt], t_pnl[:nt], t_comm[:nt], t_swap[:nt],
            t_reason[:nt], t_risk[:nt], t_eq[:nt], t_spread[:nt], t_slip[:nt])


@dataclass
class BacktestResult:
    equity: pd.DataFrame  # columns: equity (close), equity_low (intrabar worst), position
    trades: pd.DataFrame
    initial_balance: float
    skipped_trades: int
    meta: dict = field(default_factory=dict)

    @property
    def final_equity(self) -> float:
        return float(self.equity["equity"].iloc[-1]) if len(self.equity) else self.initial_balance


def _year_reference(index: pd.DatetimeIndex, costs: CostModel, so: np.ndarray) -> np.ndarray:
    """Typical (median) spread of each bar's calendar year used as normaliser."""
    years = np.asarray(index.year)
    ref = {int(y): float(v) for y, v in costs.typical_reference}
    if not ref:  # fall back to the bars themselves
        s = pd.Series(so).groupby(years).median()
        ref = {int(y): float(v) for y, v in s.items() if np.isfinite(v) and v > 0}
    if not ref:
        return np.full(len(years), np.nan)
    keys = np.array(sorted(ref))
    out = np.empty(len(years))
    for y in np.unique(years):
        k = keys[np.argmin(np.abs(keys - y))]  # nearest year if missing
        out[years == y] = ref[int(k)]
    return out


def effective_spreads(bars: pd.DataFrame, costs: CostModel):
    n = len(bars)
    floor = costs.spread_floor
    if costs.spread_mode == "typical_profile":
        typ = costs.typical_spread
        if costs.use_data_spread and "spread_open" in bars.columns:
            so = bars["spread_open"].to_numpy(dtype=float)
            sa = bars["spread_avg"].to_numpy(dtype=float) if "spread_avg" in bars else so
            ref = _year_reference(bars.index, costs, so)
            with np.errstate(invalid="ignore", divide="ignore"):
                ro = np.where(np.isfinite(so) & (ref > 0), so / ref, 1.0)
                ra = np.where(np.isfinite(sa) & (ref > 0), sa / ref, 1.0)
            so, sa = typ * ro, typ * ra
        else:
            so = np.full(n, typ)
            sa = np.full(n, typ)
        return so * costs.spread_multiplier, sa * costs.spread_multiplier
    if costs.spread_mode != "data_floor":
        raise ValueError(f"unknown spread_mode {costs.spread_mode!r}")
    if costs.use_data_spread and "spread_open" in bars.columns:
        so = bars["spread_open"].to_numpy(dtype=float)
        sa = bars["spread_avg"].to_numpy(dtype=float) if "spread_avg" in bars else so
        so = np.where(np.isnan(so), floor, np.maximum(so, floor))
        sa = np.where(np.isnan(sa), floor, np.maximum(sa, floor))
    else:
        so = np.full(n, floor)
        sa = np.full(n, floor)
    return so * costs.spread_multiplier, sa * costs.spread_multiplier


class PreparedBars:
    """Numpy views of the bars needed by the kernel (built once, sliced many times)."""

    def __init__(self, bars: pd.DataFrame, costs: CostModel):
        f = lambda x: np.ascontiguousarray(np.asarray(x, dtype=np.float64))
        self.index = bars.index
        self.n = len(bars)
        self.o, self.h, self.l, self.c = (f(bars[k]) for k in ("open", "high", "low", "close"))
        so, sa = effective_spreads(bars, costs)
        self.so, self.sa = f(so), f(sa)
        self.roll = f(bars["rollover_mult"]) if "rollover_mult" in bars else np.zeros(self.n)
        if "server_date" in bars:
            sd = bars["server_date"].to_numpy()
            de = np.ones(self.n, dtype=bool)
            de[:-1] = sd[1:] != sd[:-1]
            self.day_end = de
        else:
            self.day_end = np.ones(self.n, dtype=bool)
        self.costs = costs


def swap_daily_rate(annual_pct: float, multiplier: float = 1.0) -> float:
    """Nightly swap as a fraction of notional (annual % / 360, MT5 style).

    A stress multiplier > 1 makes swap WORSE: charges are multiplied, credits
    (positive swap, e.g. short gold at some brokers) are divided by it.
    """
    rate = annual_pct / 100.0 / 360.0
    if rate < 0 or multiplier <= 0:
        return rate * multiplier
    return rate / multiplier


def simulate_arrays(pb: PreparedBars, signals: Signals, a: int, b: int, costs: CostModel,
                    account: AccountConfig, instrument: InstrumentSpec, initial_balance: float):
    """Run the kernel on bars [a, b) - returns the raw kernel tuple."""
    bo = lambda x: np.ascontiguousarray(np.asarray(x[a:b], dtype=np.bool_))
    sd = np.asarray(signals.stop_dist[a:b], dtype=np.float64)
    sd = np.ascontiguousarray(np.where(np.isfinite(sd), sd, -1.0))
    td = np.asarray(signals.tp_dist[a:b], dtype=np.float64)
    td = np.ascontiguousarray(np.where(np.isfinite(td), td, -1.0))
    swap_l = swap_daily_rate(costs.swap_long_annual_pct, costs.swap_multiplier)
    swap_s = swap_daily_rate(costs.swap_short_annual_pct, costs.swap_multiplier)
    tr = np.asarray(signals.trail_dist[a:b], dtype=np.float64)
    tr = np.ascontiguousarray(np.where(np.isfinite(tr), tr, -1.0))
    if costs is pb.costs:
        so, sa = pb.so[a:b], pb.sa[a:b]
    else:  # spread multiplier relative to the prepared cost model
        k = costs.spread_multiplier / pb.costs.spread_multiplier
        so, sa = pb.so[a:b] * k, pb.sa[a:b] * k
    return _simulate(
        pb.o[a:b], pb.h[a:b], pb.l[a:b], pb.c[a:b], np.ascontiguousarray(so), np.ascontiguousarray(sa),
        pb.roll[a:b], bo(signals.entry_long), bo(signals.entry_short), bo(signals.exit_long),
        bo(signals.exit_short), sd, td, int(signals.max_bars), tr,
        float(initial_balance), account.risk_per_trade, account.max_risk_per_trade,
        bool(account.fractional_lots), instrument.contract_size, instrument.min_lot,
        instrument.lot_step, instrument.max_lot, costs.commission_per_lot_side,
        costs.slippage_market, costs.slippage_stop, swap_l, swap_s, account.leverage,
        account.stop_out_level,
    )


def kernel_to_result(out, index: pd.DatetimeIndex, initial_balance: float) -> BacktestResult:
    (eq_c, eq_l, pos, skipped, ei, xi, d, lots, epx, xpx, sl, pnl, comm, swap, reason, risk,
     eq_entry, spread_cost, slip_cost) = out
    equity = pd.DataFrame({"equity": eq_c, "equity_low": eq_l, "position": pos}, index=index)
    empty_idx = pd.DatetimeIndex([], tz="UTC")
    trades = pd.DataFrame({
        "entry_time": index[ei] if len(ei) else empty_idx,
        "exit_time": index[xi] if len(xi) else empty_idx,
        "entry_bar": ei, "exit_bar": xi, "direction": d.astype(int), "lots": lots,
        "entry_price": epx, "exit_price": xpx, "stop_price": sl, "pnl": pnl,
        "commission": comm, "swap": swap, "spread_cost": spread_cost, "slippage_cost": slip_cost,
        "exit_reason": [EXIT_NAMES[int(r)] for r in reason], "risk_amount": risk,
        "equity_at_entry": eq_entry,
    })
    trades["bars_held"] = trades["exit_bar"] - trades["entry_bar"]
    with np.errstate(divide="ignore", invalid="ignore"):
        trades["return_pct"] = trades["pnl"] / trades["equity_at_entry"]
        trades["r_multiple"] = np.where(trades["risk_amount"] > 0, trades["pnl"] / trades["risk_amount"], np.nan)
    return BacktestResult(equity, trades, float(initial_balance), int(skipped))


def run_backtest(bars: pd.DataFrame, signals: Signals, costs: CostModel | None = None,
                 account: AccountConfig | None = None, instrument: InstrumentSpec | None = None,
                 initial_balance: float | None = None) -> BacktestResult:
    costs = costs or CostModel()
    account = account or AccountConfig()
    instrument = instrument or InstrumentSpec()
    n = len(bars)
    if n != len(signals.entry_long):
        raise ValueError("bars and signals must have equal length")
    bal = account.initial_balance if initial_balance is None else float(initial_balance)
    if n == 0:
        return BacktestResult(pd.DataFrame(columns=["equity", "equity_low", "position"]),
                              _empty_trades(), bal, 0)
    pb = PreparedBars(bars, costs)
    out = simulate_arrays(pb, signals, 0, n, costs, account, instrument, bal)
    return kernel_to_result(out, bars.index, bal)


def _empty_trades() -> pd.DataFrame:
    cols = ["entry_time", "exit_time", "entry_bar", "exit_bar", "direction", "lots", "entry_price",
            "exit_price", "stop_price", "pnl", "commission", "swap", "spread_cost", "slippage_cost",
            "exit_reason", "risk_amount", "equity_at_entry", "bars_held", "return_pct", "r_multiple"]
    return pd.DataFrame({c: [] for c in cols})
