"""Central configuration for GoldLab.

Every number here is an *assumption* unless stated otherwise. When broker
specific data is not available we pick conservative values (costs on the
high side) and document them in docs/ASSUMPTIONS_AR.md.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
SYNTHETIC_DATA_DIR = DATA_DIR / "synthetic"
RESULTS_DIR = ROOT / "results"
REAL_RESULTS_DIR = RESULTS_DIR / "real"
SYNTHETIC_RESULTS_DIR = RESULTS_DIR / "synthetic"

TIMEFRAMES = ["M5", "M15", "M30", "H1", "H4", "D1"]
TF_MINUTES = {"M1": 1, "M5": 5, "M15": 15, "M30": 30, "H1": 60, "H4": 240, "D1": 1440}


@dataclass(frozen=True)
class InstrumentSpec:
    """Contract specification of XAUUSD as offered by typical MT5 brokers."""

    symbol: str = "XAUUSD"
    contract_size: float = 100.0  # troy ounces per 1.00 lot
    min_lot: float = 0.01
    lot_step: float = 0.01
    max_lot: float = 50.0
    digits: int = 2  # price quoted with 2 decimals (tick 0.01 USD)


@dataclass(frozen=True)
class CostModel:
    """Trading cost assumptions (all prices in USD per ounce).

    spread_floor: if the data carries a real bid/ask spread we use
        max(observed_spread, spread_floor); otherwise spread_floor is the
        fixed spread. 0.30 USD ~ 30 "points" on a 2-digit MT5 gold symbol,
        typical for a raw/ECN account in liquid hours (standard accounts are
        wider but commission-free).
    commission_per_lot_side: 3.5 USD per lot per side (7 USD round trip), a
        common raw-account commission.
    slippage_market: adverse slippage on market orders at the bar open.
    slippage_stop: adverse slippage on stop-loss fills (stops fill worse).
    swap_long_annual_pct / swap_short_annual_pct: overnight financing as an
        annual percentage of notional (negative = you pay). Gold swaps are
        mostly negative on both sides at retail brokers; longs pay much more
        in a high USD-rate environment. Charged 3x on the Wednesday rollover.
    """

    spread_floor: float = 0.30
    spread_multiplier: float = 1.0
    commission_per_lot_side: float = 3.5
    slippage_market: float = 0.05
    slippage_stop: float = 0.15
    swap_long_annual_pct: float = -6.0
    swap_short_annual_pct: float = -1.5
    swap_multiplier: float = 1.0
    use_data_spread: bool = True
    # spread_mode:
    #   "data_floor"      max(observed/modelled spread, spread_floor)  (round 1)
    #   "typical_profile" a broker's published TYPICAL spread, shaped by the
    #                     real hour-of-day profile: typical_spread * spread /
    #                     (median hourly spread of that calendar year). The
    #                     yearly medians come from H1 data (typical_reference,
    #                     tuple of (year, median)) so that every timeframe uses
    #                     the same normaliser (a D1 bar opens at the wide
    #                     rollover hour and must pay more than "typical").
    spread_mode: str = "data_floor"
    typical_spread: float = 0.0
    typical_reference: tuple = ()
    profile: str = "lab_estimate"

    def scaled(self, spread: float = 1.0, slippage: float = 1.0,
               commission: float = 1.0, swap: float = 1.0) -> "CostModel":
        return replace(
            self,
            spread_multiplier=self.spread_multiplier * spread,
            slippage_market=self.slippage_market * slippage,
            slippage_stop=self.slippage_stop * slippage,
            commission_per_lot_side=self.commission_per_lot_side * commission,
            swap_multiplier=self.swap_multiplier * swap,
        )


@dataclass(frozen=True)
class AccountConfig:
    """Simulated retail account."""

    initial_balance: float = 500.0
    leverage: float = 100.0  # 1:100 assumption (many brokers offer more)
    stop_out_level: float = 0.5  # margin level 50% -> forced liquidation
    risk_per_trade: float = 0.01  # 1% of equity risked per trade (fixed fractional)
    # If even the minimum lot would risk more than this fraction of equity,
    # the trade is SKIPPED (capital protection; no oversized min-lot gambles).
    max_risk_per_trade: float = 0.03
    # research mode: allow fractional lots (ignores min lot / lot step) to
    # measure the raw edge independent of the $500 size constraint.
    fractional_lots: bool = False


@dataclass(frozen=True)
class ResearchConfig:
    """Data split and validation design. Fixed BEFORE looking at results."""

    data_start: str = "2016-01-01"
    # Development data (used for walk-forward optimisation) ends here.
    dev_end: str = "2025-01-01"  # exclusive
    # Final hold-out: from dev_end to the last available bar. NEVER used to
    # choose parameters or strategies.
    is_years: int = 3
    oos_years: int = 1
    first_oos_year: int = 2019
    min_is_trades: int = 20
    mc_simulations: int = 3000
    mc_seed: int = 20260101
    ruin_drawdown: float = 0.50  # "ruin" = losing 50% of the account from its peak
    timeframes: tuple = tuple(TIMEFRAMES)


@dataclass(frozen=True)
class PassCriteria:
    """Criteria decided in advance (documented in the report)."""

    min_oos_trades: int = 60
    min_profit_factor: float = 1.15
    max_drawdown: float = 0.30
    max_risk_of_ruin: float = 0.05
    min_positive_year_ratio: float = 0.5
    stress_must_be_profitable: bool = True
    # multiple-testing guard (added after the synthetic-noise run showed ~7%
    # false positives without it; fixed BEFORE any real-data result existed)
    min_deflated_sharpe: float = 0.95


@dataclass
class LabConfig:
    instrument: InstrumentSpec = field(default_factory=InstrumentSpec)
    costs: CostModel = field(default_factory=CostModel)
    account: AccountConfig = field(default_factory=AccountConfig)
    research: ResearchConfig = field(default_factory=ResearchConfig)
    criteria: PassCriteria = field(default_factory=PassCriteria)

    def to_dict(self) -> dict:
        return asdict(self)


DEFAULT_CONFIG = LabConfig()
