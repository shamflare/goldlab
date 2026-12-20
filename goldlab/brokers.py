"""Broker cost profiles.

``lab_estimate`` is the conservative estimate used in research round 1.
``equiti_sc_standard`` uses the gold (XAUUSD) costs PUBLISHED by Equiti
Brokerage (Seychelles) Limited on its public website (no account, no login).

How the Equiti numbers were obtained (2026-12-20):
  * www.equiti.com answers scripted requests with a bot-protection challenge
    ("Just a moment... Enable JavaScript and cookies"), and the old
    www1.equiti.com site returns "404 Web Site not found". We did NOT try to
    get around the challenge.
  * The figures below are therefore the content of Equiti's own pages as
    indexed by a web search engine (searches restricted to equiti.com),
    cross-checked across several independent queries that returned the same
    values. They are labelled as such in the report and should be confirmed
    in the MT5 terminal: Market Watch -> XAUUSD -> Specification.

Conversions (documented, reproducible):
  * Spread: "typical spread 0.28" (USD per ounce, = 28 points on a 2-digit
    symbol). It is a typical value, so we keep the REAL hour-of-day shape of
    spreads (wide around the daily rollover) and scale it so that the median
    hour of every year equals 0.28 (CostModel.spread_mode="typical_profile").
  * Swap: Equiti quotes swaps in points per lot per night and gives the
    formula Lots x Contract Size x Swap x Point Size. With point 0.01 and
    100 oz: long -67.766 -> -67.77 USD/lot/night, short +26.734 -> +26.73.
    The engine models swap as an annual % of notional (so that it scales
    with the gold price over 2016-2026). We convert with the gold price on
    the publication date ("Latest update was at 26/10/2026"): D1 close of
    server day 2026-10-26 = 4015.83 -> long -6.07 %/yr, short +2.40 %/yr
    (360-day MT5 convention, triple swap on Wednesday). Historical swaps were
    different (they follow interest rates); this is a documented limitation.
  * Slippage is not published by any broker; we keep the round-1 assumptions
    (0.05 on market orders, 0.15 on stop fills).
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

from goldlab.config import AccountConfig, CostModel

EQUITI_RETRIEVED = "2026-12-20"
EQUITI_SWAP_REFERENCE_DATE = "2026-10-26"
EQUITI_SWAP_REFERENCE_PRICE = 4015.831  # D1 close, server day 2026-10-26 (our HistData series)
XAU_POINT = 0.01
XAU_CONTRACT = 100.0


def swap_points_to_annual_pct(points: float, price: float, point: float = XAU_POINT,
                              contract: float = XAU_CONTRACT) -> float:
    """MT5 swap in points/lot/night -> annual % of notional (360-day convention)."""
    usd_per_lot_night = points * point * contract
    return usd_per_lot_night / (contract * price) * 360.0 * 100.0


@dataclass(frozen=True)
class BrokerProfile:
    id: str
    name_ar: str
    name_en: str
    entity: str
    account_type: str
    costs: CostModel
    leverage: float
    published: dict = field(default_factory=dict)
    sources: tuple = ()
    retrieved: str = ""
    notes_ar: tuple = ()

    def account(self, base: AccountConfig) -> AccountConfig:
        return replace(base, leverage=self.leverage)

    def cost_model(self, typical_reference: tuple = ()) -> CostModel:
        if self.costs.spread_mode == "typical_profile":
            return replace(self.costs, typical_reference=tuple(typical_reference))
        return self.costs

    def to_dict(self) -> dict:
        return {
            "id": self.id, "name_ar": self.name_ar, "name_en": self.name_en, "entity": self.entity,
            "account_type": self.account_type, "leverage": self.leverage,
            "published": self.published, "sources": [dict(s) for s in self.sources],
            "retrieved": self.retrieved, "notes_ar": list(self.notes_ar),
        }


LAB_ESTIMATE = BrokerProfile(
    id="lab_estimate",
    name_ar="تقدير المختبر (الجولة 1)",
    name_en="Lab estimate (round 1)",
    entity="-",
    account_type="raw/ECN-like estimate",
    costs=CostModel(),
    leverage=100.0,
    notes_ar=("سبريد Dukascopy الحقيقي بحد أدنى 0.30، عمولة 3.5$ لكل لوت لكل جهة، "
              "تبييت -6%/-1.5% سنوياً، رافعة 1:100.",),
)

_EQ_LONG = -67.766
_EQ_SHORT = 26.734

EQUITI_SC_STANDARD = BrokerProfile(
    id="equiti_sc_standard",
    name_ar="Equiti سيشل - الحساب القياسي (تكاليف منشورة)",
    name_en="Equiti (Seychelles) - Standard account, published costs",
    entity="Equiti Brokerage (Seychelles) Limited",
    account_type="Standard (commission-free, spread only)",
    costs=CostModel(
        spread_mode="typical_profile",
        typical_spread=0.28,
        spread_floor=0.0,
        commission_per_lot_side=0.0,
        slippage_market=0.05,
        slippage_stop=0.15,
        swap_long_annual_pct=round(swap_points_to_annual_pct(_EQ_LONG, EQUITI_SWAP_REFERENCE_PRICE), 3),
        swap_short_annual_pct=round(swap_points_to_annual_pct(_EQ_SHORT, EQUITI_SWAP_REFERENCE_PRICE), 3),
        profile="equiti_sc_standard",
    ),
    leverage=500.0,
    published={
        "xauusd_typical_spread_usd": 0.28,
        "xauusd_commission": "commission free (pricing table); Standard account: $0 commission",
        "xauusd_contract_size_oz": 100,
        "xauusd_min_max_lot": "0.01 - 100",
        "xauusd_fixed_margin_pct": 0.20,
        "xauusd_fixed_leverage": "1:500",
        "xauusd_swap_long_points": _EQ_LONG,
        "xauusd_swap_short_points": _EQ_SHORT,
        "swap_latest_update": "26/10/2026",
        "swap_formula": "Lots x Contract Size x Long/Short Swap x Point Size",
        "triple_swap": "Wednesday night (MT5 charges 3x)",
        "trading_hours_gmt": "Sun 22:00-24:00; Mon-Thu 00:00-20:59, 22:00-24:00; Fri 00:00-20:57",
        "accounts_sc": {
            "Classic": "average spreads 1.6 pips (FX), $0 commission, no minimum deposit",
            "Standard": "average spreads 1.4 pips (FX), $0 commission, $30 minimum deposit",
            "Premier": "spreads from 0.0 pips, $3.5 per lot per side commission, deposits from $100",
            "max_leverage": "1:2000 (account level)",
        },
        "swap_reference_price": EQUITI_SWAP_REFERENCE_PRICE,
        "swap_reference_date": EQUITI_SWAP_REFERENCE_DATE,
    },
    sources=(
        {"url": "https://www.equiti.com/sc-en/products/commodities/",
         "what": "XAUUSD typical spread 0.28, commission free, 100 oz, 0.01-100 lots, margin 0.20% (1:500), hours"},
        {"url": "https://www.equiti.com/sc-en/financing-fees/",
         "what": "XAUUSD swap long -67.766 / short 26.734 (latest update 26/10/2026), formula, triple swap"},
        {"url": "https://www.equiti.com/sc-en/accounts/",
         "what": "account types Classic / Standard / Premier, commissions, deposits, leverage"},
    ),
    retrieved=EQUITI_RETRIEVED,
    notes_ar=(
        "موقع equiti.com يحجب القراءة الآلية بتحدٍّ لمكافحة الروبوتات، ولم نتجاوزه. "
        "الأرقام مأخوذة من نصوص صفحات Equiti نفسها كما فهرستها محركات البحث، "
        "وتطابقت عبر عدة عمليات بحث مستقلة.",
        "السبريد المنشور 0.28 «نموذجي»: حافظنا على شكله الحقيقي عبر ساعات اليوم "
        "(يتسع عند التبييت الليلي) وضبطنا وسيطه ليساوي 0.28.",
        "التبييت المنشور بالنقاط حُوِّل إلى نسبة سنوية بسعر الذهب يوم نشره (26/10/2026): "
        "شراء -6.07% وبيع +2.40% سنوياً.",
        "الانزلاق لا ينشره أي وسيط: أبقينا افتراضات الجولة 1.",
        "حساب Premier: عمولته 3.5$ لكل لوت لكل جهة منشورة، لكن سبريد الذهب فيه غير منشور، "
        "فلم نختبره.",
    ),
)

PROFILES = {p.id: p for p in (LAB_ESTIMATE, EQUITI_SC_STANDARD)}
