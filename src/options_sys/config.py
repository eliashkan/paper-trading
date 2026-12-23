"""Centralized configuration for universe, risk limits, friction, and promotion gates."""

from __future__ import annotations

import os
from pathlib import Path

from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.getenv("OPTIONS_DATA_DIR", str(PROJECT_ROOT / "data")))
CACHE_DIR = DATA_DIR / "cache"


class SymbolSpec(BaseModel):
    """Metadata per tradable underlying symbol."""

    symbol: str
    is_etf: bool = True
    is_broad_us_index: bool = False
    dividend_yield: float = 0.012
    skew_slope: float = -0.14
    base_half_spread: float = 0.015
    vrp_base: float = 1.15


DEFAULT_UNIVERSE: tuple[SymbolSpec, ...] = (
    # Core US index & macro ETFs
    SymbolSpec(
        symbol="SPY", is_etf=True, is_broad_us_index=True,
        dividend_yield=0.013, skew_slope=-0.18, base_half_spread=0.015, vrp_base=1.16,
    ),
    SymbolSpec(
        symbol="QQQ", is_etf=True, is_broad_us_index=True,
        dividend_yield=0.006, skew_slope=-0.17, base_half_spread=0.020, vrp_base=1.16,
    ),
    SymbolSpec(
        symbol="IWM", is_etf=True, is_broad_us_index=True,
        dividend_yield=0.012, skew_slope=-0.18, base_half_spread=0.020, vrp_base=1.17,
    ),
    SymbolSpec(
        symbol="TLT", is_etf=True, is_broad_us_index=False,
        dividend_yield=0.035, skew_slope=-0.06, base_half_spread=0.015, vrp_base=1.12,
    ),
    SymbolSpec(
        symbol="GLD", is_etf=True, is_broad_us_index=False,
        dividend_yield=0.000, skew_slope=0.03, base_half_spread=0.020, vrp_base=1.13,
    ),
    SymbolSpec(
        symbol="USO", is_etf=True, is_broad_us_index=False,
        dividend_yield=0.000, skew_slope=-0.08, base_half_spread=0.020, vrp_base=1.15,
    ),
    # Affordable penny-spread sector & global ETFs (ideal for $2,500 sizing across A, B, C)
    SymbolSpec(
        symbol="XLF", is_etf=True, is_broad_us_index=False,
        dividend_yield=0.016, skew_slope=-0.15, base_half_spread=0.010, vrp_base=1.15,
    ),
    SymbolSpec(
        symbol="SLV", is_etf=True, is_broad_us_index=False,
        dividend_yield=0.000, skew_slope=0.05, base_half_spread=0.010, vrp_base=1.14,
    ),
    SymbolSpec(
        symbol="EEM", is_etf=True, is_broad_us_index=False,
        dividend_yield=0.022, skew_slope=-0.14, base_half_spread=0.010, vrp_base=1.15,
    ),
    SymbolSpec(
        symbol="GDX", is_etf=True, is_broad_us_index=False,
        dividend_yield=0.012, skew_slope=0.02, base_half_spread=0.015, vrp_base=1.14,
    ),
    SymbolSpec(
        symbol="KRE", is_etf=True, is_broad_us_index=False,
        dividend_yield=0.026, skew_slope=-0.18, base_half_spread=0.020, vrp_base=1.17,
    ),
    SymbolSpec(
        symbol="EWZ", is_etf=True, is_broad_us_index=False,
        dividend_yield=0.055, skew_slope=-0.13, base_half_spread=0.015, vrp_base=1.15,
    ),
    SymbolSpec(
        symbol="FXI", is_etf=True, is_broad_us_index=False,
        dividend_yield=0.020, skew_slope=-0.10, base_half_spread=0.015, vrp_base=1.15,
    ),
    SymbolSpec(
        symbol="XLE", is_etf=True, is_broad_us_index=False,
        dividend_yield=0.032, skew_slope=-0.12, base_half_spread=0.015, vrp_base=1.14,
    ),
    # Liquid mega-cap equities (subject to 5-trading-day earnings blackout in live/paper)
    SymbolSpec(
        symbol="NVDA", is_etf=False, is_broad_us_index=False,
        dividend_yield=0.001, skew_slope=-0.08, base_half_spread=0.035, vrp_base=1.18,
    ),
    SymbolSpec(
        symbol="AMD", is_etf=False, is_broad_us_index=False,
        dividend_yield=0.000, skew_slope=-0.08, base_half_spread=0.035, vrp_base=1.18,
    ),
    SymbolSpec(
        symbol="AAPL", is_etf=False, is_broad_us_index=False,
        dividend_yield=0.005, skew_slope=-0.11, base_half_spread=0.025, vrp_base=1.16,
    ),
)

SYMBOL_MAP: dict[str, SymbolSpec] = {spec.symbol: spec for spec in DEFAULT_UNIVERSE}


class LiquidityGateConfig(BaseModel):
    """Hard liquidity rejection rules for live and paper option contracts."""

    min_open_interest: int = 500
    min_daily_volume: int = 100
    max_spread_pct_of_mid: float = 0.08
    max_spread_abs_usd: float = 0.15


class RiskSurvivalConfig(BaseModel):
    """Position sizing, drawdown brake, PDT, and ruin limits ($2,500 base)."""

    starting_equity: float = 2500.0
    target_risk_per_trade_pct: float = 0.125
    max_risk_per_trade_pct: float = 0.15
    max_concurrent_risk_pct: float = 0.35
    max_correlated_broad_index_positions: int = 2
    drawdown_brake_trigger_pct: float = 0.35
    drawdown_brake_risk_multiplier: float = 0.50
    drawdown_survival_floor_usd: float = 100.0
    drawdown_survival_max_pct: float = 0.10
    hard_halt_equity_usd: float = 900.0
    monte_carlo_ruin_equity_usd: float = 700.0
    reg_t_live_margin_floor_usd: float = 2000.0
    mandatory_exit_dte: int = 2
    max_pdt_day_trades_5d: int = 3
    earnings_blackout_days: int = 5


class FrictionConfig(BaseModel):
    """Execution slippage and fee schedule modeling."""

    spread_cross_fraction: float = 0.40
    fee_per_contract_usd: float = 0.65
    alpaca_reg_fee_per_contract_usd: float = 0.05
    stress_multiplier: float = 2.0


class CalamityConfig(BaseModel):
    """Macro volatility spike detector that pauses short-vol Strategy C."""

    vix_hard_ceiling: float = 28.0
    vix_5d_surge_pct: float = 0.30
    spy_hv10_to_hv60_ratio_ceiling: float = 1.60


class PromotionGateConfig(BaseModel):
    """Hard statistical promotion requirements before live paper trading."""

    min_expectancy_r: float = 0.0
    max_probability_of_ruin: float = 0.15
    min_spy_return_multiple: float = 2.0
    max_sensitivity_pf_drop_pct: float = 0.40
    blind_holdout_months: int = 18
    monte_carlo_runs: int = 1000


class SystemConfig(BaseModel):
    """Aggregate system configuration."""

    universe: tuple[SymbolSpec, ...] = DEFAULT_UNIVERSE
    liquidity: LiquidityGateConfig = Field(default_factory=LiquidityGateConfig)
    risk: RiskSurvivalConfig = Field(default_factory=RiskSurvivalConfig)
    friction: FrictionConfig = Field(default_factory=FrictionConfig)
    calamity: CalamityConfig = Field(default_factory=CalamityConfig)
    promotion: PromotionGateConfig = Field(default_factory=PromotionGateConfig)
