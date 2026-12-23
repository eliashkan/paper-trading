"""Base strategy interfaces, signal specifications, and macro Calamity Guard."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Literal

import pandas as pd

from options_sys.config import CalamityConfig

Direction = Literal["bullish", "bearish"]
StructureType = Literal["debit_spread", "long_option", "credit_spread"]


def is_calamity_regime(row: pd.Series, cfg: CalamityConfig) -> bool:
    """Return True during macro volatility spikes when short-vol credit spreads must pause."""
    vix = float(row.get("vix_close", 18.0))
    vix_5d = float(row.get("vix_5d_chg", 0.0))
    spy_hv10 = float(row.get("spy_hv10", 0.15))
    spy_hv60 = max(0.05, float(row.get("spy_hv60", 0.15)))

    if vix > cfg.vix_hard_ceiling:
        return True
    if vix_5d > cfg.vix_5d_surge_pct:
        return True
    return (spy_hv10 / spy_hv60) > cfg.spy_hv10_to_hv60_ratio_ceiling


@dataclass(frozen=True)
class SignalSpec:
    """Causal end-of-day signal specification executed at next trading session open."""

    strategy_id: str
    strategy_name: str
    symbol: str
    signal_date: pd.Timestamp
    direction: Direction
    structure: StructureType
    target_dte: int
    min_dte: int
    max_dte: int
    conviction: float
    long_delta: float | None = None
    short_delta: float | None = None
    requested_width: float | None = None
    tp_multiple: float = 2.0
    stop_loss_param: float = 0.50
    trail_pct: float | None = None
    max_hold_days: int = 10
    stall_min_gain_pct: float = 0.15
    exit_dte: int | None = None
    max_debit_width_ratio: float = 0.60


class OptionStrategy(ABC):
    """Abstract base class enforcing <= 3 tunable parameters per candidate strategy."""

    strategy_id: str
    name: str
    requires_level_3: bool

    @abstractmethod
    def tunable_params(self) -> dict[str, float | int]:
        """Return dictionary of tunable parameters (strictly <= 3 keys)."""

    @abstractmethod
    def param_grid(self) -> list[dict[str, float | int]]:
        """Return coarse parameter grid for walk-forward selection."""

    @abstractmethod
    def with_params(self, **kwargs: float | int) -> OptionStrategy:
        """Return a new strategy instance with updated parameter values."""

    @abstractmethod
    def generate_signals_for_symbol(
        self,
        symbol: str,
        df: pd.DataFrame,
        calamity_cfg: CalamityConfig,
    ) -> dict[pd.Timestamp, SignalSpec]:
        """Scan causal OHLCV feature DataFrame and emit end-of-day SignalSpecs."""

    def validate_param_budget(self) -> None:
        """Enforce hard <= 3 tunable parameters invariant."""
        params = self.tunable_params()
        if len(params) > 3:
            raise ValueError(f"Strategy {self.strategy_id} violates <= 3 param cap: {params}")
