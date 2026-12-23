"""Strategy C: High-IV Regime Defined-Risk Credit Spreads with Calamity Guard."""

from __future__ import annotations

import pandas as pd

from options_sys.config import CalamityConfig
from options_sys.strategies.base import (
    Direction,
    OptionStrategy,
    SignalSpec,
    is_calamity_regime,
)


class HighIvCreditSpreadStrategy(OptionStrategy):
    """Sell 20-35 DTE OTM vertical credit spreads when IVR is elevated and aligned with trend.

    Automatically pauses during macro volatility spikes via CalamityGuard.

    Tunable Parameters (3):
      1. ivr_min: Minimum 252-day Implied Volatility Rank threshold to enter.
      2. short_delta: Target absolute delta for the short option leg (~0.18-0.25).
      3. spread_width: Vertical strike width in USD ($1-$3).
    """

    strategy_id = "C"
    name = "High-IV Regime Credit Spread"
    requires_level_3 = True

    def __init__(
        self,
        ivr_min: float = 55.0,
        short_delta: float = 0.22,
        spread_width: float = 2.0,
    ) -> None:
        self.ivr_min = float(min(90.0, max(25.0, ivr_min)))
        self.short_delta = float(min(0.30, max(0.14, short_delta)))
        self.spread_width = float(min(5.0, max(1.0, spread_width)))
        self.validate_param_budget()

    def tunable_params(self) -> dict[str, float | int]:
        return {
            "ivr_min": self.ivr_min,
            "short_delta": self.short_delta,
            "spread_width": self.spread_width,
        }

    def param_grid(self) -> list[dict[str, float | int]]:
        grid: list[dict[str, float | int]] = []
        for ivr in (45.0, 55.0, 65.0):
            for delta in (0.19, 0.23):
                for width in (1.0, 2.0):
                    grid.append(
                        {"ivr_min": ivr, "short_delta": delta, "spread_width": width}
                    )
        return grid

    def with_params(self, **kwargs: float | int) -> HighIvCreditSpreadStrategy:
        merged = {**self.tunable_params(), **kwargs}
        return HighIvCreditSpreadStrategy(
            ivr_min=float(merged["ivr_min"]),
            short_delta=float(merged["short_delta"]),
            spread_width=float(merged["spread_width"]),
        )

    def generate_signals_for_symbol(
        self,
        symbol: str,
        df: pd.DataFrame,
        calamity_cfg: CalamityConfig,
    ) -> dict[pd.Timestamp, SignalSpec]:
        if len(df) < 65:
            return {}

        prev_close = df["close"].shift(1)
        high_ivr = df["ivr_252"] >= self.ivr_min

        bull_put = (
            high_ivr
            & (df["close"] > df["ema50"])
            & (df["ema20"] >= df["ema50"] * 0.995)
            & (df["close"] >= prev_close)
        )
        bear_call = (
            high_ivr
            & (df["close"] < df["ema50"])
            & (df["ema20"] <= df["ema50"] * 1.005)
            & (df["close"] <= prev_close)
        )

        signals: dict[pd.Timestamp, SignalSpec] = {}
        active_dates = df.index[bull_put | bear_call]
        for dt in active_dates:
            row = df.loc[dt]
            if is_calamity_regime(row, calamity_cfg):
                continue

            direction: Direction = "bullish" if bool(bull_put.loc[dt]) else "bearish"
            ivr_val = float(row["ivr_252"])
            conviction = round(ivr_val / 100.0, 4)

            signals[dt] = SignalSpec(
                strategy_id=self.strategy_id,
                strategy_name=self.name,
                symbol=symbol,
                signal_date=dt,
                direction=direction,
                structure="credit_spread",
                target_dte=28,
                min_dte=20,
                max_dte=35,
                conviction=conviction,
                short_delta=self.short_delta,
                requested_width=self.spread_width,
                tp_multiple=0.50,
                stop_loss_param=1.75,
                max_hold_days=26,
            )
        return signals
