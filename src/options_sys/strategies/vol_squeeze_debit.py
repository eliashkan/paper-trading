"""Strategy A: Volatility-Squeeze Breakout Vertical Debit Spreads (Convex Directional)."""

from __future__ import annotations

import pandas as pd

from options_sys.config import CalamityConfig
from options_sys.strategies.base import Direction, OptionStrategy, SignalSpec


class VolSqueezeDebitStrategy(OptionStrategy):
    """Enter 14-30 DTE vertical debit spreads on Bollinger/Keltner squeeze trend breakouts.

    Tunable Parameters (3):
      1. kc_mult: Keltner Channel ATR multiplier defining volatility compression.
      2. tp_multiple: Target spread exit value as a multiple of entry net debit (2.0x-3.0x).
      3. max_hold_days: Stall time-stop in trading days if breakout fails to follow through.
    """

    strategy_id = "A"
    name = "Vol-Squeeze Breakout Debit Spread"
    requires_level_3 = True

    def __init__(
        self,
        kc_mult: float = 1.50,
        tp_multiple: float = 2.20,
        max_hold_days: int = 8,
    ) -> None:
        self.kc_mult = float(kc_mult)
        self.tp_multiple = float(tp_multiple)
        self.max_hold_days = int(max(3, round(max_hold_days)))
        self.validate_param_budget()

    def tunable_params(self) -> dict[str, float | int]:
        return {
            "kc_mult": self.kc_mult,
            "tp_multiple": self.tp_multiple,
            "max_hold_days": self.max_hold_days,
        }

    def param_grid(self) -> list[dict[str, float | int]]:
        grid: list[dict[str, float | int]] = []
        for kc in (1.35, 1.55, 1.75):
            for tp in (2.0, 2.4):
                for hold in (6, 9):
                    grid.append({"kc_mult": kc, "tp_multiple": tp, "max_hold_days": hold})
        return grid

    def with_params(self, **kwargs: float | int) -> VolSqueezeDebitStrategy:
        merged = {**self.tunable_params(), **kwargs}
        return VolSqueezeDebitStrategy(
            kc_mult=float(merged["kc_mult"]),
            tp_multiple=float(merged["tp_multiple"]),
            max_hold_days=int(round(float(merged["max_hold_days"]))),
        )

    @staticmethod
    def _adaptive_spread_width(spot: float, atr20: float) -> float:
        target = max(1.0, min(5.0, round(0.85 * atr20)))
        if spot < 45.0:
            return min(2.0, max(1.0, target))
        if spot < 150.0:
            return min(3.0, max(1.0, target))
        return min(5.0, max(2.0, target))

    def generate_signals_for_symbol(
        self,
        symbol: str,
        df: pd.DataFrame,
        calamity_cfg: CalamityConfig,
    ) -> dict[pd.Timestamp, SignalSpec]:
        _ = calamity_cfg
        if len(df) < 65:
            return {}

        bb_upper = df["sma20"] + 2.0 * df["std20"]
        bb_lower = df["sma20"] - 2.0 * df["std20"]
        kc_upper = df["ema20"] + self.kc_mult * df["atr20"]
        kc_lower = df["ema20"] - self.kc_mult * df["atr20"]

        bb_width = (bb_upper - bb_lower) / df["sma20"].clip(lower=1e-6)
        low_bw_q30 = bb_width.rolling(60, min_periods=30).quantile(0.30)

        in_squeeze = ((bb_upper <= kc_upper) & (bb_lower >= kc_lower)) | (bb_width <= low_bw_q30)
        recent_squeeze = in_squeeze.shift(1).rolling(5, min_periods=1).sum() >= 2

        prev_high_5 = df["high"].shift(1).rolling(5).max()
        prev_low_5 = df["low"].shift(1).rolling(5).min()

        bull_break = (
            recent_squeeze
            & ((df["close"] > bb_upper) | (df["close"] > prev_high_5))
            & (df["close"] > df["ema20"])
            & (df["ema20"] > df["ema50"])
            & (df["vol_ratio"] >= 1.05)
        )
        bear_break = (
            recent_squeeze
            & ((df["close"] < bb_lower) | (df["close"] < prev_low_5))
            & (df["close"] < df["ema20"])
            & (df["ema20"] < df["ema50"])
            & (df["vol_ratio"] >= 1.05)
        )

        signals: dict[pd.Timestamp, SignalSpec] = {}
        active_dates = df.index[bull_break | bear_break]
        for dt in active_dates:
            row = df.loc[dt]
            direction: Direction = "bullish" if bool(bull_break.loc[dt]) else "bearish"
            spot = float(row["close"])
            atr = float(row["atr20"])
            vol_r = float(row.get("vol_ratio", 1.0) or 1.0)
            width = self._adaptive_spread_width(spot, atr)
            conviction = round(vol_r * (1.0 + abs(spot - float(row["ema20"])) / max(atr, 0.01)), 4)

            signals[dt] = SignalSpec(
                strategy_id=self.strategy_id,
                strategy_name=self.name,
                symbol=symbol,
                signal_date=dt,
                direction=direction,
                structure="debit_spread",
                target_dte=21,
                min_dte=14,
                max_dte=30,
                conviction=conviction,
                long_delta=0.44,
                requested_width=width,
                tp_multiple=self.tp_multiple,
                stop_loss_param=0.50,
                max_hold_days=self.max_hold_days,
                stall_min_gain_pct=0.20,
            )
        return signals
