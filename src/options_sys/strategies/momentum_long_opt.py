"""Strategy B: Asymmetric Momentum Long Options (Tail-Capture Single-Leg Calls/Puts)."""

from __future__ import annotations

import pandas as pd

from options_sys.config import CalamityConfig
from options_sys.strategies.base import Direction, OptionStrategy, SignalSpec


class MomentumLongOptionStrategy(OptionStrategy):
    """Buy liquid 14-30 DTE directional options (0.35-0.50 delta) on high-volume breakouts.

    Tunable Parameters (3):
      1. breakout_len: Lookback days for high/low price breakout.
      2. entry_delta: Target absolute option delta at entry (0.35-0.50).
      3. trail_pct: Percentage pullback from peak gain once +100% unrealized profit is reached.
    """

    strategy_id = "B"
    name = "Asymmetric Momentum Long Option"
    requires_level_3 = False

    def __init__(
        self,
        breakout_len: int = 20,
        entry_delta: float = 0.42,
        trail_pct: float = 0.30,
    ) -> None:
        self.breakout_len = int(max(8, round(breakout_len)))
        self.entry_delta = float(min(0.52, max(0.30, entry_delta)))
        self.trail_pct = float(min(0.50, max(0.15, trail_pct)))
        self.validate_param_budget()

    def tunable_params(self) -> dict[str, float | int]:
        return {
            "breakout_len": self.breakout_len,
            "entry_delta": self.entry_delta,
            "trail_pct": self.trail_pct,
        }

    def param_grid(self) -> list[dict[str, float | int]]:
        grid: list[dict[str, float | int]] = []
        for length in (15, 20, 25):
            for delta in (0.37, 0.44):
                for trail in (0.26, 0.34):
                    grid.append(
                        {"breakout_len": length, "entry_delta": delta, "trail_pct": trail}
                    )
        return grid

    def with_params(self, **kwargs: float | int) -> MomentumLongOptionStrategy:
        merged = {**self.tunable_params(), **kwargs}
        return MomentumLongOptionStrategy(
            breakout_len=int(round(float(merged["breakout_len"]))),
            entry_delta=float(merged["entry_delta"]),
            trail_pct=float(merged["trail_pct"]),
        )

    def generate_signals_for_symbol(
        self,
        symbol: str,
        df: pd.DataFrame,
        calamity_cfg: CalamityConfig,
    ) -> dict[pd.Timestamp, SignalSpec]:
        _ = calamity_cfg
        if len(df) < self.breakout_len + 30:
            return {}

        rolling_high = df["high"].shift(1).rolling(self.breakout_len).max()
        rolling_low = df["low"].shift(1).rolling(self.breakout_len).min()

        bull_mom = (
            (df["close"] > rolling_high)
            & (df["close"] > df["ema20"])
            & (df["ema20"] > df["ema50"])
            & (df["vol_ratio"] >= 1.25)
            & (df["ivr_252"] <= 78.0)
        )
        bear_mom = (
            (df["close"] < rolling_low)
            & (df["close"] < df["ema20"])
            & (df["ema20"] < df["ema50"])
            & (df["vol_ratio"] >= 1.25)
            & (df["ivr_252"] <= 85.0)
        )

        signals: dict[pd.Timestamp, SignalSpec] = {}
        active_dates = df.index[bull_mom | bear_mom]
        for dt in active_dates:
            row = df.loc[dt]
            direction: Direction = "bullish" if bool(bull_mom.loc[dt]) else "bearish"
            vol_r = float(row.get("vol_ratio", 1.0) or 1.0)
            atr = max(0.01, float(row["atr20"]))
            extension = abs(float(row["close"]) - float(row["ema20"])) / atr
            conviction = round(vol_r * (1.0 + 0.5 * extension), 4)

            signals[dt] = SignalSpec(
                strategy_id=self.strategy_id,
                strategy_name=self.name,
                symbol=symbol,
                signal_date=dt,
                direction=direction,
                structure="long_option",
                target_dte=21,
                min_dte=14,
                max_dte=30,
                conviction=conviction,
                long_delta=self.entry_delta,
                tp_multiple=3.50,
                stop_loss_param=0.40,
                trail_pct=self.trail_pct,
                max_hold_days=5,
                stall_min_gain_pct=0.15,
            )
        return signals
