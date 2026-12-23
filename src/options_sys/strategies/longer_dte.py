"""Round 2 longer-dated (45-90 DTE) defined-risk options strategies (max 3 tunable params each)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from options_sys.config import CalamityConfig
from options_sys.strategies.base import (
    Direction,
    OptionStrategy,
    SignalSpec,
    is_calamity_regime,
)


def compute_wilder_rsi(close: pd.Series, window: int = 2) -> pd.Series:
    """Compute strictly causal Wilder RSI indicator."""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    both_zero = (avg_gain == 0.0) & (avg_loss == 0.0)
    only_gain = (avg_loss == 0.0) & (avg_gain > 0.0)
    rsi = rsi.where(~only_gain, 100.0).where(~both_zero, 50.0)
    return rsi.fillna(50.0).clip(0.0, 100.0)


class LongerDteCreditSpreadStrategy(OptionStrategy):
    """Strategy D: 45-75 DTE High-IV Credit Spread (manage at 50% TP or 21 DTE).

    Implements the classic Tastytrade empirical short-vol mechanics: longer DTE
    reduces gamma risk and spread-crossing drag as a fraction of credit collected,
    while exiting at 21 DTE avoids late-cycle expiration whip and assignment risk.
    Wider $3 spreads (where allowed by risk cap) further cut fee/slippage drag.

    Tunable Parameters (3):
      1. ivr_min: Minimum 252-day IV Rank to sell premium.
      2. short_delta: Target absolute delta of the short option (~0.20-0.30).
      3. target_dte: Entry expiration target in calendar days (45, 60, 75).
    """

    strategy_id = "D"
    name = "45-75 DTE High-IV Credit Spread (21-DTE Manage)"
    requires_level_3 = True

    def __init__(
        self,
        ivr_min: float = 45.0,
        short_delta: float = 0.25,
        target_dte: int = 60,
    ) -> None:
        self.ivr_min = float(min(85.0, max(20.0, ivr_min)))
        self.short_delta = float(min(0.34, max(0.15, short_delta)))
        self.target_dte = int(min(90, max(40, round(target_dte))))
        self.validate_param_budget()

    def tunable_params(self) -> dict[str, float | int]:
        return {
            "ivr_min": self.ivr_min,
            "short_delta": self.short_delta,
            "target_dte": self.target_dte,
        }

    def param_grid(self) -> list[dict[str, float | int]]:
        grid: list[dict[str, float | int]] = []
        for ivr in (35.0, 50.0):
            for delta in (0.22, 0.28):
                for dte in (45, 60, 75):
                    grid.append({"ivr_min": ivr, "short_delta": delta, "target_dte": dte})
        return grid

    def with_params(self, **kwargs: float | int) -> LongerDteCreditSpreadStrategy:
        merged = {**self.tunable_params(), **kwargs}
        return LongerDteCreditSpreadStrategy(
            ivr_min=float(merged["ivr_min"]),
            short_delta=float(merged["short_delta"]),
            target_dte=int(round(float(merged["target_dte"]))),
        )

    def generate_signals_for_symbol(
        self,
        symbol: str,
        df: pd.DataFrame,
        calamity_cfg: CalamityConfig,
    ) -> dict[pd.Timestamp, SignalSpec]:
        if len(df) < 100:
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
            # Fixed empirical $3 width on liquid ETFs/stocks minimizes relative bid-ask & fee drag
            # while remaining strictly affordable inside $2,500 * 12.5% = $312 max risk budget.
            spot = float(row["close"])
            width = 2.0 if spot < 45.0 else 3.0

            signals[dt] = SignalSpec(
                strategy_id=self.strategy_id,
                strategy_name=self.name,
                symbol=symbol,
                signal_date=dt,
                direction=direction,
                structure="credit_spread",
                target_dte=self.target_dte,
                min_dte=max(38, self.target_dte - 12),
                max_dte=min(95, self.target_dte + 12),
                conviction=round(ivr_val / 100.0, 4),
                short_delta=self.short_delta,
                requested_width=width,
                tp_multiple=0.50,
                stop_loss_param=1.75,
                max_hold_days=max(25, self.target_dte - 18),
                exit_dte=21,
            )
        return signals


class PullbackDebitSpread60Strategy(OptionStrategy):
    """Strategy E: 60-90 DTE Trend-Pullback Debit Spread (Defined-Risk Stock Replacement).

    Buys an ITM-leaning call debit spread (0.62 delta long / 0.35 delta short) on
    short-term RSI(2) pullbacks strictly inside a confirmed 200-SMA uptrend. High
    net delta and long DTE minimize theta bleed and bid-ask drag relative to 21-DTE
    breakout spreads, while staying under the $312-$375 small-account risk budget.

    Tunable Parameters (3):
      1. rsi_entry: RSI(2) pullback oversold threshold (10-30).
      2. target_dte: Target expiration DTE (55-85).
      3. tp_multiple: Target exit multiple of net debit paid (1.40-1.75).
    """

    strategy_id = "E"
    name = "60-90 DTE Trend-Pullback Debit Spread"
    requires_level_3 = True

    def __init__(
        self,
        rsi_entry: float = 20.0,
        target_dte: int = 70,
        tp_multiple: float = 1.55,
    ) -> None:
        self.rsi_entry = float(min(40.0, max(5.0, rsi_entry)))
        self.target_dte = int(min(95, max(45, round(target_dte))))
        self.tp_multiple = float(min(2.20, max(1.25, tp_multiple)))
        self.validate_param_budget()

    def tunable_params(self) -> dict[str, float | int]:
        return {
            "rsi_entry": self.rsi_entry,
            "target_dte": self.target_dte,
            "tp_multiple": self.tp_multiple,
        }

    def param_grid(self) -> list[dict[str, float | int]]:
        grid: list[dict[str, float | int]] = []
        for rsi in (12.0, 22.0):
            for dte in (55, 75):
                for tp in (1.40, 1.65):
                    grid.append({"rsi_entry": rsi, "target_dte": dte, "tp_multiple": tp})
        return grid

    def with_params(self, **kwargs: float | int) -> PullbackDebitSpread60Strategy:
        merged = {**self.tunable_params(), **kwargs}
        return PullbackDebitSpread60Strategy(
            rsi_entry=float(merged["rsi_entry"]),
            target_dte=int(round(float(merged["target_dte"]))),
            tp_multiple=float(merged["tp_multiple"]),
        )

    def generate_signals_for_symbol(
        self,
        symbol: str,
        df: pd.DataFrame,
        calamity_cfg: CalamityConfig,
    ) -> dict[pd.Timestamp, SignalSpec]:
        _ = calamity_cfg
        if len(df) < 210:
            return {}

        sma200 = df["close"].rolling(200).mean()
        rsi2 = compute_wilder_rsi(df["close"], window=2)
        # Confirmed long-term uptrend + sharp short-term dip (avoid chasing extended highs)
        setup = (
            (df["close"] > sma200)
            & (rsi2 <= self.rsi_entry)
            & (df["ivr_252"] <= 75.0)
        )

        signals: dict[pd.Timestamp, SignalSpec] = {}
        for dt in df.index[setup]:
            rsi_val = float(rsi2.loc[dt])
            row = df.loc[dt]
            spot = float(row["close"])
            # Fixed affordable $2-$4 spread width caps max debit well inside $312-$375 budget
            width = 2.0 if spot < 45.0 else (3.0 if spot < 180.0 else 4.0)
            conviction = round((100.0 - rsi_val) / 100.0, 4)

            signals[dt] = SignalSpec(
                strategy_id=self.strategy_id,
                strategy_name=self.name,
                symbol=symbol,
                signal_date=dt,
                direction="bullish",
                structure="debit_spread",
                target_dte=self.target_dte,
                min_dte=max(42, self.target_dte - 15),
                max_dte=min(98, self.target_dte + 15),
                conviction=conviction,
                long_delta=0.62,
                requested_width=width,
                tp_multiple=self.tp_multiple,
                stop_loss_param=0.50,
                max_hold_days=30,
                stall_min_gain_pct=0.10,
                exit_dte=14,
                max_debit_width_ratio=0.72,
            )
        return signals


class LongerDteMomentumOptionStrategy(OptionStrategy):
    """Strategy F: 60-90 DTE Asymmetric Momentum Long Option (DTE Upgrade of Strategy B).

    Direct apples-to-apples test of whether extending expiration from 14-30 DTE to
    60-90 DTE (and managing before 21 DTE) reduces theta bleed and stop-outs on
    affordable liquid ETFs and stocks.

    Tunable Parameters (3):
      1. breakout_len: Donchian high/low breakout lookback in trading days.
      2. target_dte: Target expiration in calendar days (55, 70, 85).
      3. trail_pct: Trailing stop pullback fraction once +100% unrealized gain is hit.
    """

    strategy_id = "F"
    name = "60-90 DTE Momentum Long Option"
    requires_level_3 = False

    def __init__(
        self,
        breakout_len: int = 20,
        target_dte: int = 70,
        trail_pct: float = 0.30,
    ) -> None:
        self.breakout_len = int(max(10, round(breakout_len)))
        self.target_dte = int(min(95, max(45, round(target_dte))))
        self.trail_pct = float(min(0.50, max(0.15, trail_pct)))
        self.validate_param_budget()

    def tunable_params(self) -> dict[str, float | int]:
        return {
            "breakout_len": self.breakout_len,
            "target_dte": self.target_dte,
            "trail_pct": self.trail_pct,
        }

    def param_grid(self) -> list[dict[str, float | int]]:
        grid: list[dict[str, float | int]] = []
        for length in (15, 22):
            for dte in (55, 75, 90):
                for trail in (0.28, 0.36):
                    grid.append({"breakout_len": length, "target_dte": dte, "trail_pct": trail})
        return grid

    def with_params(self, **kwargs: float | int) -> LongerDteMomentumOptionStrategy:
        merged = {**self.tunable_params(), **kwargs}
        return LongerDteMomentumOptionStrategy(
            breakout_len=int(round(float(merged["breakout_len"]))),
            target_dte=int(round(float(merged["target_dte"]))),
            trail_pct=float(merged["trail_pct"]),
        )

    def generate_signals_for_symbol(
        self,
        symbol: str,
        df: pd.DataFrame,
        calamity_cfg: CalamityConfig,
    ) -> dict[pd.Timestamp, SignalSpec]:
        _ = calamity_cfg
        if len(df) < self.breakout_len + 40:
            return {}

        rolling_high = df["high"].shift(1).rolling(self.breakout_len).max()
        rolling_low = df["low"].shift(1).rolling(self.breakout_len).min()

        bull_mom = (
            (df["close"] > rolling_high)
            & (df["close"] > df["ema20"])
            & (df["ema20"] > df["ema50"])
            & (df["vol_ratio"] >= 1.20)
            & (df["ivr_252"] <= 75.0)
        )
        bear_mom = (
            (df["close"] < rolling_low)
            & (df["close"] < df["ema20"])
            & (df["ema20"] < df["ema50"])
            & (df["vol_ratio"] >= 1.20)
            & (df["ivr_252"] <= 82.0)
        )

        signals: dict[pd.Timestamp, SignalSpec] = {}
        for dt in df.index[bull_mom | bear_mom]:
            row = df.loc[dt]
            direction: Direction = "bullish" if bool(bull_mom.loc[dt]) else "bearish"
            vol_r = float(row.get("vol_ratio", 1.0) or 1.0)
            atr = max(0.01, float(row["atr20"]))
            ext = abs(float(row["close"]) - float(row["ema20"])) / atr

            signals[dt] = SignalSpec(
                strategy_id=self.strategy_id,
                strategy_name=self.name,
                symbol=symbol,
                signal_date=dt,
                direction=direction,
                structure="long_option",
                target_dte=self.target_dte,
                min_dte=max(42, self.target_dte - 12),
                max_dte=min(100, self.target_dte + 12),
                conviction=round(vol_r * (1.0 + 0.5 * ext), 4),
                long_delta=0.45,
                tp_multiple=3.50,
                stop_loss_param=0.42,
                trail_pct=self.trail_pct,
                max_hold_days=15,
                stall_min_gain_pct=0.12,
                exit_dte=21,
            )
        return signals
