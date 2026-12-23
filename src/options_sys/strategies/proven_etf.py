"""Proven, academically replicated ETF strategies (strictly <= 3 tunable parameters each)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from options_sys.engine.etf_backtester import EtfStrategy
from options_sys.strategies.longer_dte import compute_wilder_rsi

DUAL_MOMENTUM_UNIVERSE: tuple[str, ...] = (
    "SPY",
    "QQQ",
    "IWM",
    "EEM",
    "FXI",
    "EWZ",
    "GLD",
    "SLV",
    "TLT",
    "XLE",
    "XLF",
    "GDX",
    "KRE",
    "USO",
)

MEAN_REV_UNIVERSE: tuple[str, ...] = (
    "SPY",
    "QQQ",
    "IWM",
    "XLF",
    "XLE",
    "EEM",
    "GLD",
    "SLV",
    "TLT",
    "GDX",
)

CTA_TREND_UNIVERSE: tuple[str, ...] = (
    "SPY",
    "QQQ",
    "IWM",
    "EEM",
    "GLD",
    "SLV",
    "TLT",
    "USO",
    "XLE",
    "XLF",
    "GDX",
)


class DualMomentumRotationStrategy(EtfStrategy):
    """Strategy G: Dual Momentum / Relative-Strength ETF Rotation (Antonacci / Faber).

    Every 21 trading days, ranks cross-asset ETFs by `mom_lookback`-day total return.
    Invests equal weight into the top `top_k` ETFs strictly passing BOTH:
      1. Relative momentum (top ranked among diverse asset classes), AND
      2. Absolute momentum (lookback return > cumulative risk-free rate AND close > SMA).
    Unqualified slots stay in cash (or BIL T-bills when enabled).

    Tunable Parameters (3):
      1. mom_lookback: Trailing return ranking window in trading days (63, 126, 189, 252).
      2. top_k: Number of leading ETFs held simultaneously (1, 2, 3).
      3. trend_sma: Absolute trend moving-average window (100, 150, 200).
    """

    strategy_id = "G"
    name = "Dual Momentum ETF Rotation (Antonacci/Faber)"

    def __init__(
        self,
        mom_lookback: int = 126,
        top_k: int = 2,
        trend_sma: int = 150,
    ) -> None:
        self.mom_lookback = int(max(21, round(mom_lookback)))
        self.top_k = int(max(1, min(5, round(top_k))))
        self.trend_sma = int(max(50, round(trend_sma)))
        self.validate_param_budget()

    def tunable_params(self) -> dict[str, float | int]:
        return {
            "mom_lookback": self.mom_lookback,
            "top_k": self.top_k,
            "trend_sma": self.trend_sma,
        }

    def param_grid(self) -> list[dict[str, float | int]]:
        grid: list[dict[str, float | int]] = []
        for lb in (63, 126, 210):
            for k in (1, 2, 3):
                for sma in (120, 200):
                    grid.append({"mom_lookback": lb, "top_k": k, "trend_sma": sma})
        return grid

    def with_params(self, **kwargs: float | int) -> DualMomentumRotationStrategy:
        merged = {**self.tunable_params(), **kwargs}
        return DualMomentumRotationStrategy(
            mom_lookback=int(round(float(merged["mom_lookback"]))),
            top_k=int(round(float(merged["top_k"]))),
            trend_sma=int(round(float(merged["trend_sma"]))),
        )

    def target_weights_on_date(
        self,
        date_idx: int,
        current_date: pd.Timestamp,
        current_weights: dict[str, float],
        panel: dict[str, pd.DataFrame],
        calendar: pd.DatetimeIndex,
    ) -> dict[str, float] | None:
        _ = (current_weights, calendar)
        if date_idx % 21 != 0:
            return None

        ranked: list[tuple[float, str]] = []
        for sym in DUAL_MOMENTUM_UNIVERSE:
            df = panel.get(sym)
            if df is None or current_date not in df.index:
                continue
            hist = df.loc[:current_date]
            need = max(self.mom_lookback, self.trend_sma) + 1
            if len(hist) < need:
                continue

            close_now = float(hist["close"].iloc[-1])
            close_prev = float(hist["close"].iloc[-1 - self.mom_lookback])
            mom_ret = (close_now / max(close_prev, 1e-6)) - 1.0
            rf_annual = float(hist["risk_free_rate"].iloc[-1])
            rf_hurdle = rf_annual * (self.mom_lookback / 252.0)
            sma_val = float(hist["close"].iloc[-self.trend_sma :].mean())

            if mom_ret > rf_hurdle and close_now > sma_val:
                ranked.append((mom_ret, sym))

        ranked.sort(key=lambda x: -x[0])
        chosen = ranked[: self.top_k]
        if not chosen:
            return {}
        slot_w = 1.0 / float(self.top_k)
        return {sym: slot_w for _, sym in chosen}


class Rsi2MeanReversionStrategy(EtfStrategy):
    """Strategy H: Trend-Filtered RSI(2) Mean Reversion (Larry Connors / Cesar Alvarez).

    Buys oversold liquid ETFs (`RSI(2) <= rsi_entry`) strictly inside a primary
    uptrend (`close > SMA(trend_len)`). Exits on snapback above `SMA(exit_sma_len)`,
    after 10 trading days, or on an -8% catastrophic breakdown.

    Tunable Parameters (3):
      1. trend_len: Primary uptrend moving-average window (150, 200, 250).
      2. rsi_entry: Oversold RSI(2) threshold to enter (5, 10, 15).
      3. exit_sma_len: Fast recovery SMA length for exit (3, 5, 7).
    """

    strategy_id = "H"
    name = "Trend-Filtered RSI(2) Mean Reversion (Connors)"

    def __init__(
        self,
        trend_len: int = 200,
        rsi_entry: float = 10.0,
        exit_sma_len: int = 5,
    ) -> None:
        self.trend_len = int(max(50, round(trend_len)))
        self.rsi_entry = float(max(2.0, min(30.0, rsi_entry)))
        self.exit_sma_len = int(max(2, round(exit_sma_len)))
        self._max_slots = 4
        self._entry_prices: dict[str, float] = {}
        self._days_held: dict[str, int] = {}
        self.validate_param_budget()

    def tunable_params(self) -> dict[str, float | int]:
        return {
            "trend_len": self.trend_len,
            "rsi_entry": self.rsi_entry,
            "exit_sma_len": self.exit_sma_len,
        }

    def param_grid(self) -> list[dict[str, float | int]]:
        grid: list[dict[str, float | int]] = []
        for tlen in (150, 200):
            for rsi in (5.0, 10.0, 18.0):
                for esma in (3, 5):
                    grid.append({"trend_len": tlen, "rsi_entry": rsi, "exit_sma_len": esma})
        return grid

    def with_params(self, **kwargs: float | int) -> Rsi2MeanReversionStrategy:
        merged = {**self.tunable_params(), **kwargs}
        return Rsi2MeanReversionStrategy(
            trend_len=int(round(float(merged["trend_len"]))),
            rsi_entry=float(merged["rsi_entry"]),
            exit_sma_len=int(round(float(merged["exit_sma_len"]))),
        )

    def target_weights_on_date(
        self,
        date_idx: int,
        current_date: pd.Timestamp,
        current_weights: dict[str, float],
        panel: dict[str, pd.DataFrame],
        calendar: pd.DatetimeIndex,
    ) -> dict[str, float] | None:
        _ = (date_idx, calendar)
        # Keep internal tracking synced with actual active holdings
        active_syms = {s for s, w in current_weights.items() if w > 1e-4}
        for stale in list(self._days_held.keys()):
            if stale not in active_syms:
                self._days_held.pop(stale, None)
                self._entry_prices.pop(stale, None)
        for s in active_syms:
            self._days_held[s] = self._days_held.get(s, 0) + 1

        next_weights: dict[str, float] = {}
        changed = False

        # 1. Check exits on currently held positions
        for sym in sorted(active_syms):
            df = panel.get(sym)
            if df is None or current_date not in df.index:
                next_weights[sym] = current_weights[sym]
                continue
            hist = df.loc[:current_date]
            close_now = float(hist["close"].iloc[-1])
            sma_exit = float(hist["close"].iloc[-self.exit_sma_len :].mean())
            entry_px = self._entry_prices.get(sym, close_now)
            held_d = self._days_held.get(sym, 1)

            if close_now > sma_exit or held_d >= 10 or close_now < entry_px * 0.92:
                changed = True
                self._days_held.pop(sym, None)
                self._entry_prices.pop(sym, None)
                continue
            next_weights[sym] = current_weights[sym]

        # 2. Check new oversold pullback entries if slots remain
        open_slots = self._max_slots - len(next_weights)
        if open_slots > 0:
            cands: list[tuple[float, str, float]] = []
            for sym in MEAN_REV_UNIVERSE:
                if sym in next_weights:
                    continue
                df = panel.get(sym)
                if df is None or current_date not in df.index:
                    continue
                hist = df.loc[:current_date]
                if len(hist) < self.trend_len + 5:
                    continue
                close_now = float(hist["close"].iloc[-1])
                sma_trend = float(hist["close"].iloc[-self.trend_len :].mean())
                if close_now <= sma_trend:
                    continue
                rsi_series = compute_wilder_rsi(hist["close"].iloc[-40:], window=2)
                rsi_val = float(rsi_series.iloc[-1])
                if rsi_val <= self.rsi_entry:
                    cands.append((rsi_val, sym, close_now))

            cands.sort(key=lambda x: x[0])
            slot_w = 1.0 / float(self._max_slots)
            for _, sym, c_px in cands[:open_slots]:
                next_weights[sym] = slot_w
                self._entry_prices[sym] = c_px
                self._days_held[sym] = 0
                changed = True

        return next_weights if changed else None


class VolTargetedTrendStrategy(EtfStrategy):
    """Strategy I: Cross-Asset Vol-Targeted Trend Following (Donchian + ATR Trail).

    Classic CTA-inspired time-series trend following adapted for long-only ETFs:
    enters on `donchian_len`-day closing high breakouts above 150-SMA, trails an
    ATR stop (`atr_mult * ATR20`) below peak close, and scales position size
    inversely to 20-day realized volatility (capped at 100% total invested).

    Tunable Parameters (3):
      1. donchian_len: Breakout lookback window in trading days (40, 55, 80).
      2. atr_mult: ATR trailing stop multiplier (2.5, 3.5, 4.5).
      3. target_vol: Per-position annualized volatility target (0.04, 0.06, 0.08).
    """

    strategy_id = "I"
    name = "Cross-Asset Vol-Targeted Trend (Donchian/ATR)"

    def __init__(
        self,
        donchian_len: int = 55,
        atr_mult: float = 3.5,
        target_vol: float = 0.06,
    ) -> None:
        self.donchian_len = int(max(20, round(donchian_len)))
        self.atr_mult = float(max(1.5, min(6.0, atr_mult)))
        self.target_vol = float(max(0.02, min(0.18, target_vol)))
        self._peaks: dict[str, float] = {}
        self.validate_param_budget()

    def tunable_params(self) -> dict[str, float | int]:
        return {
            "donchian_len": self.donchian_len,
            "atr_mult": self.atr_mult,
            "target_vol": self.target_vol,
        }

    def param_grid(self) -> list[dict[str, float | int]]:
        grid: list[dict[str, float | int]] = []
        for dlen in (40, 55, 80):
            for mult in (2.8, 3.8):
                for tv in (0.05, 0.08):
                    grid.append({"donchian_len": dlen, "atr_mult": mult, "target_vol": tv})
        return grid

    def with_params(self, **kwargs: float | int) -> VolTargetedTrendStrategy:
        merged = {**self.tunable_params(), **kwargs}
        return VolTargetedTrendStrategy(
            donchian_len=int(round(float(merged["donchian_len"]))),
            atr_mult=float(merged["atr_mult"]),
            target_vol=float(merged["target_vol"]),
        )

    def target_weights_on_date(
        self,
        date_idx: int,
        current_date: pd.Timestamp,
        current_weights: dict[str, float],
        panel: dict[str, pd.DataFrame],
        calendar: pd.DatetimeIndex,
    ) -> dict[str, float] | None:
        _ = (date_idx, calendar)
        active_syms = {s for s, w in current_weights.items() if w > 1e-4}
        for stale in list(self._peaks.keys()):
            if stale not in active_syms:
                self._peaks.pop(stale, None)

        raw_weights: dict[str, float] = {}
        changed = False

        for sym in CTA_TREND_UNIVERSE:
            df = panel.get(sym)
            if df is None or current_date not in df.index:
                continue
            hist = df.loc[:current_date]
            if len(hist) < max(self.donchian_len, 150) + 2:
                continue

            close_now = float(hist["close"].iloc[-1])
            hv20 = max(0.08, float(hist["hv20"].iloc[-1]))
            atr20 = max(0.01, float(hist["atr20"].iloc[-1]))
            sma150 = float(hist["close"].iloc[-150:].mean())
            prev_high = float(hist["high"].iloc[-1 - self.donchian_len : -1].max())
            prev_low_half = float(hist["low"].iloc[-max(10, self.donchian_len // 2) - 1 : -1].min())

            if sym in active_syms:
                peak = max(self._peaks.get(sym, close_now), close_now)
                self._peaks[sym] = peak
                stop_px = peak - self.atr_mult * atr20
                if close_now < stop_px or close_now < prev_low_half:
                    self._peaks.pop(sym, None)
                    changed = True
                    continue
                raw_weights[sym] = min(0.30, self.target_vol / hv20)
            else:
                if close_now > prev_high and close_now > sma150:
                    self._peaks[sym] = close_now
                    raw_weights[sym] = min(0.30, self.target_vol / hv20)
                    changed = True

        # Rebalance periodically or whenever entry/exit triggered
        if not changed and date_idx % 21 != 0:
            return None

        total_w = sum(raw_weights.values())
        if total_w > 1.0:
            return {s: w / total_w for s, w in raw_weights.items()}
        return raw_weights


class RegimeLeveragedEtfStrategy(EtfStrategy):
    """Strategy J: SMA-Gated 2x Leveraged ETF Trend ('Leverage for the Long Run').

    Holds `SSO` (2x SPY) and `QLD` (2x QQQ) only when their underlying (`SPY`/`QQQ`)
    closes above its `sma_len`-day moving average (plus optional volatility cap to
    side-step violent crash whiplash). Rotates to cash/T-bills below the trend line.

    NOTE: 2x daily-reset ETFs suffer beta slippage during high-volatility choppy
    regimes and overnight gap-down amplification. Evaluated with realistic 8 bps
    slippage (16 bps at 2x stress) and full survival monitoring.

    Tunable Parameters (3):
      1. sma_len: Underlying trend filter moving average (150, 200, 250).
      2. vol_cap: Max SPY 20-day realized vol to stay leveraged (0.28, 0.35, 0.50).
      3. qld_share: Portfolio allocation fraction to QLD vs SSO (0.0, 0.5, 1.0).
    """

    strategy_id = "J"
    name = "SMA-Gated 2x Leveraged ETF Trend (SSO/QLD)"

    def __init__(
        self,
        sma_len: int = 200,
        vol_cap: float = 0.35,
        qld_share: float = 0.50,
    ) -> None:
        self.sma_len = int(max(50, round(sma_len)))
        self.vol_cap = float(max(0.18, min(1.0, vol_cap)))
        self.qld_share = float(max(0.0, min(1.0, qld_share)))
        self._state: dict[str, bool] = {"SSO": False, "QLD": False}
        self.validate_param_budget()

    def tunable_params(self) -> dict[str, float | int]:
        return {
            "sma_len": self.sma_len,
            "vol_cap": self.vol_cap,
            "qld_share": self.qld_share,
        }

    def param_grid(self) -> list[dict[str, float | int]]:
        grid: list[dict[str, float | int]] = []
        for sma in (150, 200, 230):
            for vcap in (0.28, 0.40):
                for qshare in (0.25, 0.50, 0.75):
                    grid.append({"sma_len": sma, "vol_cap": vcap, "qld_share": qshare})
        return grid

    def with_params(self, **kwargs: float | int) -> RegimeLeveragedEtfStrategy:
        merged = {**self.tunable_params(), **kwargs}
        return RegimeLeveragedEtfStrategy(
            sma_len=int(round(float(merged["sma_len"]))),
            vol_cap=float(merged["vol_cap"]),
            qld_share=float(merged["qld_share"]),
        )

    def target_weights_on_date(
        self,
        date_idx: int,
        current_date: pd.Timestamp,
        current_weights: dict[str, float],
        panel: dict[str, pd.DataFrame],
        calendar: pd.DatetimeIndex,
    ) -> dict[str, float] | None:
        _ = (date_idx, calendar)
        pairs = (
            ("SPY", "SSO", 1.0 - self.qld_share),
            ("QQQ", "QLD", self.qld_share),
        )
        desired: dict[str, float] = {}
        changed = False

        for signal_sym, trade_sym, alloc in pairs:
            if alloc <= 1e-6:
                continue
            sdf = panel.get(signal_sym)
            if sdf is None or current_date not in sdf.index or trade_sym not in panel:
                continue
            hist = sdf.loc[:current_date]
            if len(hist) < self.sma_len + 2:
                continue

            close_now = float(hist["close"].iloc[-1])
            sma_val = float(hist["close"].iloc[-self.sma_len :].mean())
            hv20 = float(hist["hv20"].iloc[-1])
            # Mild 1% hysteresis band prevents whipsaw right on top of the moving average
            was_on = self._state.get(trade_sym, current_weights.get(trade_sym, 0.0) > 1e-4)
            if was_on:
                stay_on = (close_now > sma_val * 0.99) and (hv20 <= self.vol_cap * 1.15)
            else:
                stay_on = (close_now > sma_val * 1.005) and (hv20 <= self.vol_cap)

            if stay_on != was_on:
                changed = True
            self._state[trade_sym] = stay_on
            if stay_on:
                desired[trade_sym] = alloc

        return desired if changed else None


def build_round2_panel(
    base_panel: dict[str, pd.DataFrame],
    extra_raw: dict[str, pd.DataFrame],
) -> dict[str, pd.DataFrame]:
    """Attach SSO, QLD, and BIL onto the exact SPY trading index for apples-to-apples evaluation."""
    spy_idx = base_panel["SPY"].index
    merged = dict(base_panel)
    for sym, raw in extra_raw.items():
        aligned = raw.reindex(spy_idx).ffill().bfill()
        aligned["log_ret"] = np.log(aligned["close"] / aligned["close"].shift(1)).fillna(0.0)
        aligned["hv20"] = aligned["log_ret"].rolling(20).std() * np.sqrt(252.0)
        prev_c = aligned["close"].shift(1)
        tr = pd.concat(
            [
                aligned["high"] - aligned["low"],
                (aligned["high"] - prev_c).abs(),
                (aligned["low"] - prev_c).abs(),
            ],
            axis=1,
        ).max(axis=1)
        aligned["atr20"] = tr.rolling(20).mean()
        merged[sym] = aligned
    return merged
