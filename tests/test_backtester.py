"""Unit tests for portfolio backtester survival invariants, gap stops, and integer sizing."""

from __future__ import annotations

import numpy as np
import pandas as pd

from options_sys.config import SystemConfig
from options_sys.engine.backtester import PortfolioBacktester
from options_sys.strategies.high_iv_credit import HighIvCreditSpreadStrategy
from options_sys.strategies.momentum_long_opt import MomentumLongOptionStrategy
from options_sys.strategies.vol_squeeze_debit import VolSqueezeDebitStrategy


def _make_panel_for_test(
    symbols: tuple[str, ...] = ("SPY", "XLF", "SLV"),
    n_days: int = 160,
    crash_after_day: int | None = None,
) -> dict[str, pd.DataFrame]:
    dates = pd.bdate_range("2024-01-02", periods=n_days)
    panel: dict[str, pd.DataFrame] = {}

    for i, sym in enumerate(symbols):
        base_px = 500.0 if sym == "SPY" else (42.0 if sym == "XLF" else 28.0)
        trend = np.linspace(0.0, 0.22, n_days)
        wave = 0.015 * np.sin(np.arange(n_days) * 0.4 + i)
        close = base_px * (1.0 + trend + wave)

        if crash_after_day is not None:
            # Inject sudden overnight -18% gap crash to verify gap-through stop & defined max loss
            close[crash_after_day:] *= 0.82

        df = pd.DataFrame(index=dates)
        df["open"] = close * 0.999
        if crash_after_day is not None:
            df.iloc[crash_after_day, df.columns.get_loc("open")] = close[crash_after_day]
        df["high"] = np.maximum(df["open"], close) * 1.008
        df["low"] = np.minimum(df["open"], close) * 0.992
        df["close"] = close
        df["volume"] = 5_000_000.0
        # Periodic volume surges to trigger breakouts
        df.iloc[::12, df.columns.get_loc("volume")] = 9_500_000.0

        df["ema20"] = df["close"].ewm(span=20, adjust=False).mean()
        df["ema50"] = df["close"].ewm(span=50, adjust=False).mean()
        df["sma20"] = df["close"].rolling(20).mean().bfill()
        df["std20"] = df["close"].rolling(20).std().fillna(base_px * 0.005)
        df["atr20"] = base_px * 0.014
        df["vol_sma20"] = df["volume"].rolling(20).mean().bfill()
        df["vol_ratio"] = df["volume"] / df["vol_sma20"]
        df["synth_iv_atm"] = 0.24
        df["ivr_252"] = 62.0
        df["vix_close"] = 19.0
        df["vix_5d_chg"] = 0.01
        df["spy_hv10"] = 0.14
        df["spy_hv60"] = 0.15
        df["risk_free_rate"] = 0.045
        df["dividend_yield"] = 0.012
        panel[sym] = df

    return panel


def test_integer_sizing_2_dte_rule_and_defined_risk_caps() -> None:
    cfg = SystemConfig()
    bt = PortfolioBacktester(cfg)
    panel = _make_panel_for_test(crash_after_day=105)

    for strat in (
        VolSqueezeDebitStrategy(),
        MomentumLongOptionStrategy(),
        HighIvCreditSpreadStrategy(),
    ):
        res = bt.run(strat, panel, "2024-02-15", "2024-08-09")
        for tr in res.trades:
            assert isinstance(tr.contracts, int)
            assert tr.contracts >= 1
            # Never hold inside < 2 DTE unless window closed early
            if tr.exit_reason != "window_end_close":
                assert tr.dte_at_exit >= cfg.risk.mandatory_exit_dte or tr.holding_days == 1
            # Defined-risk guarantee: loss never exceeds initial_risk_usd
            assert tr.pnl_usd >= -(tr.initial_risk_usd + 0.05)


def test_hard_halt_triggers_below_900_equity() -> None:
    cfg = SystemConfig()
    # Start right near the $900 halt floor to verify immediate halt after first losing trade
    cfg.risk.starting_equity = 915.0
    bt = PortfolioBacktester(cfg)
    panel = _make_panel_for_test(crash_after_day=65)

    res = bt.run(MomentumLongOptionStrategy(breakout_len=10), panel, "2024-02-01", "2024-08-09")
    if res.ending_equity < cfg.risk.hard_halt_equity_usd:
        assert res.halted_due_to_ruin
        assert res.halt_date is not None
