"""Unit tests for candidate strategies A, B, C and Calamity Guard."""

from __future__ import annotations

import numpy as np
import pandas as pd

from options_sys.config import CalamityConfig
from options_sys.strategies.base import is_calamity_regime
from options_sys.strategies.high_iv_credit import HighIvCreditSpreadStrategy
from options_sys.strategies.momentum_long_opt import MomentumLongOptionStrategy
from options_sys.strategies.vol_squeeze_debit import VolSqueezeDebitStrategy


def _synthetic_feature_df(n_days: int = 120, vix: float = 18.0, ivr: float = 65.0) -> pd.DataFrame:
    dates = pd.bdate_range("2024-01-02", periods=n_days)
    close = np.linspace(45.0, 51.4, n_days)
    # Inject a genuine 22-bar volatility squeeze at 51.4 followed by sharp breakout
    close[-24:-2] = 51.4 + np.sin(np.arange(22)) * 0.03
    close[-2] = 52.1
    close[-1] = 52.8

    df = pd.DataFrame(index=dates)
    df["open"] = close - 0.10
    df["high"] = close + 0.25
    df["low"] = close - 0.25
    df["close"] = close
    df["volume"] = 1_000_000.0
    df.loc[dates[-2:], "volume"] = 2_000_000.0

    df["ema20"] = df["close"].ewm(span=20, adjust=False).mean()
    df["ema50"] = df["close"].ewm(span=50, adjust=False).mean()
    df["sma20"] = df["close"].rolling(20).mean().bfill()
    df["std20"] = df["close"].rolling(20).std().fillna(0.2)
    df["atr20"] = 0.65
    df["vol_sma20"] = df["volume"].rolling(20).mean().bfill()
    df["vol_ratio"] = df["volume"] / df["vol_sma20"]
    df["synth_iv_atm"] = 0.24
    df["ivr_252"] = ivr
    df["vix_close"] = vix
    df["vix_5d_chg"] = 0.02
    df["spy_hv10"] = 0.14
    df["spy_hv60"] = 0.15
    df["risk_free_rate"] = 0.045
    df["dividend_yield"] = 0.015
    return df


def test_all_strategies_strictly_respect_max_3_tunable_params() -> None:
    for strat in (
        VolSqueezeDebitStrategy(),
        MomentumLongOptionStrategy(),
        HighIvCreditSpreadStrategy(),
    ):
        assert len(strat.tunable_params()) <= 3
        strat.validate_param_budget()
        grid = strat.param_grid()
        assert len(grid) >= 6
        cloned = strat.with_params(**grid[0])
        assert cloned.tunable_params() == grid[0]


def test_calamity_guard_pauses_strategy_c_during_vix_spike() -> None:
    cal_cfg = CalamityConfig()
    calm_df = _synthetic_feature_df(vix=19.0, ivr=70.0)
    crisis_df = _synthetic_feature_df(vix=34.0, ivr=70.0)

    strat_c = HighIvCreditSpreadStrategy(ivr_min=55.0)
    calm_sigs = strat_c.generate_signals_for_symbol("XLF", calm_df, cal_cfg)
    crisis_sigs = strat_c.generate_signals_for_symbol("XLF", crisis_df, cal_cfg)

    assert len(calm_sigs) > 0
    assert len(crisis_sigs) == 0
    assert is_calamity_regime(crisis_df.iloc[-1], cal_cfg)


def test_strategies_a_and_b_emit_breakout_signals() -> None:
    cal_cfg = CalamityConfig()
    df = _synthetic_feature_df(vix=18.0, ivr=45.0)

    sigs_a = VolSqueezeDebitStrategy().generate_signals_for_symbol("XLF", df, cal_cfg)
    sigs_b = MomentumLongOptionStrategy().generate_signals_for_symbol("XLF", df, cal_cfg)

    assert len(sigs_a) >= 1
    assert len(sigs_b) >= 1
    for sig in (*sigs_a.values(), *sigs_b.values()):
        assert sig.direction == "bullish"
