"""Unit tests for Round 2 longer-dated options (D-F), ETF backtester, and proven ETF strategies (G-J)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from options_sys.config import CalamityConfig, SystemConfig
from options_sys.engine.backtester import PortfolioBacktester
from options_sys.engine.etf_backtester import EtfPortfolioBacktester
from options_sys.strategies.longer_dte import (
    LongerDteCreditSpreadStrategy,
    LongerDteMomentumOptionStrategy,
    PullbackDebitSpread60Strategy,
    compute_wilder_rsi,
)
from options_sys.strategies.proven_etf import (
    DualMomentumRotationStrategy,
    RegimeLeveragedEtfStrategy,
    Rsi2MeanReversionStrategy,
    VolTargetedTrendStrategy,
    build_round2_panel,
)
from options_sys.validation.round2 import run_daily_block_monte_carlo


def _make_synthetic_panel(n_days: int = 260, bear_tail: bool = False) -> dict[str, pd.DataFrame]:
    dates = pd.bdate_range("2023-01-02", periods=n_days)
    panel: dict[str, pd.DataFrame] = {}

    for i, sym in enumerate(("SPY", "QQQ", "XLF", "SLV", "GLD", "TLT")):
        base = 400.0 if sym in {"SPY", "QQQ"} else (40.0 if sym == "XLF" else 30.0)
        slope = 0.28 if sym in {"SPY", "QQQ", "XLF"} else 0.08
        close = base * (1.0 + np.linspace(0.0, slope, n_days) + 0.015 * np.sin(np.arange(n_days) * 0.25 + i))
        # Inject sharp 3-day pullback near end so RSI(2) triggers inside primary uptrend
        close[-6] *= 0.97
        close[-5] *= 0.95
        close[-4] *= 0.94
        if bear_tail:
            close[-60:] *= np.linspace(1.0, 0.70, 60)

        df = pd.DataFrame(index=dates)
        df["open"] = close * 0.999
        df["high"] = np.maximum(df["open"], close) * 1.007
        df["low"] = np.minimum(df["open"], close) * 0.993
        df["close"] = close
        df["volume"] = 5_000_000.0
        df["ema20"] = df["close"].ewm(span=20, adjust=False).mean()
        df["ema50"] = df["close"].ewm(span=50, adjust=False).mean()
        df["sma20"] = df["close"].rolling(20).mean().bfill()
        df["std20"] = df["close"].rolling(20).std().fillna(base * 0.005)
        df["atr20"] = base * 0.015
        df["vol_sma20"] = df["volume"].rolling(20).mean().bfill()
        df["vol_ratio"] = 1.35
        df["hv20"] = 0.16
        df["synth_iv_atm"] = 0.22
        df["ivr_252"] = 62.0
        df["vix_close"] = 18.0
        df["vix_5d_chg"] = 0.01
        df["spy_hv10"] = 0.14
        df["spy_hv60"] = 0.15
        df["risk_free_rate"] = 0.045
        df["dividend_yield"] = 0.012
        panel[sym] = df

    return panel


def test_all_round2_strategies_enforce_max_3_params() -> None:
    for strat in (
        LongerDteCreditSpreadStrategy(),
        PullbackDebitSpread60Strategy(),
        LongerDteMomentumOptionStrategy(),
        DualMomentumRotationStrategy(),
        Rsi2MeanReversionStrategy(),
        VolTargetedTrendStrategy(),
        RegimeLeveragedEtfStrategy(),
    ):
        assert len(strat.tunable_params()) <= 3
        strat.validate_param_budget()
        grid = strat.param_grid()
        assert len(grid) >= 6
        cloned = strat.with_params(**grid[0])
        assert cloned.tunable_params() == grid[0]


def test_longer_dte_credit_spread_respects_calamity_guard_and_21_dte_exit() -> None:
    cal_cfg = CalamityConfig()
    panel = _make_synthetic_panel(n_days=220)
    crisis_df = panel["XLF"].copy()
    crisis_df["vix_close"] = 35.0

    strat_d = LongerDteCreditSpreadStrategy(ivr_min=45.0, short_delta=0.25, target_dte=60)
    assert len(strat_d.generate_signals_for_symbol("XLF", panel["XLF"], cal_cfg)) > 0
    assert len(strat_d.generate_signals_for_symbol("XLF", crisis_df, cal_cfg)) == 0

    bt = PortfolioBacktester(SystemConfig())
    res = bt.run(strat_d, panel, "2023-06-01", "2023-12-20")
    for tr in res.trades:
        if tr.exit_reason not in {"window_end_close", "stop_loss", "profit_target", "time_stop"}:
            assert tr.exit_reason == "21_dte_cutoff"
            assert tr.dte_at_exit >= 20


def test_wilder_rsi_and_pullback_debit_spread() -> None:
    s = pd.Series([100.0, 102.0, 104.0, 106.0, 101.0, 96.0])
    rsi = compute_wilder_rsi(s, window=2)
    assert float(rsi.iloc[-1]) < 35.0
    assert float(rsi.iloc[3]) > 80.0

    panel = _make_synthetic_panel(n_days=260)
    strat_e = PullbackDebitSpread60Strategy(rsi_entry=25.0, target_dte=70, tp_multiple=1.50)
    sigs = strat_e.generate_signals_for_symbol("XLF", panel["XLF"], CalamityConfig())
    assert len(sigs) >= 1
    assert all(sig.exit_dte == 14 and sig.structure == "debit_spread" for sig in sigs.values())


def test_etf_backtester_2x_slippage_and_bil_sweep() -> None:
    base_panel = _make_synthetic_panel(n_days=260)
    dates = base_panel["SPY"].index
    extra = {
        "SSO": base_panel["SPY"][["open", "high", "low", "close", "volume"]].copy(),
        "QLD": base_panel["QQQ"][["open", "high", "low", "close", "volume"]].copy(),
        "BIL": pd.DataFrame(
            {
                "open": 90.0 * (1.0002 ** np.arange(len(dates))),
                "high": 90.0 * (1.0002 ** np.arange(len(dates))),
                "low": 90.0 * (1.0002 ** np.arange(len(dates))),
                "close": 90.0 * (1.0002 ** np.arange(len(dates))),
                "volume": 1_000_000.0,
            },
            index=dates,
        ),
    }
    full_panel = build_round2_panel(base_panel, extra)
    strat_g = DualMomentumRotationStrategy(mom_lookback=63, top_k=2, trend_sma=100)

    r_1x = EtfPortfolioBacktester(stress_multiplier=1.0).run(strat_g, full_panel, "2023-06-01", "2023-12-20")
    r_2x = EtfPortfolioBacktester(stress_multiplier=2.0).run(strat_g, full_panel, "2023-06-01", "2023-12-20")
    assert r_2x.ending_equity <= r_1x.ending_equity

    # Bear tail pushes RegimeLeveragedEtfStrategy to cash where BIL yields strictly > $0
    bear_panel = build_round2_panel(_make_synthetic_panel(n_days=260, bear_tail=True), extra)
    strat_j_cash = RegimeLeveragedEtfStrategy(sma_len=150, vol_cap=0.40, qld_share=0.5)
    r_nocash = EtfPortfolioBacktester(cash_earns_bil=False).run(
        strat_j_cash, bear_panel, "2023-09-01", "2023-12-20"
    )
    r_bil = EtfPortfolioBacktester(cash_earns_bil=True).run(
        RegimeLeveragedEtfStrategy(sma_len=150, vol_cap=0.40, qld_share=0.5),
        bear_panel,
        "2023-09-01",
        "2023-12-20",
        bil_df=extra["BIL"],
    )
    assert r_bil.ending_equity >= r_nocash.ending_equity - 1e-6


def test_daily_block_monte_carlo_ordering() -> None:
    rng = np.random.default_rng(123)
    eq = pd.Series(2500.0 * np.cumprod(1.0 + rng.normal(0.0007, 0.012, size=500)))
    mc = run_daily_block_monte_carlo(eq, num_runs=400, block_size=21, seed=7)
    assert mc.num_runs == 400
    assert mc.p90_12m_equity_usd >= mc.median_12m_equity_usd >= mc.p10_12m_equity_usd
    assert mc.p95_max_drawdown_pct >= mc.median_max_drawdown_pct
    assert 0.0 <= mc.conservative_prob_ruin_pct <= 100.0
    assert pytest.approx(mc.conservative_prob_ruin_pct) == max(mc.prob_ruin_iid_pct, mc.prob_ruin_block_pct)
