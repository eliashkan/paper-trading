"""Round 2 validation engine comparing 45-90 DTE options (D-F) and proven ETF strategies (G-J)."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from options_sys.config import DATA_DIR, PROJECT_ROOT, RiskSurvivalConfig, SystemConfig
from options_sys.engine.backtester import BacktestResult, PortfolioBacktester
from options_sys.engine.etf_backtester import EtfPortfolioBacktester, EtfStrategy
from options_sys.engine.friction import FrictionModel
from options_sys.strategies.base import OptionStrategy
from options_sys.validation.metrics import (
    PerformanceSummary,
    _cagr_pct,
    _max_drawdown_pct,
    summarize_backtest,
    summarize_spy_buy_and_hold,
)
from options_sys.validation.monte_carlo import MonteCarloReport, run_monte_carlo_survival
from options_sys.validation.walk_forward import (
    PerturbationCase,
    RegimeFoldResult,
    SensitivityReport,
    _objective_score,
    _perturb_value,
)


def _etf_objective_score(summary: PerformanceSummary, eq_curve: pd.Series) -> float:
    """Sharpe/CAGR-balanced objective for ETF strategies penalizing deep drawdowns & low activity."""
    if summary.halted_due_to_ruin or summary.num_trades < 2:
        return -999.0 + summary.cagr_pct
    daily_ret = eq_curve.pct_change().dropna()
    if len(daily_ret) < 20 or float(daily_ret.std()) < 1e-8:
        return -999.0
    sharpe = (float(daily_ret.mean()) / float(daily_ret.std())) * math.sqrt(252.0)
    dd_pen = 0.85 * (summary.max_drawdown_pct / 100.0)
    return sharpe - dd_pen


def run_daily_block_monte_carlo(
    equity_curve: pd.Series,
    risk_cfg: RiskSurvivalConfig | None = None,
    num_runs: int = 1000,
    block_size: int = 21,
    seed: int = 42,
) -> MonteCarloReport:
    """1,000-run IID and 21-day block-bootstrapped 12m survival MC from daily ETF equity returns."""
    cfg = risk_cfg or RiskSurvivalConfig()
    rets = equity_curve.pct_change().dropna().to_numpy(dtype=float)
    n_obs = len(rets)
    horizon = 252
    if n_obs < 30:
        return MonteCarloReport(
            num_runs=num_runs,
            trades_per_12m=0,
            prob_ruin_iid_pct=0.0,
            prob_ruin_block_pct=0.0,
            conservative_prob_ruin_pct=0.0,
            prob_halt_pct=0.0,
            median_12m_equity_usd=cfg.starting_equity,
            p90_12m_equity_usd=cfg.starting_equity,
            p10_12m_equity_usd=cfg.starting_equity,
            median_12m_return_pct=0.0,
            median_max_drawdown_pct=0.0,
            p95_max_drawdown_pct=0.0,
            median_max_consec_losses=0,
            p95_max_consec_losses=0,
        )

    def _sim(blk: int, rng_seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        rng = np.random.default_rng(rng_seed)
        end_eq = np.zeros(num_runs)
        min_eq = np.zeros(num_runs)
        max_dd = np.zeros(num_runs)
        halt_arr = np.zeros(num_runs, dtype=bool)
        for i in range(num_runs):
            if blk <= 1 or n_obs <= blk:
                idxs = rng.integers(0, n_obs, size=horizon)
            else:
                n_blk = math.ceil(horizon / blk)
                starts = rng.integers(0, n_obs - blk + 1, size=n_blk)
                arr = np.concatenate([np.arange(s, s + blk) for s in starts])
                idxs = arr[:horizon]
            path_r = rets[idxs]
            eq_path = cfg.starting_equity * np.cumprod(1.0 + path_r)
            run_peak = np.maximum.accumulate(np.insert(eq_path, 0, cfg.starting_equity))[1:]
            dd_path = (run_peak - eq_path) / np.maximum(run_peak, 1e-6)
            end_eq[i] = float(eq_path[-1])
            min_eq[i] = float(np.min(eq_path))
            max_dd[i] = float(np.max(dd_path) * 100.0)
            halt_arr[i] = bool(min_eq[i] < cfg.hard_halt_equity_usd)
        return end_eq, min_eq, max_dd, halt_arr

    _, min_iid, dd_iid, halt_iid = _sim(1, seed)
    end_blk, min_blk, _, halt_blk = _sim(block_size, seed + 101)

    ruin_iid = float(np.mean(min_iid < cfg.monte_carlo_ruin_equity_usd) * 100.0)
    ruin_blk = float(np.mean(min_blk < cfg.monte_carlo_ruin_equity_usd) * 100.0)
    halt_prob = max(float(np.mean(halt_iid)), float(np.mean(halt_blk))) * 100.0
    med_eq = float(np.median(end_blk))
    p90_eq = float(np.percentile(end_blk, 90))
    p10_eq = float(np.percentile(end_blk, 10))
    med_ret = ((med_eq / cfg.starting_equity) - 1.0) * 100.0

    # Report approximate monthly losing streaks (for intuition alongside options trade streaks)
    return MonteCarloReport(
        num_runs=num_runs,
        trades_per_12m=horizon,
        prob_ruin_iid_pct=round(ruin_iid, 2),
        prob_ruin_block_pct=round(ruin_blk, 2),
        conservative_prob_ruin_pct=round(max(ruin_iid, ruin_blk), 2),
        prob_halt_pct=round(halt_prob, 2),
        median_12m_equity_usd=round(med_eq, 2),
        p90_12m_equity_usd=round(p90_eq, 2),
        p10_12m_equity_usd=round(p10_eq, 2),
        median_12m_return_pct=round(med_ret, 2),
        median_max_drawdown_pct=round(float(np.median(dd_iid)), 2),
        p95_max_drawdown_pct=round(float(np.percentile(dd_iid, 95)), 2),
        median_max_consec_losses=0,
        p95_max_consec_losses=0,
    )


def _sharpe_ratio(eq_curve: pd.Series) -> float:
    rets = eq_curve.pct_change().dropna()
    if len(rets) < 20 or float(rets.std()) < 1e-9:
        return 0.0
    return round(float((rets.mean() / rets.std()) * math.sqrt(252.0)), 2)


@dataclass(frozen=True)
class Round2Bundle:
    """Unified Round 2 evaluation outputs for either an options (D-F) or ETF (G-J) strategy."""

    strategy_id: str
    strategy_name: str
    family: str  # "Options 45-90 DTE" | "Underlying ETF"
    requires_level_3: bool
    locked_params: dict[str, float | int]
    folds: list[RegimeFoldResult]
    wf_oos_summary: PerformanceSummary
    wf_oos_sharpe: float
    wf_spy_summary: PerformanceSummary
    wf_2x_stress_summary: PerformanceSummary
    wf_alt_summary: PerformanceSummary  # Alpaca $0.05 fee (options) OR BIL cash sweep (ETF)
    wf_alt_label: str
    holdout_1x_summary: PerformanceSummary
    holdout_1x_sharpe: float
    holdout_2x_stress_summary: PerformanceSummary
    holdout_alt_summary: PerformanceSummary
    holdout_spy_summary: PerformanceSummary
    wf_equity_curve: pd.Series
    holdout_equity_curve: pd.Series
    wf_alt_equity_curve: pd.Series
    holdout_alt_equity_curve: pd.Series
    sensitivity: SensitivityReport
    monte_carlo: MonteCarloReport
    beats_spy_risk_adj: bool
    promoted_strict: bool
    failure_modes: list[str]


@dataclass(frozen=True)
class PortfolioComboSummary:
    """Fixed, zero-tuned portfolio combination diagnostic (e.g., core + overlay)."""

    name: str
    description: str
    wf_ending_equity: float
    wf_cagr_pct: float
    wf_max_dd_pct: float
    wf_sharpe: float
    ho_ending_equity: float
    ho_cagr_pct: float
    ho_max_dd_pct: float
    ho_sharpe: float
    mc_prob_ruin_pct: float
    mc_median_12m_equity: float
    mc_p90_12m_equity: float


def _fold_specs(dev_end: pd.Timestamp) -> list[tuple[str, str, pd.Timestamp, pd.Timestamp, pd.Timestamp, pd.Timestamp]]:
    return [
        (
            "Fold 1",
            "Late Bull + 2020 COVID Crash",
            pd.Timestamp("2017-01-01"),
            pd.Timestamp("2018-12-31"),
            pd.Timestamp("2019-01-01"),
            pd.Timestamp("2020-12-31"),
        ),
        (
            "Fold 2",
            "2021 Low-Vol Bull",
            pd.Timestamp("2017-01-01"),
            pd.Timestamp("2020-12-31"),
            pd.Timestamp("2021-01-01"),
            pd.Timestamp("2021-12-31"),
        ),
        (
            "Fold 3",
            "2022 Bear Market",
            pd.Timestamp("2018-01-01"),
            pd.Timestamp("2021-12-31"),
            pd.Timestamp("2022-01-01"),
            pd.Timestamp("2022-12-31"),
        ),
        (
            "Fold 4",
            "2023-2025H1 Chop/AI Bull",
            pd.Timestamp("2019-01-01"),
            pd.Timestamp("2022-12-31"),
            pd.Timestamp("2023-01-01"),
            dev_end,
        ),
    ]


def _check_promotion(
    wf_oos: PerformanceSummary,
    wf_spy: PerformanceSummary,
    wf_sharpe: float,
    ho_1x: PerformanceSummary,
    ho_spy: PerformanceSummary,
    ho_sharpe: float,
    sensitivity: SensitivityReport,
    mc: MonteCarloReport,
    spy_wf_sharpe: float,
    cfg: SystemConfig,
) -> tuple[bool, bool, list[str]]:
    """Evaluate both Strict >2x SPY gate AND realistic Risk-Adjusted Outperformance tier."""
    failures: list[str] = []
    gate = cfg.promotion

    if wf_oos.expectancy_r <= gate.min_expectancy_r:
        failures.append(f"NON_POSITIVE_WF_EXPECTANCY ({wf_oos.expectancy_r:+.3f}R, CAGR {wf_oos.cagr_pct:+.1f}%).")
    if ho_1x.expectancy_r <= gate.min_expectancy_r:
        failures.append(f"NON_POSITIVE_HOLDOUT_EXPECTANCY ({ho_1x.expectancy_r:+.3f}R, CAGR {ho_1x.cagr_pct:+.1f}%).")
    if not sensitivity.passed:
        failures.append(f"PARAMETER_FRAGILITY: {sensitivity.reason}")
    if mc.conservative_prob_ruin_pct >= gate.max_probability_of_ruin * 100.0:
        failures.append(
            f"EXCESS_RISK_OF_RUIN ({mc.conservative_prob_ruin_pct:.1f}% >= {gate.max_probability_of_ruin * 100:.0f}%)."
        )

    spy_wf_hurdle = max(10.0, gate.min_spy_return_multiple * wf_spy.cagr_pct)
    spy_ho_hurdle = max(10.0, gate.min_spy_return_multiple * max(0.0, ho_spy.cagr_pct))
    clears_2x = (wf_oos.cagr_pct >= spy_wf_hurdle) or (
        ho_1x.cagr_pct >= spy_ho_hurdle and mc.median_12m_return_pct >= spy_wf_hurdle
    )
    if not clears_2x:
        failures.append(
            f"BELOW_2X_SPY_CAGR_HURDLE (WF {wf_oos.cagr_pct:+.1f}%, HO {ho_1x.cagr_pct:+.1f}%, "
            f"MC Med {mc.median_12m_return_pct:+.1f}% vs 2x SPY {spy_wf_hurdle:.1f}%)."
        )

    beats_risk_adj = (
        wf_oos.expectancy_r > 0.0
        and ho_1x.expectancy_r > 0.0
        and mc.conservative_prob_ruin_pct < gate.max_probability_of_ruin * 100.0
        and sensitivity.passed
        and (
            (wf_sharpe > spy_wf_sharpe and wf_oos.max_drawdown_pct < wf_spy.max_drawdown_pct)
            or wf_oos.cagr_pct > wf_spy.cagr_pct
        )
        and ho_sharpe >= 0.35
    )
    return (len(failures) == 0), beats_risk_adj, failures


def evaluate_option_strategy_r2(
    strategy: OptionStrategy,
    panel: dict[str, pd.DataFrame],
    cfg: SystemConfig,
) -> Round2Bundle:
    """Evaluate a 45-90 DTE options strategy through identical walk-forward, sensitivity, & MC."""
    spy_df = panel["SPY"]
    latest_dt = spy_df.index.max()
    holdout_start = (latest_dt - pd.DateOffset(months=cfg.promotion.blind_holdout_months)).normalize()
    dev_end = spy_df.index[spy_df.index < holdout_start][-1]
    sealed_dev = {sym: df.loc[df.index <= dev_end] for sym, df in panel.items()}

    bt_1x = PortfolioBacktester(
        cfg, FrictionModel(cfg.friction, cfg.liquidity, stress_factor=1.0, use_alpaca_reg_fees=False)
    )
    bt_2x = PortfolioBacktester(
        cfg,
        FrictionModel(
            cfg.friction, cfg.liquidity, stress_factor=cfg.friction.stress_multiplier, use_alpaca_reg_fees=False
        ),
    )
    bt_alp = PortfolioBacktester(
        cfg, FrictionModel(cfg.friction, cfg.liquidity, stress_factor=1.0, use_alpaca_reg_fees=True)
    )

    def _pick(p: dict[str, pd.DataFrame], tr_s: pd.Timestamp, tr_e: pd.Timestamp) -> dict[str, float | int]:
        best_p = strategy.tunable_params()
        best_sc = -1e9
        for cand in strategy.param_grid():
            res = bt_1x.run(strategy.with_params(**cand), p, tr_s, tr_e)
            sc = _objective_score(summarize_backtest(res))
            if sc > best_sc:
                best_sc = sc
                best_p = cand
        return best_p

    folds: list[RegimeFoldResult] = []
    oos_trades = []
    oos_curves: list[pd.Series] = []
    alt_curves: list[pd.Series] = []
    run_cap = cfg.risk.starting_equity
    alt_cap = cfg.risk.starting_equity
    halted = False
    alt_halted = False
    days_below_2000 = 0

    for f_name, reg_lbl, tr_s, tr_e, te_s, te_e in _fold_specs(dev_end):
        chosen = _pick(sealed_dev, tr_s, tr_e)
        fold_s = strategy.with_params(**chosen)
        standalone = bt_1x.run(fold_s, sealed_dev, te_s, te_e)
        folds.append(
            RegimeFoldResult(
                fold_name=f_name,
                regime_label=reg_lbl,
                train_start=str(tr_s.date()),
                train_end=str(tr_e.date()),
                test_start=str(te_s.date()),
                test_end=str(te_e.date()),
                selected_params=chosen,
                oos_summary=summarize_backtest(standalone, label=f"{f_name} ({reg_lbl})"),
            )
        )
        if not halted:
            c_cfg = cfg.model_copy(deep=True)
            c_cfg.risk.starting_equity = run_cap
            c_res = PortfolioBacktester(c_cfg, bt_1x.friction).run(fold_s, sealed_dev, te_s, te_e)
            oos_trades.extend(c_res.trades)
            oos_curves.append(c_res.equity_curve)
            run_cap = c_res.ending_equity
            days_below_2000 += c_res.days_below_reg_t_2000
            halted = c_res.halted_due_to_ruin
        if not alt_halted:
            a_cfg = cfg.model_copy(deep=True)
            a_cfg.risk.starting_equity = alt_cap
            a_res = PortfolioBacktester(a_cfg, bt_alp.friction).run(fold_s, sealed_dev, te_s, te_e)
            alt_curves.append(a_res.equity_curve)
            alt_cap = a_res.ending_equity
            alt_halted = a_res.halted_due_to_ruin

    wf_curve = pd.concat(oos_curves).sort_index()
    wf_curve = wf_curve[~wf_curve.index.duplicated(keep="last")]
    wf_alt_curve = pd.concat(alt_curves).sort_index()
    wf_alt_curve = wf_alt_curve[~wf_alt_curve.index.duplicated(keep="last")]

    wf_start = pd.Timestamp("2019-01-01")
    wf_res = BacktestResult(
        strategy_id=strategy.strategy_id,
        strategy_name=strategy.name,
        params=folds[-1].selected_params,
        start_date=wf_curve.index[0],
        end_date=wf_curve.index[-1],
        starting_equity=cfg.risk.starting_equity,
        ending_equity=run_cap,
        trades=oos_trades,
        equity_curve=wf_curve,
        halted_due_to_ruin=halted,
        days_below_reg_t_2000=days_below_2000,
    )
    wf_sum = summarize_backtest(wf_res, label=f"Strategy {strategy.strategy_id} (1x)")
    wf_spy = summarize_spy_buy_and_hold(spy_df, wf_start, dev_end, cfg.risk.starting_equity)
    spy_wf_curve = (
        spy_df.loc[(spy_df.index >= wf_start) & (spy_df.index <= dev_end), "close"]
        / float(spy_df.loc[(spy_df.index >= wf_start) & (spy_df.index <= dev_end), "open"].iloc[0])
    ) * cfg.risk.starting_equity
    spy_wf_sharpe = _sharpe_ratio(spy_wf_curve)

    locked = _pick(sealed_dev, pd.Timestamp("2021-01-01"), dev_end)
    locked_strat = strategy.with_params(**locked)

    # Sensitivity (+/- 15%) on full pre-holdout window [2019-01-01, dev_end]
    base_sens = summarize_backtest(bt_1x.run(locked_strat, sealed_dev, wf_start, dev_end))
    cases: list[PerturbationCase] = []
    for pn, bv in locked.items():
        for lbl, mult in (("-15%", 0.85), ("+15%", 1.15)):
            nv = _perturb_value(bv, mult)
            ps = summarize_backtest(bt_1x.run(locked_strat.with_params(**{pn: nv}), sealed_dev, wf_start, dev_end))
            cases.append(PerturbationCase(pn, lbl, bv, nv, ps.expectancy_r, ps.profit_factor, ps.cagr_pct))

    sens = _build_sensitivity_report(base_sens, cases, cfg)
    wf_2x = summarize_backtest(bt_2x.run(locked_strat, sealed_dev, wf_start, dev_end))
    wf_alp = summarize_backtest(bt_alp.run(locked_strat, sealed_dev, wf_start, dev_end))

    ho_1x_res = bt_1x.run(locked_strat, panel, holdout_start, latest_dt)
    ho_2x_res = bt_2x.run(locked_strat, panel, holdout_start, latest_dt)
    ho_alp_res = bt_alp.run(locked_strat, panel, holdout_start, latest_dt)

    ho_1x = summarize_backtest(ho_1x_res, label=f"Strategy {strategy.strategy_id} Holdout (1x)")
    ho_2x = summarize_backtest(ho_2x_res)
    ho_alp = summarize_backtest(ho_alp_res)
    ho_spy = summarize_spy_buy_and_hold(spy_df, holdout_start, latest_dt, cfg.risk.starting_equity)

    all_oos_trades = list(oos_trades) + list(ho_1x_res.trades)
    oos_years = max(1.0, float((latest_dt - wf_curve.index[0]).days) / 365.25)
    mc = run_monte_carlo_survival(all_oos_trades, oos_years, cfg.risk, cfg.promotion.monte_carlo_runs)

    wf_sh = _sharpe_ratio(wf_curve)
    ho_sh = _sharpe_ratio(ho_1x_res.equity_curve)
    promoted, beats_ra, failures = _check_promotion(
        wf_sum, wf_spy, wf_sh, ho_1x, ho_spy, ho_sh, sens, mc, spy_wf_sharpe, cfg
    )

    return Round2Bundle(
        strategy_id=strategy.strategy_id,
        strategy_name=strategy.name,
        family="Options 45-90 DTE",
        requires_level_3=strategy.requires_level_3,
        locked_params=locked,
        folds=folds,
        wf_oos_summary=wf_sum,
        wf_oos_sharpe=wf_sh,
        wf_spy_summary=wf_spy,
        wf_2x_stress_summary=wf_2x,
        wf_alt_summary=wf_alp,
        wf_alt_label="Alpaca $0.05/leg Fee",
        holdout_1x_summary=ho_1x,
        holdout_1x_sharpe=ho_sh,
        holdout_2x_stress_summary=ho_2x,
        holdout_alt_summary=ho_alp,
        holdout_spy_summary=ho_spy,
        wf_equity_curve=wf_curve,
        holdout_equity_curve=ho_1x_res.equity_curve,
        wf_alt_equity_curve=wf_alt_curve,
        holdout_alt_equity_curve=ho_alp_res.equity_curve,
        sensitivity=sens,
        monte_carlo=mc,
        beats_spy_risk_adj=beats_ra,
        promoted_strict=promoted,
        failure_modes=failures,
    )


def evaluate_etf_strategy_r2(
    strategy: EtfStrategy,
    panel: dict[str, pd.DataFrame],
    bil_df: pd.DataFrame,
    cfg: SystemConfig,
) -> Round2Bundle:
    """Evaluate a proven ETF strategy (G-J) through identical walk-forward, sensitivity, & MC."""
    spy_df = panel["SPY"]
    latest_dt = spy_df.index.max()
    holdout_start = (latest_dt - pd.DateOffset(months=cfg.promotion.blind_holdout_months)).normalize()
    dev_end = spy_df.index[spy_df.index < holdout_start][-1]
    sealed_dev = {sym: df.loc[df.index <= dev_end] for sym, df in panel.items()}
    bil_dev = bil_df.loc[bil_df.index <= dev_end]

    bt_1x = EtfPortfolioBacktester(cfg, stress_multiplier=1.0, cash_earns_bil=False)
    bt_2x = EtfPortfolioBacktester(cfg, stress_multiplier=2.0, cash_earns_bil=False)
    bt_bil = EtfPortfolioBacktester(cfg, stress_multiplier=1.0, cash_earns_bil=True)

    def _pick(p: dict[str, pd.DataFrame], tr_s: pd.Timestamp, tr_e: pd.Timestamp) -> dict[str, float | int]:
        best_p = strategy.tunable_params()
        best_sc = -1e9
        for cand in strategy.param_grid():
            res = bt_1x.run(strategy.with_params(**cand), p, tr_s, tr_e)
            sc = _etf_objective_score(summarize_backtest(res), res.equity_curve)
            if sc > best_sc:
                best_sc = sc
                best_p = cand
        return best_p

    folds: list[RegimeFoldResult] = []
    oos_trades = []
    oos_curves: list[pd.Series] = []
    alt_curves: list[pd.Series] = []
    run_cap = cfg.risk.starting_equity
    alt_cap = cfg.risk.starting_equity
    halted = False
    alt_halted = False
    days_below_2000 = 0

    for f_name, reg_lbl, tr_s, tr_e, te_s, te_e in _fold_specs(dev_end):
        chosen = _pick(sealed_dev, tr_s, tr_e)
        standalone = bt_1x.run(strategy.with_params(**chosen), sealed_dev, te_s, te_e)
        folds.append(
            RegimeFoldResult(
                fold_name=f_name,
                regime_label=reg_lbl,
                train_start=str(tr_s.date()),
                train_end=str(tr_e.date()),
                test_start=str(te_s.date()),
                test_end=str(te_e.date()),
                selected_params=chosen,
                oos_summary=summarize_backtest(standalone, label=f"{f_name} ({reg_lbl})"),
            )
        )
        if not halted:
            c_cfg = cfg.model_copy(deep=True)
            c_cfg.risk.starting_equity = run_cap
            c_res = EtfPortfolioBacktester(c_cfg, stress_multiplier=1.0, cash_earns_bil=False).run(
                strategy.with_params(**chosen), sealed_dev, te_s, te_e
            )
            oos_trades.extend(c_res.trades)
            oos_curves.append(c_res.equity_curve)
            run_cap = c_res.ending_equity
            days_below_2000 += c_res.days_below_reg_t_2000
            halted = c_res.halted_due_to_ruin
        if not alt_halted:
            a_cfg = cfg.model_copy(deep=True)
            a_cfg.risk.starting_equity = alt_cap
            a_res = EtfPortfolioBacktester(a_cfg, stress_multiplier=1.0, cash_earns_bil=True).run(
                strategy.with_params(**chosen), sealed_dev, te_s, te_e, bil_df=bil_dev
            )
            alt_curves.append(a_res.equity_curve)
            alt_cap = a_res.ending_equity
            alt_halted = a_res.halted_due_to_ruin

    wf_curve = pd.concat(oos_curves).sort_index()
    wf_curve = wf_curve[~wf_curve.index.duplicated(keep="last")]
    wf_alt_curve = pd.concat(alt_curves).sort_index()
    wf_alt_curve = wf_alt_curve[~wf_alt_curve.index.duplicated(keep="last")]

    wf_start = pd.Timestamp("2019-01-01")
    wf_res = BacktestResult(
        strategy_id=strategy.strategy_id,
        strategy_name=strategy.name,
        params=folds[-1].selected_params,
        start_date=wf_curve.index[0],
        end_date=wf_curve.index[-1],
        starting_equity=cfg.risk.starting_equity,
        ending_equity=run_cap,
        trades=oos_trades,
        equity_curve=wf_curve,
        halted_due_to_ruin=halted,
        days_below_reg_t_2000=days_below_2000,
    )
    wf_sum = summarize_backtest(wf_res, label=f"Strategy {strategy.strategy_id} (1x)")
    wf_spy = summarize_spy_buy_and_hold(spy_df, wf_start, dev_end, cfg.risk.starting_equity)
    spy_wf_curve = (
        spy_df.loc[(spy_df.index >= wf_start) & (spy_df.index <= dev_end), "close"]
        / float(spy_df.loc[(spy_df.index >= wf_start) & (spy_df.index <= dev_end), "open"].iloc[0])
    ) * cfg.risk.starting_equity
    spy_wf_sharpe = _sharpe_ratio(spy_wf_curve)

    locked = _pick(sealed_dev, pd.Timestamp("2021-01-01"), dev_end)
    base_sens = summarize_backtest(bt_1x.run(strategy.with_params(**locked), sealed_dev, wf_start, dev_end))
    cases: list[PerturbationCase] = []
    for pn, bv in locked.items():
        for lbl, mult in (("-15%", 0.85), ("+15%", 1.15)):
            nv = _perturb_value(bv, mult)
            ps = summarize_backtest(
                bt_1x.run(strategy.with_params(**{pn: nv}), sealed_dev, wf_start, dev_end)
            )
            cases.append(PerturbationCase(pn, lbl, bv, nv, ps.expectancy_r, ps.profit_factor, ps.cagr_pct))

    sens = _build_sensitivity_report(base_sens, cases, cfg)
    wf_2x = summarize_backtest(bt_2x.run(strategy.with_params(**locked), sealed_dev, wf_start, dev_end))
    wf_bil = summarize_backtest(
        bt_bil.run(strategy.with_params(**locked), sealed_dev, wf_start, dev_end, bil_df=bil_dev)
    )

    ho_1x_res = bt_1x.run(strategy.with_params(**locked), panel, holdout_start, latest_dt)
    ho_2x_res = bt_2x.run(strategy.with_params(**locked), panel, holdout_start, latest_dt)
    ho_bil_res = bt_bil.run(strategy.with_params(**locked), panel, holdout_start, latest_dt, bil_df=bil_df)

    ho_1x = summarize_backtest(ho_1x_res, label=f"Strategy {strategy.strategy_id} Holdout (1x)")
    ho_2x = summarize_backtest(ho_2x_res)
    ho_bil = summarize_backtest(ho_bil_res)
    ho_spy = summarize_spy_buy_and_hold(spy_df, holdout_start, latest_dt, cfg.risk.starting_equity)

    # For ETF strategies, bootstrap daily return blocks directly from stitched OOS + holdout equity
    ho_scaled = (ho_1x_res.equity_curve / max(1.0, float(ho_1x_res.equity_curve.iloc[0]))) * float(wf_curve.iloc[-1])
    full_oos_curve = pd.concat([wf_curve, ho_scaled.iloc[1:]]).sort_index()
    mc = run_daily_block_monte_carlo(full_oos_curve, cfg.risk, cfg.promotion.monte_carlo_runs, block_size=21)

    wf_sh = _sharpe_ratio(wf_curve)
    ho_sh = _sharpe_ratio(ho_1x_res.equity_curve)
    promoted, beats_ra, failures = _check_promotion(
        wf_sum, wf_spy, wf_sh, ho_1x, ho_spy, ho_sh, sens, mc, spy_wf_sharpe, cfg
    )

    return Round2Bundle(
        strategy_id=strategy.strategy_id,
        strategy_name=strategy.name,
        family="Underlying ETF",
        requires_level_3=False,
        locked_params=locked,
        folds=folds,
        wf_oos_summary=wf_sum,
        wf_oos_sharpe=wf_sh,
        wf_spy_summary=wf_spy,
        wf_2x_stress_summary=wf_2x,
        wf_alt_summary=wf_bil,
        wf_alt_label="BIL T-Bill Cash Sweep",
        holdout_1x_summary=ho_1x,
        holdout_1x_sharpe=ho_sh,
        holdout_2x_stress_summary=ho_2x,
        holdout_alt_summary=ho_bil,
        holdout_spy_summary=ho_spy,
        wf_equity_curve=wf_curve,
        holdout_equity_curve=ho_1x_res.equity_curve,
        wf_alt_equity_curve=wf_alt_curve,
        holdout_alt_equity_curve=ho_bil_res.equity_curve,
        sensitivity=sens,
        monte_carlo=mc,
        beats_spy_risk_adj=beats_ra,
        promoted_strict=promoted,
        failure_modes=failures,
    )


def _build_sensitivity_report(
    base_sum: PerformanceSummary,
    cases: list[PerturbationCase],
    cfg: SystemConfig,
) -> SensitivityReport:
    if base_sum.expectancy_r <= 0.0:
        return SensitivityReport(
            passed=False,
            reason="Baseline pre-holdout expectancy is non-positive.",
            base_expectancy_r=base_sum.expectancy_r,
            base_profit_factor=base_sum.profit_factor,
            cases=cases,
        )
    min_pf = base_sum.profit_factor * (1.0 - cfg.promotion.max_sensitivity_pf_drop_pct)
    for c in cases:
        if c.expectancy_r < 0.0:
            return SensitivityReport(
                passed=False,
                reason=(
                    f"Fragile peak: {c.param_name} ({c.direction} -> {c.perturbed_value}) "
                    f"flipped expectancy negative ({c.expectancy_r:+.3f}R)."
                ),
                base_expectancy_r=base_sum.expectancy_r,
                base_profit_factor=base_sum.profit_factor,
                cases=cases,
            )
        if c.profit_factor < min_pf:
            return SensitivityReport(
                passed=False,
                reason=(
                    f"Fragile peak: {c.param_name} ({c.direction}) dropped PF "
                    f"{base_sum.profit_factor:.2f} -> {c.profit_factor:.2f} (>40% drop)."
                ),
                base_expectancy_r=base_sum.expectancy_r,
                base_profit_factor=base_sum.profit_factor,
                cases=cases,
            )
    return SensitivityReport(
        passed=True,
        reason="Stable across all +/-15% parameter perturbations.",
        base_expectancy_r=base_sum.expectancy_r,
        base_profit_factor=base_sum.profit_factor,
        cases=cases,
    )


def build_portfolio_combos(
    bundle_map: dict[str, Round2Bundle],
    bil_df: pd.DataFrame,
    cfg: SystemConfig,
) -> list[PortfolioComboSummary]:
    """Evaluate fixed, unoptimized Core+Overlay portfolio combinations from OOS curves."""
    combos: list[PortfolioComboSummary] = []

    def _eval_blend(name: str, desc: str, wf_ret: pd.Series, ho_ret: pd.Series) -> PortfolioComboSummary:
        wf_r = wf_ret.dropna()
        ho_r = ho_ret.dropna()
        wf_eq = cfg.risk.starting_equity * (1.0 + wf_r).cumprod()
        ho_eq = cfg.risk.starting_equity * (1.0 + ho_r).cumprod()
        ho_scaled = (ho_eq / max(1.0, float(ho_eq.iloc[0]))) * float(wf_eq.iloc[-1])
        full_eq = pd.concat([wf_eq, ho_scaled.iloc[1:]]).sort_index()
        mc = run_daily_block_monte_carlo(full_eq, cfg.risk, cfg.promotion.monte_carlo_runs, block_size=21)
        return PortfolioComboSummary(
            name=name,
            description=desc,
            wf_ending_equity=round(float(wf_eq.iloc[-1]), 2),
            wf_cagr_pct=_cagr_pct(cfg.risk.starting_equity, float(wf_eq.iloc[-1]), wf_eq.index[0], wf_eq.index[-1]),
            wf_max_dd_pct=_max_drawdown_pct(wf_eq),
            wf_sharpe=_sharpe_ratio(wf_eq),
            ho_ending_equity=round(float(ho_eq.iloc[-1]), 2),
            ho_cagr_pct=_cagr_pct(cfg.risk.starting_equity, float(ho_eq.iloc[-1]), ho_eq.index[0], ho_eq.index[-1]),
            ho_max_dd_pct=_max_drawdown_pct(ho_eq),
            ho_sharpe=_sharpe_ratio(ho_eq),
            mc_prob_ruin_pct=mc.conservative_prob_ruin_pct,
            mc_median_12m_equity=mc.median_12m_equity_usd,
            mc_p90_12m_equity=mc.p90_12m_equity_usd,
        )

    # 1. Fixed 50/50 Dual Momentum (G) + RSI(2) Mean Reversion (H) with BIL cash sweep
    if "G" in bundle_map and "H" in bundle_map:
        g_b, h_b = bundle_map["G"], bundle_map["H"]
        wf_g = g_b.wf_alt_equity_curve.pct_change().fillna(0.0)
        wf_h = h_b.wf_alt_equity_curve.pct_change().fillna(0.0)
        ho_g = g_b.holdout_alt_equity_curve.pct_change().fillna(0.0)
        ho_h = h_b.holdout_alt_equity_curve.pct_change().fillna(0.0)
        combos.append(
            _eval_blend(
                "Combo K1: 50% G + 50% H (BIL Sweep)",
                "Unlevered diversified blend: Dual Momentum + Connors RSI(2) + T-bill idle cash.",
                0.5 * wf_g + 0.5 * wf_h,
                0.5 * ho_g + 0.5 * ho_h,
            )
        )

    # 2. BIL T-Bill Reserve + Strategy D (45-75 DTE Credit Spreads @ Alpaca $0.05/leg fee) overlay
    if "D" in bundle_map:
        d_b = bundle_map["D"]
        wf_d_idx = d_b.wf_alt_equity_curve.index
        ho_d_idx = d_b.holdout_alt_equity_curve.index
        bil_wf = bil_df["close"].reindex(wf_d_idx).ffill().bfill().pct_change().fillna(0.0)
        bil_ho = bil_df["close"].reindex(ho_d_idx).ffill().bfill().pct_change().fillna(0.0)
        opt_wf = d_b.wf_alt_equity_curve.pct_change().fillna(0.0)
        opt_ho = d_b.holdout_alt_equity_curve.pct_change().fillna(0.0)
        # Collateral overlay: T-bills earn yield on 100% cash collateral while D trades on top
        combos.append(
            _eval_blend(
                "Combo K2: BIL T-Bills + D Overlay ($0.05 fee)",
                "100% cash parked in BIL T-bills + 45-75 DTE Credit Spreads on top (Alpaca fees).",
                bil_wf + opt_wf,
                bil_ho + opt_ho,
            )
        )

    # 3. Barbell: 50% J (SMA-gated 2x SSO/QLD w/ BIL) + 25% G (Dual Momentum) + 25% H (RSI2)
    if "J" in bundle_map and "G" in bundle_map and "H" in bundle_map:
        j_b, g_b, h_b = bundle_map["J"], bundle_map["G"], bundle_map["H"]
        wf_r = (
            0.50 * j_b.wf_alt_equity_curve.pct_change().fillna(0.0)
            + 0.25 * g_b.wf_alt_equity_curve.pct_change().fillna(0.0)
            + 0.25 * h_b.wf_alt_equity_curve.pct_change().fillna(0.0)
        )
        ho_r = (
            0.50 * j_b.holdout_alt_equity_curve.pct_change().fillna(0.0)
            + 0.25 * g_b.holdout_alt_equity_curve.pct_change().fillna(0.0)
            + 0.25 * h_b.holdout_alt_equity_curve.pct_change().fillna(0.0)
        )
        combos.append(
            _eval_blend(
                "Combo K3: 50% J + 25% G + 25% H (BIL Sweep)",
                "Asymmetric barbell: SMA-gated 2x core + Dual Momentum + RSI(2) + T-bill cash.",
                wf_r,
                ho_r,
            )
        )

    return combos


def write_round2_report(
    bundles: list[Round2Bundle],
    combos: list[PortfolioComboSummary],
    spy_wf_curve: pd.Series,
    spy_ho_curve: pd.Series,
    cfg: SystemConfig,
    report_path: Path | None = None,
    json_path: Path | None = None,
) -> tuple[Path, Path]:
    """Generate `round2_validation_report.md` and `data/round2_results.json`."""
    out_md = report_path or (PROJECT_ROOT / "round2_validation_report.md")
    out_json = json_path or (DATA_DIR / "round2_results.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    now_iso = datetime.now(tz=UTC).strftime("%Y-%m-%d %H:%M:%S UTC")

    r1_ref_path = DATA_DIR / "promotion_decision.json"
    r1_data: dict[str, object] = {}
    if r1_ref_path.exists():
        r1_data = json.loads(r1_ref_path.read_text(encoding="utf-8"))

    wf_spy = bundles[0].wf_spy_summary
    ho_spy = bundles[0].holdout_spy_summary
    spy_wf_sh = _sharpe_ratio(spy_wf_curve)
    spy_ho_sh = _sharpe_ratio(spy_ho_curve)

    strict_winners = [b.strategy_id for b in bundles if b.promoted_strict]
    risk_adj_winners = [b.strategy_id for b in bundles if b.beats_spy_risk_adj]

    payload = {
        "generated_at_utc": now_iso,
        "starting_equity_usd": cfg.risk.starting_equity,
        "holdout_reuse_note": (
            "Same chronological 18m holdout window (2025-06-18..2026-12-18) used in Round 1; "
            "Round 2 evaluates structurally distinct hypotheses (45-90 DTE options & proven ETFs)."
        ),
        "strict_2x_spy_promoted": strict_winners,
        "risk_adjusted_outperformers": risk_adj_winners,
        "strategies": {
            b.strategy_id: {
                "name": b.strategy_name,
                "family": b.family,
                "locked_params": b.locked_params,
                "wf_oos_cagr_pct": b.wf_oos_summary.cagr_pct,
                "wf_oos_max_dd_pct": b.wf_oos_summary.max_drawdown_pct,
                "wf_oos_sharpe": b.wf_oos_sharpe,
                "wf_oos_expectancy_r": b.wf_oos_summary.expectancy_r,
                "wf_alt_label": b.wf_alt_label,
                "wf_alt_cagr_pct": b.wf_alt_summary.cagr_pct,
                "holdout_cagr_pct": b.holdout_1x_summary.cagr_pct,
                "holdout_max_dd_pct": b.holdout_1x_summary.max_drawdown_pct,
                "holdout_sharpe": b.holdout_1x_sharpe,
                "holdout_alt_cagr_pct": b.holdout_alt_summary.cagr_pct,
                "sensitivity_passed": b.sensitivity.passed,
                "mc_prob_ruin_pct": b.monte_carlo.conservative_prob_ruin_pct,
                "mc_median_12m_equity_usd": b.monte_carlo.median_12m_equity_usd,
                "mc_p90_12m_equity_usd": b.monte_carlo.p90_12m_equity_usd,
                "beats_spy_risk_adj": b.beats_spy_risk_adj,
                "promoted_strict": b.promoted_strict,
                "failure_modes": b.failure_modes,
            }
            for b in bundles
        },
        "combos": [c.__dict__ for c in combos],
    }
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = [
        "# Round 2 Research Report: 45–90 DTE Options & Proven ETF Strategies ($2,500 Base)",
        "",
        f"- **Generated:** `{now_iso}`",
        f"- **Starting Hard Capital:** `${cfg.risk.starting_equity:,.2f} USD`",
        "- **Holdout-Reuse & Multiple-Testing Disclosure:** The `2025-06-18`..`2026-12-18` holdout window "
        "was previously viewed in Round 1 for Strategies A/B/C. Round 2 tests structurally distinct, "
        "practitioner-proven hypotheses (45–90 DTE options & cross-asset ETF trend/mean-reversion) with "
        "strictly ≤ 3 tunable parameters each—treat pre-holdout Walk-Forward OOS (`2019–2025H1`) and "
        "sensitivity stability as the primary unbiased signal.",
        "- **Friction Modeling:** Options use Round 1's brutal `mid +/- 40% spread` + `$0.65/leg` retail fees "
        "(plus Alpaca `$0.05/leg` actual fee column & 2x stress test). ETFs use `$0` commission, `5 bps` "
        "slippage (`8 bps` on 2x `SSO`/`QLD`), `0.3 bps` sell-side regulatory fee, next-day Open fills "
        "(zero lookahead), and optional actual `BIL` T-bill cash sweep.",
        f"- **Strict `>2x SPY` Gate Winners:** "
        f"**{', '.join(strict_winners) if strict_winners else 'None (0 / 7)'}**",
        f"- **Risk-Adjusted Outperformers (Positive OOS & HO, Stable +/-15%, <15% Ruin, Beats SPY):** "
        f"**{', '.join(risk_adj_winners) if risk_adj_winners else 'None (0 / 7)'}**",
        "",
        "---",
        "",
        f"## 1. Walk-Forward Out-of-Sample Summary (`{wf_spy.start_date}` to `{wf_spy.end_date}`)",
        "",
        "| Strategy | Family | Ending $ | CAGR | Sharpe | Max DD | PF | Expectancy (R) | Win Rate | "
        "Trades | Alt Mode CAGR | MC Ruin | Strict 2x | Risk-Adj |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |",
        f"| Buy-and-Hold SPY | Benchmark | ${wf_spy.ending_equity:,.2f} | {wf_spy.cagr_pct:+.1f}% | "
        f"{spy_wf_sh:.2f} | {wf_spy.max_drawdown_pct:.1f}% | — | {wf_spy.expectancy_r:+.3f}R | — | 1 | — | "
        "— | — | BASE |",
    ]
    for b in bundles:
        s = b.wf_oos_summary
        alt_tag = "$0.05" if b.family.startswith("Options") else "BIL"
        strict_lbl = "PASS" if b.promoted_strict else "NO"
        ra_lbl = "YES" if b.beats_spy_risk_adj else "NO"
        lines.append(
            f"| **{b.strategy_id}**: {b.strategy_name} | {b.family} | ${s.ending_equity:,.2f} | "
            f"**{s.cagr_pct:+.1f}%** | {b.wf_oos_sharpe:.2f} | {s.max_drawdown_pct:.1f}% | "
            f"{s.profit_factor:.2f} | {s.expectancy_r:+.3f}R | {s.win_rate_pct:.1f}% | {s.num_trades} | "
            f"{b.wf_alt_summary.cagr_pct:+.1f}% ({alt_tag}) | {b.monte_carlo.conservative_prob_ruin_pct:.1f}% | "
            f"**{strict_lbl}** | **{ra_lbl}** |"
        )

    # Apples-to-apples Round 1 comparison rows if available
    r1_strats = r1_data.get("strategies", {})
    if isinstance(r1_strats, dict) and r1_strats:
        lines.extend(["", "### Direct Comparison vs Round 1 (14–30 DTE Options)"])
        lines.append("")
        lines.append(
            "| Round 1 Strategy | WF OOS CAGR | WF Expectancy (R) | 18m Holdout CAGR | MC Ruin | MC 90th-Pct |"
        )
        lines.append("| :--- | ---: | ---: | ---: | ---: | ---: |")
        for sid in ("A", "B", "C"):
            meta = r1_strats.get(sid)
            if isinstance(meta, dict):
                lines.append(
                    f"| **R1-{sid}**: {meta.get('name', '')} | {float(meta.get('wf_oos_cagr_pct', 0)):+.1f}% | "
                    f"{float(meta.get('wf_oos_expectancy_r', 0)):+.3f}R | "
                    f"{float(meta.get('holdout_cagr_pct', 0)):+.1f}% | "
                    f"{float(meta.get('mc_prob_ruin_pct', 0)):.1f}% | "
                    f"${float(meta.get('mc_p90_12m_equity_usd', 0)):,.2f} |"
                )

    lines.extend(
        [
            "",
            "---",
            "",
            f"## 2. 18-Month Evaluation Window (`{ho_spy.start_date}` to `{ho_spy.end_date}`)",
            "",
            "| Strategy | Ending $ | CAGR | Sharpe | Max DD | PF | Expectancy (R) | Trades | Alt Mode CAGR | "
            "2x Friction CAGR |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            f"| Buy-and-Hold SPY | ${ho_spy.ending_equity:,.2f} | {ho_spy.cagr_pct:+.1f}% | "
            f"{spy_ho_sh:.2f} | {ho_spy.max_drawdown_pct:.1f}% | — | {ho_spy.expectancy_r:+.3f}R | 1 | — | — |",
        ]
    )
    for b in bundles:
        h = b.holdout_1x_summary
        alt_tag = "$0.05" if b.family.startswith("Options") else "BIL"
        lines.append(
            f"| **{b.strategy_id}**: {b.strategy_name} | ${h.ending_equity:,.2f} | **{h.cagr_pct:+.1f}%** | "
            f"{b.holdout_1x_sharpe:.2f} | {h.max_drawdown_pct:.1f}% | {h.profit_factor:.2f} | "
            f"{h.expectancy_r:+.3f}R | {h.num_trades} | {b.holdout_alt_summary.cagr_pct:+.1f}% ({alt_tag}) | "
            f"{b.holdout_2x_stress_summary.cagr_pct:+.1f}% |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 3. Monte Carlo 12-Month Survival Simulation (1,000 IID & Block Runs)",
            "",
            "| Strategy | Ruin (<$700) [Cons / IID / Block] | Halt (<$900) | 10th-Pct $ | Median 12m $ | "
            "90th-Pct $ | Med / 95th Max DD |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for b in bundles:
        mc = b.monte_carlo
        lines.append(
            f"| **{b.strategy_id}**: {b.strategy_name} | "
            f"**{mc.conservative_prob_ruin_pct:.1f}%** ({mc.prob_ruin_iid_pct:.1f}% / {mc.prob_ruin_block_pct:.1f}%) | "
            f"{mc.prob_halt_pct:.1f}% | ${mc.p10_12m_equity_usd:,.2f} | "
            f"**${mc.median_12m_equity_usd:,.2f}** ({mc.median_12m_return_pct:+.1f}%) | "
            f"**${mc.p90_12m_equity_usd:,.2f}** | "
            f"{mc.median_max_drawdown_pct:.1f}% / {mc.p95_max_drawdown_pct:.1f}% |"
        )

    if combos:
        lines.extend(
            [
                "",
                "---",
                "",
                "## 4. Fixed, Unoptimized Portfolio Combination Diagnostics (Core + Overlay)",
                "",
                "| Portfolio Blend | Description | WF Ending $ | WF CAGR | WF Max DD | WF Sharpe | "
                "HO CAGR | HO Max DD | MC Ruin | MC Med 12m $ | MC 90th-Pct $ |",
                "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for c in combos:
            lines.append(
                f"| **{c.name}** | {c.description} | ${c.wf_ending_equity:,.2f} | "
                f"**{c.wf_cagr_pct:+.1f}%** | {c.wf_max_dd_pct:.1f}% | {c.wf_sharpe:.2f} | "
                f"{c.ho_cagr_pct:+.1f}% | {c.ho_max_dd_pct:.1f}% | {c.mc_prob_ruin_pct:.1f}% | "
                f"${c.mc_median_12m_equity:,.2f} | ${c.mc_p90_12m_equity:,.2f} |"
            )

    lines.extend(["", "---", "", "## 5. Regime-by-Regime Folds & +/-15% Parameter Stability", ""])
    for b in bundles:
        lines.append(f"### Strategy {b.strategy_id}: {b.strategy_name} ({b.family})")
        lines.append(f"- **Locked Params (<=3):** `{json.dumps(b.locked_params)}`")
        lines.append(
            f"- **Parameter Sensitivity (+/-15%):** **{'PASS' if b.sensitivity.passed else 'FAIL'}** — "
            f"{b.sensitivity.reason}"
        )
        lines.append(
            f"- **WF 2x Stress CAGR:** `{b.wf_2x_stress_summary.cagr_pct:+.1f}%` "
            f"(`{b.wf_2x_stress_summary.expectancy_r:+.3f}R`) | "
            f"**WF {b.wf_alt_label} CAGR:** `{b.wf_alt_summary.cagr_pct:+.1f}%` | "
            f"**WF Days < $2,000:** `{b.wf_oos_summary.pct_days_below_reg_t_2000:.1f}%`"
        )
        lines.append("")
        lines.append("| Fold | Regime | Selected Params | Return | PF | Expectancy | Max DD | Trades |")
        lines.append("| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |")
        for f in b.folds:
            fs = f.oos_summary
            lines.append(
                f"| {f.fold_name} | {f.regime_label} | `{json.dumps(f.selected_params)}` | "
                f"{fs.total_return_pct:+.1f}% | {fs.profit_factor:.2f} | {fs.expectancy_r:+.3f}R | "
                f"{fs.max_drawdown_pct:.1f}% | {fs.num_trades} |"
            )
        lines.append("")
        lines.append("| Perturbed Param | Shift | Base -> Perturbed | Expectancy (R) | PF | CAGR |")
        lines.append("| :--- | :---: | :---: | ---: | ---: | ---: |")
        for c in b.sensitivity.cases:
            lines.append(
                f"| `{c.param_name}` | {c.direction} | `{c.base_value}` -> `{c.perturbed_value}` | "
                f"{c.expectancy_r:+.3f}R | {c.profit_factor:.2f} | {c.cagr_pct:+.1f}% |"
            )
        lines.append("")
        if b.promoted_strict:
            lines.append("- **Strict 2x SPY Verdict:** **PROMOTED**")
        else:
            lines.append("- **Strict 2x SPY Verdict:** **REJECTED** — Exact failure modes:")
            for fm in b.failure_modes:
                lines.append(f"  - {fm}")
        lines.append("")

    out_md.write_text("\n".join(lines), encoding="utf-8")
    return out_md, out_json
