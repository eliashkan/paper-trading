"""Multi-regime walk-forward validation, +/-15% perturbation check, and sealed 18m blind holdout."""

from __future__ import annotations

import math
from dataclasses import dataclass

import pandas as pd

from options_sys.config import SystemConfig
from options_sys.engine.backtester import BacktestResult, ClosedTrade, PortfolioBacktester
from options_sys.engine.friction import FrictionModel
from options_sys.strategies.base import OptionStrategy
from options_sys.validation.metrics import (
    PerformanceSummary,
    summarize_backtest,
    summarize_spy_buy_and_hold,
)
from options_sys.validation.monte_carlo import MonteCarloReport, run_monte_carlo_survival


@dataclass(frozen=True)
class RegimeFoldResult:
    """Out-of-sample performance for a single historical market regime fold."""

    fold_name: str
    regime_label: str
    train_start: str
    train_end: str
    test_start: str
    test_end: str
    selected_params: dict[str, float | int]
    oos_summary: PerformanceSummary


@dataclass(frozen=True)
class PerturbationCase:
    """Result of perturbing one frozen parameter by -15% or +15%."""

    param_name: str
    direction: str
    base_value: float | int
    perturbed_value: float | int
    expectancy_r: float
    profit_factor: float
    cagr_pct: float


@dataclass(frozen=True)
class SensitivityReport:
    """Parameter stability assessment under +/- 15% perturbation."""

    passed: bool
    reason: str
    base_expectancy_r: float
    base_profit_factor: float
    cases: list[PerturbationCase]


@dataclass(frozen=True)
class StrategyValidationBundle:
    """Complete out-of-sample, holdout, stress-test, Monte Carlo, and gate verdict for a strategy."""

    strategy_id: str
    strategy_name: str
    requires_level_3: bool
    locked_params: dict[str, float | int]
    folds: list[RegimeFoldResult]
    wf_oos_summary: PerformanceSummary
    wf_spy_summary: PerformanceSummary
    holdout_1x_summary: PerformanceSummary
    holdout_2x_stress_summary: PerformanceSummary
    holdout_alpaca_fee_summary: PerformanceSummary
    holdout_etf_only_summary: PerformanceSummary
    holdout_spy_summary: PerformanceSummary
    wf_2x_stress_summary: PerformanceSummary
    wf_alpaca_fee_summary: PerformanceSummary
    wf_etf_only_summary: PerformanceSummary
    sensitivity: SensitivityReport
    monte_carlo: MonteCarloReport
    promoted: bool
    failure_modes: list[str]


def _objective_score(summary: PerformanceSummary) -> float:
    """Risk-adjusted training objective penalizing low sample count, drawdowns, and ruin."""
    if summary.num_trades < 12 or summary.halted_due_to_ruin:
        return -999.0 + summary.expectancy_r
    dd_penalty = 0.65 * (summary.max_drawdown_pct / 100.0)
    return summary.expectancy_r * math.sqrt(summary.num_trades) - dd_penalty


def _perturb_value(val: float | int, factor: float) -> float | int:
    if isinstance(val, int):
        delta = max(1, int(round(abs(val) * abs(factor - 1.0))))
        return max(2, val + delta if factor > 1.0 else val - delta)
    return round(float(val) * factor, 4)


class ValidationPipeline:
    """Executes sealed multi-regime walk-forward, perturbation, stress, and Monte Carlo checks."""

    def __init__(self, config: SystemConfig | None = None) -> None:
        self.cfg = config or SystemConfig()
        self._evaluated_holdout_ids: set[str] = set()

    def _select_best_params(
        self,
        strategy: OptionStrategy,
        panel: dict[str, pd.DataFrame],
        train_start: pd.Timestamp,
        train_end: pd.Timestamp,
        bt: PortfolioBacktester,
    ) -> dict[str, float | int]:
        best_params = strategy.tunable_params()
        best_score = -1e9
        for cand in strategy.param_grid():
            inst = strategy.with_params(**cand)
            res = bt.run(inst, panel, train_start, train_end)
            summ = summarize_backtest(res)
            score = _objective_score(summ)
            if score > best_score:
                best_score = score
                best_params = cand
        return best_params

    def _run_sensitivity_check(
        self,
        locked_strategy: OptionStrategy,
        panel: dict[str, pd.DataFrame],
        eval_start: pd.Timestamp,
        eval_end: pd.Timestamp,
        bt: PortfolioBacktester,
    ) -> SensitivityReport:
        base_res = bt.run(locked_strategy, panel, eval_start, eval_end)
        base_sum = summarize_backtest(base_res)
        cases: list[PerturbationCase] = []

        for p_name, base_val in locked_strategy.tunable_params().items():
            for label, mult in (("-15%", 0.85), ("+15%", 1.15)):
                new_val = _perturb_value(base_val, mult)
                pert_strat = locked_strategy.with_params(**{p_name: new_val})
                p_res = bt.run(pert_strat, panel, eval_start, eval_end)
                p_sum = summarize_backtest(p_res)
                cases.append(
                    PerturbationCase(
                        param_name=p_name,
                        direction=label,
                        base_value=base_val,
                        perturbed_value=new_val,
                        expectancy_r=p_sum.expectancy_r,
                        profit_factor=p_sum.profit_factor,
                        cagr_pct=p_sum.cagr_pct,
                    )
                )

        if base_sum.expectancy_r <= 0.0:
            return SensitivityReport(
                passed=False,
                reason="Baseline pre-holdout expectancy is non-positive.",
                base_expectancy_r=base_sum.expectancy_r,
                base_profit_factor=base_sum.profit_factor,
                cases=cases,
            )

        min_pf_allowed = base_sum.profit_factor * (1.0 - self.cfg.promotion.max_sensitivity_pf_drop_pct)
        for c in cases:
            if c.expectancy_r < 0.0:
                return SensitivityReport(
                    passed=False,
                    reason=(
                        f"Fragile parameter peak: {c.param_name} ({c.direction} -> {c.perturbed_value}) "
                        f"flipped expectancy negative ({c.expectancy_r:.3f}R)."
                    ),
                    base_expectancy_r=base_sum.expectancy_r,
                    base_profit_factor=base_sum.profit_factor,
                    cases=cases,
                )
            if c.profit_factor < min_pf_allowed:
                return SensitivityReport(
                    passed=False,
                    reason=(
                        f"Fragile parameter peak: {c.param_name} ({c.direction}) dropped PF from "
                        f"{base_sum.profit_factor:.2f} to {c.profit_factor:.2f} (>40% drop)."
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

    def evaluate_strategy(
        self,
        strategy: OptionStrategy,
        panel: dict[str, pd.DataFrame],
    ) -> StrategyValidationBundle:
        """Run full walk-forward, sensitivity, single-shot 18m holdout, stress tests, and MC ruin."""
        if strategy.strategy_id in self._evaluated_holdout_ids:
            raise RuntimeError(
                f"Blind holdout already evaluated once for Strategy {strategy.strategy_id}!"
            )

        spy_df = panel["SPY"]
        latest_dt = spy_df.index.max()
        holdout_start = (latest_dt - pd.DateOffset(months=self.cfg.promotion.blind_holdout_months)).normalize()
        dev_dates = spy_df.index[spy_df.index < holdout_start]
        dev_end = dev_dates[-1]

        # Strictly seal development panel against any accidental holdout access during tuning
        sealed_dev_panel = {sym: df.loc[df.index <= dev_end] for sym, df in panel.items()}

        bt_1x = PortfolioBacktester(
            self.cfg,
            FrictionModel(self.cfg.friction, self.cfg.liquidity, stress_factor=1.0, use_alpaca_reg_fees=False),
        )
        bt_2x = PortfolioBacktester(
            self.cfg,
            FrictionModel(
                self.cfg.friction,
                self.cfg.liquidity,
                stress_factor=self.cfg.friction.stress_multiplier,
                use_alpaca_reg_fees=False,
            ),
        )
        bt_alpaca = PortfolioBacktester(
            self.cfg,
            FrictionModel(self.cfg.friction, self.cfg.liquidity, stress_factor=1.0, use_alpaca_reg_fees=True),
        )

        fold_specs = [
            (
                "Fold 1",
                "Late Bull + 2020 COVID High-Vol Crash",
                pd.Timestamp("2017-01-01"),
                pd.Timestamp("2018-12-31"),
                pd.Timestamp("2019-01-01"),
                pd.Timestamp("2020-12-31"),
            ),
            (
                "Fold 2",
                "2021 Low-Vol Trending Bull",
                pd.Timestamp("2017-01-01"),
                pd.Timestamp("2020-12-31"),
                pd.Timestamp("2021-01-01"),
                pd.Timestamp("2021-12-31"),
            ),
            (
                "Fold 3",
                "2022 Inflationary Bear Market",
                pd.Timestamp("2018-01-01"),
                pd.Timestamp("2021-12-31"),
                pd.Timestamp("2022-01-01"),
                pd.Timestamp("2022-12-31"),
            ),
            (
                "Fold 4",
                "2023-2025H1 Choppy & AI-Led Bull",
                pd.Timestamp("2019-01-01"),
                pd.Timestamp("2022-12-31"),
                pd.Timestamp("2023-01-01"),
                dev_end,
            ),
        ]

        folds: list[RegimeFoldResult] = []
        stitched_oos_trades: list[ClosedTrade] = []
        stitched_eq_parts: list[pd.Series] = []
        running_capital = self.cfg.risk.starting_equity
        stitched_halted = False
        stitched_days_below_2000 = 0

        for f_name, regime_lbl, tr_s, tr_e, te_s, te_e in fold_specs:
            chosen = self._select_best_params(strategy, sealed_dev_panel, tr_s, tr_e, bt_1x)
            fold_strat = strategy.with_params(**chosen)

            # Standalone fold run (from $2,500) for clean regime comparison
            standalone_res = bt_1x.run(fold_strat, sealed_dev_panel, te_s, te_e)
            folds.append(
                RegimeFoldResult(
                    fold_name=f_name,
                    regime_label=regime_lbl,
                    train_start=str(tr_s.date()),
                    train_end=str(tr_e.date()),
                    test_start=str(te_s.date()),
                    test_end=str(te_e.date()),
                    selected_params=chosen,
                    oos_summary=summarize_backtest(standalone_res, label=f"{f_name} ({regime_lbl})"),
                )
            )

            # Continuous compounding OOS chain carrying running_capital across folds
            if not stitched_halted:
                chain_cfg = self.cfg.model_copy(deep=True)
                chain_cfg.risk.starting_equity = running_capital
                chain_bt = PortfolioBacktester(chain_cfg, bt_1x.friction)
                chain_res = chain_bt.run(fold_strat, sealed_dev_panel, te_s, te_e)
                stitched_oos_trades.extend(chain_res.trades)
                stitched_eq_parts.append(chain_res.equity_curve)
                running_capital = chain_res.ending_equity
                stitched_days_below_2000 += chain_res.days_below_reg_t_2000
                if chain_res.halted_due_to_ruin:
                    stitched_halted = True

        stitched_curve = pd.concat(stitched_eq_parts).sort_index()
        stitched_curve = stitched_curve[~stitched_curve.index.duplicated(keep="last")]
        wf_start = pd.Timestamp("2019-01-01")
        stitched_bt_result = BacktestResult(
            strategy_id=strategy.strategy_id,
            strategy_name=strategy.name,
            params=folds[-1].selected_params,
            start_date=stitched_curve.index[0],
            end_date=stitched_curve.index[-1],
            starting_equity=self.cfg.risk.starting_equity,
            ending_equity=running_capital,
            trades=stitched_oos_trades,
            equity_curve=stitched_curve,
            halted_due_to_ruin=stitched_halted,
            days_below_reg_t_2000=stitched_days_below_2000,
        )
        wf_oos_summary = summarize_backtest(
            stitched_bt_result,
            label=f"Strategy {strategy.strategy_id} Walk-Forward OOS (1x)",
        )
        wf_spy_summary = summarize_spy_buy_and_hold(
            spy_df, wf_start, dev_end, self.cfg.risk.starting_equity
        )

        # Lock final production parameter set strictly on pre-holdout window [2021-01-01, dev_end]
        locked_params = self._select_best_params(
            strategy, sealed_dev_panel, pd.Timestamp("2021-01-01"), dev_end, bt_1x
        )
        locked_strat = strategy.with_params(**locked_params)

        # Sensitivity & friction diagnostics on pre-holdout window
        sensitivity = self._run_sensitivity_check(locked_strat, sealed_dev_panel, wf_start, dev_end, bt_1x)
        wf_2x_summary = summarize_backtest(
            bt_2x.run(locked_strat, sealed_dev_panel, wf_start, dev_end),
            label=f"Strategy {strategy.strategy_id} Pre-Holdout (2x Stress)",
        )
        wf_alpaca_summary = summarize_backtest(
            bt_alpaca.run(locked_strat, sealed_dev_panel, wf_start, dev_end),
            label=f"Strategy {strategy.strategy_id} Pre-Holdout (Alpaca $0.05 Fee)",
        )
        wf_etf_summary = summarize_backtest(
            bt_1x.run(locked_strat, sealed_dev_panel, wf_start, dev_end, etf_only=True),
            label=f"Strategy {strategy.strategy_id} Pre-Holdout (ETF-Only)",
        )

        # SINGLE-SHOT UNTOUCHED 18-MONTH BLIND HOLDOUT EVALUATION
        self._evaluated_holdout_ids.add(strategy.strategy_id)
        holdout_1x_res = bt_1x.run(locked_strat, panel, holdout_start, latest_dt)
        holdout_2x_res = bt_2x.run(locked_strat, panel, holdout_start, latest_dt)
        holdout_alp_res = bt_alpaca.run(locked_strat, panel, holdout_start, latest_dt)
        holdout_etf_res = bt_1x.run(locked_strat, panel, holdout_start, latest_dt, etf_only=True)

        holdout_1x_sum = summarize_backtest(
            holdout_1x_res, label=f"Strategy {strategy.strategy_id} 18m Blind Holdout (1x)"
        )
        holdout_2x_sum = summarize_backtest(
            holdout_2x_res, label=f"Strategy {strategy.strategy_id} 18m Blind Holdout (2x Stress)"
        )
        holdout_alp_sum = summarize_backtest(
            holdout_alp_res, label=f"Strategy {strategy.strategy_id} 18m Blind Holdout (Alpaca Fee)"
        )
        holdout_etf_sum = summarize_backtest(
            holdout_etf_res, label=f"Strategy {strategy.strategy_id} 18m Blind Holdout (ETF-Only)"
        )
        holdout_spy_sum = summarize_spy_buy_and_hold(
            spy_df, holdout_start, latest_dt, self.cfg.risk.starting_equity
        )

        # 1,000-Run Monte Carlo Survival Simulation across all strictly Out-of-Sample trades
        all_oos_trades = list(stitched_oos_trades) + list(holdout_1x_res.trades)
        total_oos_years = max(
            1.0,
            float((latest_dt - stitched_curve.index[0]).days) / 365.25,
        )
        mc_report = run_monte_carlo_survival(
            oos_trades=all_oos_trades,
            oos_years=total_oos_years,
            risk_cfg=self.cfg.risk,
            num_runs=self.cfg.promotion.monte_carlo_runs,
        )

        promoted, failure_modes = self._evaluate_promotion_gate(
            wf_oos=wf_oos_summary,
            wf_spy=wf_spy_summary,
            holdout_1x=holdout_1x_sum,
            holdout_alp=holdout_alp_sum,
            holdout_spy=holdout_spy_sum,
            sensitivity=sensitivity,
            mc=mc_report,
        )

        return StrategyValidationBundle(
            strategy_id=strategy.strategy_id,
            strategy_name=strategy.name,
            requires_level_3=strategy.requires_level_3,
            locked_params=locked_params,
            folds=folds,
            wf_oos_summary=wf_oos_summary,
            wf_spy_summary=wf_spy_summary,
            holdout_1x_summary=holdout_1x_sum,
            holdout_2x_stress_summary=holdout_2x_sum,
            holdout_alpaca_fee_summary=holdout_alp_sum,
            holdout_etf_only_summary=holdout_etf_sum,
            holdout_spy_summary=holdout_spy_sum,
            wf_2x_stress_summary=wf_2x_summary,
            wf_alpaca_fee_summary=wf_alpaca_summary,
            wf_etf_only_summary=wf_etf_summary,
            sensitivity=sensitivity,
            monte_carlo=mc_report,
            promoted=promoted,
            failure_modes=failure_modes,
        )

    def _evaluate_promotion_gate(
        self,
        wf_oos: PerformanceSummary,
        wf_spy: PerformanceSummary,
        holdout_1x: PerformanceSummary,
        holdout_alp: PerformanceSummary,
        holdout_spy: PerformanceSummary,
        sensitivity: SensitivityReport,
        mc: MonteCarloReport,
    ) -> tuple[bool, list[str]]:
        """Enforce hard quantitative promotion gate without loosening standards."""
        failures: list[str] = []
        gate = self.cfg.promotion

        if wf_oos.expectancy_r <= gate.min_expectancy_r:
            if wf_oos.win_rate_pct >= 65.0 and holdout_alp.expectancy_r > wf_oos.expectancy_r:
                failures.append(
                    f"SPREAD_AND_FEE_DRAG: Walk-Forward OOS expectancy is {wf_oos.expectancy_r:.3f}R "
                    f"despite {wf_oos.win_rate_pct:.1f}% win rate (${wf_oos.total_fees_usd:.0f} fee drag + "
                    "2-leg bid-ask crossing erodes capped credit/spread gains)."
                )
            else:
                failures.append(
                    f"THETA_AND_STOP_BLEED_OOS: Walk-Forward OOS net expectancy is non-positive "
                    f"({wf_oos.expectancy_r:.3f}R, PF={wf_oos.profit_factor:.2f})."
                )

        if holdout_1x.expectancy_r <= gate.min_expectancy_r:
            if holdout_alp.expectancy_r > 0.0:
                failures.append(
                    f"FEE_DRAG_ON_BLIND_HOLDOUT: Holdout is positive under Alpaca $0.05 reg fees "
                    f"({holdout_alp.expectancy_r:.3f}R) but negative under $0.65 retail fee drag "
                    f"({holdout_1x.expectancy_r:.3f}R)."
                )
            else:
                failures.append(
                    f"NEGATIVE_BLIND_HOLDOUT_EXPECTANCY: Untouched 18m holdout expectancy is "
                    f"{holdout_1x.expectancy_r:.3f}R (PF={holdout_1x.profit_factor:.2f})."
                )

        if not sensitivity.passed:
            failures.append(f"PARAMETER_FRAGILITY: {sensitivity.reason}")

        max_ruin_pct = gate.max_probability_of_ruin * 100.0
        ruin_floor = self.cfg.risk.monte_carlo_ruin_equity_usd
        if mc.conservative_prob_ruin_pct >= max_ruin_pct:
            failures.append(
                f"EXCESS_RISK_OF_RUIN: Monte Carlo Probability of Ruin (<${ruin_floor:.0f}) "
                f"is {mc.conservative_prob_ruin_pct:.1f}% (>= {max_ruin_pct:.1f}% ceiling)."
            )

        spy_wf_hurdle = max(10.0, gate.min_spy_return_multiple * wf_spy.cagr_pct)
        spy_ho_hurdle = max(10.0, gate.min_spy_return_multiple * max(0.0, holdout_spy.cagr_pct))
        clears_wf_upside = wf_oos.cagr_pct >= spy_wf_hurdle
        clears_ho_upside = holdout_1x.cagr_pct >= spy_ho_hurdle
        clears_mc_upside = mc.median_12m_return_pct >= spy_wf_hurdle

        if not (clears_wf_upside or (clears_ho_upside and clears_mc_upside)):
            failures.append(
                f"INSUFFICIENT_ASYMMETRIC_UPSIDE: Strategy CAGR (WF OOS {wf_oos.cagr_pct:.1f}%, "
                f"Holdout {holdout_1x.cagr_pct:.1f}%, MC Median 12m {mc.median_12m_return_pct:.1f}%) "
                f"did not achieve >2x SPY CAGR ({wf_spy.cagr_pct:.1f}% WF / {holdout_spy.cagr_pct:.1f}% Holdout)."
            )

        return (len(failures) == 0), failures
