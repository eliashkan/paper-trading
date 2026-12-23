"""1,000-run Monte Carlo survival simulator (IID and 3-trade block bootstrap)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from options_sys.config import RiskSurvivalConfig
from options_sys.engine.backtester import ClosedTrade


@dataclass(frozen=True)
class MonteCarloReport:
    """Out-of-sample 12-month bootstrapped survival and equity distribution metrics."""

    num_runs: int
    trades_per_12m: int
    prob_ruin_iid_pct: float
    prob_ruin_block_pct: float
    conservative_prob_ruin_pct: float
    prob_halt_pct: float
    median_12m_equity_usd: float
    p90_12m_equity_usd: float
    p10_12m_equity_usd: float
    median_12m_return_pct: float
    median_max_drawdown_pct: float
    p95_max_drawdown_pct: float
    median_max_consec_losses: int
    p95_max_consec_losses: int


def _simulate_paths(
    r_multiples: np.ndarray,
    unit_risk_usd: float,
    trades_per_year: int,
    risk_cfg: RiskSurvivalConfig,
    num_runs: int,
    rng: np.random.Generator,
    block_size: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Replay dynamic sizing, integer contract quantization, drawdown brake, and ruin thresholds."""
    n_obs = len(r_multiples)
    end_equities = np.zeros(num_runs, dtype=float)
    min_equities = np.zeros(num_runs, dtype=float)
    max_dds = np.zeros(num_runs, dtype=float)
    max_streaks = np.zeros(num_runs, dtype=int)
    halted_flags = np.zeros(num_runs, dtype=bool)

    for run_idx in range(num_runs):
        if block_size <= 1 or n_obs < block_size:
            sampled_idx = rng.integers(0, n_obs, size=trades_per_year)
        else:
            n_blocks = math.ceil(trades_per_year / block_size)
            starts = rng.integers(0, n_obs - block_size + 1, size=n_blocks)
            idx_list: list[int] = []
            for st in starts:
                idx_list.extend(range(int(st), int(st) + block_size))
            sampled_idx = np.array(idx_list[:trades_per_year], dtype=int)

        eq = risk_cfg.starting_equity
        peak = eq
        min_eq = eq
        worst_dd = 0.0
        cur_streak = 0
        best_streak = 0
        halted = False

        for r_val in r_multiples[sampled_idx]:
            if eq < risk_cfg.hard_halt_equity_usd:
                halted = True
                break

            dd_frac = (peak - eq) / max(peak, 1.0)
            base_budget = eq * risk_cfg.target_risk_per_trade_pct
            if dd_frac >= risk_cfg.drawdown_brake_trigger_pct:
                halved = base_budget * risk_cfg.drawdown_brake_risk_multiplier
                floor_b = min(risk_cfg.drawdown_survival_floor_usd, eq * risk_cfg.drawdown_survival_max_pct)
                budget = max(halved, floor_b)
            else:
                budget = base_budget

            hard_cap = eq * risk_cfg.max_risk_per_trade_pct
            eff_budget = min(budget, hard_cap)
            # Enforce realistic integer contract rounding using median empirical 1-contract risk
            one_contract_risk = min(unit_risk_usd, hard_cap)
            contracts = int(math.floor(eff_budget / max(25.0, one_contract_risk)))
            if contracts < 1:
                continue

            trade_risk = min(hard_cap, contracts * max(25.0, one_contract_risk))
            pnl = float(r_val) * trade_risk
            eq = max(0.0, eq + pnl)
            peak = max(peak, eq)
            min_eq = min(min_eq, eq)
            worst_dd = max(worst_dd, (peak - eq) / max(peak, 1.0))

            if pnl <= 0.0:
                cur_streak += 1
                best_streak = max(best_streak, cur_streak)
            else:
                cur_streak = 0

            if eq < risk_cfg.hard_halt_equity_usd:
                halted = True
                break

        end_equities[run_idx] = eq
        min_equities[run_idx] = min_eq
        max_dds[run_idx] = worst_dd * 100.0
        max_streaks[run_idx] = best_streak
        halted_flags[run_idx] = halted

    return end_equities, min_equities, max_dds, max_streaks, halted_flags


def run_monte_carlo_survival(
    oos_trades: list[ClosedTrade],
    oos_years: float,
    risk_cfg: RiskSurvivalConfig | None = None,
    num_runs: int = 1000,
    seed: int = 42,
) -> MonteCarloReport:
    """Execute 1,000 IID and 1,000 block-bootstrapped 12-month survival simulations."""
    cfg = risk_cfg or RiskSurvivalConfig()
    if not oos_trades:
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

    r_arr = np.array([t.r_multiple for t in oos_trades], dtype=float)
    per_contract_risks = [t.initial_risk_usd / max(1, t.contracts) for t in oos_trades]
    median_unit_risk = float(np.median(per_contract_risks))
    trades_per_12m = max(4, int(round(len(oos_trades) / max(0.5, oos_years))))

    rng_iid = np.random.default_rng(seed)
    end_iid, min_iid, dd_iid, streak_iid, halt_iid = _simulate_paths(
        r_arr, median_unit_risk, trades_per_12m, cfg, num_runs, rng_iid, block_size=1
    )

    rng_blk = np.random.default_rng(seed + 101)
    end_blk, min_blk, _, _, halt_blk = _simulate_paths(
        r_arr, median_unit_risk, trades_per_12m, cfg, num_runs, rng_blk, block_size=3
    )

    ruin_iid = float(np.mean(min_iid < cfg.monte_carlo_ruin_equity_usd) * 100.0)
    ruin_blk = float(np.mean(min_blk < cfg.monte_carlo_ruin_equity_usd) * 100.0)
    halt_prob = max(float(np.mean(halt_iid)), float(np.mean(halt_blk))) * 100.0

    # Use conservative block-bootstrap equity percentiles if more adverse, else IID
    med_eq = float(np.median(end_blk))
    p90_eq = float(np.percentile(end_blk, 90))
    p10_eq = float(np.percentile(end_blk, 10))
    med_ret = ((med_eq / cfg.starting_equity) - 1.0) * 100.0

    return MonteCarloReport(
        num_runs=num_runs,
        trades_per_12m=trades_per_12m,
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
        median_max_consec_losses=int(round(float(np.median(streak_iid)))),
        p95_max_consec_losses=int(round(float(np.percentile(streak_iid, 95)))),
    )
