#!/usr/bin/env python3
"""Run Round 2 research: 45-90 DTE options (D-F) and proven ETF strategies (G-J) + core blends."""

from __future__ import annotations

import logging

import pandas as pd

from options_sys.config import SystemConfig
from options_sys.data.market_data import build_feature_panel, fetch_or_load_raw_ohlcv
from options_sys.strategies.longer_dte import (
    LongerDteCreditSpreadStrategy,
    LongerDteMomentumOptionStrategy,
    PullbackDebitSpread60Strategy,
)
from options_sys.strategies.proven_etf import (
    DualMomentumRotationStrategy,
    RegimeLeveragedEtfStrategy,
    Rsi2MeanReversionStrategy,
    VolTargetedTrendStrategy,
    build_round2_panel,
)
from options_sys.validation.round2 import (
    Round2Bundle,
    build_portfolio_combos,
    evaluate_etf_strategy_r2,
    evaluate_option_strategy_r2,
    write_round2_report,
)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    cfg = SystemConfig()
    logging.info("Loading 10-year causal base panel + SSO/QLD/BIL...")
    base_panel = build_feature_panel(config=cfg)
    extra_raw = {
        sym: fetch_or_load_raw_ohlcv(sym, start_date="2016-01-01")
        for sym in ("SSO", "QLD", "BIL")
    }
    full_panel = build_round2_panel(base_panel, extra_raw)
    bil_df = full_panel["BIL"]

    bundles: list[Round2Bundle] = []

    option_candidates = [
        LongerDteCreditSpreadStrategy(),
        PullbackDebitSpread60Strategy(),
        LongerDteMomentumOptionStrategy(),
    ]
    for opt_strat in option_candidates:
        logging.info("Evaluating Options 45-90 DTE Strategy %s (%s)...", opt_strat.strategy_id, opt_strat.name)
        b = evaluate_option_strategy_r2(opt_strat, base_panel, cfg)
        bundles.append(b)
        logging.info(
            "Strategy %s -> WF CAGR=%+.1f%% (Alt=%+.1f%%, E=%+.3fR), HO CAGR=%+.1f%%, "
            "Sens=%s, MC Ruin=%.1f%%, Strict2x=%s, RiskAdj=%s",
            b.strategy_id,
            b.wf_oos_summary.cagr_pct,
            b.wf_alt_summary.cagr_pct,
            b.wf_oos_summary.expectancy_r,
            b.holdout_1x_summary.cagr_pct,
            "PASS" if b.sensitivity.passed else "FAIL",
            b.monte_carlo.conservative_prob_ruin_pct,
            b.promoted_strict,
            b.beats_spy_risk_adj,
        )

    etf_candidates = [
        DualMomentumRotationStrategy(),
        Rsi2MeanReversionStrategy(),
        VolTargetedTrendStrategy(),
        RegimeLeveragedEtfStrategy(),
    ]
    for etf_strat in etf_candidates:
        logging.info("Evaluating Proven ETF Strategy %s (%s)...", etf_strat.strategy_id, etf_strat.name)
        b = evaluate_etf_strategy_r2(etf_strat, full_panel, bil_df, cfg)
        bundles.append(b)
        logging.info(
            "Strategy %s -> WF CAGR=%+.1f%% (BIL=%+.1f%%, Sh=%.2f, DD=%.1f%%), HO CAGR=%+.1f%%, "
            "Sens=%s, MC Ruin=%.1f%%, Strict2x=%s, RiskAdj=%s",
            b.strategy_id,
            b.wf_oos_summary.cagr_pct,
            b.wf_alt_summary.cagr_pct,
            b.wf_oos_sharpe,
            b.wf_oos_summary.max_drawdown_pct,
            b.holdout_1x_summary.cagr_pct,
            "PASS" if b.sensitivity.passed else "FAIL",
            b.monte_carlo.conservative_prob_ruin_pct,
            b.promoted_strict,
            b.beats_spy_risk_adj,
        )

    bundle_map = {b.strategy_id: b for b in bundles}
    combos = build_portfolio_combos(bundle_map, bil_df, cfg)

    spy_df = base_panel["SPY"]
    latest_dt = spy_df.index.max()
    ho_start = (latest_dt - pd.DateOffset(months=cfg.promotion.blind_holdout_months)).normalize()
    dev_end = spy_df.index[spy_df.index < ho_start][-1]
    wf_start = pd.Timestamp("2019-01-01")
    wf_slice = spy_df.loc[(spy_df.index >= wf_start) & (spy_df.index <= dev_end)]
    ho_slice = spy_df.loc[(spy_df.index >= ho_start) & (spy_df.index <= latest_dt)]
    spy_wf_eq = (wf_slice["close"] / float(wf_slice["open"].iloc[0])) * cfg.risk.starting_equity
    spy_ho_eq = (ho_slice["close"] / float(ho_slice["open"].iloc[0])) * cfg.risk.starting_equity

    md_path, json_path = write_round2_report(bundles, combos, spy_wf_eq, spy_ho_eq, cfg)
    logging.info("Round 2 validation report written to %s", md_path)
    logging.info("Round 2 JSON results written to %s", json_path)


if __name__ == "__main__":
    main()
