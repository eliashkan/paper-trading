#!/usr/bin/env python3
"""End-to-end options research, walk-forward validation, Monte Carlo, and promotion report CLI."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from options_sys.config import DATA_DIR, SystemConfig
from options_sys.data.alpaca_probe import probe_alpaca_options
from options_sys.data.market_data import build_feature_panel
from options_sys.strategies.high_iv_credit import HighIvCreditSpreadStrategy
from options_sys.strategies.momentum_long_opt import MomentumLongOptionStrategy
from options_sys.strategies.vol_squeeze_debit import VolSqueezeDebitStrategy
from options_sys.validation.report import write_validation_outputs
from options_sys.validation.walk_forward import ValidationPipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run defined-risk US options walk-forward validation and Monte Carlo risk-of-ruin."
    )
    parser.add_argument(
        "--probe-alpaca",
        action="store_true",
        help="Probe live Alpaca OptionHistoricalDataClient and save calibration_summary.json.",
    )
    parser.add_argument(
        "--refresh-data",
        action="store_true",
        help="Force fresh download of 10-year daily OHLCV, VIX, and IRX market data.",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = parse_args()
    cfg = SystemConfig()

    cal_path: Path = DATA_DIR / "calibration_summary.json"
    if args.probe_alpaca or not cal_path.exists():
        logging.info("Probing Alpaca options historical coverage and account level...")
        probe_summary = probe_alpaca_options(output_path=cal_path)
    else:
        probe_summary = json.loads(cal_path.read_text(encoding="utf-8"))

    logging.info("Building 10-year causal feature panel across %d symbols...", len(cfg.universe))
    panel = build_feature_panel(config=cfg, refresh=args.refresh_data)

    pipeline = ValidationPipeline(config=cfg)
    candidates = [
        VolSqueezeDebitStrategy(),
        MomentumLongOptionStrategy(),
        HighIvCreditSpreadStrategy(),
    ]

    bundles = []
    for strat in candidates:
        logging.info("Validating Strategy %s (%s)...", strat.strategy_id, strat.name)
        bundle = pipeline.evaluate_strategy(strat, panel)
        bundles.append(bundle)
        logging.info(
            "Strategy %s -> WF OOS Expectancy=%+.3fR (CAGR=%+.1f%%), "
            "Holdout Expectancy=%+.3fR (CAGR=%+.1f%%), MC Ruin=%.1f%%, Promoted=%s",
            bundle.strategy_id,
            bundle.wf_oos_summary.expectancy_r,
            bundle.wf_oos_summary.cagr_pct,
            bundle.holdout_1x_summary.expectancy_r,
            bundle.holdout_1x_summary.cagr_pct,
            bundle.monte_carlo.conservative_prob_ruin_pct,
            bundle.promoted,
        )

    md_path, json_path = write_validation_outputs(bundles, probe_summary, config=cfg)
    logging.info("Validation report written to %s", md_path)
    logging.info("Promotion decision gate written to %s", json_path)


if __name__ == "__main__":
    main()
