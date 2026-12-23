"""Generate `options_validation_report.md` and machine-readable `data/promotion_decision.json`."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from options_sys.config import DATA_DIR, PROJECT_ROOT, SystemConfig
from options_sys.validation.metrics import PerformanceSummary
from options_sys.validation.walk_forward import StrategyValidationBundle


def _fmt_row(s: PerformanceSummary, ruin_str: str = "N/A", verdict: str = "BENCHMARK") -> str:
    return (
        f"| {s.label} | ${s.ending_equity:,.2f} | {s.total_return_pct:+.1f}% | "
        f"{s.cagr_pct:+.1f}% | {s.profit_factor:.2f} | {s.expectancy_r:+.3f}R | "
        f"{s.max_drawdown_pct:.1f}% | {s.win_rate_pct:.1f}% | {s.win_loss_ratio:.2f} | "
        f"{s.num_trades} | {ruin_str} | **{verdict}** |"
    )


def write_validation_outputs(
    bundles: list[StrategyValidationBundle],
    probe_summary: dict[str, object],
    config: SystemConfig | None = None,
    report_path: Path | None = None,
    decision_path: Path | None = None,
) -> tuple[Path, Path]:
    """Render comprehensive markdown report and JSON promotion gate lock."""
    cfg = config or SystemConfig()
    out_md = report_path or (PROJECT_ROOT / "options_validation_report.md")
    out_json = decision_path or (DATA_DIR / "promotion_decision.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)

    promoted_ids = [b.strategy_id for b in bundles if b.promoted]
    now_iso = datetime.now(tz=UTC).strftime("%Y-%m-%d %H:%M:%S UTC")

    decision_payload = {
        "generated_at_utc": now_iso,
        "starting_equity_usd": cfg.risk.starting_equity,
        "backtest_mode": "SYNTHETIC_BLACK_SCHOLES_APPROXIMATION",
        "any_promoted": bool(promoted_ids),
        "promoted_strategies": promoted_ids,
        "strategies": {
            b.strategy_id: {
                "name": b.strategy_name,
                "requires_level_3": b.requires_level_3,
                "promoted": b.promoted,
                "locked_params": b.locked_params,
                "wf_oos_cagr_pct": b.wf_oos_summary.cagr_pct,
                "wf_oos_expectancy_r": b.wf_oos_summary.expectancy_r,
                "holdout_cagr_pct": b.holdout_1x_summary.cagr_pct,
                "holdout_expectancy_r": b.holdout_1x_summary.expectancy_r,
                "mc_prob_ruin_pct": b.monte_carlo.conservative_prob_ruin_pct,
                "mc_median_12m_equity_usd": b.monte_carlo.median_12m_equity_usd,
                "mc_p90_12m_equity_usd": b.monte_carlo.p90_12m_equity_usd,
                "failure_modes": b.failure_modes,
            }
            for b in bundles
        },
    }
    out_json.write_text(json.dumps(decision_payload, indent=2), encoding="utf-8")

    overall_verdict = (
        f"PROMOTED: {', '.join(promoted_ids)}"
        if promoted_ids
        else "NO STRATEGY PROMOTED (0 / 3 PASSED HARD GATE)"
    )
    ho_spy = bundles[0].holdout_spy_summary

    lines: list[str] = [
        "# US Options Small-Account ($2,500) Quantitative Validation & Risk-of-Ruin Report",
        "",
        f"- **Generated:** `{now_iso}`",
        f"- **Starting Hard Capital:** `${cfg.risk.starting_equity:,.2f} USD` "
        "(strict integer contract sizing; zero fractional options; zero naked short legs)",
        "- **Pricing & Data Transparency Notice:** **SYNTHETIC BLACK-SCHOLES SCREENING APPROXIMATION** "
        "(Not OPRA Ground Truth). Alpaca historical option bars start in Feb 2024 (~2.8 years) and free tier "
        f"uses the `{probe_summary.get('active_options_feed', 'indicative')}` feed "
        f"(Account Level: `{probe_summary.get('options_approved_level', 'N/A')}`). "
        "Multi-regime validation uses 10+ years of split/dividend-adjusted daily OHLCV (`2016-2026`), "
        "`^VIX`-anchored Variance Risk Premium, log-moneyness volatility skew, overnight gap-through "
        "stop repricing, and mandatory 2-DTE exits.",
        f"- **Brutal Friction Model (1x Base):** Entry pays `mid + 40% of spread`, exit sells `mid - 40% of spread`, "
        f"plus `${cfg.friction.fee_per_contract_usd:.2f}/contract` per leg fill "
        f"(2x Stress Test = `mid +/- 80% of spread` + `${cfg.friction.fee_per_contract_usd * 2:.2f}/contract`; "
        f"Alpaca Regulatory Fee Diagnostic = `${cfg.friction.alpaca_reg_fee_per_contract_usd:.2f}/contract`).",
        f"- **Overall Promotion Gate Verdict:** **{overall_verdict}**",
        "",
        "---",
        "",
        "## 1. Walk-Forward Out-of-Sample Summary (`"
        f"{bundles[0].wf_spy_summary.start_date}` to `{bundles[0].wf_spy_summary.end_date}`)",
        "",
        "| Strategy / Benchmark | Ending Equity ($2,500) | Total Return | CAGR | Profit Factor | "
        "Expectancy (R) | Max DD | Win Rate | Avg Win/Loss | Trades | MC Ruin (<$700) | Gate Verdict |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
        _fmt_row(bundles[0].wf_spy_summary),
    ]

    for b in bundles:
        verdict = "PROMOTE" if b.promoted else "REJECT"
        lines.append(
            _fmt_row(
                b.wf_oos_summary,
                ruin_str=f"{b.monte_carlo.conservative_prob_ruin_pct:.1f}%",
                verdict=verdict,
            )
        )

    lines.extend(
        [
            "",
            "## 2. Untouched 18-Month Blind Holdout Evaluated ONCE (`"
            f"{ho_spy.start_date}` to `{ho_spy.end_date}`)",
            "",
            "| Strategy / Benchmark | Ending Equity ($2,500) | Total Return | CAGR | Profit Factor | "
            "Expectancy (R) | Max DD | Win Rate | Avg Win/Loss | Trades | MC Ruin (<$700) | Gate Verdict |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
            _fmt_row(ho_spy),
        ]
    )
    for b in bundles:
        verdict = "PROMOTE" if b.promoted else "REJECT"
        lines.append(
            _fmt_row(
                b.holdout_1x_summary,
                ruin_str=f"{b.monte_carlo.conservative_prob_ruin_pct:.1f}%",
                verdict=verdict,
            )
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 3. Monte Carlo 12-Month Survival Simulation (1,000 IID & Block-Bootstrapped Runs)",
            "",
            "| Strategy | Annualized OOS Trades | Prob of Ruin (<$700) [Conservative / IID / Block] | "
            "Prob of Halt (<$900) | 10th-Pct Equity | Median 12m Equity (Return) | 90th-Pct Equity | "
            "Max Consec Losses (Med / 95th) |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for b in bundles:
        mc = b.monte_carlo
        lines.append(
            f"| Strategy {b.strategy_id}: {b.strategy_name} | {mc.trades_per_12m} | "
            f"**{mc.conservative_prob_ruin_pct:.1f}%** ({mc.prob_ruin_iid_pct:.1f}% / {mc.prob_ruin_block_pct:.1f}%) | "
            f"{mc.prob_halt_pct:.1f}% | ${mc.p10_12m_equity_usd:,.2f} | "
            f"**${mc.median_12m_equity_usd:,.2f}** ({mc.median_12m_return_pct:+.1f}%) | "
            f"**${mc.p90_12m_equity_usd:,.2f}** | "
            f"{mc.median_max_consec_losses} / {mc.p95_max_consec_losses} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 4. Friction Stress Tests, Fee Attribution & ETF-Only Breakdown",
            "",
            "| Strategy | Window | 1x Base ($0.65/leg) | 2x Brutal Stress ($1.30/leg) | "
            "Alpaca Actual Fee ($0.05/leg) | ETF-Only Universe (1x) | Days < $2,000 Reg T Floor |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for b in bundles:
        wf_win = f"`{b.wf_oos_summary.start_date}`..`{b.wf_oos_summary.end_date}`"
        ho_win = f"`{b.holdout_1x_summary.start_date}`..`{b.holdout_1x_summary.end_date}`"
        lines.append(
            f"| Strategy {b.strategy_id} | Pre-Holdout ({wf_win}) | "
            f"{b.wf_oos_summary.expectancy_r:+.3f}R (CAGR {b.wf_oos_summary.cagr_pct:+.1f}%) | "
            f"{b.wf_2x_stress_summary.expectancy_r:+.3f}R (CAGR {b.wf_2x_stress_summary.cagr_pct:+.1f}%) | "
            f"{b.wf_alpaca_fee_summary.expectancy_r:+.3f}R (CAGR {b.wf_alpaca_fee_summary.cagr_pct:+.1f}%) | "
            f"{b.wf_etf_only_summary.expectancy_r:+.3f}R (CAGR {b.wf_etf_only_summary.cagr_pct:+.1f}%) | "
            f"{b.wf_oos_summary.pct_days_below_reg_t_2000:.1f}% |"
        )
        lines.append(
            f"| Strategy {b.strategy_id} | 18m Holdout ({ho_win}) | "
            f"{b.holdout_1x_summary.expectancy_r:+.3f}R (CAGR {b.holdout_1x_summary.cagr_pct:+.1f}%) | "
            f"{b.holdout_2x_stress_summary.expectancy_r:+.3f}R (CAGR {b.holdout_2x_stress_summary.cagr_pct:+.1f}%) | "
            f"{b.holdout_alpaca_fee_summary.expectancy_r:+.3f}R (CAGR {b.holdout_alpaca_fee_summary.cagr_pct:+.1f}%) | "
            f"{b.holdout_etf_only_summary.expectancy_r:+.3f}R (CAGR {b.holdout_etf_only_summary.cagr_pct:+.1f}%) | "
            f"{b.holdout_1x_summary.pct_days_below_reg_t_2000:.1f}% |"
        )

    lines.extend(["", "---", "", "## 5. Walk-Forward Regime Breakdown & Parameter Stability (+/-15%)", ""])
    for b in bundles:
        lines.append(f"### Strategy {b.strategy_id}: {b.strategy_name}")
        lines.append(f"- **Locked Pre-Holdout Parameters (<=3):** `{json.dumps(b.locked_params)}`")
        lines.append(
            f"- **Parameter Sensitivity (+/-15%):** **{'PASS' if b.sensitivity.passed else 'FAIL'}** — "
            f"{b.sensitivity.reason}"
        )
        lines.append(
            f"- **Holdout Exit Reason Distribution:** `{json.dumps(b.holdout_1x_summary.exit_reason_counts)}`"
        )
        lines.append("")
        lines.append(
            "| Fold | Market Regime | Test Window | Selected Params | Return | PF | Expectancy | Max DD | Trades |"
        )
        lines.append("| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |")
        for f in b.folds:
            fs = f.oos_summary
            lines.append(
                f"| {f.fold_name} | {f.regime_label} | `{f.test_start}`..`{f.test_end}` | "
                f"`{json.dumps(f.selected_params)}` | {fs.total_return_pct:+.1f}% | "
                f"{fs.profit_factor:.2f} | {fs.expectancy_r:+.3f}R | {fs.max_drawdown_pct:.1f}% | {fs.num_trades} |"
            )
        lines.append("")
        lines.append("| Perturbed Param | Shift | Base -> Perturbed | Expectancy (R) | Profit Factor | CAGR |")
        lines.append("| :--- | :---: | :---: | ---: | ---: | ---: |")
        for c in b.sensitivity.cases:
            lines.append(
                f"| `{c.param_name}` | {c.direction} | `{c.base_value}` -> `{c.perturbed_value}` | "
                f"{c.expectancy_r:+.3f}R | {c.profit_factor:.2f} | {c.cagr_pct:+.1f}% |"
            )
        lines.append("")
        if b.promoted:
            lines.append("- **Promotion Verdict:** **PROMOTED TO PAPER TRADING** (cleared all hard gates).")
        else:
            lines.append("- **Promotion Verdict:** **REJECTED / NOT PROMOTED** — Exact Failure Modes:")
            for fm in b.failure_modes:
                lines.append(f"  - {fm}")
        lines.append("")

    out_md.write_text("\n".join(lines), encoding="utf-8")
    return out_md, out_json
