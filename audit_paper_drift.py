#!/usr/bin/env python3
"""Audit realized paper fills and slippage against synthetic backtest friction assumptions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from options_sys.config import DATA_DIR, SystemConfig
from options_sys.execution.ledger import PaperLedger


def generate_drift_audit(db_path: Path, csv_path: Path) -> dict[str, object]:
    """Compare SQLite/CSV paper trade executions against backtest spread-crossing assumptions."""
    cfg = SystemConfig()
    ledger = PaperLedger(db_path=db_path, csv_path=csv_path, risk_cfg=cfg.risk)
    state = ledger.get_account_state()
    events = ledger.list_events()
    open_pos = ledger.list_open_positions()

    # Backtest 1x assumes paying 40% of full spread across typical 3%-6% option relative spreads (~1.6%-2.4%)
    modeled_slippage_pct = round(cfg.friction.spread_cross_fraction * 5.0, 2)

    if not events:
        return {
            "status": "NO_TRADES_YET",
            "db_path": str(db_path),
            "csv_path": str(csv_path),
            "virtual_equity_usd": state["running_equity"],
            "open_positions": len(open_pos),
            "backtest_modeled_slippage_pct": modeled_slippage_pct,
            "note": "Ledger initialized cleanly with 0 live fills recorded so far.",
        }

    slips = np.array([ev.realized_slippage_pct for ev in events], dtype=float)
    quoted_rel_spreads = np.array(
        [
            abs(ev.quoted_ask - ev.quoted_bid) / max(0.01, abs(ev.signal_mid)) * 100.0
            for ev in events
        ],
        dtype=float,
    )
    exits = [ev for ev in events if ev.event_type == "EXIT"]
    win_rate = (
        round(sum(1 for e in exits if e.pnl_usd > 0) / len(exits) * 100.0, 2)
        if exits
        else 0.0
    )
    mean_slip = round(float(np.mean(slips)), 3)
    median_slip = round(float(np.median(slips)), 3)
    p90_slip = round(float(np.percentile(slips, 90)), 3)
    drift_ratio = round(mean_slip / max(0.1, modeled_slippage_pct), 3)
    drift_alert = mean_slip > (modeled_slippage_pct * 1.25)

    return {
        "status": "DRIFT_WARNING" if drift_alert else "WITHIN_MODEL_BOUNDS",
        "total_events": len(events),
        "closed_trades": len(exits),
        "open_positions": len(open_pos),
        "virtual_equity_usd": state["running_equity"],
        "peak_equity_usd": state["peak_equity"],
        "halted": state["halted"],
        "realized_win_rate_pct": win_rate,
        "median_quoted_spread_pct": round(float(np.median(quoted_rel_spreads)), 3),
        "realized_mean_slippage_pct": mean_slip,
        "realized_median_slippage_pct": median_slip,
        "realized_p90_slippage_pct": p90_slip,
        "backtest_modeled_slippage_pct": modeled_slippage_pct,
        "slippage_drift_ratio": drift_ratio,
        "feeds_observed": sorted({ev.feed_type for ev in events}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare realized Alpaca paper option fills against synthetic backtest assumptions."
    )
    parser.add_argument("--db", type=Path, default=DATA_DIR / "paper_ledger.db", help="Path to SQLite paper ledger.")
    parser.add_argument("--csv", type=Path, default=DATA_DIR / "paper_trades.csv", help="Path to CSV paper ledger.")
    args = parser.parse_args()

    audit = generate_drift_audit(db_path=args.db, csv_path=args.csv)
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
