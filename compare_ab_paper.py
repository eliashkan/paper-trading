#!/usr/bin/env python3
"""Side-by-side live A/B paper scoreboard comparing Option 1 (Combo K3) vs Option 2 (Conservative)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from options_sys.config import DATA_DIR, RiskSurvivalConfig
from options_sys.execution.ab_books import AB_BOOKS
from options_sys.execution.etf_ledger import EtfPaperLedger


def summarize_book(book_id: str, data_dir: Path) -> dict[str, object]:
    """Compute live equity, return %, max DD %, realized slippage bps, and holdings for one book."""
    ledger = EtfPaperLedger(
        book_id=book_id,
        db_path=data_dir / f"paper_etf_{book_id}.db",
        csv_path=data_dir / f"paper_etf_{book_id}.csv",
        risk_cfg=RiskSurvivalConfig(),
    )
    st = ledger.get_state()
    trades = ledger.list_trades()
    snaps = ledger.list_equity_snapshots()
    holdings = ledger.get_holdings()

    start_eq = float(st["starting_equity"])
    cur_eq = float(st["running_equity"])
    ret_pct = round(((cur_eq / max(start_eq, 1e-6)) - 1.0) * 100.0, 2)

    max_dd_pct = 0.0
    spy_ret_pct = 0.0
    if snaps:
        eqs = np.array([float(s["equity_usd"]) for s in snaps], dtype=float)
        peaks = np.maximum.accumulate(np.insert(eqs, 0, start_eq))[1:]
        dds = (peaks - eqs) / np.maximum(peaks, 1e-6)
        max_dd_pct = round(float(np.max(dds) * 100.0), 2)
        spy_vals = [float(s["spy_close"]) for s in snaps if float(s["spy_close"]) > 0.0]
        if len(spy_vals) >= 2:
            spy_ret_pct = round(((spy_vals[-1] / spy_vals[0]) - 1.0) * 100.0, 2)

    slips = [t.slippage_bps for t in trades]
    mean_slip = round(float(np.mean(slips)), 2) if slips else 0.0
    realized_pnl = round(sum(t.realized_pnl_usd for t in trades), 2)
    reg_fees = round(sum(t.reg_fee_usd for t in trades), 4)

    return {
        "book_id": book_id,
        "name": AB_BOOKS[book_id].display_name,
        "description": AB_BOOKS[book_id].description,
        "starting_equity_usd": round(start_eq, 2),
        "current_equity_usd": round(cur_eq, 2),
        "total_return_pct": ret_pct,
        "spy_return_same_window_pct": spy_ret_pct,
        "max_drawdown_pct": max_dd_pct,
        "halted": bool(st["halted"]),
        "trading_days_recorded": int(st["trading_day_counter"]),
        "last_rebalance_date_et": str(st["last_rebalance_date_et"]),
        "total_fills": len(trades),
        "realized_pnl_usd": realized_pnl,
        "total_reg_fees_usd": reg_fees,
        "mean_realized_slippage_bps": mean_slip,
        "backtest_modeled_slippage_bps": "5.0 (8.0 on SSO/QLD)",
        "holdings": {sym: round(h.shares, 6) for sym, h in holdings.items()},
        "cash_usd": round(float(st["virtual_cash"]), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare live A/B ETF paper books (K3 vs CONS).")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    args = parser.parse_args()

    out = {
        "books": [summarize_book("k3", args.data_dir), summarize_book("cons", args.data_dir)],
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
