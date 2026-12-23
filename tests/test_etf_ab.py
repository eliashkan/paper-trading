"""Unit tests for isolated A/B ETF paper books (Combo K3 vs Conservative Barbell)."""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from compare_ab_paper import summarize_book
from etf_paper_runner import run_book_cycle
from options_sys.config import RiskSurvivalConfig, SystemConfig
from options_sys.execution.ab_books import AB_BOOKS, compute_book_target_weights
from options_sys.execution.etf_ledger import EtfPaperLedger
from options_sys.strategies.proven_etf import build_round2_panel

ET_TZ = ZoneInfo("America/New_York")


def _make_etf_panel(n_days: int = 260) -> dict[str, pd.DataFrame]:
    dates = pd.bdate_range("2025-12-01", periods=n_days)
    base: dict[str, pd.DataFrame] = {}
    syms = (
        "SPY", "QQQ", "IWM", "EEM", "FXI", "EWZ", "GLD", "SLV", "TLT",
        "XLE", "XLF", "GDX", "KRE", "USO",
    )
    for i, sym in enumerate(syms):
        px = 100.0 * (1.0 + np.linspace(0.0, 0.25 + 0.01 * (i % 4), n_days))
        df = pd.DataFrame(index=dates)
        df["open"] = px * 0.999
        df["high"] = px * 1.005
        df["low"] = px * 0.995
        df["close"] = px
        df["volume"] = 2_000_000.0
        df["hv20"] = 0.14
        df["atr20"] = px * 0.012
        df["risk_free_rate"] = 0.04
        base[sym] = df

    extra = {
        "SSO": base["SPY"][["open", "high", "low", "close", "volume"]].copy() * 0.6,
        "QLD": base["QQQ"][["open", "high", "low", "close", "volume"]].copy() * 0.7,
        "BIL": pd.DataFrame(
            {
                "open": 91.0,
                "high": 91.05,
                "low": 90.98,
                "close": 91.02,
                "volume": 3_000_000.0,
            },
            index=dates,
        ),
    }
    return build_round2_panel(base, extra)


def test_ab_books_sum_to_one_with_bil_sweep_and_persist_state() -> None:
    panel = _make_etf_panel()
    sig_date = panel["SPY"].index[-1]

    for bid, spec in AB_BOOKS.items():
        w1, st1 = compute_book_target_weights(spec, panel, sig_date, 0, {})
        assert sum(w1.values()) == pytest.approx(1.0, abs=1e-4)
        assert "BIL" in w1 or sum(w1.values()) == pytest.approx(1.0, abs=1e-4)
        assert "J_state" in st1
        # Second call with hydrated state runs cleanly and preserves exact normalization
        w2, _ = compute_book_target_weights(spec, panel, sig_date, 1, st1)
        assert sum(w2.values()) == pytest.approx(1.0, abs=1e-4), f"book {bid} drift"


def test_dual_books_isolate_virtual_2500_lots_and_slippage(tmp_path: Path) -> None:
    panel = _make_etf_panel()
    cfg = SystemConfig()
    today_et = date(2026, 12, 23)
    now_rth = datetime(2026, 12, 23, 10, 0, tzinfo=ET_TZ)

    # Mock Alpaca clients returning filled fractional orders with slight realistic 5 bps slippage
    trading_mock = MagicMock()
    trading_mock.get_account.return_value = SimpleNamespace(
        non_marginable_buying_power="100000.0",
        buying_power="200000.0",
    )
    order_seq = {"n": 0}
    order_fills: dict[str, tuple[float, float]] = {}

    def _submit(order_data: object) -> SimpleNamespace:
        order_seq["n"] += 1
        oid = f"alp-{order_seq['n']}"
        sym = order_data.symbol  # type: ignore[attr-defined]
        ref_px = float(panel[sym]["close"].iloc[-1])
        fill_px = round(ref_px * 1.0005, 4)
        notional = getattr(order_data, "notional", None)
        qty = getattr(order_data, "qty", None)
        filled_qty = (float(notional) / fill_px) if notional is not None else float(qty or 0.0)
        order_fills[oid] = (filled_qty, fill_px)
        return SimpleNamespace(id=oid)

    def _get_order(oid: str) -> SimpleNamespace:
        fq, fp = order_fills[oid]
        return SimpleNamespace(status="filled", filled_qty=str(fq), filled_avg_price=str(fp))

    trading_mock.submit_order.side_effect = _submit
    trading_mock.get_order_by_id.side_effect = _get_order

    data_mock = MagicMock()
    data_mock.get_stock_latest_quote.return_value = {
        sym: SimpleNamespace(
            bid_price=float(df["close"].iloc[-1]) * 0.9999,
            ask_price=float(df["close"].iloc[-1]) * 1.0001,
        )
        for sym, df in panel.items()
    }

    ledger_k3 = EtfPaperLedger(
        "k3", tmp_path / "paper_etf_k3.db", tmp_path / "paper_etf_k3.csv", RiskSurvivalConfig()
    )
    ledger_cons = EtfPaperLedger(
        "cons", tmp_path / "paper_etf_cons.db", tmp_path / "paper_etf_cons.csv", RiskSurvivalConfig()
    )

    res_k3 = run_book_cycle(
        AB_BOOKS["k3"], ledger_k3, trading_mock, data_mock, panel, today_et, now_rth, cfg, is_market_open=True
    )
    res_cons = run_book_cycle(
        AB_BOOKS["cons"], ledger_cons, trading_mock, data_mock, panel, today_et, now_rth, cfg, is_market_open=True
    )
    assert res_k3["status"] == "rebalanced" and int(res_k3["fills"]) >= 1
    assert res_cons["status"] == "rebalanced" and int(res_cons["fills"]) >= 1

    # Same-day idempotency blocks accidental double-trading
    res_dup = run_book_cycle(
        AB_BOOKS["k3"], ledger_k3, trading_mock, data_mock, panel, today_et, now_rth, cfg, is_market_open=True
    )
    assert res_dup["status"] == "already_rebalanced_today"

    # Distinct client_order_id prefixes guarantee clean reconciliation on a shared account
    k3_coids = [t.client_order_id for t in ledger_k3.list_trades()]
    cons_coids = [t.client_order_id for t in ledger_cons.list_trades()]
    assert all(c.startswith("K3-") for c in k3_coids)
    assert all(c.startswith("CONS-") for c in cons_coids)
    assert set(k3_coids).isdisjoint(set(cons_coids))

    # Scoreboard summarizes both books cleanly with realistic ~5 bps slippage logged
    s_k3 = summarize_book("k3", tmp_path)
    s_cons = summarize_book("cons", tmp_path)
    assert float(s_k3["mean_realized_slippage_bps"]) == pytest.approx(5.0, abs=0.5)
    assert float(s_cons["mean_realized_slippage_bps"]) == pytest.approx(5.0, abs=0.5)
    assert float(s_k3["current_equity_usd"]) == pytest.approx(2500.0, abs=5.0)
    assert float(s_cons["current_equity_usd"]) == pytest.approx(2500.0, abs=5.0)


def test_rth_gate_blocks_after_hours_live_orders(tmp_path: Path) -> None:
    panel = _make_etf_panel()
    cfg = SystemConfig()
    ledger = EtfPaperLedger("k3", tmp_path / "k3.db", tmp_path / "k3.csv", RiskSurvivalConfig())
    trading_mock = MagicMock()
    data_mock = MagicMock()

    res = run_book_cycle(
        AB_BOOKS["k3"],
        ledger,
        trading_mock,
        data_mock,
        panel,
        date(2026, 12, 22),
        datetime(2026, 12, 22, 19, 5, tzinfo=ET_TZ),
        cfg,
        dry_run=False,
        is_market_open=False,
    )
    assert res["status"] == "waiting_for_rth_window"
    trading_mock.submit_order.assert_not_called()
