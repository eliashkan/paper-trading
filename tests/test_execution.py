"""Unit tests for Alpaca execution, Level 2/3 handling, limit step-up, ledger, and drift audit."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from alpaca.trading.enums import OrderClass, OrderType

from audit_paper_drift import generate_drift_audit
from options_paper_runner import load_active_strategies
from options_sys.config import LiquidityGateConfig, RiskSurvivalConfig, SystemConfig
from options_sys.engine.backtester import ClosedTrade
from options_sys.execution.alpaca_broker import (
    AlpacaOptionsBroker,
    check_contract_liquidity_gate,
)
from options_sys.execution.auth import resolve_alpaca_credentials
from options_sys.execution.ledger import PaperLedger
from options_sys.strategies.base import SignalSpec
from options_sys.validation.monte_carlo import run_monte_carlo_survival
from options_sys.validation.walk_forward import ValidationPipeline


def test_auth_resolves_cli_oauth_profile_and_redacts_secrets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("ALPACA_API_KEY", raising=False)
    monkeypatch.delenv("ALPACA_SECRET_KEY", raising=False)
    monkeypatch.delenv("ALPACA_OAUTH_TOKEN", raising=False)
    monkeypatch.setenv("ALPACA_PROFILE", "paper")

    prof_dir = tmp_path / "profiles"
    prof_dir.mkdir()
    secret_tok = "super-secret-oauth-token-12345"
    (prof_dir / "paper.yaml").write_text(
        f'api_key: ""\nsecret_key: ""\naccess_token: {secret_tok}\nscopes: trading data\n',
        encoding="utf-8",
    )

    creds = resolve_alpaca_credentials(env_file=tmp_path / "missing.env", profiles_dir=prof_dir)
    assert creds.auth_mode == "oauth"
    assert creds.oauth_token == secret_tok
    assert secret_tok not in repr(creds)
    assert secret_tok not in str(creds)


def test_hard_liquidity_gate_rejects_illiquid_or_wide_contracts() -> None:
    gate = LiquidityGateConfig()
    ok, _ = check_contract_liquidity_gate(bid=1.96, ask=2.04, open_interest=1200, daily_volume=350, gate=gate)
    assert ok

    ok_oi, reason_oi = check_contract_liquidity_gate(1.98, 2.02, 420, 350, gate)
    assert not ok_oi and "open_interest" in reason_oi

    ok_vol, reason_vol = check_contract_liquidity_gate(1.98, 2.02, 900, 45, gate)
    assert not ok_vol and "daily_volume" in reason_vol

    ok_abs, reason_abs = check_contract_liquidity_gate(4.00, 4.18, 2000, 500, gate)
    assert not ok_abs and "spread" in reason_abs

    ok_pct, reason_pct = check_contract_liquidity_gate(0.50, 0.56, 2000, 500, gate)
    assert not ok_pct and "spread/mid" in reason_pct


def test_level_2_restricts_cleanly_to_single_leg_strategy_b(tmp_path: Path) -> None:
    decision_file = tmp_path / "promotion_decision.json"
    decision_file.write_text(
        json.dumps(
            {
                "promoted_strategies": ["A", "B", "C"],
                "strategies": {
                    "A": {"locked_params": {"kc_mult": 1.5, "tp_multiple": 2.2, "max_hold_days": 8}},
                    "B": {"locked_params": {"breakout_len": 20, "entry_delta": 0.42, "trail_pct": 0.30}},
                    "C": {"locked_params": {"ivr_min": 55.0, "short_delta": 0.22, "spread_width": 2.0}},
                },
            }
        ),
        encoding="utf-8",
    )

    lvl3_strats = load_active_strategies(decision_file, options_level=3)
    assert [s.strategy_id for s in lvl3_strats] == ["A", "B", "C"]

    lvl2_strats = load_active_strategies(decision_file, options_level=2)
    assert [s.strategy_id for s in lvl2_strats] == ["B"]

    # Gate lock when 0 promoted unless explicitly overridden
    decision_file.write_text(json.dumps({"promoted_strategies": []}), encoding="utf-8")
    assert load_active_strategies(decision_file, options_level=3, allow_unpromoted=False) == []
    assert [s.strategy_id for s in load_active_strategies(decision_file, 2, allow_unpromoted=True)] == ["B"]


def test_mleg_and_single_leg_limit_step_up_and_timeout_cancel() -> None:
    trading_mock = MagicMock()
    opt_data_mock = MagicMock()
    opt_data_mock.get_option_chain.side_effect = RuntimeError("No OPRA on free plan")

    broker = AlpacaOptionsBroker(trading_mock, opt_data_mock, SystemConfig())
    assert broker.active_feed.value == "indicative"

    # Case 1: Multi-leg credit spread steps limit and cancels cleanly on timeout (ZERO market orders!)
    trading_mock.submit_order.return_value = SimpleNamespace(id="ord-1")
    trading_mock.replace_order_by_id.side_effect = [
        SimpleNamespace(id="ord-2"),
        SimpleNamespace(id="ord-3"),
    ]
    trading_mock.get_order_by_id.return_value = SimpleNamespace(status="new", filled_avg_price=None)

    legs = [
        {"symbol": "XLF270115P00050000", "side": "SELL"},
        {"symbol": "XLF270115P00048000", "side": "BUY"},
    ]
    out_timeout = broker.execute_pegged_limit_order(
        occ_legs=legs,
        contracts=2,
        initial_mid_price=-0.52,
        worst_acceptable_price=-0.48,
        is_closing=False,
        max_steps=3,
        step_wait_sec=0.0,
    )
    assert not out_timeout.filled
    assert out_timeout.status == "cancelled_timeout"
    trading_mock.cancel_order_by_id.assert_called_once_with("ord-3")

    submitted_req = trading_mock.submit_order.call_args.kwargs["order_data"]
    assert submitted_req.order_class == OrderClass.MLEG
    assert submitted_req.type == OrderType.LIMIT
    assert submitted_req.limit_price == -0.52

    # Case 2: Single-leg order fills on step 2
    trading_mock.reset_mock()
    trading_mock.submit_order.return_value = SimpleNamespace(id="s-1")
    trading_mock.replace_order_by_id.return_value = SimpleNamespace(id="s-2")
    trading_mock.get_order_by_id.side_effect = [
        SimpleNamespace(status="new", filled_avg_price=None),
        SimpleNamespace(status="filled", filled_avg_price="1.44"),
    ]
    out_fill = broker.execute_pegged_limit_order(
        occ_legs=[{"symbol": "SLV270115C00038000", "side": "BUY"}],
        contracts=1,
        initial_mid_price=1.42,
        worst_acceptable_price=1.46,
        is_closing=False,
        max_steps=3,
        step_wait_sec=0.0,
    )
    assert out_fill.filled
    assert out_fill.filled_avg_price == pytest.approx(1.44)
    assert out_fill.steps_attempted == 2


def test_level_2_broker_skips_spread_selection_cleanly() -> None:
    trading_mock = MagicMock()
    opt_data_mock = MagicMock()
    opt_data_mock.get_option_chain.side_effect = RuntimeError("indicative")
    broker = AlpacaOptionsBroker(trading_mock, opt_data_mock, SystemConfig())

    sig = SignalSpec(
        strategy_id="A",
        strategy_name="Vol-Squeeze",
        symbol="SPY",
        signal_date=datetime.now(tz=UTC),
        direction="bullish",
        structure="debit_spread",
        target_dte=21,
        min_dte=14,
        max_dte=30,
        conviction=1.5,
    )
    assert broker.select_legs_for_signal(sig, spot=600.0, options_level=2) is None


def test_virtual_2500_ledger_and_drift_audit(tmp_path: Path) -> None:
    db_file = tmp_path / "ledger.db"
    csv_file = tmp_path / "trades.csv"
    ledger = PaperLedger(db_path=db_file, csv_path=csv_file, risk_cfg=RiskSurvivalConfig())

    init_state = ledger.get_account_state()
    assert init_state["starting_equity"] == 2500.0
    assert init_state["running_equity"] == 2500.0

    exp_str = (datetime.now(tz=UTC).date() + timedelta(days=21)).isoformat()
    legs = [{"symbol": "SLV270115C00038000", "side": "BUY", "strike": 38.0, "right": "call"}]
    pos_id = ledger.record_entry(
        strategy_id="B",
        underlying="SLV",
        structure="long_option",
        direction="bullish",
        occ_legs=legs,
        contracts=2,
        expiration_date=exp_str,
        dte_entry=21,
        delta_entry=0.42,
        iv_entry=0.31,
        quoted_bid=1.18,
        quoted_ask=1.22,
        signal_mid=1.20,
        entry_fill_price=1.21,
        max_risk_usd=242.20,
        spread_width=0.0,
        tp_multiple=2.5,
        stop_loss_param=0.40,
        trail_pct=0.30,
        max_hold_days=5,
        feed_type="indicative",
        order_id="ord-entry-1",
    )
    assert pos_id == 1
    open_pos = ledger.list_open_positions()
    assert len(open_pos) == 1

    pnl = ledger.record_exit(
        pos=open_pos[0],
        dte_remaining=16,
        quoted_bid=1.84,
        quoted_ask=1.88,
        exit_mid=1.86,
        exit_fill_price=1.85,
        exit_reason="trailing_stop",
        order_id="ord-exit-1",
    )
    # Gross: 2 * (1.85 - 1.21) * 100 = +128.00; fees = 2 * 1 * 0.05 * 2 = 0.20 -> +127.80
    assert pnl == pytest.approx(127.80)
    final_state = ledger.get_account_state()
    assert final_state["running_equity"] == pytest.approx(2627.80)

    audit = generate_drift_audit(db_file, csv_file)
    assert audit["status"] == "WITHIN_MODEL_BOUNDS"
    assert audit["closed_trades"] == 1
    assert audit["realized_win_rate_pct"] == 100.0


def test_monte_carlo_and_blind_holdout_single_shot_seal() -> None:
    now_ts = datetime(2025, 1, 10, tzinfo=UTC)
    sample_trades = [
        ClosedTrade(
            trade_id=i,
            strategy_id="B",
            symbol="XLF",
            is_etf=True,
            structure="long_option",
            direction="bullish",
            entry_date=now_ts,
            exit_date=now_ts,
            expiration_date=now_ts,
            dte_at_entry=21,
            dte_at_exit=15,
            holding_days=4,
            contracts=2,
            strikes_desc="C50",
            net_entry_per_share=1.10,
            net_exit_per_share=1.80 if i % 3 == 0 else 0.65,
            total_fees_usd=2.60,
            initial_risk_usd=222.60,
            pnl_usd=137.40 if i % 3 == 0 else -92.60,
            r_multiple=0.617 if i % 3 == 0 else -0.416,
            return_on_risk_pct=61.7 if i % 3 == 0 else -41.6,
            exit_reason="trailing_stop" if i % 3 == 0 else "stop_loss",
            equity_after_usd=2500.0,
        )
        for i in range(1, 31)
    ]
    mc = run_monte_carlo_survival(sample_trades, oos_years=2.0, num_runs=500, seed=7)
    assert mc.num_runs == 500
    assert 0.0 <= mc.conservative_prob_ruin_pct <= 100.0
    assert mc.p90_12m_equity_usd >= mc.median_12m_equity_usd >= mc.p10_12m_equity_usd

    vp = ValidationPipeline()
    vp._evaluated_holdout_ids.add("B")
    with pytest.raises(RuntimeError, match="Blind holdout already evaluated once"):
        vp.evaluate_strategy(MagicMock(strategy_id="B"), {})
