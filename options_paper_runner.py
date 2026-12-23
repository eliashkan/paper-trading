#!/usr/bin/env python3
"""Production `alpaca-py` options paper-trading service enforcing $2,500 defined-risk constraints."""

from __future__ import annotations

import argparse
import json
import logging
import math
import time
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from options_sys.config import DATA_DIR, SYMBOL_MAP, SystemConfig
from options_sys.data.market_data import build_feature_panel
from options_sys.execution.alpaca_broker import AlpacaOptionsBroker, is_in_earnings_blackout
from options_sys.execution.auth import resolve_alpaca_credentials
from options_sys.execution.ledger import PaperLedger, TrackedPaperPosition
from options_sys.strategies.base import OptionStrategy, SignalSpec
from options_sys.strategies.high_iv_credit import HighIvCreditSpreadStrategy
from options_sys.strategies.momentum_long_opt import MomentumLongOptionStrategy
from options_sys.strategies.vol_squeeze_debit import VolSqueezeDebitStrategy

logger = logging.getLogger("options_paper_runner")
ET_TZ = ZoneInfo("America/New_York")


def load_active_strategies(
    decision_path: Path,
    options_level: int,
    allow_unpromoted: bool = False,
) -> list[OptionStrategy]:
    """Load promoted strategies (with locked parameters) and filter by account options level."""
    registry: dict[str, OptionStrategy] = {
        "A": VolSqueezeDebitStrategy(),
        "B": MomentumLongOptionStrategy(),
        "C": HighIvCreditSpreadStrategy(),
    }

    if options_level < 2:
        logger.error("Account Options Level is %d (<2). Options buying is not enabled.", options_level)
        return []

    promoted_ids: list[str] = []
    locked_map: dict[str, dict[str, float | int]] = {}
    if decision_path.exists():
        payload = json.loads(decision_path.read_text(encoding="utf-8"))
        promoted_ids = list(payload.get("promoted_strategies") or [])
        strats_meta = payload.get("strategies") or {}
        for sid, meta in strats_meta.items():
            if isinstance(meta, dict) and isinstance(meta.get("locked_params"), dict):
                locked_map[sid] = meta["locked_params"]

    selected_ids = promoted_ids
    if not selected_ids:
        if not allow_unpromoted:
            logger.warning(
                "Promotion Gate locked: 0 strategies promoted in %s. "
                "Refusing to place orders (pass --allow-unpromoted-paper for shadow testing).",
                decision_path,
            )
            return []
        logger.warning(
            "Override --allow-unpromoted-paper active: enabling candidate strategies in shadow paper mode."
        )
        selected_ids = ["A", "B", "C"]

    active: list[OptionStrategy] = []
    for sid in selected_ids:
        base = registry.get(sid)
        if base is None:
            continue
        if base.requires_level_3 and options_level < 3:
            logger.info(
                "Account is Options Level %d (<3): restricting out multi-leg Strategy %s (%s).",
                options_level,
                sid,
                base.name,
            )
            continue
        params = locked_map.get(sid)
        active.append(base.with_params(**params) if params else base)
    return active


def _evaluate_live_position_exit(
    pos: TrackedPaperPosition,
    liq_mid: float,
    today: date,
    mandatory_dte: int,
) -> tuple[bool, str, float, float | None]:
    """Check 2-DTE cutoff, earnings blackout, stop-loss, trailing stop, profit target, and time-stop."""
    exp_d = date.fromisoformat(pos.expiration_date)
    dte_rem = max(0, (exp_d - today).days)
    entry_dt = datetime.fromisoformat(pos.entry_timestamp_utc).date()
    held_calendar_days = max(0, (today - entry_dt).days)
    approx_trading_days = max(0, int(round(held_calendar_days * 5.0 / 7.0)))

    new_peak = max(pos.peak_liq_price, liq_mid)
    new_floor = pos.dynamic_stop_floor

    if dte_rem <= mandatory_dte:
        return True, "2_dte_cutoff", new_peak, new_floor

    if is_in_earnings_blackout(pos.underlying, today, blackout_days=2):
        return True, "earnings_blackout", new_peak, new_floor

    if pos.structure in {"long_option", "debit_spread"}:
        entry_debit = pos.entry_fill_price
        if pos.trail_pct is not None:
            if new_peak >= 2.00 * entry_debit:
                new_floor = max(new_floor or 0.0, 1.35 * entry_debit, new_peak * (1.0 - pos.trail_pct))
            elif new_peak >= 1.50 * entry_debit:
                new_floor = max(new_floor or 0.0, 1.05 * entry_debit)

        base_stop = entry_debit * (1.0 - pos.stop_loss_param)
        eff_stop = max(base_stop, new_floor or 0.0)
        tp_target = entry_debit * pos.tp_multiple
        if pos.structure == "debit_spread" and pos.spread_width > 0:
            tp_target = min(tp_target, 0.88 * pos.spread_width)

        if liq_mid <= eff_stop:
            reason = "trailing_stop" if (new_floor or 0.0) > base_stop else "stop_loss"
            return True, reason, new_peak, new_floor
        if liq_mid >= tp_target:
            return True, "profit_target", new_peak, new_floor
        gain_pct = (liq_mid - entry_debit) / max(entry_debit, 0.01)
        if approx_trading_days >= pos.max_hold_days and gain_pct < 0.15:
            return True, "time_stop", new_peak, new_floor
        return False, "", new_peak, new_floor

    # Credit spread: entry_fill_price < 0 (-credit); liq_mid < 0 (-buyback_cost)
    credit = -pos.entry_fill_price
    tp_liq = -(1.0 - pos.tp_multiple) * credit
    sl_liq = -min(pos.spread_width, (1.0 + pos.stop_loss_param) * credit)
    if liq_mid <= sl_liq:
        return True, "stop_loss", new_peak, new_floor
    if liq_mid >= tp_liq:
        return True, "profit_target", new_peak, new_floor
    if approx_trading_days >= pos.max_hold_days:
        return True, "time_stop", new_peak, new_floor
    return False, "", new_peak, new_floor


def run_single_cycle(
    broker: AlpacaOptionsBroker,
    ledger: PaperLedger,
    cfg: SystemConfig,
    decision_path: Path,
    dry_run: bool = False,
    allow_unpromoted: bool = False,
) -> dict[str, object]:
    """Execute one full position-monitoring, risk-check, and signal-execution cycle."""
    acct_info = broker.get_account_summary()
    opt_level = int(acct_info["options_level"])
    broker_bp = float(acct_info["options_buying_power"])
    daytrade_cnt = int(acct_info["daytrade_count"])
    feed_name = str(acct_info["feed"])

    state = ledger.get_account_state()
    virt_eq = float(state["running_equity"])
    peak_eq = float(state["peak_equity"])
    halted = bool(state["halted"]) or (virt_eq < cfg.risk.hard_halt_equity_usd)
    sizing_eq = min(virt_eq, broker_bp)

    logger.info(
        "Account Status=%s | OptionsLevel=%d | Feed=%s | VirtualEquity=$%.2f (Peak=$%.2f) | "
        "BrokerOptionsBP=$%.2f | PDT=%d | Halted=%s | DryRun=%s",
        acct_info["status"],
        opt_level,
        feed_name,
        virt_eq,
        peak_eq,
        broker_bp,
        daytrade_cnt,
        halted,
        dry_run,
    )

    today_et = datetime.now(tz=ET_TZ).date()
    exits_executed = 0

    # 1. Monitor and manage exits on tracked open positions
    for pos in ledger.list_open_positions():
        entry_d = datetime.fromisoformat(pos.entry_timestamp_utc).astimezone(ET_TZ).date()
        is_same_day = entry_d == today_et
        if is_same_day and daytrade_cnt >= cfg.risk.max_pdt_day_trades_5d:
            logger.info("PDT guard active (%d day trades): holding %s overnight.", daytrade_cnt, pos.underlying)
            continue

        occ_legs = json.loads(pos.occ_legs_json)
        q_low, q_high, liq_mid = broker.get_multi_leg_quotes(occ_legs, is_closing=True)
        should_exit, reason, new_peak, new_floor = _evaluate_live_position_exit(
            pos, liq_mid, today_et, cfg.risk.mandatory_exit_dte
        )
        if (new_peak != pos.peak_liq_price or new_floor != pos.dynamic_stop_floor) and not dry_run:
            ledger.update_trailing_state(pos.position_id, new_peak, new_floor)

        if not should_exit:
            continue

        exp_d = date.fromisoformat(pos.expiration_date)
        dte_rem = max(0, (exp_d - today_et).days)
        logger.info(
            "Exit triggered for %s (%s) reason=%s liq_mid=%.2f [%.2f..%.2f]",
            pos.underlying,
            pos.strategy_id,
            reason,
            liq_mid,
            q_low,
            q_high,
        )
        if dry_run:
            continue

        is_mleg = len(occ_legs) > 1
        # Map liquidation value (positive=cash received, negative=cash paid) to Alpaca order limit sign
        if not is_mleg:
            init_lim = max(0.01, liq_mid)
            worst_lim = max(0.01, round(liq_mid - 0.45 * max(0.02, q_high - q_low), 2))
        else:
            # Alpaca MLEG limit_price = cash outflow (-liq_mid)
            mleg_mid_outflow = -liq_mid
            spread_w = max(0.02, q_high - q_low)
            init_lim = round(mleg_mid_outflow, 2)
            worst_lim = round(mleg_mid_outflow + 0.45 * spread_w, 2)

        outcome = broker.execute_pegged_limit_order(
            occ_legs=occ_legs,
            contracts=pos.contracts,
            initial_mid_price=init_lim,
            worst_acceptable_price=worst_lim,
            is_closing=True,
        )
        if outcome.filled:
            realized_liq = outcome.filled_avg_price if not is_mleg else -outcome.filled_avg_price
            ledger.record_exit(
                pos=pos,
                dte_remaining=dte_rem,
                quoted_bid=q_low,
                quoted_ask=q_high,
                exit_mid=liq_mid,
                exit_fill_price=realized_liq,
                exit_reason=reason,
                order_id=outcome.order_id,
                fee_per_leg_usd=cfg.friction.alpaca_reg_fee_per_contract_usd,
            )
            exits_executed += 1

    if halted:
        logger.error("HARD HALT ACTIVE: Virtual equity $%.2f < $%.2f floor.", virt_eq, cfg.risk.hard_halt_equity_usd)
        return {"status": "halted", "virtual_equity": virt_eq, "entries": 0, "exits": exits_executed}

    strategies = load_active_strategies(decision_path, opt_level, allow_unpromoted=allow_unpromoted)
    if not strategies:
        return {
            "status": "no_active_strategies",
            "options_level": opt_level,
            "virtual_equity": virt_eq,
            "entries": 0,
            "exits": exits_executed,
        }

    # 2. Compute latest causal signals from daily feature panel
    panel = build_feature_panel(config=cfg)
    candidates: list[tuple[SignalSpec, OptionStrategy, float]] = []
    for strat in strategies:
        for sym, df in panel.items():
            if is_in_earnings_blackout(sym, today_et, cfg.risk.earnings_blackout_days):
                continue
            sigs = strat.generate_signals_for_symbol(sym, df.iloc[-90:], cfg.calamity)
            latest_bar_dt = df.index[-1]
            if latest_bar_dt in sigs:
                candidates.append((sigs[latest_bar_dt], strat, float(df["close"].iloc[-1])))

    candidates.sort(key=lambda item: (-item[0].conviction, item[0].symbol))

    # Refresh state after exits and compute survival sizing envelope
    state = ledger.get_account_state()
    virt_eq = float(state["running_equity"])
    peak_eq = float(state["peak_equity"])
    sizing_eq = min(virt_eq, broker_bp)
    dd_frac = (peak_eq - virt_eq) / max(peak_eq, 1.0)

    base_budget = sizing_eq * cfg.risk.target_risk_per_trade_pct
    if dd_frac >= cfg.risk.drawdown_brake_trigger_pct:
        halved = base_budget * cfg.risk.drawdown_brake_risk_multiplier
        surv_floor = min(cfg.risk.drawdown_survival_floor_usd, sizing_eq * cfg.risk.drawdown_survival_max_pct)
        per_trade_budget = max(halved, surv_floor)
    else:
        per_trade_budget = base_budget

    open_list = ledger.list_open_positions()
    open_syms = {p.underlying for p in open_list}
    broad_count = sum(1 for p in open_list if SYMBOL_MAP.get(p.underlying, SYMBOL_MAP["SPY"]).is_broad_us_index)
    cur_open_risk = sum(p.max_risk_usd for p in open_list)
    max_open_risk = sizing_eq * cfg.risk.max_concurrent_risk_pct

    entries_executed = 0
    inspected_candidates = 0
    for sig, _strat, last_spot in candidates:
        if sig.symbol in open_syms:
            continue
        if SYMBOL_MAP[sig.symbol].is_broad_us_index and broad_count >= cfg.risk.max_correlated_broad_index_positions:
            continue
        avail_risk = max_open_risk - cur_open_risk
        if avail_risk < 30.0:
            break

        inspected_candidates += 1
        selected = broker.select_legs_for_signal(sig, spot=last_spot, options_level=opt_level)
        if selected is None:
            continue
        legs_spec, q_bid, q_ask, net_mid, max_loss_1, exp_iso = selected
        if max_loss_1 <= 0.0:
            continue

        hard_cap = sizing_eq * cfg.risk.max_risk_per_trade_pct
        if sig.structure == "long_option" and max_loss_1 > hard_cap:
            continue

        eff_budget = min(per_trade_budget, hard_cap, avail_risk)
        contracts = int(math.floor(eff_budget / max_loss_1))
        if contracts < 1:
            continue

        spread_w = (
            abs(float(legs_spec[0]["strike"]) - float(legs_spec[1]["strike"]))
            if len(legs_spec) > 1
            else 0.0
        )
        logger.info(
            "Candidate %s [%s %s]: qty=%d legs=%s mid=%.2f [%.2f..%.2f] risk=$%.2f exp=%s",
            sig.symbol,
            sig.strategy_id,
            sig.structure,
            contracts,
            "/".join(str(x["symbol"]) for x in legs_spec),
            net_mid,
            q_bid,
            q_ask,
            contracts * max_loss_1,
            exp_iso,
        )

        if dry_run:
            continue

        quote_span = max(0.02, abs(q_ask - q_bid))
        worst_open_px = round(net_mid + min(0.15, 0.45 * quote_span), 2)
        outcome = broker.execute_pegged_limit_order(
            occ_legs=legs_spec,
            contracts=contracts,
            initial_mid_price=net_mid,
            worst_acceptable_price=worst_open_px,
            is_closing=False,
        )
        if outcome.filled:
            fill_signed = outcome.filled_avg_price
            if len(legs_spec) == 1 and net_mid < 0:
                fill_signed = -abs(outcome.filled_avg_price)
            first_leg = legs_spec[0]
            ledger.record_entry(
                strategy_id=sig.strategy_id,
                underlying=sig.symbol,
                structure=sig.structure,
                direction=sig.direction,
                occ_legs=legs_spec,
                contracts=contracts,
                expiration_date=exp_iso,
                dte_entry=int(first_leg["dte"]),
                delta_entry=float(first_leg["delta"]),
                iv_entry=float(first_leg["iv"]),
                quoted_bid=q_bid,
                quoted_ask=q_ask,
                signal_mid=net_mid,
                entry_fill_price=fill_signed,
                max_risk_usd=round(contracts * max_loss_1, 2),
                spread_width=spread_w,
                tp_multiple=sig.tp_multiple,
                stop_loss_param=sig.stop_loss_param,
                trail_pct=sig.trail_pct,
                max_hold_days=sig.max_hold_days,
                feed_type=feed_name,
                order_id=outcome.order_id,
                fee_per_leg_usd=cfg.friction.alpaca_reg_fee_per_contract_usd,
            )
            entries_executed += 1
            open_syms.add(sig.symbol)
            cur_open_risk += contracts * max_loss_1
            if SYMBOL_MAP[sig.symbol].is_broad_us_index:
                broad_count += 1

    return {
        "status": "ok",
        "options_level": opt_level,
        "feed": feed_name,
        "virtual_equity": virt_eq,
        "signals_found": len(candidates),
        "candidates_inspected": inspected_candidates,
        "entries": entries_executed,
        "exits": exits_executed,
        "dry_run": dry_run,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Alpaca defined-risk US options paper-trading runner.")
    parser.add_argument("--once", action="store_true", help="Run a single evaluation cycle and exit.")
    parser.add_argument("--daemon", action="store_true", help="Run continuously during US market hours.")
    parser.add_argument("--interval-seconds", type=int, default=900, help="Polling interval in daemon mode.")
    parser.add_argument("--dry-run", action="store_true", help="Evaluate chains and signals without placing orders.")
    parser.add_argument(
        "--allow-unpromoted-paper",
        action="store_true",
        help="Allow shadow paper execution even if 0 strategies passed the hard promotion gate.",
    )
    parser.add_argument("--db-path", type=Path, default=DATA_DIR / "paper_ledger.db")
    parser.add_argument("--csv-path", type=Path, default=DATA_DIR / "paper_trades.csv")
    parser.add_argument("--decision-path", type=Path, default=DATA_DIR / "promotion_decision.json")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = parse_args()
    cfg = SystemConfig()
    creds = resolve_alpaca_credentials(force_paper=True)
    broker = AlpacaOptionsBroker(
        trading_client=creds.create_trading_client(),
        option_data_client=creds.create_option_data_client(),
        config=cfg,
    )
    ledger = PaperLedger(db_path=args.db_path, csv_path=args.csv_path, risk_cfg=cfg.risk)

    if args.daemon and not args.once:
        logger.info("Starting daemon paper loop (interval=%ds)...", args.interval_seconds)
        while True:
            clock = broker.trading.get_clock()
            if getattr(clock, "is_open", False) or args.dry_run:
                summary = run_single_cycle(
                    broker=broker,
                    ledger=ledger,
                    cfg=cfg,
                    decision_path=args.decision_path,
                    dry_run=args.dry_run,
                    allow_unpromoted=args.allow_unpromoted_paper,
                )
                logger.info("Cycle summary: %s", json.dumps(summary))
            else:
                logger.info("US options market closed; sleeping %ds...", args.interval_seconds)
            time.sleep(max(30, args.interval_seconds))
        return

    summary = run_single_cycle(
        broker=broker,
        ledger=ledger,
        cfg=cfg,
        decision_path=args.decision_path,
        dry_run=args.dry_run,
        allow_unpromoted=args.allow_unpromoted_paper,
    )
    logger.info("Cycle summary: %s", json.dumps(summary))


if __name__ == "__main__":
    main()
