#!/usr/bin/env python3
"""Live `alpaca-py` fractional-share ETF A/B paper-trading runner (Option 1: K3, Option 2: CONS)."""

from __future__ import annotations

import argparse
import json
import logging
import time
from datetime import date, datetime
from datetime import time as dtime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
from alpaca.data.historical.stock import StockHistoricalDataClient
from alpaca.data.requests import StockLatestQuoteRequest, StockLatestTradeRequest
from alpaca.trading.client import TradingClient
from alpaca.trading.enums import OrderSide, TimeInForce
from alpaca.trading.requests import MarketOrderRequest

from options_sys.config import DATA_DIR, SystemConfig
from options_sys.data.market_data import build_feature_panel, fetch_or_load_raw_ohlcv
from options_sys.execution.ab_books import AB_BOOKS, AbBookSpec, compute_book_target_weights
from options_sys.execution.auth import resolve_alpaca_credentials
from options_sys.execution.etf_ledger import EtfPaperLedger
from options_sys.strategies.proven_etf import build_round2_panel

logger = logging.getLogger("etf_paper_runner")
ET_TZ = ZoneInfo("America/New_York")
RTH_START = dtime(9, 35)
RTH_END = dtime(15, 55)
EXTRA_ETFS: tuple[str, ...] = ("SSO", "QLD", "BIL")


def load_completed_daily_panel(cfg: SystemConfig, today_et: date, refresh: bool = False) -> dict[str, pd.DataFrame]:
    """Load daily feature panel strictly capped to completed bars < today_et (zero lookahead)."""
    base_panel = build_feature_panel(config=cfg, refresh=refresh)
    extra_raw = {
        sym: fetch_or_load_raw_ohlcv(sym, start_date="2016-01-01", refresh=refresh)
        for sym in EXTRA_ETFS
    }
    full = build_round2_panel(base_panel, extra_raw)
    cutoff_ts = pd.Timestamp(today_et)
    return {sym: df.loc[df.index < cutoff_ts] for sym, df in full.items()}


def fetch_reference_prices(
    data_client: StockHistoricalDataClient,
    symbols: list[str],
    panel: dict[str, pd.DataFrame],
) -> dict[str, float]:
    """Fetch best available live reference price per symbol (tight IEX quote -> trade -> last close)."""
    unique_syms = sorted(set(symbols))
    if not unique_syms:
        return {}
    refs: dict[str, float] = {}
    try:
        quotes = data_client.get_stock_latest_quote(StockLatestQuoteRequest(symbol_or_symbols=unique_syms)) or {}
        for sym, q in quotes.items():
            bid = float(getattr(q, "bid_price", 0.0) or 0.0)
            ask = float(getattr(q, "ask_price", 0.0) or 0.0)
            if bid > 0.0 and ask >= bid and ((ask - bid) / (0.5 * (bid + ask))) <= 0.005:
                refs[sym] = round(0.5 * (bid + ask), 4)
    except Exception as exc:
        logger.debug("Quote lookup fallback triggered: %s", exc)

    missing = [s for s in unique_syms if s not in refs]
    if missing:
        try:
            trades = data_client.get_stock_latest_trade(StockLatestTradeRequest(symbol_or_symbols=missing)) or {}
            for sym, tr in trades.items():
                px = float(getattr(tr, "price", 0.0) or 0.0)
                if px > 0.0:
                    refs[sym] = round(px, 4)
        except Exception as exc:
            logger.debug("Trade lookup fallback triggered: %s", exc)

    for sym in unique_syms:
        if sym not in refs and sym in panel and not panel[sym].empty:
            refs[sym] = round(float(panel[sym]["close"].iloc[-1]), 4)
    return refs


def _submit_and_wait_fractional_order(
    trading_client: TradingClient,
    symbol: str,
    side: OrderSide,
    client_order_id: str,
    notional_usd: float | None = None,
    qty_shares: float | None = None,
    max_wait_sec: float = 45.0,
) -> tuple[bool, str, float, float]:
    """Submit a DAY fractional market order during RTH and poll until filled or timed out."""
    if notional_usd is not None:
        req = MarketOrderRequest(
            symbol=symbol,
            notional=round(notional_usd, 2),
            side=side,
            time_in_force=TimeInForce.DAY,
            client_order_id=client_order_id,
        )
    elif qty_shares is not None:
        req = MarketOrderRequest(
            symbol=symbol,
            qty=round(qty_shares, 6),
            side=side,
            time_in_force=TimeInForce.DAY,
            client_order_id=client_order_id,
        )
    else:
        raise ValueError("Either notional_usd or qty_shares must be specified.")

    order = trading_client.submit_order(order_data=req)
    order_id = str(order.id)
    deadline = time.monotonic() + max_wait_sec
    while time.monotonic() < deadline:
        live = trading_client.get_order_by_id(order_id)
        st = str(getattr(live, "status", "")).lower()
        if "filled" in st and "partially" not in st:
            f_qty = float(getattr(live, "filled_qty", 0.0) or 0.0)
            f_px = float(getattr(live, "filled_avg_price", 0.0) or 0.0)
            return True, order_id, f_qty, f_px
        if any(term in st for term in ("canceled", "cancelled", "rejected", "expired")):
            logger.warning("Order %s (%s %s) ended with status=%s", order_id, side, symbol, st)
            return False, order_id, 0.0, 0.0
        time.sleep(1.5)

    logger.warning("Order %s (%s %s) did not fill within %.0fs.", order_id, side, symbol, max_wait_sec)
    return False, order_id, 0.0, 0.0


def run_book_cycle(
    book: AbBookSpec,
    ledger: EtfPaperLedger,
    trading_client: TradingClient,
    data_client: StockHistoricalDataClient,
    panel: dict[str, pd.DataFrame],
    today_et: date,
    now_et: datetime,
    cfg: SystemConfig,
    dry_run: bool = False,
    force_rebalance: bool = False,
    is_market_open: bool = False,
    min_trade_pct: float = 0.02,
) -> dict[str, object]:
    """Execute one crash-safe, idempotent rebalance & mark cycle for a single A/B virtual book."""
    today_str = today_et.isoformat()
    state = ledger.get_state()
    last_date = str(state["last_rebalance_date_et"])
    day_counter = int(state["trading_day_counter"])
    halted = bool(state["halted"])
    saved_strat_state = dict(state["strategy_state"])  # type: ignore[arg-type]

    if last_date == today_str and not force_rebalance and not dry_run:
        return {"book": book.book_id, "status": "already_rebalanced_today", "date": today_str}

    # Check market hours gate for live order placement
    in_rth_window = is_market_open and (RTH_START <= now_et.time() <= RTH_END)
    if not dry_run and not in_rth_window:
        return {
            "book": book.book_id,
            "status": "waiting_for_rth_window",
            "now_et": now_et.strftime("%Y-%m-%d %H:%M:%S ET"),
        }

    spy_df = panel["SPY"]
    if spy_df.empty:
        return {"book": book.book_id, "status": "empty_panel"}
    signal_date = spy_df.index[-1]

    if halted:
        target_weights: dict[str, float] = {}
        new_strat_state = saved_strat_state
    else:
        target_weights, new_strat_state = compute_book_target_weights(
            book=book,
            panel=panel,
            signal_date=signal_date,
            trading_day_counter=day_counter,
            persisted_state=saved_strat_state,
        )

    holdings = ledger.get_holdings()
    all_syms = sorted(set(holdings.keys()) | set(target_weights.keys()) | {"SPY"})
    refs = fetch_reference_prices(data_client, all_syms, panel)
    spy_px = refs.get("SPY", float(spy_df["close"].iloc[-1]))

    cash = float(state["virtual_cash"])
    mv = sum(h.shares * refs.get(sym, h.avg_cost) for sym, h in holdings.items())
    est_equity = cash + mv
    if est_equity < cfg.risk.hard_halt_equity_usd:
        halted = True
        target_weights = {}

    # Guard against exceeding actual broker buying power on small/real accounts
    acct = trading_client.get_account()
    broker_bp = float(getattr(acct, "non_marginable_buying_power", None) or getattr(acct, "buying_power", 0.0) or 0.0)

    orders_planned: list[tuple[str, str, float]] = []  # (side, sym, dollar_delta)
    for sym, h in sorted(holdings.items()):
        px = refs.get(sym, h.avg_cost)
        cur_val = h.shares * px
        tgt_w = target_weights.get(sym, 0.0)
        tgt_val = est_equity * tgt_w
        delta = tgt_val - cur_val
        if tgt_w == 0.0 and cur_val >= 1.0:
            orders_planned.append(("SELL", sym, cur_val))
        elif delta < 0.0 and abs(delta) >= max(5.0, min_trade_pct * est_equity):
            orders_planned.append(("SELL", sym, abs(delta)))

    for sym, tgt_w in sorted(target_weights.items()):
        if tgt_w <= 1e-6:
            continue
        px = refs.get(sym, 0.0)
        if px <= 0.0:
            continue
        cur_val = holdings[sym].shares * px if sym in holdings else 0.0
        delta = (est_equity * tgt_w) - cur_val
        if delta >= max(5.0, min_trade_pct * est_equity):
            orders_planned.append(("BUY", sym, delta))

    logger.info(
        "[%s] signal_date=%s | est_eq=$%.2f | cash=$%.2f | target_weights=%s | planned_orders=%d | dry_run=%s",
        book.book_id.upper(),
        signal_date.date(),
        est_equity,
        cash,
        {k: round(v, 3) for k, v in sorted(target_weights.items())},
        len(orders_planned),
        dry_run,
    )
    for side_s, sym, usd in orders_planned:
        logger.info("  [%s] PLAN %s %s ~$%.2f (ref=$%.4f)", book.book_id.upper(), side_s, sym, usd, refs.get(sym, 0.0))

    if dry_run:
        return {
            "book": book.book_id,
            "status": "dry_run_ok",
            "signal_date": str(signal_date.date()),
            "est_equity_usd": round(est_equity, 2),
            "target_weights": {k: round(v, 4) for k, v in sorted(target_weights.items())},
            "planned_orders": [
                {"side": s, "symbol": sym, "usd": round(u, 2), "ref_price": refs.get(sym, 0.0)}
                for s, sym, u in orders_planned
            ],
        }

    # Execute SELLS first to recycle virtual cash before BUYS
    fills_count = 0
    order_seq = 0
    ts_suffix = int(time.time()) % 100_000
    for side_s, sym, usd in orders_planned:
        if side_s != "SELL":
            continue
        h = ledger.get_holdings().get(sym)
        if h is None:
            continue
        px = refs.get(sym, h.avg_cost)
        tgt_w = target_weights.get(sym, 0.0)
        sell_qty = h.shares if tgt_w == 0.0 else min(h.shares, usd / max(px, 1e-6))
        if sell_qty * px < 1.0:
            continue
        order_seq += 1
        coid = f"{book.book_id.upper()}-{today_str.replace('-', '')}-{sym}-S-{order_seq}-{ts_suffix}"
        ok, oid, f_qty, f_px = _submit_and_wait_fractional_order(
            trading_client, sym, OrderSide.SELL, coid, qty_shares=sell_qty
        )
        if ok and f_qty > 0.0 and f_px > 0.0:
            cur_cash = float(ledger.get_state()["virtual_cash"])
            cur_mv = sum(
                hh.shares * refs.get(ss, hh.avg_cost) for ss, hh in ledger.get_holdings().items()
            )
            ledger.record_fill(
                trade_date_et=today_str,
                symbol=sym,
                side="SELL",
                shares=f_qty,
                ref_price=px,
                fill_price=f_px,
                client_order_id=coid,
                alpaca_order_id=oid,
                equity_after_estimate=cur_cash + cur_mv,
            )
            fills_count += 1

    # Execute BUYS strictly bounded by virtual cash AND broker buying power
    for side_s, sym, usd in orders_planned:
        if side_s != "BUY":
            continue
        cur_cash = float(ledger.get_state()["virtual_cash"])
        buy_usd = min(usd, cur_cash, broker_bp)
        if buy_usd < 5.0:
            continue
        px = refs.get(sym, 0.0)
        if px <= 0.0:
            continue
        order_seq += 1
        coid = f"{book.book_id.upper()}-{today_str.replace('-', '')}-{sym}-B-{order_seq}-{ts_suffix}"
        ok, oid, f_qty, f_px = _submit_and_wait_fractional_order(
            trading_client, sym, OrderSide.BUY, coid, notional_usd=buy_usd
        )
        if ok and f_qty > 0.0 and f_px > 0.0:
            broker_bp = max(0.0, broker_bp - f_qty * f_px)
            cur_mv = sum(
                hh.shares * refs.get(ss, hh.avg_cost) for ss, hh in ledger.get_holdings().items()
            )
            ledger.record_fill(
                trade_date_et=today_str,
                symbol=sym,
                side="BUY",
                shares=f_qty,
                ref_price=px,
                fill_price=f_px,
                client_order_id=coid,
                alpaca_order_id=oid,
                equity_after_estimate=max(0.0, cur_cash - f_qty * f_px) + cur_mv + f_qty * f_px,
            )
            fills_count += 1

    # Final EOD-style mark & checkpoint for idempotency
    post_holdings = ledger.get_holdings()
    post_cash = float(ledger.get_state()["virtual_cash"])
    post_mv = sum(hh.shares * refs.get(ss, hh.avg_cost) for ss, hh in post_holdings.items())
    post_eq = post_cash + post_mv
    actual_w = {ss: (hh.shares * refs.get(ss, hh.avg_cost)) / max(post_eq, 1.0) for ss, hh in post_holdings.items()}
    ledger.save_rebalance_checkpoint(
        trade_date_et=today_str,
        trading_day_counter=day_counter + 1,
        strategy_state=new_strat_state,
        equity_usd=post_eq,
        cash_usd=post_cash,
        spy_close=spy_px,
        weights=actual_w,
    )
    return {
        "book": book.book_id,
        "status": "rebalanced",
        "date": today_str,
        "fills": fills_count,
        "equity_usd": round(post_eq, 2),
        "cash_usd": round(post_cash, 2),
        "weights": {k: round(v, 4) for k, v in sorted(actual_w.items())},
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Live Alpaca A/B fractional-share ETF paper runner.")
    parser.add_argument("--book", choices=["k3", "cons", "both"], default="both")
    parser.add_argument("--once", action="store_true", help="Run one cycle and exit.")
    parser.add_argument("--daemon", action="store_true", help="Stay running and rebalance once per US market day.")
    parser.add_argument("--interval-seconds", type=int, default=300, help="Polling interval in daemon mode.")
    parser.add_argument("--dry-run", action="store_true", help="Plan trades without submitting broker orders.")
    parser.add_argument("--force-rebalance", action="store_true", help="Ignore same-day idempotency guard.")
    parser.add_argument("--refresh-data", action="store_true", help="Force fresh Yahoo Finance daily bar download.")
    parser.add_argument("--profile", type=str, default=None, help="Optional Alpaca CLI profile override.")
    parser.add_argument("--env-file", type=Path, default=None, help="Optional .env file override.")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR, help="Directory for book SQLite/CSV ledgers.")
    return parser.parse_args()


def _execute_iteration(
    args: argparse.Namespace,
    cfg: SystemConfig,
    trading_client: TradingClient,
    data_client: StockHistoricalDataClient,
    books: list[AbBookSpec],
    ledgers: dict[str, EtfPaperLedger],
    last_refresh_day: str,
) -> tuple[list[dict[str, object]], str]:
    clock = trading_client.get_clock()
    is_open = bool(getattr(clock, "is_open", False))
    now_et = datetime.now(tz=ET_TZ)
    today_et = now_et.date()
    today_str = today_et.isoformat()

    cache_spy = args.data_dir / "cache" / "SPY_daily.parquet"
    cache_fresh = cache_spy.exists() and (time.time() - cache_spy.stat().st_mtime) < 6 * 3600
    need_refresh = args.refresh_data or (last_refresh_day != today_str and not cache_fresh)
    panel = load_completed_daily_panel(cfg, today_et, refresh=need_refresh)
    new_refresh_day = today_str if (need_refresh or cache_fresh) else last_refresh_day

    results: list[dict[str, object]] = []
    for book in books:
        res = run_book_cycle(
            book=book,
            ledger=ledgers[book.book_id],
            trading_client=trading_client,
            data_client=data_client,
            panel=panel,
            today_et=today_et,
            now_et=now_et,
            cfg=cfg,
            dry_run=args.dry_run,
            force_rebalance=args.force_rebalance,
            is_market_open=is_open,
        )
        results.append(res)
    return results, new_refresh_day


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = parse_args()
    cfg = SystemConfig()
    creds = resolve_alpaca_credentials(
        env_file=args.env_file,
        force_paper=True,
        profile_override=args.profile,
    )
    logger.info("Authenticated via %s (%s) | paper=True | book=%s", creds.source, creds.auth_mode, args.book)

    trading_client = creds.create_trading_client()
    data_client = creds.create_stock_data_client()
    book_ids = ["k3", "cons"] if args.book == "both" else [args.book]
    books = [AB_BOOKS[bid] for bid in book_ids]
    ledgers = {
        bid: EtfPaperLedger(
            book_id=bid,
            db_path=args.data_dir / f"paper_etf_{bid}.db",
            csv_path=args.data_dir / f"paper_etf_{bid}.csv",
            risk_cfg=cfg.risk,
        )
        for bid in book_ids
    }

    last_refresh_day = ""
    if args.daemon and not args.once:
        logger.info("Starting A/B ETF paper daemon (interval=%ds)...", args.interval_seconds)
        while True:
            try:
                results, last_refresh_day = _execute_iteration(
                    args, cfg, trading_client, data_client, books, ledgers, last_refresh_day
                )
                logger.info("Cycle results: %s", json.dumps(results))
            except Exception as exc:
                logger.exception("Cycle error (will retry next interval): %s", exc)
            time.sleep(max(30, args.interval_seconds))
        return

    results, _ = _execute_iteration(args, cfg, trading_client, data_client, books, ledgers, last_refresh_day)
    logger.info("Cycle results: %s", json.dumps(results))


if __name__ == "__main__":
    main()
