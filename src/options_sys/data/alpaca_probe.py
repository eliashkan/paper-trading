"""Probe Alpaca historical option availability and calibrate empirical bid-ask spreads."""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
from alpaca.data.enums import OptionsFeed
from alpaca.data.requests import OptionBarsRequest, OptionChainRequest
from alpaca.data.timeframe import TimeFrame

from options_sys.config import DATA_DIR, DEFAULT_UNIVERSE
from options_sys.execution.auth import AlpacaAuthError, resolve_alpaca_credentials

logger = logging.getLogger(__name__)


def probe_alpaca_options(
    output_path: Path | None = None,
    sample_symbols: tuple[str, ...] = ("SPY", "QQQ", "IWM", "TLT", "GLD", "XLF", "SLV", "EEM", "NVDA"),
) -> dict[str, object]:
    """Check Alpaca option history depth, active feed, account approval level, and live spreads."""
    target_path = output_path or (DATA_DIR / "calibration_summary.json")
    target_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        creds = resolve_alpaca_credentials()
    except AlpacaAuthError as exc:
        summary: dict[str, object] = {
            "probed_at_utc": datetime.now(tz=UTC).isoformat(),
            "authenticated": False,
            "reason": str(exc),
            "has_8yr_option_history": False,
            "backtest_mode": "SYNTHETIC_BLACK_SCHOLES_APPROXIMATION",
            "symbol_spreads": {},
        }
        target_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary

    trading_client = creds.create_trading_client()
    option_client = creds.create_option_data_client()

    account = trading_client.get_account()
    clock = trading_client.get_clock()
    is_rth_open = bool(getattr(clock, "is_open", False))
    approved_level = getattr(account, "options_approved_level", None)
    trading_level = getattr(account, "options_trading_level", None)

    active_feed = "indicative"
    now_utc = datetime.now(tz=UTC)
    exp_min = (now_utc + timedelta(days=14)).date()
    exp_max = (now_utc + timedelta(days=35)).date()

    # Detect whether OPRA real-time feed is entitled or fallback to indicative
    try:
        test_req = OptionChainRequest(
            underlying_symbol="SPY",
            feed=OptionsFeed.OPRA,
            expiration_date_gte=exp_min,
            expiration_date_lte=exp_max,
        )
        _ = option_client.get_option_chain(test_req)
        active_feed = "opra"
    except Exception:
        active_feed = "indicative"

    feed_enum = OptionsFeed.OPRA if active_feed == "opra" else OptionsFeed.INDICATIVE

    # Check pre-2024 historical bar availability (Alpaca option history starts Feb 2024)
    has_pre_2024 = False
    try:
        old_bars_req = OptionBarsRequest(
            symbol_or_symbols=["SPY220121C00450000"],
            timeframe=TimeFrame.Day,
            start=datetime(2022, 1, 3, tzinfo=UTC),
            end=datetime(2022, 1, 20, tzinfo=UTC),
        )
        old_resp = option_client.get_option_bars(old_bars_req)
        bars_dict = getattr(old_resp, "data", {}) or {}
        has_pre_2024 = bool(bars_dict.get("SPY220121C00450000"))
    except Exception:
        has_pre_2024 = False

    symbol_stats: dict[str, dict[str, float | int]] = {}
    universe_names = {s.symbol for s in DEFAULT_UNIVERSE}
    for sym in sample_symbols:
        if sym not in universe_names:
            continue
        try:
            chain_req = OptionChainRequest(
                underlying_symbol=sym,
                feed=feed_enum,
                expiration_date_gte=exp_min,
                expiration_date_lte=exp_max,
            )
            chain = option_client.get_option_chain(chain_req)
            half_spreads: list[float] = []
            rel_spreads: list[float] = []
            ivs: list[float] = []
            for snap in chain.values():
                quote = getattr(snap, "latest_quote", None)
                if quote is None:
                    continue
                bid = float(getattr(quote, "bid_price", 0.0) or 0.0)
                ask = float(getattr(quote, "ask_price", 0.0) or 0.0)
                if bid <= 0.05 or ask <= bid:
                    continue
                mid = 0.5 * (bid + ask)
                spread = ask - bid
                if spread / mid > 0.35:
                    continue
                half_spreads.append(0.5 * spread)
                rel_spreads.append(spread / mid)
                iv_val = getattr(snap, "implied_volatility", None)
                if iv_val is not None and 0.05 < float(iv_val) < 2.50:
                    ivs.append(float(iv_val))
            if half_spreads:
                symbol_stats[sym] = {
                    "contracts_sampled": len(half_spreads),
                    "median_half_spread_usd": round(float(np.median(half_spreads)), 4),
                    "p25_half_spread_usd": round(float(np.percentile(half_spreads, 25)), 4),
                    "median_rel_spread_pct": round(float(np.median(rel_spreads) * 100.0), 3),
                    "median_iv": round(float(np.median(ivs)), 4) if ivs else 0.0,
                }
        except Exception as exc:
            logger.warning("Option chain probe failed for %s: %s", sym, exc)

    summary = {
        "probed_at_utc": now_utc.isoformat(),
        "authenticated": True,
        "auth_source": creds.source,
        "auth_mode": creds.auth_mode,
        "account_status": str(getattr(account, "status", "UNKNOWN")),
        "probed_during_rth": is_rth_open,
        "options_approved_level": int(approved_level) if approved_level is not None else None,
        "options_trading_level": int(trading_level) if trading_level is not None else None,
        "active_options_feed": active_feed,
        "has_pre_2024_bars": has_pre_2024,
        "has_8yr_option_history": has_pre_2024,
        "historical_coverage_note": (
            "Alpaca historical option bars begin Feb 2024 (~2.8 yrs) and free tier uses the 15-min "
            "delayed Indicative feed. Using 10-year Synthetic Black-Scholes Engine calibrated with "
            "empirical VRP, skew, and observed spread tiers for multi-regime validation."
        ),
        "backtest_mode": "SYNTHETIC_BLACK_SCHOLES_APPROXIMATION",
        "symbol_spreads": symbol_stats,
    }
    target_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
