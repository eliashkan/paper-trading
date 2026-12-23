"""Official `alpaca-py` options execution broker: Level 2/3 auto-detect, liquidity gate, limit step-up."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta

import yfinance as yf
from alpaca.data.enums import OptionsFeed
from alpaca.data.historical.option import OptionHistoricalDataClient
from alpaca.data.requests import OptionChainRequest, OptionSnapshotRequest
from alpaca.trading.client import TradingClient
from alpaca.trading.enums import (
    AssetStatus,
    ContractType,
    OrderClass,
    OrderSide,
    OrderType,
    PositionIntent,
    TimeInForce,
)
from alpaca.trading.requests import (
    GetOptionContractsRequest,
    LimitOrderRequest,
    OptionLegRequest,
    ReplaceOrderRequest,
)

from options_sys.config import SYMBOL_MAP, LiquidityGateConfig, SystemConfig
from options_sys.engine.pricing import OptionRight, bsm_price_and_greeks
from options_sys.strategies.base import SignalSpec

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LiveContractQuote:
    """Validated live/paper option contract passing or failing the Hard Liquidity Gate."""

    occ_symbol: str
    underlying: str
    right: OptionRight
    strike: float
    expiration: date
    dte: int
    bid: float
    ask: float
    mid: float
    spread: float
    open_interest: int
    daily_volume: int
    delta: float
    iv: float
    passes_liquidity_gate: bool
    rejection_reason: str = ""


@dataclass(frozen=True)
class OrderExecutionOutcome:
    """Result of a pegged limit order step-up loop (never uses market orders)."""

    filled: bool
    status: str
    order_id: str
    filled_avg_price: float
    submitted_limit_price: float
    steps_attempted: int


def check_contract_liquidity_gate(
    bid: float,
    ask: float,
    open_interest: int,
    daily_volume: int,
    gate: LiquidityGateConfig,
) -> tuple[bool, str]:
    """Enforce Hard Liquidity Gate: OI >= 500, vol >= 100, spread <= 8% of mid AND <= $0.15."""
    if open_interest < gate.min_open_interest:
        return False, f"open_interest {open_interest} < {gate.min_open_interest}"
    if daily_volume < gate.min_daily_volume:
        return False, f"daily_volume {daily_volume} < {gate.min_daily_volume}"
    if bid <= 0.0 or ask <= bid:
        return False, f"invalid quote bid={bid} ask={ask}"

    mid = 0.5 * (bid + ask)
    spread = round(ask - bid, 4)
    if spread > gate.max_spread_abs_usd:
        return False, f"spread ${spread:.3f} > ${gate.max_spread_abs_usd:.2f}"
    if (spread / max(mid, 0.01)) > gate.max_spread_pct_of_mid:
        return False, f"spread/mid {(spread / mid) * 100:.1f}% > {gate.max_spread_pct_of_mid * 100:.1f}%"
    return True, ""


def is_in_earnings_blackout(symbol: str, today: date, blackout_days: int = 5) -> bool:
    """Return True if a single-name equity has an earnings report within blackout_days."""
    spec = SYMBOL_MAP.get(symbol)
    if spec is None or spec.is_etf:
        return False
    try:
        cal = yf.Ticker(symbol).calendar
        if not isinstance(cal, dict):
            return False
        raw_dates = cal.get("Earnings Date") or []
        for dt_item in raw_dates:
            earn_dt = dt_item.date() if isinstance(dt_item, datetime) else dt_item
            if isinstance(earn_dt, date):
                diff = (earn_dt - today).days
                if -1 <= diff <= int(blackout_days * 1.5):
                    return True
    except Exception as exc:
        logger.debug("Earnings calendar lookup skipped for %s: %s", symbol, exc)
    return False


class AlpacaOptionsBroker:
    """Production `alpaca-py` wrapper for Level 2/3 detection, chain selection, and limit execution."""

    def __init__(
        self,
        trading_client: TradingClient,
        option_data_client: OptionHistoricalDataClient,
        config: SystemConfig | None = None,
    ) -> None:
        self.trading = trading_client
        self.opt_data = option_data_client
        self.cfg = config or SystemConfig()
        self.active_feed: OptionsFeed = self._detect_feed()

    def _detect_feed(self) -> OptionsFeed:
        now_d = datetime.now(tz=UTC).date()
        try:
            req = OptionChainRequest(
                underlying_symbol="SPY",
                feed=OptionsFeed.OPRA,
                expiration_date_gte=now_d + timedelta(days=7),
                expiration_date_lte=now_d + timedelta(days=25),
            )
            _ = self.opt_data.get_option_chain(req)
            return OptionsFeed.OPRA
        except Exception:
            return OptionsFeed.INDICATIVE

    def get_account_summary(self) -> dict[str, int | float | str]:
        """Inspect Alpaca paper account status, options approval level, buying power, and PDT count."""
        acct = self.trading.get_account()
        raw_lvl = getattr(acct, "options_trading_level", None)
        if raw_lvl is None:
            raw_lvl = getattr(acct, "options_approved_level", 0)
        pdt_raw = getattr(acct, "daytrade_count", 0)
        opt_bp = getattr(acct, "options_buying_power", None) or getattr(acct, "buying_power", 0.0)
        return {
            "status": str(getattr(acct, "status", "UNKNOWN")),
            "options_level": int(raw_lvl or 0),
            "broker_equity": float(getattr(acct, "equity", 0.0) or 0.0),
            "options_buying_power": float(opt_bp or 0.0),
            "daytrade_count": int(pdt_raw or 0),
            "feed": self.active_feed.value,
        }

    def fetch_liquid_chain(
        self,
        underlying: str,
        spot: float,
        right: OptionRight,
        min_dte: int,
        max_dte: int,
        rate: float = 0.045,
    ) -> list[LiveContractQuote]:
        """Fetch live option contracts + snapshots and filter via Hard Liquidity Gate + BSM sanity."""
        today = datetime.now(tz=UTC).date()
        exp_gte = today + timedelta(days=min_dte)
        exp_lte = today + timedelta(days=max_dte)
        c_type = ContractType.CALL if right == "call" else ContractType.PUT
        low_k = max(1.0, round(spot * 0.78, 2))
        high_k = round(spot * 1.22, 2)

        contracts_req = GetOptionContractsRequest(
            underlying_symbols=[underlying],
            status=AssetStatus.ACTIVE,
            expiration_date_gte=exp_gte,
            expiration_date_lte=exp_lte,
            type=c_type,
            strike_price_gte=f"{low_k:.2f}",
            strike_price_lte=f"{high_k:.2f}",
            limit=250,
        )
        contracts_resp = self.trading.get_option_contracts(contracts_req)
        contract_list = getattr(contracts_resp, "option_contracts", None) or []
        if not contract_list:
            return []

        chain_req = OptionChainRequest(
            underlying_symbol=underlying,
            feed=self.active_feed,
            type=c_type,
            expiration_date_gte=exp_gte,
            expiration_date_lte=exp_lte,
            strike_price_gte=low_k,
            strike_price_lte=high_k,
        )
        snapshots = self.opt_data.get_option_chain(chain_req) or {}
        div_y = SYMBOL_MAP[underlying].dividend_yield if underlying in SYMBOL_MAP else 0.01

        results: list[LiveContractQuote] = []
        for contract in contract_list:
            if not getattr(contract, "tradable", True):
                continue
            occ = str(contract.symbol)
            snap = snapshots.get(occ)
            if snap is None:
                continue

            quote = getattr(snap, "latest_quote", None)
            bar = getattr(snap, "daily_bar", None)
            bid = float(getattr(quote, "bid_price", 0.0) or 0.0) if quote else 0.0
            ask = float(getattr(quote, "ask_price", 0.0) or 0.0) if quote else 0.0
            mid = round(0.5 * (bid + ask), 4) if (bid > 0 and ask > bid) else 0.0
            spread = round(ask - bid, 4) if ask > bid else 99.0

            oi_raw = getattr(contract, "open_interest", 0)
            oi = int(float(oi_raw)) if oi_raw is not None else 0
            vol_raw = getattr(bar, "volume", 0) if bar else 0
            vol = int(float(vol_raw)) if vol_raw is not None else 0

            exp_raw = contract.expiration_date
            exp_d = exp_raw if isinstance(exp_raw, date) else date.fromisoformat(str(exp_raw))
            dte = max(1, (exp_d - today).days)
            strike = float(contract.strike_price)

            snap_iv = getattr(snap, "implied_volatility", None)
            iv_val = float(snap_iv) if (snap_iv is not None and 0.04 < float(snap_iv) < 2.5) else 0.25
            greeks_obj = getattr(snap, "greeks", None)
            bsm = bsm_price_and_greeks(spot, strike, dte / 365.0, iv_val, rate, div_y, right)
            delta_val = (
                float(greeks_obj.delta)
                if (greeks_obj is not None and getattr(greeks_obj, "delta", None) is not None)
                else bsm.delta
            )

            ok, reason = check_contract_liquidity_gate(bid, ask, oi, vol, self.cfg.liquidity)
            # On free Indicative feed, guard against stale/divergent quotes vs BSM theoretical value
            if ok and self.active_feed == OptionsFeed.INDICATIVE and mid > 0.35:
                rel_diff = abs(mid - bsm.price) / max(bsm.price, 0.25)
                if rel_diff > 0.45 and abs(mid - bsm.price) > 0.45:
                    ok = False
                    reason = f"indicative quote {mid:.2f} diverges >45% from BSM {bsm.price:.2f}"

            results.append(
                LiveContractQuote(
                    occ_symbol=occ,
                    underlying=underlying,
                    right=right,
                    strike=strike,
                    expiration=exp_d,
                    dte=dte,
                    bid=bid,
                    ask=ask,
                    mid=mid,
                    spread=spread,
                    open_interest=oi,
                    daily_volume=vol,
                    delta=delta_val,
                    iv=iv_val,
                    passes_liquidity_gate=ok,
                    rejection_reason=reason,
                )
            )
        return results

    def select_legs_for_signal(
        self,
        sig: SignalSpec,
        spot: float,
        options_level: int,
    ) -> tuple[list[dict[str, object]], float, float, float, float, str] | None:
        """Select liquid OCC contracts for a signal respecting Level 2 vs Level 3 approval.

        Returns:
            (legs_spec, quoted_bid, quoted_ask, net_mid, max_loss_1_contract, expiration_iso)
            where net_mid > 0 for debit and net_mid < 0 for credit.
        """
        if sig.structure in {"debit_spread", "credit_spread"} and options_level < 3:
            logger.info(
                "Account is Options Level %d (<3); skipping multi-leg Strategy %s on %s.",
                options_level,
                sig.strategy_id,
                sig.symbol,
            )
            return None

        right: OptionRight
        if sig.structure in {"long_option", "debit_spread"}:
            right = "call" if sig.direction == "bullish" else "put"
        else:
            right = "put" if sig.direction == "bullish" else "call"

        chain = self.fetch_liquid_chain(sig.symbol, spot, right, sig.min_dte, sig.max_dte)
        liquid = [c for c in chain if c.passes_liquidity_gate]
        if not liquid:
            return None

        # Pick expiration closest to target_dte with sufficient liquid strikes
        by_exp: dict[date, list[LiveContractQuote]] = {}
        for c in liquid:
            by_exp.setdefault(c.expiration, []).append(c)
        sorted_exps = sorted(by_exp.keys(), key=lambda d: abs(by_exp[d][0].dte - sig.target_dte))

        for exp_d in sorted_exps:
            pool = sorted(by_exp[exp_d], key=lambda x: x.strike)
            if sig.structure == "long_option":
                target_d = sig.long_delta or 0.42
                best = min(pool, key=lambda c: abs(abs(c.delta) - target_d))
                legs = [
                    {
                        "symbol": best.occ_symbol,
                        "side": "BUY",
                        "intent": PositionIntent.BUY_TO_OPEN.value,
                        "strike": best.strike,
                        "right": best.right,
                        "delta": best.delta,
                        "iv": best.iv,
                        "dte": best.dte,
                    }
                ]
                return legs, best.bid, best.ask, best.mid, best.ask * 100.0, exp_d.isoformat()

            if len(pool) < 2:
                continue

            req_w = sig.requested_width or 2.0
            if sig.structure == "debit_spread":
                long_c = min(pool, key=lambda c: abs(abs(c.delta) - (sig.long_delta or 0.44)))
                candidates = [
                    c for c in pool if (c.strike > long_c.strike if right == "call" else c.strike < long_c.strike)
                ]
                if not candidates:
                    continue
                short_c = min(candidates, key=lambda c: abs(abs(c.strike - long_c.strike) - req_w))
                width = abs(short_c.strike - long_c.strike)
                net_bid = max(0.01, round(long_c.bid - short_c.ask, 2))
                net_ask = round(long_c.ask - short_c.bid, 2)
                net_mid = round(long_c.mid - short_c.mid, 2)
                if net_mid <= 0.05 or net_mid >= 0.65 * width:
                    continue
                legs = [
                    {
                        "symbol": long_c.occ_symbol,
                        "side": "BUY",
                        "intent": PositionIntent.BUY_TO_OPEN.value,
                        "strike": long_c.strike,
                        "right": right,
                        "delta": long_c.delta,
                        "iv": long_c.iv,
                        "dte": long_c.dte,
                    },
                    {
                        "symbol": short_c.occ_symbol,
                        "side": "SELL",
                        "intent": PositionIntent.SELL_TO_OPEN.value,
                        "strike": short_c.strike,
                        "right": right,
                        "delta": short_c.delta,
                        "iv": short_c.iv,
                        "dte": short_c.dte,
                    },
                ]
                return legs, net_bid, net_ask, net_mid, net_ask * 100.0, exp_d.isoformat()

            # Credit spread
            short_c = min(pool, key=lambda c: abs(abs(c.delta) - (sig.short_delta or 0.22)))
            candidates = [
                c for c in pool if (c.strike < short_c.strike if right == "put" else c.strike > short_c.strike)
            ]
            if not candidates:
                continue
            long_c = min(candidates, key=lambda c: abs(abs(short_c.strike - c.strike) - req_w))
            width = abs(short_c.strike - long_c.strike)
            credit_mid = round(short_c.mid - long_c.mid, 2)
            credit_worst = round(short_c.bid - long_c.ask, 2)
            credit_best = round(short_c.ask - long_c.bid, 2)
            if credit_mid <= 0.10 or credit_mid >= 0.65 * width:
                continue
            max_loss_1 = (width - max(0.05, credit_worst)) * 100.0
            legs = [
                {
                    "symbol": short_c.occ_symbol,
                    "side": "SELL",
                    "intent": PositionIntent.SELL_TO_OPEN.value,
                    "strike": short_c.strike,
                    "right": right,
                    "delta": short_c.delta,
                    "iv": short_c.iv,
                    "dte": short_c.dte,
                },
                {
                    "symbol": long_c.occ_symbol,
                    "side": "BUY",
                    "intent": PositionIntent.BUY_TO_OPEN.value,
                    "strike": long_c.strike,
                    "right": right,
                    "delta": long_c.delta,
                    "iv": long_c.iv,
                    "dte": long_c.dte,
                },
            ]
            return legs, -credit_best, -credit_worst, -credit_mid, max_loss_1, exp_d.isoformat()

        return None

    def get_multi_leg_quotes(self, occ_legs: list[dict[str, object]], is_closing: bool) -> tuple[float, float, float]:
        """Fetch live snapshots for tracked legs and compute (quoted_bid, quoted_ask, net_mid)."""
        symbols = [str(leg["symbol"]) for leg in occ_legs]
        req = OptionSnapshotRequest(symbol_or_symbols=symbols, feed=self.active_feed)
        snaps = self.opt_data.get_option_snapshot(req) or {}

        net_mid = 0.0
        worst_price = 0.0
        best_price = 0.0
        for leg in occ_legs:
            sym = str(leg["symbol"])
            snap = snaps.get(sym)
            quote = getattr(snap, "latest_quote", None) if snap else None
            bid = float(getattr(quote, "bid_price", 0.0) or 0.0) if quote else 0.0
            ask = float(getattr(quote, "ask_price", 0.0) or 0.0) if quote else 0.0
            mid = 0.5 * (bid + ask) if (bid > 0 and ask >= bid) else 0.0

            was_long = str(leg["side"]) == "BUY"
            if is_closing:
                # Closing a long leg sells (positive cash); closing a short leg buys back (negative cash)
                if was_long:
                    net_mid += mid
                    worst_price += bid
                    best_price += ask
                else:
                    net_mid -= mid
                    worst_price -= ask
                    best_price -= bid
            else:
                if was_long:
                    net_mid += mid
                    worst_price += ask
                    best_price += bid
                else:
                    net_mid -= mid
                    worst_price -= bid
                    best_price -= ask

        low_q = round(min(worst_price, best_price), 2)
        high_q = round(max(worst_price, best_price), 2)
        return low_q, high_q, round(net_mid, 2)

    def execute_pegged_limit_order(
        self,
        occ_legs: list[dict[str, object]],
        contracts: int,
        initial_mid_price: float,
        worst_acceptable_price: float,
        is_closing: bool = False,
        max_steps: int = 4,
        step_wait_sec: float = 3.0,
    ) -> OrderExecutionOutcome:
        """Submit LIMIT order near mid and step price incrementally; cancel cleanly on timeout.

        Convention for `initial_mid_price` and `worst_acceptable_price`:
          - Single-leg: positive option limit price (> 0).
          - Multi-leg (`OrderClass.MLEG`): signed net limit price per Alpaca MLEG convention
            (positive > 0 for net debit paid; negative < 0 for net credit received).
            When closing a credit spread (buying back for a net debit), negate the liquidation value
            before passing or compute signed MLEG debit/credit automatically below.
        """
        if contracts < 1:
            raise ValueError("Contract count must be a positive integer >= 1.")

        is_mleg = len(occ_legs) > 1
        step_prices: list[float] = []
        for idx in range(max(1, max_steps)):
            frac = idx / max(1, max_steps - 1) if max_steps > 1 else 0.0
            px = round(initial_mid_price + frac * (worst_acceptable_price - initial_mid_price), 2)
            if not is_mleg:
                px = max(0.01, abs(px))
            elif px == 0.0:
                px = 0.01
            step_prices.append(px)

        def _build_request(limit_px: float) -> LimitOrderRequest:
            if not is_mleg:
                leg = occ_legs[0]
                was_buy = str(leg["side"]) == "BUY"
                if not is_closing:
                    side = OrderSide.BUY if was_buy else OrderSide.SELL
                    intent = PositionIntent.BUY_TO_OPEN if was_buy else PositionIntent.SELL_TO_OPEN
                else:
                    side = OrderSide.SELL if was_buy else OrderSide.BUY
                    intent = PositionIntent.SELL_TO_CLOSE if was_buy else PositionIntent.BUY_TO_CLOSE
                return LimitOrderRequest(
                    symbol=str(leg["symbol"]),
                    qty=contracts,
                    side=side,
                    type=OrderType.LIMIT,
                    time_in_force=TimeInForce.DAY,
                    position_intent=intent,
                    limit_price=max(0.01, abs(limit_px)),
                )

            leg_reqs: list[OptionLegRequest] = []
            for leg in occ_legs:
                was_buy = str(leg["side"]) == "BUY"
                if not is_closing:
                    side = OrderSide.BUY if was_buy else OrderSide.SELL
                    intent = PositionIntent.BUY_TO_OPEN if was_buy else PositionIntent.SELL_TO_OPEN
                else:
                    side = OrderSide.SELL if was_buy else OrderSide.BUY
                    intent = PositionIntent.SELL_TO_CLOSE if was_buy else PositionIntent.BUY_TO_CLOSE
                leg_reqs.append(
                    OptionLegRequest(
                        symbol=str(leg["symbol"]),
                        ratio_qty=1,
                        side=side,
                        position_intent=intent,
                    )
                )
            return LimitOrderRequest(
                qty=contracts,
                order_class=OrderClass.MLEG,
                type=OrderType.LIMIT,
                time_in_force=TimeInForce.DAY,
                limit_price=limit_px,
                legs=leg_reqs,
            )

        order = self.trading.submit_order(order_data=_build_request(step_prices[0]))
        order_id = str(order.id)
        last_limit = step_prices[0]

        for step_idx, target_px in enumerate(step_prices):
            if step_idx > 0 and target_px != last_limit:
                try:
                    replaced = self.trading.replace_order_by_id(
                        order_id=order_id,
                        order_data=ReplaceOrderRequest(limit_price=target_px),
                    )
                    order_id = str(replaced.id)
                    last_limit = target_px
                except Exception:
                    # Fallback for MLEG gateways that disallow in-place limit modification
                    self.trading.cancel_order_by_id(order_id)
                    resub = self.trading.submit_order(order_data=_build_request(target_px))
                    order_id = str(resub.id)
                    last_limit = target_px

            if step_wait_sec > 0:
                time.sleep(step_wait_sec)

            live_ord = self.trading.get_order_by_id(order_id)
            st_val = str(getattr(live_ord, "status", "")).lower()
            if "filled" in st_val and "partially" not in st_val:
                raw_fill = getattr(live_ord, "filled_avg_price", None)
                fill_px = float(raw_fill) if raw_fill is not None else last_limit
                return OrderExecutionOutcome(
                    filled=True,
                    status="filled",
                    order_id=order_id,
                    filled_avg_price=fill_px,
                    submitted_limit_price=last_limit,
                    steps_attempted=step_idx + 1,
                )
            if any(term in st_val for term in ("canceled", "cancelled", "rejected", "expired")):
                return OrderExecutionOutcome(
                    filled=False,
                    status=st_val,
                    order_id=order_id,
                    filled_avg_price=0.0,
                    submitted_limit_price=last_limit,
                    steps_attempted=step_idx + 1,
                )

        # Timeout reached without fill -> cancel cleanly (NEVER submit a market order!)
        try:
            self.trading.cancel_order_by_id(order_id)
        except Exception as exc:
            logger.warning("Cancel on timeout for order %s raised: %s", order_id, exc)

        return OrderExecutionOutcome(
            filled=False,
            status="cancelled_timeout",
            order_id=order_id,
            filled_avg_price=0.0,
            submitted_limit_price=last_limit,
            steps_attempted=len(step_prices),
        )
