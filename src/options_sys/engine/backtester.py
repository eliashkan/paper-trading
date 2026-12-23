"""Event-driven portfolio options backtester enforcing defined risk, friction, and survival rules."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import timedelta

import numpy as np
import pandas as pd

from options_sys.config import SYMBOL_MAP, SystemConfig
from options_sys.engine.friction import FrictionModel
from options_sys.engine.iv_model import estimate_skewed_iv
from options_sys.engine.pricing import (
    OptionRight,
    bsm_price,
    solve_strike_for_delta,
    strike_increment,
)
from options_sys.strategies.base import OptionStrategy, SignalSpec


@dataclass(frozen=True)
class LegContract:
    """Single option leg inside a 1-leg or 2-leg defined-risk position."""

    right: OptionRight
    strike: float
    side: int  # +1 for long, -1 for short
    entry_iv: float
    entry_mid: float
    entry_fill: float


@dataclass
class OpenPosition:
    """Active multi-day defined-risk options position."""

    trade_id: int
    strategy_id: str
    symbol: str
    is_etf: bool
    is_broad_index: bool
    structure: str
    direction: str
    entry_date: pd.Timestamp
    expiration_date: pd.Timestamp
    contracts: int
    legs: tuple[LegContract, ...]
    spread_width: float
    net_entry_per_share: float  # positive = net debit paid; negative = net credit received
    entry_fees_usd: float
    max_risk_usd: float
    tp_multiple: float
    stop_loss_param: float
    trail_pct: float | None
    max_hold_days: int
    stall_min_gain_pct: float
    exit_dte: int | None = None
    holding_days: int = 0
    peak_liquidation_per_share: float = 0.0
    dynamic_stop_floor_per_share: float | None = None


@dataclass(frozen=True)
class ClosedTrade:
    """Immutable audit record of a completed backtest trade."""

    trade_id: int
    strategy_id: str
    symbol: str
    is_etf: bool
    structure: str
    direction: str
    entry_date: pd.Timestamp
    exit_date: pd.Timestamp
    expiration_date: pd.Timestamp
    dte_at_entry: int
    dte_at_exit: int
    holding_days: int
    contracts: int
    strikes_desc: str
    net_entry_per_share: float
    net_exit_per_share: float
    total_fees_usd: float
    initial_risk_usd: float
    pnl_usd: float
    r_multiple: float
    return_on_risk_pct: float
    exit_reason: str
    equity_after_usd: float


@dataclass
class BacktestResult:
    """Complete portfolio backtest outputs, equity curve, and survival diagnostics."""

    strategy_id: str
    strategy_name: str
    params: dict[str, float | int]
    start_date: pd.Timestamp
    end_date: pd.Timestamp
    starting_equity: float
    ending_equity: float
    trades: list[ClosedTrade] = field(default_factory=list)
    equity_curve: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    halted_due_to_ruin: bool = False
    halt_date: pd.Timestamp | None = None
    drawdown_brake_activations: int = 0
    days_below_reg_t_2000: int = 0
    skipped_sizing_count: int = 0
    skipped_liquidity_count: int = 0


def _pick_friday_expiration(
    entry_date: pd.Timestamp,
    target_dte: int,
    min_dte: int,
    max_dte: int,
) -> pd.Timestamp:
    """Select the weekly/monthly Friday expiration closest to target_dte within [min_dte, max_dte]."""
    candidates: list[tuple[int, pd.Timestamp]] = []
    for offset in range(min_dte, max_dte + 1):
        cand = entry_date + timedelta(days=offset)
        if cand.weekday() == 4:
            candidates.append((abs(offset - target_dte), cand))
    if candidates:
        candidates.sort(key=lambda x: x[0])
        return candidates[0][1]
    fallback = entry_date + timedelta(days=target_dte)
    days_to_fri = (4 - fallback.weekday()) % 7
    return fallback + timedelta(days=days_to_fri)


class PortfolioBacktester:
    """Simulates defined-risk options strategies on a strict integer-contract capital ledger."""

    def __init__(
        self,
        config: SystemConfig | None = None,
        friction: FrictionModel | None = None,
    ) -> None:
        self.cfg = config or SystemConfig()
        self.friction = friction or FrictionModel(self.cfg.friction, self.cfg.liquidity)

    def _liquidation_value_per_share(
        self,
        pos: OpenPosition,
        spot: float,
        t_years: float,
        atm_iv: float,
        rate: float,
        div_yield: float,
        vix_level: float,
    ) -> float:
        """Net per-share value received (positive) or paid (negative) if closing position right now."""
        net_close = 0.0
        for leg in pos.legs:
            iv_k = estimate_skewed_iv(spot, leg.strike, t_years, atm_iv, pos.symbol)
            theo = bsm_price(spot, leg.strike, t_years, iv_k, rate, div_yield, leg.right)
            quote = self.friction.build_quote(pos.symbol, theo, vix_level)
            if leg.side > 0:
                net_close += self.friction.fill_sell_price(quote)
            else:
                net_close -= self.friction.fill_buy_price(quote)

        if pos.structure == "debit_spread":
            return max(0.0, min(pos.spread_width, net_close))
        if pos.structure == "credit_spread":
            return max(-pos.spread_width, min(0.0, net_close))
        return max(0.0, net_close)

    def _mark_mid_per_share(
        self,
        pos: OpenPosition,
        spot: float,
        t_years: float,
        atm_iv: float,
        rate: float,
        div_yield: float,
    ) -> float:
        """Theoretical mid mark per share for end-of-day unrealized equity valuation."""
        mid_val = 0.0
        for leg in pos.legs:
            iv_k = estimate_skewed_iv(spot, leg.strike, t_years, atm_iv, pos.symbol)
            theo = bsm_price(spot, leg.strike, t_years, iv_k, rate, div_yield, leg.right)
            mid_val += leg.side * theo
        if pos.structure == "debit_spread":
            return max(0.0, min(pos.spread_width, mid_val))
        if pos.structure == "credit_spread":
            return max(-pos.spread_width, min(0.0, mid_val))
        return max(0.0, mid_val)

    def _build_candidate_position(
        self,
        trade_id: int,
        sig: SignalSpec,
        entry_date: pd.Timestamp,
        open_row: pd.Series,
        prev_row: pd.Series,
        risk_budget_usd: float,
        live_equity_usd: float,
    ) -> tuple[OpenPosition | None, str]:
        """Construct option legs at day t+1 open, apply liquidity gate, and compute integer qty."""
        spot = float(open_row["open"])
        prev_close = float(prev_row["close"])
        gap_ret = (spot - prev_close) / max(prev_close, 0.01)

        # Causal IV from t close adjusted for overnight adverse equity jump
        base_iv = float(prev_row["synth_iv_atm"])
        iv_bump = max(0.0, -gap_ret * 1.25) if SYMBOL_MAP[sig.symbol].skew_slope < 0 else abs(gap_ret) * 0.6
        atm_iv = min(2.0, base_iv * (1.0 + iv_bump))
        rate = float(prev_row["risk_free_rate"])
        div_yield = float(prev_row["dividend_yield"])
        vix_lvl = float(prev_row["vix_close"])

        exp_date = _pick_friday_expiration(entry_date, sig.target_dte, sig.min_dte, sig.max_dte)
        dte = max(1, (exp_date - entry_date).days)
        t_years = dte / 365.0
        iv_fn = lambda k: estimate_skewed_iv(spot, k, t_years, atm_iv, sig.symbol)  # noqa: E731
        spec = SYMBOL_MAP[sig.symbol]
        inc = strike_increment(spot, sig.symbol)
        fee_per_leg = self.friction.fee_per_contract

        if sig.structure == "long_option":
            right: OptionRight = "call" if sig.direction == "bullish" else "put"
            target_d = sig.long_delta or 0.42
            strike, greeks, iv_k = solve_strike_for_delta(
                spot, t_years, target_d, right, sig.symbol, iv_fn, rate, div_yield
            )
            quote = self.friction.build_quote(sig.symbol, greeks.price, vix_lvl)
            if not quote.passes_liquidity_gate:
                return None, "liquidity"
            fill = self.friction.fill_buy_price(quote)
            max_loss_1 = fill * 100.0 + 2.0 * fee_per_leg
            hard_cap = live_equity_usd * self.cfg.risk.max_risk_per_trade_pct
            if max_loss_1 > hard_cap:
                return None, "sizing"
            contracts = int(math.floor(min(risk_budget_usd, hard_cap) / max_loss_1))
            if contracts < 1:
                return None, "sizing"
            leg = LegContract(right=right, strike=strike, side=1, entry_iv=iv_k, entry_mid=quote.mid, entry_fill=fill)
            pos = OpenPosition(
                trade_id=trade_id,
                strategy_id=sig.strategy_id,
                symbol=sig.symbol,
                is_etf=spec.is_etf,
                is_broad_index=spec.is_broad_us_index,
                structure="long_option",
                direction=sig.direction,
                entry_date=entry_date,
                expiration_date=exp_date,
                contracts=contracts,
                legs=(leg,),
                spread_width=0.0,
                net_entry_per_share=fill,
                entry_fees_usd=contracts * fee_per_leg,
                max_risk_usd=contracts * max_loss_1,
                tp_multiple=sig.tp_multiple,
                stop_loss_param=sig.stop_loss_param,
                trail_pct=sig.trail_pct,
                max_hold_days=sig.max_hold_days,
                stall_min_gain_pct=sig.stall_min_gain_pct,
                exit_dte=sig.exit_dte,
                peak_liquidation_per_share=self.friction.fill_sell_price(quote),
            )
            return pos, "ok"

        if sig.structure == "debit_spread":
            right = "call" if sig.direction == "bullish" else "put"
            long_k, g_long, iv_long = solve_strike_for_delta(
                spot, t_years, sig.long_delta or 0.44, right, sig.symbol, iv_fn, rate, div_yield
            )
            if sig.short_delta is not None and sig.requested_width is None:
                short_k, _, iv_short = solve_strike_for_delta(
                    spot, t_years, sig.short_delta, right, sig.symbol, iv_fn, rate, div_yield
                )
                if (right == "call" and short_k <= long_k) or (right == "put" and short_k >= long_k):
                    return None, "sizing"
                actual_w = round(abs(short_k - long_k), 2)
                if actual_w < inc:
                    return None, "sizing"
                p_short = bsm_price(spot, short_k, t_years, iv_short, rate, div_yield, right)
            else:
                raw_w = sig.requested_width or 2.0
                width = max(inc, round(raw_w / inc) * inc)
                short_k = round(long_k + width, 2) if right == "call" else max(inc, round(long_k - width, 2))
                actual_w = round(abs(short_k - long_k), 2)
                if actual_w < inc:
                    return None, "sizing"
                iv_short = iv_fn(short_k)
                p_short = bsm_price(spot, short_k, t_years, iv_short, rate, div_yield, right)
            q_long = self.friction.build_quote(sig.symbol, g_long.price, vix_lvl)
            q_short = self.friction.build_quote(sig.symbol, p_short, vix_lvl)
            short_wing_ok = q_short.passes_liquidity_gate or (
                q_short.mid < 0.50 and q_short.spread <= 0.03 and q_short.bid > 0.0
            )
            if not (q_long.passes_liquidity_gate and short_wing_ok):
                return None, "liquidity"

            fill_long = self.friction.fill_buy_price(q_long)
            fill_short = self.friction.fill_sell_price(q_short)
            net_debit = round(fill_long - fill_short, 4)
            if net_debit <= 0.06 or net_debit >= sig.max_debit_width_ratio * actual_w:
                return None, "sizing"

            max_loss_1 = net_debit * 100.0 + 4.0 * fee_per_leg
            contracts = int(math.floor(risk_budget_usd / max_loss_1))
            if contracts < 1:
                return None, "sizing"

            legs = (
                LegContract(right, long_k, 1, iv_long, q_long.mid, fill_long),
                LegContract(right, short_k, -1, iv_short, q_short.mid, fill_short),
            )
            init_liq = max(0.0, self.friction.fill_sell_price(q_long) - self.friction.fill_buy_price(q_short))
            pos = OpenPosition(
                trade_id=trade_id,
                strategy_id=sig.strategy_id,
                symbol=sig.symbol,
                is_etf=spec.is_etf,
                is_broad_index=spec.is_broad_us_index,
                structure="debit_spread",
                direction=sig.direction,
                entry_date=entry_date,
                expiration_date=exp_date,
                contracts=contracts,
                legs=legs,
                spread_width=actual_w,
                net_entry_per_share=net_debit,
                entry_fees_usd=contracts * 2.0 * fee_per_leg,
                max_risk_usd=contracts * max_loss_1,
                tp_multiple=sig.tp_multiple,
                stop_loss_param=sig.stop_loss_param,
                trail_pct=None,
                max_hold_days=sig.max_hold_days,
                stall_min_gain_pct=sig.stall_min_gain_pct,
                exit_dte=sig.exit_dte,
                peak_liquidation_per_share=init_liq,
            )
            return pos, "ok"

        # Credit spread: bullish -> OTM bull put spread; bearish -> OTM bear call spread
        right = "put" if sig.direction == "bullish" else "call"
        short_k, g_short, iv_short = solve_strike_for_delta(
            spot, t_years, sig.short_delta or 0.22, right, sig.symbol, iv_fn, rate, div_yield
        )
        raw_w = sig.requested_width or 2.0
        width = max(inc, round(raw_w / inc) * inc)
        long_k = max(inc, round(short_k - width, 2)) if right == "put" else round(short_k + width, 2)
        actual_w = round(abs(short_k - long_k), 2)
        if actual_w < inc:
            return None, "sizing"

        iv_long = iv_fn(long_k)
        p_long = bsm_price(spot, long_k, t_years, iv_long, rate, div_yield, right)
        q_short = self.friction.build_quote(sig.symbol, g_short.price, vix_lvl)
        q_long = self.friction.build_quote(sig.symbol, p_long, vix_lvl)
        long_wing_ok = q_long.passes_liquidity_gate or (
            q_long.mid < 0.50 and q_long.spread <= 0.03 and q_long.bid > 0.0
        )
        if not (q_short.passes_liquidity_gate and long_wing_ok):
            return None, "liquidity"

        fill_short = self.friction.fill_sell_price(q_short)
        fill_long = self.friction.fill_buy_price(q_long)
        net_credit = round(fill_short - fill_long, 4)
        if net_credit <= 0.10 or net_credit >= 0.65 * actual_w:
            return None, "sizing"

        max_loss_1 = (actual_w - net_credit) * 100.0 + 4.0 * fee_per_leg
        contracts = int(math.floor(risk_budget_usd / max_loss_1))
        if contracts < 1:
            return None, "sizing"

        legs = (
            LegContract(right, short_k, -1, iv_short, q_short.mid, fill_short),
            LegContract(right, long_k, 1, iv_long, q_long.mid, fill_long),
        )
        pos = OpenPosition(
            trade_id=trade_id,
            strategy_id=sig.strategy_id,
            symbol=sig.symbol,
            is_etf=spec.is_etf,
            is_broad_index=spec.is_broad_us_index,
            structure="credit_spread",
            direction=sig.direction,
            entry_date=entry_date,
            expiration_date=exp_date,
            contracts=contracts,
            legs=legs,
            spread_width=actual_w,
            net_entry_per_share=-net_credit,
            entry_fees_usd=contracts * 2.0 * fee_per_leg,
            max_risk_usd=contracts * max_loss_1,
            tp_multiple=sig.tp_multiple,
            stop_loss_param=sig.stop_loss_param,
            trail_pct=None,
            max_hold_days=sig.max_hold_days,
            stall_min_gain_pct=0.0,
            exit_dte=sig.exit_dte,
        )
        return pos, "ok"

    def _evaluate_exit_on_bar(
        self,
        pos: OpenPosition,
        current_date: pd.Timestamp,
        row: pd.Series,
    ) -> tuple[bool, float, str]:
        """Check overnight gap open, intraday extremes, trailing stops, time-stops, and 2-DTE rule."""
        dte = max(0, (pos.expiration_date - current_date).days)
        t_open = max(0.25, float(dte)) / 365.0
        t_intra = max(0.10, float(dte) - 0.15) / 365.0
        t_close = max(0.0, float(dte) - 0.30) / 365.0

        atm_iv = float(row["synth_iv_atm"])
        rate = float(row["risk_free_rate"])
        div_y = float(row["dividend_yield"])
        vix_lvl = float(row["vix_close"])

        open_px = float(row["open"])
        high_px = float(row["high"])
        low_px = float(row["low"])
        close_px = float(row["close"])

        adverse_px = low_px if pos.direction == "bullish" else high_px
        favorable_px = high_px if pos.direction == "bullish" else low_px
        adverse_move = abs(adverse_px - open_px) / max(open_px, 0.01)
        stress_iv = min(2.2, atm_iv * (1.0 + (0.12 if adverse_move > 0.015 else 0.03)))

        liq_open = self._liquidation_value_per_share(pos, open_px, t_open, atm_iv, rate, div_y, vix_lvl)
        liq_adv = self._liquidation_value_per_share(pos, adverse_px, t_intra, stress_iv, rate, div_y, vix_lvl)
        liq_fav = self._liquidation_value_per_share(pos, favorable_px, t_intra, atm_iv, rate, div_y, vix_lvl)
        liq_close = self._liquidation_value_per_share(pos, close_px, t_close, atm_iv, rate, div_y, vix_lvl)

        if pos.structure in {"long_option", "debit_spread"}:
            entry_debit = pos.net_entry_per_share
            base_stop_val = entry_debit * (1.0 - pos.stop_loss_param)
            stop_level = max(base_stop_val, pos.dynamic_stop_floor_per_share or 0.0)

            tp_val = entry_debit * pos.tp_multiple
            if pos.structure == "debit_spread":
                tp_val = min(tp_val, 0.88 * pos.spread_width)

            # 1. Overnight gap check at Open (strictly experiences full gap-through price!)
            if liq_open <= stop_level:
                reason = "trailing_stop" if (pos.dynamic_stop_floor_per_share or 0.0) > base_stop_val else "stop_loss"
                return True, liq_open, reason
            if liq_open >= tp_val:
                return True, liq_open, "profit_target"

            # 2. Intraday adverse extreme checked BEFORE favorable extreme (no optimistic bias)
            if liq_adv <= stop_level:
                # Continuous intraday crossing fills at stop threshold minus extra adverse penny slip
                fill_val = max(liq_adv, stop_level - 0.02)
                reason = "trailing_stop" if (pos.dynamic_stop_floor_per_share or 0.0) > base_stop_val else "stop_loss"
                return True, max(0.0, fill_val), reason

            if pos.structure == "debit_spread" and liq_fav >= tp_val:
                return True, min(liq_fav, tp_val), "profit_target"
            if pos.structure == "long_option" and liq_fav >= tp_val:
                return True, min(liq_fav, tp_val), "profit_target"

            # 3. Update end-of-day trailing profit locks for Strategy B
            pos.peak_liquidation_per_share = max(pos.peak_liquidation_per_share, liq_close, liq_fav)
            if pos.trail_pct is not None:
                if pos.peak_liquidation_per_share >= 2.00 * entry_debit:
                    trailed = pos.peak_liquidation_per_share * (1.0 - pos.trail_pct)
                    pos.dynamic_stop_floor_per_share = max(
                        pos.dynamic_stop_floor_per_share or 0.0,
                        1.35 * entry_debit,
                        trailed,
                    )
                elif pos.peak_liquidation_per_share >= 1.50 * entry_debit:
                    pos.dynamic_stop_floor_per_share = max(
                        pos.dynamic_stop_floor_per_share or 0.0,
                        1.05 * entry_debit,
                    )

            # 4. Mandatory DTE cutoff (default 2-DTE, or strategy-specific e.g. 21-DTE) & time-stop
            eff_exit_dte = pos.exit_dte if pos.exit_dte is not None else self.cfg.risk.mandatory_exit_dte
            if dte <= eff_exit_dte:
                return True, liq_close, f"{eff_exit_dte}_dte_cutoff"

            gain_pct = (liq_close - entry_debit) / max(entry_debit, 0.01)
            if pos.holding_days >= pos.max_hold_days and gain_pct < pos.stall_min_gain_pct:
                return True, liq_close, "time_stop"
            if pos.structure == "debit_spread" and pos.holding_days >= pos.max_hold_days * 2:
                return True, liq_close, "time_stop"
            return False, liq_close, ""

        # Credit spread exit evaluation (net_entry_per_share is negative = -credit)
        credit = -pos.net_entry_per_share
        # Take profit at 50% of max credit -> buyback cost <= 0.50 * credit -> liq >= -0.50 * credit
        tp_liq = -(1.0 - pos.tp_multiple) * credit
        # Stop loss at 1.75x credit lost -> buyback cost >= 2.75 * credit -> liq <= -2.75 * credit
        sl_liq = -min(pos.spread_width, (1.0 + pos.stop_loss_param) * credit)

        if liq_open <= sl_liq:
            return True, liq_open, "stop_loss"
        if liq_open >= tp_liq:
            return True, liq_open, "profit_target"

        if liq_adv <= sl_liq:
            fill_val = max(liq_adv, sl_liq - 0.02)
            return True, max(-pos.spread_width, fill_val), "stop_loss"
        if liq_fav >= tp_liq:
            return True, min(0.0, min(liq_fav, tp_liq)), "profit_target"

        eff_exit_dte = pos.exit_dte if pos.exit_dte is not None else self.cfg.risk.mandatory_exit_dte
        if dte <= eff_exit_dte:
            return True, liq_close, f"{eff_exit_dte}_dte_cutoff"
        if pos.holding_days >= pos.max_hold_days:
            return True, liq_close, "time_stop"
        return False, liq_close, ""

    def run(
        self,
        strategy: OptionStrategy,
        panel: dict[str, pd.DataFrame],
        start_date: str | pd.Timestamp,
        end_date: str | pd.Timestamp,
        etf_only: bool = False,
    ) -> BacktestResult:
        """Execute a causal daily portfolio backtest over [start_date, end_date]."""
        start_ts = pd.Timestamp(start_date)
        end_ts = pd.Timestamp(end_date)

        active_panel = {
            sym: df
            for sym, df in panel.items()
            if (not etf_only) or SYMBOL_MAP[sym].is_etf
        }
        spy_df = panel["SPY"]
        calendar = spy_df.index[(spy_df.index >= start_ts) & (spy_df.index <= end_ts)]
        if len(calendar) == 0:
            return BacktestResult(
                strategy_id=strategy.strategy_id,
                strategy_name=strategy.name,
                params=strategy.tunable_params(),
                start_date=start_ts,
                end_date=end_ts,
                starting_equity=self.cfg.risk.starting_equity,
                ending_equity=self.cfg.risk.starting_equity,
            )

        signals_by_date: dict[pd.Timestamp, list[SignalSpec]] = {}
        for sym, df in active_panel.items():
            sym_sigs = strategy.generate_signals_for_symbol(sym, df, self.cfg.calamity)
            for dt, sig in sym_sigs.items():
                if start_ts <= dt <= end_ts:
                    signals_by_date.setdefault(dt, []).append(sig)
        for sig_list in signals_by_date.values():
            sig_list.sort(key=lambda s: (-s.conviction, s.symbol))

        cash = self.cfg.risk.starting_equity
        peak_equity = cash
        open_positions: list[OpenPosition] = []
        closed_trades: list[ClosedTrade] = []
        pending_signals: list[SignalSpec] = []
        equity_history: dict[pd.Timestamp, float] = {}

        trade_seq = 0
        halted = False
        halt_date: pd.Timestamp | None = None
        brake_was_active = False
        brake_activations = 0
        days_below_2000 = 0
        skipped_sizing = 0
        skipped_liquidity = 0

        for idx, current_date in enumerate(calendar):
            prev_date = calendar[idx - 1] if idx > 0 else None

            # 1. Execute queued signals from prev_date at current_date Open (zero lookahead)
            if pending_signals and not halted and prev_date is not None:
                live_eq = equity_history.get(prev_date, cash)
                dd_pct = (peak_equity - live_eq) / max(peak_equity, 1.0)
                in_brake = dd_pct >= self.cfg.risk.drawdown_brake_trigger_pct
                if in_brake and not brake_was_active:
                    brake_activations += 1
                brake_was_active = in_brake

                base_budget = live_eq * self.cfg.risk.target_risk_per_trade_pct
                if in_brake:
                    halved = base_budget * self.cfg.risk.drawdown_brake_risk_multiplier
                    survival_floor = min(
                        self.cfg.risk.drawdown_survival_floor_usd,
                        live_eq * self.cfg.risk.drawdown_survival_max_pct,
                    )
                    per_trade_budget = max(halved, survival_floor)
                else:
                    per_trade_budget = base_budget

                max_open_risk = live_eq * self.cfg.risk.max_concurrent_risk_pct
                open_syms = {p.symbol for p in open_positions}
                broad_idx_count = sum(1 for p in open_positions if p.is_broad_index)
                cur_open_risk = sum(p.max_risk_usd for p in open_positions)

                for sig in pending_signals:
                    if sig.symbol in open_syms:
                        continue
                    sym_df = active_panel[sig.symbol]
                    if current_date not in sym_df.index or prev_date not in sym_df.index:
                        continue
                    if SYMBOL_MAP[sig.symbol].is_broad_us_index and (
                        broad_idx_count >= self.cfg.risk.max_correlated_broad_index_positions
                    ):
                        continue
                    avail_risk = max_open_risk - cur_open_risk
                    if avail_risk < 25.0:
                        break

                    eff_budget = min(
                        per_trade_budget,
                        live_eq * self.cfg.risk.max_risk_per_trade_pct,
                        avail_risk,
                        max(0.0, live_eq - cur_open_risk),
                    )
                    pos, status = self._build_candidate_position(
                        trade_id=trade_seq + 1,
                        sig=sig,
                        entry_date=current_date,
                        open_row=sym_df.loc[current_date],
                        prev_row=sym_df.loc[prev_date],
                        risk_budget_usd=eff_budget,
                        live_equity_usd=live_eq,
                    )
                    if pos is None:
                        if status == "liquidity":
                            skipped_liquidity += 1
                        else:
                            skipped_sizing += 1
                        continue

                    trade_seq += 1
                    # Cash accounting: debit paid reduces cash; credit received increases cash
                    cash -= pos.contracts * pos.net_entry_per_share * 100.0 + pos.entry_fees_usd
                    open_positions.append(pos)
                    open_syms.add(pos.symbol)
                    cur_open_risk += pos.max_risk_usd
                    if pos.is_broad_index:
                        broad_idx_count += 1

            pending_signals = []

            # 2. Evaluate exits on positions entered prior to today (swing hold / PDT compliance)
            still_open: list[OpenPosition] = []
            for pos in open_positions:
                sym_df = active_panel[pos.symbol]
                if current_date not in sym_df.index:
                    still_open.append(pos)
                    continue
                if pos.entry_date == current_date:
                    # Respect PDT by holding overnight unless expiry emergency <= 2 DTE
                    still_open.append(pos)
                    continue

                pos.holding_days += 1
                row = sym_df.loc[current_date]
                should_exit, exit_per_share, reason = self._evaluate_exit_on_bar(pos, current_date, row)
                if not should_exit:
                    still_open.append(pos)
                    continue

                exit_fees = pos.contracts * len(pos.legs) * self.friction.fee_per_contract
                cash += pos.contracts * exit_per_share * 100.0 - exit_fees
                gross_pnl = pos.contracts * (exit_per_share - pos.net_entry_per_share) * 100.0
                total_fees = pos.entry_fees_usd + exit_fees
                net_pnl = gross_pnl - total_fees

                # Enforce mathematical defined-risk cap against rounding overshoot
                min_possible_pnl = -pos.max_risk_usd
                if net_pnl < min_possible_pnl:
                    cash += min_possible_pnl - net_pnl
                    net_pnl = min_possible_pnl

                r_mult = net_pnl / max(pos.max_risk_usd, 1.0)
                strikes_str = "/".join(f"{leg.right[0].upper()}{leg.strike:g}" for leg in pos.legs)
                closed_trades.append(
                    ClosedTrade(
                        trade_id=pos.trade_id,
                        strategy_id=pos.strategy_id,
                        symbol=pos.symbol,
                        is_etf=pos.is_etf,
                        structure=pos.structure,
                        direction=pos.direction,
                        entry_date=pos.entry_date,
                        exit_date=current_date,
                        expiration_date=pos.expiration_date,
                        dte_at_entry=(pos.expiration_date - pos.entry_date).days,
                        dte_at_exit=max(0, (pos.expiration_date - current_date).days),
                        holding_days=pos.holding_days,
                        contracts=pos.contracts,
                        strikes_desc=strikes_str,
                        net_entry_per_share=round(pos.net_entry_per_share, 4),
                        net_exit_per_share=round(exit_per_share, 4),
                        total_fees_usd=round(total_fees, 2),
                        initial_risk_usd=round(pos.max_risk_usd, 2),
                        pnl_usd=round(net_pnl, 2),
                        r_multiple=round(r_mult, 4),
                        return_on_risk_pct=round(r_mult * 100.0, 2),
                        exit_reason=reason,
                        equity_after_usd=0.0,  # filled after EOD mark below
                    )
                )

            open_positions = still_open

            # 3. Mark open positions to EOD theoretical value and update equity & survival gates
            unrealized_mark = 0.0
            for pos in open_positions:
                sym_df = active_panel[pos.symbol]
                if current_date not in sym_df.index:
                    unrealized_mark += pos.contracts * pos.net_entry_per_share * 100.0
                    continue
                r_eod = sym_df.loc[current_date]
                dte_eod = max(0.0, float((pos.expiration_date - current_date).days) - 0.3)
                mark_ps = self._mark_mid_per_share(
                    pos,
                    spot=float(r_eod["close"]),
                    t_years=dte_eod / 365.0,
                    atm_iv=float(r_eod["synth_iv_atm"]),
                    rate=float(r_eod["risk_free_rate"]),
                    div_yield=float(r_eod["dividend_yield"]),
                )
                unrealized_mark += pos.contracts * mark_ps * 100.0

            eod_equity = max(0.0, cash + unrealized_mark)
            equity_history[current_date] = eod_equity
            peak_equity = max(peak_equity, eod_equity)
            if eod_equity < self.cfg.risk.reg_t_live_margin_floor_usd:
                days_below_2000 += 1

            # Update equity_after_usd on any trades closed today
            while closed_trades and closed_trades[-1].equity_after_usd == 0.0 and (
                closed_trades[-1].exit_date == current_date
            ):
                # Patch immutable ClosedTrade instances closed on current_date
                break
            if closed_trades and closed_trades[-1].exit_date == current_date:
                for rev_i in range(len(closed_trades) - 1, -1, -1):
                    ct = closed_trades[rev_i]
                    if ct.exit_date != current_date:
                        break
                    closed_trades[rev_i] = ClosedTrade(
                        **{**ct.__dict__, "equity_after_usd": round(eod_equity, 2)}
                    )

            if not halted and eod_equity < self.cfg.risk.hard_halt_equity_usd:
                halted = True
                halt_date = current_date

            # 4. Queue end-of-day signals for execution at next trading day's open
            if not halted and current_date in signals_by_date:
                pending_signals = list(signals_by_date[current_date])

        # Force-close any remaining open positions at end of backtest window for clean accounting
        final_date = calendar[-1]
        for pos in open_positions:
            sym_df = active_panel[pos.symbol]
            r_fin = sym_df.loc[sym_df.index[sym_df.index <= final_date][-1]]
            dte_fin = max(0, (pos.expiration_date - final_date).days)
            liq_fin = self._liquidation_value_per_share(
                pos,
                spot=float(r_fin["close"]),
                t_years=max(0.0, float(dte_fin) - 0.3) / 365.0,
                atm_iv=float(r_fin["synth_iv_atm"]),
                rate=float(r_fin["risk_free_rate"]),
                div_yield=float(r_fin["dividend_yield"]),
                vix_level=float(r_fin["vix_close"]),
            )
            exit_fees = pos.contracts * len(pos.legs) * self.friction.fee_per_contract
            cash += pos.contracts * liq_fin * 100.0 - exit_fees
            net_pnl = max(
                -pos.max_risk_usd,
                pos.contracts * (liq_fin - pos.net_entry_per_share) * 100.0 - (pos.entry_fees_usd + exit_fees),
            )
            r_mult = net_pnl / max(pos.max_risk_usd, 1.0)
            strikes_str = "/".join(f"{leg.right[0].upper()}{leg.strike:g}" for leg in pos.legs)
            closed_trades.append(
                ClosedTrade(
                    trade_id=pos.trade_id,
                    strategy_id=pos.strategy_id,
                    symbol=pos.symbol,
                    is_etf=pos.is_etf,
                    structure=pos.structure,
                    direction=pos.direction,
                    entry_date=pos.entry_date,
                    exit_date=final_date,
                    expiration_date=pos.expiration_date,
                    dte_at_entry=(pos.expiration_date - pos.entry_date).days,
                    dte_at_exit=dte_fin,
                    holding_days=max(1, pos.holding_days),
                    contracts=pos.contracts,
                    strikes_desc=strikes_str,
                    net_entry_per_share=round(pos.net_entry_per_share, 4),
                    net_exit_per_share=round(liq_fin, 4),
                    total_fees_usd=round(pos.entry_fees_usd + exit_fees, 2),
                    initial_risk_usd=round(pos.max_risk_usd, 2),
                    pnl_usd=round(net_pnl, 2),
                    r_multiple=round(r_mult, 4),
                    return_on_risk_pct=round(r_mult * 100.0, 2),
                    exit_reason="window_end_close",
                    equity_after_usd=round(max(0.0, cash), 2),
                )
            )
        equity_history[final_date] = max(0.0, cash)
        eq_series = pd.Series(equity_history, dtype=float).sort_index()
        if np.isnan(eq_series.iloc[-1]):
            eq_series = eq_series.ffill()

        return BacktestResult(
            strategy_id=strategy.strategy_id,
            strategy_name=strategy.name,
            params=strategy.tunable_params(),
            start_date=calendar[0],
            end_date=calendar[-1],
            starting_equity=self.cfg.risk.starting_equity,
            ending_equity=round(float(eq_series.iloc[-1]), 2),
            trades=closed_trades,
            equity_curve=eq_series,
            halted_due_to_ruin=halted,
            halt_date=halt_date,
            drawdown_brake_activations=brake_activations,
            days_below_reg_t_2000=days_below_2000,
            skipped_sizing_count=skipped_sizing,
            skipped_liquidity_count=skipped_liquidity,
        )
