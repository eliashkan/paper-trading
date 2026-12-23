"""Zero-lookahead fractional-share ETF portfolio backtester with realistic slippage and T-bill toggle."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
import pandas as pd

from options_sys.config import SystemConfig
from options_sys.engine.backtester import BacktestResult, ClosedTrade

LEVERAGED_ETFS = frozenset({"SSO", "QLD", "UPRO", "TQQQ"})


@dataclass
class EtfPosition:
    """Open fractional-share ETF position tracked for FIFO trade-level attribution."""

    trade_id: int
    symbol: str
    shares: float
    entry_date: pd.Timestamp
    entry_price: float
    entry_notional: float
    entry_slip_usd: float


class EtfStrategy(ABC):
    """Abstract base class for proven ETF strategies (strictly <= 3 tunable parameters)."""

    strategy_id: str
    name: str
    requires_level_3: bool = False
    is_etf_strategy: bool = True

    @abstractmethod
    def tunable_params(self) -> dict[str, float | int]:
        """Return tunable parameter dictionary (strictly <= 3 keys)."""

    @abstractmethod
    def param_grid(self) -> list[dict[str, float | int]]:
        """Return coarse low-dimensional parameter grid."""

    @abstractmethod
    def with_params(self, **kwargs: float | int) -> EtfStrategy:
        """Return a new instance with updated parameter values."""

    @abstractmethod
    def target_weights_on_date(
        self,
        date_idx: int,
        current_date: pd.Timestamp,
        current_weights: dict[str, float],
        panel: dict[str, pd.DataFrame],
        calendar: pd.DatetimeIndex,
    ) -> dict[str, float] | None:
        """Return desired end-of-day target portfolio weights (sum <= 1.0) or None to hold.

        All calculations must strictly inspect data <= current_date (executed at next open).
        """

    def validate_param_budget(self) -> None:
        params = self.tunable_params()
        if len(params) > 3:
            raise ValueError(f"ETF Strategy {self.strategy_id} violates <= 3 param cap: {params}")


class EtfPortfolioBacktester:
    """Simulates unlevered or regime-gated ETF strategies on a $2,500 fractional-share ledger.

    - Signals at day t close execute at day t+1 Open (zero lookahead).
    - Zero commission (Alpaca US ETFs), realistic 5 bps slippage (8 bps on 2x ETFs),
      plus 0.3 bps sell-side regulatory fee drag (doubled under 2x stress).
    - Optional `cash_earns_bil=True` parks unallocated cash in actual BIL T-bill total return.
    """

    def __init__(
        self,
        config: SystemConfig | None = None,
        base_slippage_bps: float = 5.0,
        leveraged_slippage_bps: float = 8.0,
        stress_multiplier: float = 1.0,
        cash_earns_bil: bool = False,
        enforce_ruin_halt: bool = True,
    ) -> None:
        self.cfg = config or SystemConfig()
        self.base_slippage_bps = base_slippage_bps
        self.leveraged_slippage_bps = leveraged_slippage_bps
        self.stress_multiplier = stress_multiplier
        self.cash_earns_bil = cash_earns_bil
        self.enforce_ruin_halt = enforce_ruin_halt

    def _slip_rate(self, symbol: str) -> float:
        bps = self.leveraged_slippage_bps if symbol in LEVERAGED_ETFS else self.base_slippage_bps
        return (bps * self.stress_multiplier) / 10_000.0

    def _sell_reg_fee_rate(self) -> float:
        # SEC + FINRA TAF conservative equivalent ~0.3 bps on notional sold
        return (0.3 * self.stress_multiplier) / 10_000.0

    def run(
        self,
        strategy: EtfStrategy,
        panel: dict[str, pd.DataFrame],
        start_date: str | pd.Timestamp,
        end_date: str | pd.Timestamp,
        bil_df: pd.DataFrame | None = None,
    ) -> BacktestResult:
        """Run a strictly causal daily ETF portfolio simulation over [start_date, end_date]."""
        start_ts = pd.Timestamp(start_date)
        end_ts = pd.Timestamp(end_date)

        spy_df = panel["SPY"]
        full_calendar = spy_df.index
        mask = (full_calendar >= start_ts) & (full_calendar <= end_ts)
        calendar = full_calendar[mask]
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

        bil_daily_ret: pd.Series | None = None
        if self.cash_earns_bil and bil_df is not None and not bil_df.empty:
            bil_aligned = bil_df["close"].reindex(full_calendar).ffill().bfill()
            bil_daily_ret = bil_aligned.pct_change().fillna(0.0).clip(lower=-0.01, upper=0.01)

        cash = float(self.cfg.risk.starting_equity)
        positions: dict[str, EtfPosition] = {}
        closed_trades: list[ClosedTrade] = []
        equity_history: dict[pd.Timestamp, float] = {}
        pending_weights: dict[str, float] | None = None

        trade_seq = 0
        halted = False
        halt_date: pd.Timestamp | None = None
        days_below_2000 = 0
        peak_equity = cash
        brake_was_active = False
        brake_activations = 0

        for step_i, current_date in enumerate(calendar):
            # 0. Accrue daily T-bill return on idle cash when BIL cash sweep enabled
            if self.cash_earns_bil and bil_daily_ret is not None and step_i > 0 and cash > 0.0:
                r_bil = float(bil_daily_ret.loc[current_date])
                cash *= 1.0 + r_bil

            # 1. Execute pending target weights from prev close at current_date OPEN
            if pending_weights is not None and not halted:
                open_prices: dict[str, float] = {}
                est_equity = cash
                for sym, pos in positions.items():
                    sdf = panel[sym]
                    px = float(sdf.loc[current_date, "open"]) if current_date in sdf.index else pos.entry_price
                    open_prices[sym] = px
                    est_equity += pos.shares * px

                for sym in pending_weights:
                    if sym not in open_prices and sym in panel and current_date in panel[sym].index:
                        open_prices[sym] = float(panel[sym].loc[current_date, "open"])

                # Normalize defensively to prevent unintended leverage > 1.0
                clean_weights = {s: max(0.0, float(w)) for s, w in pending_weights.items() if w > 1e-6}
                total_w = sum(clean_weights.values())
                if total_w > 1.0:
                    clean_weights = {s: w / total_w for s, w in clean_weights.items()}

                # 1a. Execute reductions/exits FIRST to free cash
                for sym in list(positions.keys()):
                    pos = positions[sym]
                    if sym not in open_prices:
                        continue
                    open_px = open_prices[sym]
                    target_w = clean_weights.get(sym, 0.0)
                    target_val = est_equity * target_w
                    cur_val = pos.shares * open_px
                    delta_val = target_val - cur_val

                    # Skip tiny rebalance noise (< 2% of equity) unless full exit
                    if target_w > 0.0 and abs(delta_val) < 0.02 * est_equity:
                        continue
                    if delta_val >= 0.0:
                        continue

                    shares_to_sell = pos.shares if target_w == 0.0 else min(pos.shares, (-delta_val) / open_px)
                    slip_r = self._slip_rate(sym)
                    reg_r = self._sell_reg_fee_rate()
                    fill_px = open_px * (1.0 - slip_r)
                    gross_proceeds = shares_to_sell * fill_px
                    reg_fee = gross_proceeds * reg_r
                    slip_cost = shares_to_sell * (open_px - fill_px)
                    cash += gross_proceeds - reg_fee

                    frac = shares_to_sell / max(pos.shares, 1e-12)
                    alloc_entry = pos.entry_notional * frac
                    entry_slip_part = pos.entry_slip_usd * frac
                    pnl = (gross_proceeds - reg_fee) - alloc_entry
                    r_mult = pnl / max(alloc_entry, 1.0)
                    hold_d = max(1, int((current_date - pos.entry_date).days * 5 / 7))

                    closed_trades.append(
                        ClosedTrade(
                            trade_id=pos.trade_id,
                            strategy_id=strategy.strategy_id,
                            symbol=sym,
                            is_etf=True,
                            structure="etf_shares",
                            direction="bullish",
                            entry_date=pos.entry_date,
                            exit_date=current_date,
                            expiration_date=current_date,
                            dte_at_entry=0,
                            dte_at_exit=0,
                            holding_days=hold_d,
                            contracts=1,
                            strikes_desc=f"{shares_to_sell:.3f}sh",
                            net_entry_per_share=round(pos.entry_price, 4),
                            net_exit_per_share=round(fill_px, 4),
                            total_fees_usd=round(entry_slip_part + slip_cost + reg_fee, 2),
                            initial_risk_usd=round(alloc_entry, 2),
                            pnl_usd=round(pnl, 2),
                            r_multiple=round(r_mult, 4),
                            return_on_risk_pct=round(r_mult * 100.0, 2),
                            exit_reason="rebalance_exit" if target_w == 0.0 else "partial_rebalance",
                            equity_after_usd=round(est_equity, 2),
                        )
                    )

                    if target_w == 0.0 or (pos.shares - shares_to_sell) <= 1e-8:
                        del positions[sym]
                    else:
                        pos.shares -= shares_to_sell
                        pos.entry_notional -= alloc_entry
                        pos.entry_slip_usd -= entry_slip_part

                # 1b. Execute additions/entries using available cash
                for sym, target_w in clean_weights.items():
                    if sym not in open_prices or cash < 1.0:
                        continue
                    open_px = open_prices[sym]
                    cur_val = positions[sym].shares * open_px if sym in positions else 0.0
                    target_val = est_equity * target_w
                    buy_val = min(target_val - cur_val, cash)
                    if buy_val < 0.02 * est_equity or buy_val < 5.0:
                        continue

                    slip_r = self._slip_rate(sym)
                    fill_px = open_px * (1.0 + slip_r)
                    shares_bought = buy_val / fill_px
                    slip_cost = shares_bought * (fill_px - open_px)
                    cash = max(0.0, cash - buy_val)

                    if sym in positions:
                        pos = positions[sym]
                        total_sh = pos.shares + shares_bought
                        pos.entry_notional += buy_val
                        pos.entry_slip_usd += slip_cost
                        pos.entry_price = pos.entry_notional / max(total_sh, 1e-12)
                        pos.shares = total_sh
                    else:
                        trade_seq += 1
                        positions[sym] = EtfPosition(
                            trade_id=trade_seq,
                            symbol=sym,
                            shares=shares_bought,
                            entry_date=current_date,
                            entry_price=fill_px,
                            entry_notional=buy_val,
                            entry_slip_usd=slip_cost,
                        )

            pending_weights = None

            # 2. End-of-day mark-to-market
            mv = 0.0
            cur_weights: dict[str, float] = {}
            for sym, pos in positions.items():
                sdf = panel[sym]
                px = float(sdf.loc[current_date, "close"]) if current_date in sdf.index else pos.entry_price
                mv += pos.shares * px
            eod_eq = max(0.0, cash + mv)
            if eod_eq > 0.0:
                for sym, pos in positions.items():
                    sdf = panel[sym]
                    px = float(sdf.loc[current_date, "close"]) if current_date in sdf.index else pos.entry_price
                    cur_weights[sym] = (pos.shares * px) / eod_eq

            equity_history[current_date] = eod_eq
            peak_equity = max(peak_equity, eod_eq)
            dd_pct = (peak_equity - eod_eq) / max(peak_equity, 1.0)
            in_brake = dd_pct >= self.cfg.risk.drawdown_brake_trigger_pct
            if in_brake and not brake_was_active:
                brake_activations += 1
            brake_was_active = in_brake

            if eod_eq < self.cfg.risk.reg_t_live_margin_floor_usd:
                days_below_2000 += 1

            if self.enforce_ruin_halt and not halted and eod_eq < self.cfg.risk.hard_halt_equity_usd:
                halted = True
                halt_date = current_date
                # Liquidate at next open to lock remaining capital safely
                pending_weights = {}
                continue

            # 3. Compute causal end-of-day signals (executed at next trading session OPEN)
            if not halted:
                next_w = strategy.target_weights_on_date(step_i, current_date, cur_weights, panel, calendar)
                if next_w is not None:
                    pending_weights = next_w

        # Close remaining positions cleanly for complete trade attribution at window end
        final_date = calendar[-1]
        for sym, pos in list(positions.items()):
            sdf = panel[sym]
            close_px = float(sdf.loc[sdf.index[sdf.index <= final_date][-1], "close"])
            slip_r = self._slip_rate(sym)
            reg_r = self._sell_reg_fee_rate()
            fill_px = close_px * (1.0 - slip_r)
            gross_proc = pos.shares * fill_px
            reg_fee = gross_proc * reg_r
            slip_cost = pos.shares * (close_px - fill_px)
            cash += gross_proc - reg_fee
            pnl = (gross_proc - reg_fee) - pos.entry_notional
            r_mult = pnl / max(pos.entry_notional, 1.0)
            hold_d = max(1, int((final_date - pos.entry_date).days * 5 / 7))
            closed_trades.append(
                ClosedTrade(
                    trade_id=pos.trade_id,
                    strategy_id=strategy.strategy_id,
                    symbol=sym,
                    is_etf=True,
                    structure="etf_shares",
                    direction="bullish",
                    entry_date=pos.entry_date,
                    exit_date=final_date,
                    expiration_date=final_date,
                    dte_at_entry=0,
                    dte_at_exit=0,
                    holding_days=hold_d,
                    contracts=1,
                    strikes_desc=f"{pos.shares:.3f}sh",
                    net_entry_per_share=round(pos.entry_price, 4),
                    net_exit_per_share=round(fill_px, 4),
                    total_fees_usd=round(pos.entry_slip_usd + slip_cost + reg_fee, 2),
                    initial_risk_usd=round(pos.entry_notional, 2),
                    pnl_usd=round(pnl, 2),
                    r_multiple=round(r_mult, 4),
                    return_on_risk_pct=round(r_mult * 100.0, 2),
                    exit_reason="window_end_close",
                    equity_after_usd=round(max(0.0, cash), 2),
                )
            )

        eq_series = pd.Series(equity_history, dtype=float).sort_index()
        if not eq_series.empty and np.isnan(eq_series.iloc[-1]):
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
        )
