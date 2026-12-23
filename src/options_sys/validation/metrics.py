"""Standardized performance, expectancy, drawdown, and SPY benchmark metrics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from options_sys.engine.backtester import BacktestResult, ClosedTrade


@dataclass(frozen=True)
class PerformanceSummary:
    """Comprehensive strategy or benchmark metrics over a test window."""

    label: str
    start_date: str
    end_date: str
    starting_equity: float
    ending_equity: float
    total_return_pct: float
    cagr_pct: float
    max_drawdown_pct: float
    num_trades: int
    win_rate_pct: float
    profit_factor: float
    expectancy_r: float
    expectancy_usd: float
    avg_win_usd: float
    avg_loss_usd: float
    win_loss_ratio: float
    max_consecutive_losses: int
    total_fees_usd: float
    pct_days_below_reg_t_2000: float
    halted_due_to_ruin: bool
    exit_reason_counts: dict[str, int]


def _max_drawdown_pct(equity: pd.Series) -> float:
    if equity.empty:
        return 0.0
    running_max = equity.cummax().clip(lower=1e-6)
    dd = (running_max - equity) / running_max
    return round(float(dd.max() * 100.0), 2)


def _cagr_pct(start_eq: float, end_eq: float, start_dt: pd.Timestamp, end_dt: pd.Timestamp) -> float:
    days = max(1.0, float((end_dt - start_dt).days))
    years = days / 365.25
    if start_eq <= 0.0 or end_eq <= 0.0:
        return -100.0
    ratio = end_eq / start_eq
    return round(float((ratio ** (1.0 / years) - 1.0) * 100.0), 2)


def _max_losing_streak(trades: list[ClosedTrade]) -> int:
    longest = 0
    current = 0
    for tr in trades:
        if tr.pnl_usd <= 0.0:
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    return longest


def summarize_backtest(result: BacktestResult, label: str | None = None) -> PerformanceSummary:
    """Compute standardized performance and survival statistics from a BacktestResult."""
    trades = result.trades
    n_trades = len(trades)
    start_eq = result.starting_equity
    end_eq = result.ending_equity
    tot_ret = round(((end_eq / max(start_eq, 1e-6)) - 1.0) * 100.0, 2)
    cagr = _cagr_pct(start_eq, end_eq, result.start_date, result.end_date)
    max_dd = _max_drawdown_pct(result.equity_curve)

    wins = [t.pnl_usd for t in trades if t.pnl_usd > 0.0]
    losses = [t.pnl_usd for t in trades if t.pnl_usd <= 0.0]
    gross_profit = float(sum(wins))
    gross_loss = abs(float(sum(losses)))

    if gross_loss > 0.0:
        pf = round(gross_profit / gross_loss, 3)
    elif gross_profit > 0.0:
        pf = 99.0
    else:
        pf = 0.0

    win_rate = round((len(wins) / n_trades) * 100.0, 2) if n_trades > 0 else 0.0
    exp_r = round(float(np.mean([t.r_multiple for t in trades])), 4) if n_trades > 0 else 0.0
    exp_usd = round(float(np.mean([t.pnl_usd for t in trades])), 2) if n_trades > 0 else 0.0
    avg_win = round(float(np.mean(wins)), 2) if wins else 0.0
    avg_loss = round(abs(float(np.mean(losses))), 2) if losses else 0.0
    wl_ratio = round(avg_win / avg_loss, 3) if avg_loss > 0.0 else (99.0 if avg_win > 0 else 0.0)
    total_fees = round(float(sum(t.total_fees_usd for t in trades)), 2)

    exit_counts: dict[str, int] = {}
    for tr in trades:
        exit_counts[tr.exit_reason] = exit_counts.get(tr.exit_reason, 0) + 1

    total_days = max(1, len(result.equity_curve))
    pct_below_2000 = round((result.days_below_reg_t_2000 / total_days) * 100.0, 2)

    return PerformanceSummary(
        label=label or f"Strategy {result.strategy_id}",
        start_date=str(result.start_date.date()),
        end_date=str(result.end_date.date()),
        starting_equity=round(start_eq, 2),
        ending_equity=round(end_eq, 2),
        total_return_pct=tot_ret,
        cagr_pct=cagr,
        max_drawdown_pct=max_dd,
        num_trades=n_trades,
        win_rate_pct=win_rate,
        profit_factor=pf,
        expectancy_r=exp_r,
        expectancy_usd=exp_usd,
        avg_win_usd=avg_win,
        avg_loss_usd=avg_loss,
        win_loss_ratio=wl_ratio,
        max_consecutive_losses=_max_losing_streak(trades),
        total_fees_usd=total_fees,
        pct_days_below_reg_t_2000=pct_below_2000,
        halted_due_to_ruin=result.halted_due_to_ruin,
        exit_reason_counts=exit_counts,
    )


def summarize_spy_buy_and_hold(
    spy_df: pd.DataFrame,
    start_date: str | pd.Timestamp,
    end_date: str | pd.Timestamp,
    starting_equity: float = 2500.0,
) -> PerformanceSummary:
    """Compute exact Buy-and-Hold SPY benchmark on the same capital base and date range."""
    s_ts = pd.Timestamp(start_date)
    e_ts = pd.Timestamp(end_date)
    sub = spy_df.loc[(spy_df.index >= s_ts) & (spy_df.index <= e_ts)]
    if sub.empty:
        raise ValueError("Empty SPY slice for benchmark summary.")

    entry_px = float(sub["open"].iloc[0])
    shares = starting_equity / entry_px
    eq_curve = sub["close"] * shares
    end_eq = float(eq_curve.iloc[-1])
    pnl = end_eq - starting_equity
    tot_ret = round(((end_eq / starting_equity) - 1.0) * 100.0, 2)
    cagr = _cagr_pct(starting_equity, end_eq, sub.index[0], sub.index[-1])
    max_dd = _max_drawdown_pct(eq_curve)
    days_below_2000 = int((eq_curve < 2000.0).sum())

    return PerformanceSummary(
        label="Buy-and-Hold SPY",
        start_date=str(sub.index[0].date()),
        end_date=str(sub.index[-1].date()),
        starting_equity=round(starting_equity, 2),
        ending_equity=round(end_eq, 2),
        total_return_pct=tot_ret,
        cagr_pct=cagr,
        max_drawdown_pct=max_dd,
        num_trades=1,
        win_rate_pct=100.0 if pnl > 0 else 0.0,
        profit_factor=99.0 if pnl > 0 else 0.0,
        expectancy_r=round(pnl / starting_equity, 4),
        expectancy_usd=round(pnl, 2),
        avg_win_usd=round(max(0.0, pnl), 2),
        avg_loss_usd=round(max(0.0, -pnl), 2),
        win_loss_ratio=99.0 if pnl > 0 else 0.0,
        max_consecutive_losses=0 if pnl > 0 else 1,
        total_fees_usd=0.0,
        pct_days_below_reg_t_2000=round((days_below_2000 / len(eq_curve)) * 100.0, 2),
        halted_due_to_ruin=bool((eq_curve < 900.0).any()),
        exit_reason_counts={"buy_and_hold": 1},
    )
