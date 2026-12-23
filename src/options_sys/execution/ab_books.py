"""Locked Round 2 A/B portfolio book definitions (Option 1: Combo K3, Option 2: Conservative)."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from options_sys.strategies.proven_etf import (
    DualMomentumRotationStrategy,
    RegimeLeveragedEtfStrategy,
    Rsi2MeanReversionStrategy,
    VolTargetedTrendStrategy,
)

# Exact locked parameters produced by Round 2 Walk-Forward (zero post-hoc tweaking!)
LOCKED_PARAMS: dict[str, dict[str, float | int]] = {
    "G": {"mom_lookback": 210, "top_k": 3, "trend_sma": 200},
    "H": {"trend_len": 150, "rsi_entry": 10.0, "exit_sma_len": 3},
    "I": {"donchian_len": 55, "atr_mult": 3.8, "target_vol": 0.08},
    "J": {"sma_len": 150, "vol_cap": 0.40, "qld_share": 0.75},
}


@dataclass(frozen=True)
class AbBookSpec:
    """Fixed sleeve allocation for a live A/B paper book with BIL T-bill cash sweep."""

    book_id: str
    display_name: str
    description: str
    sleeve_weights: tuple[tuple[str, float], ...]
    cash_sweep_symbol: str = "BIL"


AB_BOOKS: dict[str, AbBookSpec] = {
    "k3": AbBookSpec(
        book_id="k3",
        display_name="Option 1: Combo K3 (Barbell)",
        description="50% J (SMA-gated 2x SSO/QLD) + 25% G (Dual Mom) + 25% H (RSI2) + BIL sweep",
        sleeve_weights=(("J", 0.50), ("G", 0.25), ("H", 0.25)),
        cash_sweep_symbol="BIL",
    ),
    "cons": AbBookSpec(
        book_id="cons",
        display_name="Option 2: Conservative Barbell",
        description="50% J (SMA-gated 2x SSO/QLD) + 50% I (Vol-Targeted Donchian/ATR) + BIL sweep",
        sleeve_weights=(("J", 0.50), ("I", 0.50)),
        cash_sweep_symbol="BIL",
    ),
}


def compute_book_target_weights(
    book: AbBookSpec,
    panel: dict[str, pd.DataFrame],
    signal_date: pd.Timestamp,
    trading_day_counter: int,
    persisted_state: dict[str, object],
) -> tuple[dict[str, float], dict[str, object]]:
    """Compute combined target ETF weights strictly from completed bars <= signal_date.

    Returns (combined_target_weights_with_BIL, updated_persisted_state).
    """
    spy_idx = panel["SPY"].index
    calendar = spy_idx[spy_idx <= signal_date]
    prev_weights_map: dict[str, dict[str, float]] = {
        k: dict(v)
        for k, v in (persisted_state.get("sleeve_weights", {}) or {}).items()
        if isinstance(v, dict)
    }
    h_days_saved = {str(k): int(v) for k, v in (persisted_state.get("H_days_held", {}) or {}).items()}
    h_entry_saved = {str(k): float(v) for k, v in (persisted_state.get("H_entry_prices", {}) or {}).items()}
    i_peaks_saved = {str(k): float(v) for k, v in (persisted_state.get("I_peaks", {}) or {}).items()}
    j_state_saved = {str(k): bool(v) for k, v in (persisted_state.get("J_state", {}) or {}).items()}

    new_sleeve_weights: dict[str, dict[str, float]] = {}
    new_state: dict[str, object] = {
        "sleeve_weights": new_sleeve_weights,
        "H_days_held": h_days_saved,
        "H_entry_prices": h_entry_saved,
        "I_peaks": i_peaks_saved,
        "J_state": j_state_saved,
    }

    combined: dict[str, float] = {}
    for sleeve_id, sleeve_alloc in book.sleeve_weights:
        prev_w = prev_weights_map.get(sleeve_id, {})
        if sleeve_id == "G":
            strat = DualMomentumRotationStrategy(**LOCKED_PARAMS["G"])
            out = strat.target_weights_on_date(trading_day_counter, signal_date, prev_w, panel, calendar)
            eff_w = prev_w if out is None else out
        elif sleeve_id == "H":
            strat_h = Rsi2MeanReversionStrategy(**LOCKED_PARAMS["H"])
            strat_h._days_held = dict(h_days_saved)
            strat_h._entry_prices = dict(h_entry_saved)
            out = strat_h.target_weights_on_date(trading_day_counter, signal_date, prev_w, panel, calendar)
            eff_w = prev_w if out is None else out
            new_state["H_days_held"] = dict(strat_h._days_held)
            new_state["H_entry_prices"] = dict(strat_h._entry_prices)
        elif sleeve_id == "I":
            strat_i = VolTargetedTrendStrategy(**LOCKED_PARAMS["I"])
            strat_i._peaks = dict(i_peaks_saved)
            out = strat_i.target_weights_on_date(trading_day_counter, signal_date, prev_w, panel, calendar)
            eff_w = prev_w if out is None else out
            new_state["I_peaks"] = dict(strat_i._peaks)
        elif sleeve_id == "J":
            strat_j = RegimeLeveragedEtfStrategy(**LOCKED_PARAMS["J"])
            if j_state_saved:
                strat_j._state = dict(j_state_saved)
            out = strat_j.target_weights_on_date(trading_day_counter, signal_date, prev_w, panel, calendar)
            eff_w = prev_w if out is None else out
            new_state["J_state"] = dict(strat_j._state)
        else:
            raise ValueError(f"Unknown sleeve id: {sleeve_id}")

        clean_eff = {str(s): float(w) for s, w in eff_w.items() if float(w) > 1e-6}
        # Normalize defensive safety inside each sleeve
        tot_s = sum(clean_eff.values())
        if tot_s > 1.0:
            clean_eff = {s: w / tot_s for s, w in clean_eff.items()}
        new_sleeve_weights[sleeve_id] = clean_eff

        for sym, w in clean_eff.items():
            combined[sym] = combined.get(sym, 0.0) + sleeve_alloc * w

    risky_sum = sum(combined.values())
    if risky_sum > 1.0:
        combined = {s: w / risky_sum for s, w in combined.items()}
        risky_sum = 1.0

    # Sweep all unallocated capital into BIL T-bill ETF
    bil_w = max(0.0, 1.0 - risky_sum)
    if bil_w >= 0.01:
        combined[book.cash_sweep_symbol] = combined.get(book.cash_sweep_symbol, 0.0) + bil_w

    return combined, new_state
