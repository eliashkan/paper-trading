"""Black-Scholes-Merton analytical pricer, Greeks, strike grid snapper, and delta solver."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from scipy.stats import norm

from options_sys.config import SYMBOL_MAP

OptionRight = Literal["call", "put"]


@dataclass(frozen=True)
class OptionGreeks:
    """Analytical European Black-Scholes-Merton price and first/second-order sensitivities."""

    price: float
    delta: float
    gamma: float
    theta_per_day: float
    vega_per_pct: float


def _intrinsic_value(spot: float, strike: float, right: OptionRight) -> float:
    if right == "call":
        return max(0.0, spot - strike)
    return max(0.0, strike - spot)


def bsm_price_and_greeks(
    spot: float,
    strike: float,
    t_years: float,
    iv: float,
    rate: float = 0.04,
    div_yield: float = 0.0,
    right: OptionRight = "call",
) -> OptionGreeks:
    """Compute Black-Scholes-Merton option value and analytical Greeks."""
    if spot <= 0.0 or strike <= 0.0:
        raise ValueError(f"Spot ({spot}) and strike ({strike}) must be strictly positive.")

    if t_years <= 1e-7 or iv <= 1e-6:
        intrinsic = _intrinsic_value(spot, strike, right)
        if right == "call":
            itm_delta = 1.0 if spot > strike else (0.5 if spot == strike else 0.0)
        else:
            itm_delta = -1.0 if spot < strike else (-0.5 if spot == strike else 0.0)
        return OptionGreeks(
            price=intrinsic,
            delta=itm_delta,
            gamma=0.0,
            theta_per_day=0.0,
            vega_per_pct=0.0,
        )

    sqrt_t = math.sqrt(t_years)
    vol_sqrt_t = iv * sqrt_t
    d1 = (math.log(spot / strike) + (rate - div_yield + 0.5 * iv * iv) * t_years) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t

    disc_q = math.exp(-div_yield * t_years)
    disc_r = math.exp(-rate * t_years)
    pdf_d1 = float(norm.pdf(d1))

    if right == "call":
        cdf_d1 = float(norm.cdf(d1))
        cdf_d2 = float(norm.cdf(d2))
        price = max(0.0, spot * disc_q * cdf_d1 - strike * disc_r * cdf_d2)
        delta = disc_q * cdf_d1
        theta_annual = (
            -(spot * disc_q * pdf_d1 * iv) / (2.0 * sqrt_t)
            - rate * strike * disc_r * cdf_d2
            + div_yield * spot * disc_q * cdf_d1
        )
    else:
        cdf_neg_d1 = float(norm.cdf(-d1))
        cdf_neg_d2 = float(norm.cdf(-d2))
        price = max(0.0, strike * disc_r * cdf_neg_d2 - spot * disc_q * cdf_neg_d1)
        delta = -disc_q * cdf_neg_d1
        theta_annual = (
            -(spot * disc_q * pdf_d1 * iv) / (2.0 * sqrt_t)
            + rate * strike * disc_r * cdf_neg_d2
            - div_yield * spot * disc_q * cdf_neg_d1
        )

    gamma = (disc_q * pdf_d1) / (spot * vol_sqrt_t)
    vega_per_pct = spot * disc_q * pdf_d1 * sqrt_t * 0.01
    theta_per_day = theta_annual / 365.0

    return OptionGreeks(
        price=price,
        delta=delta,
        gamma=gamma,
        theta_per_day=theta_per_day,
        vega_per_pct=vega_per_pct,
    )


def bsm_price(
    spot: float,
    strike: float,
    t_years: float,
    iv: float,
    rate: float = 0.04,
    div_yield: float = 0.0,
    right: OptionRight = "call",
) -> float:
    """Convenience wrapper returning only the Black-Scholes-Merton theoretical price."""
    return bsm_price_and_greeks(spot, strike, t_years, iv, rate, div_yield, right).price


def strike_increment(spot: float, symbol: str) -> float:
    """Return realistic US option exchange strike spacing for 14-35 DTE expirations."""
    spec = SYMBOL_MAP.get(symbol)
    is_etf = spec.is_etf if spec is not None else True

    if is_etf:
        if spot < 35.0:
            return 0.50
        if spot < 750.0:
            return 1.00
        return 5.00

    if spot < 50.0:
        return 1.00
    if spot < 200.0:
        return 2.50
    return 5.00


def snap_strike_to_grid(raw_strike: float, spot: float, symbol: str) -> float:
    """Snap a theoretical strike to the nearest tradable strike ladder increment."""
    inc = strike_increment(spot, symbol)
    snapped = round(raw_strike / inc) * inc
    return max(inc, round(snapped, 2))


def generate_strike_ladder(spot: float, symbol: str, pct_range: float = 0.30) -> list[float]:
    """Generate realistic tradable strikes around spot within +/- pct_range."""
    inc = strike_increment(spot, symbol)
    low = max(inc, math.floor((spot * (1.0 - pct_range)) / inc) * inc)
    high = math.ceil((spot * (1.0 + pct_range)) / inc) * inc
    count = int(round((high - low) / inc)) + 1
    return [round(low + i * inc, 2) for i in range(max(1, count))]


def solve_strike_for_delta(
    spot: float,
    t_years: float,
    target_abs_delta: float,
    right: OptionRight,
    symbol: str,
    iv_fn: Callable[[float], float],
    rate: float = 0.04,
    div_yield: float = 0.0,
) -> tuple[float, OptionGreeks, float]:
    """Select the exchange-listed strike whose |delta| best matches target_abs_delta."""
    ladder = generate_strike_ladder(spot, symbol, pct_range=0.32)
    best_strike = ladder[0]
    best_iv = iv_fn(best_strike)
    best_greeks = bsm_price_and_greeks(spot, best_strike, t_years, best_iv, rate, div_yield, right)
    best_err = abs(abs(best_greeks.delta) - target_abs_delta)

    for strike in ladder[1:]:
        iv_k = iv_fn(strike)
        greeks = bsm_price_and_greeks(spot, strike, t_years, iv_k, rate, div_yield, right)
        err = abs(abs(greeks.delta) - target_abs_delta)
        if err < best_err:
            best_err = err
            best_strike = strike
            best_iv = iv_k
            best_greeks = greeks

    return best_strike, best_greeks, best_iv
