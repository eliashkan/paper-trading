"""Synthetic implied volatility surface with regime VRP and log-moneyness skew."""

from __future__ import annotations

import math

from options_sys.config import SYMBOL_MAP


def estimate_skewed_iv(
    spot: float,
    strike: float,
    t_years: float,
    atm_iv: float,
    symbol: str,
) -> float:
    """Compute strike-specific implied volatility incorporating skew and smile curvature.

    Normalized log-moneyness z = ln(K / S) / (atm_iv * sqrt(T)):
      - For equity index ETFs (skew_slope < 0), downside strikes (K < S -> z < 0)
        carry elevated implied volatility (put skew), while upside strikes taper slightly.
      - Gentle quadratic curvature (0.035 * z^2) prevents unrealistic wing vol collapse.
    """
    if spot <= 0.0 or strike <= 0.0:
        return max(0.08, atm_iv)

    spec = SYMBOL_MAP.get(symbol)
    skew_slope = spec.skew_slope if spec is not None else -0.14

    eff_t = max(t_years, 5.0 / 365.0)
    denom = max(0.04, atm_iv * math.sqrt(eff_t))
    z = max(-3.0, min(3.0, math.log(strike / spot) / denom))

    mult = 1.0 + skew_slope * z + 0.035 * (z * z)
    return max(0.06, min(2.50, atm_iv * max(0.65, mult)))
