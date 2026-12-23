"""Unit tests for Black-Scholes-Merton pricing, Greeks, strike snapping, skew, and friction."""

from __future__ import annotations

import math

import pytest

from options_sys.engine.friction import FrictionModel
from options_sys.engine.iv_model import estimate_skewed_iv
from options_sys.engine.pricing import (
    bsm_price,
    bsm_price_and_greeks,
    snap_strike_to_grid,
    solve_strike_for_delta,
)


def test_put_call_parity_holds_across_strikes_and_dividends() -> None:
    spot = 520.0
    rate = 0.045
    div_yield = 0.013
    t_years = 24.0 / 365.0
    iv = 0.19

    for strike in (490.0, 520.0, 550.0):
        call = bsm_price(spot, strike, t_years, iv, rate, div_yield, "call")
        put = bsm_price(spot, strike, t_years, iv, rate, div_yield, "put")
        lhs = call - put
        rhs = spot * math.exp(-div_yield * t_years) - strike * math.exp(-rate * t_years)
        assert lhs == pytest.approx(rhs, abs=1e-7)


def test_analytical_greeks_match_finite_differences() -> None:
    spot = 100.0
    strike = 102.0
    t_years = 21.0 / 365.0
    iv = 0.25
    rate = 0.04
    div_yield = 0.01

    g_call = bsm_price_and_greeks(spot, strike, t_years, iv, rate, div_yield, "call")
    eps_s = 0.01
    p_up = bsm_price(spot + eps_s, strike, t_years, iv, rate, div_yield, "call")
    p_dn = bsm_price(spot - eps_s, strike, t_years, iv, rate, div_yield, "call")

    fd_delta = (p_up - p_dn) / (2.0 * eps_s)
    fd_gamma = (p_up - 2.0 * g_call.price + p_dn) / (eps_s * eps_s)
    assert g_call.delta == pytest.approx(fd_delta, abs=1e-4)
    assert g_call.gamma == pytest.approx(fd_gamma, abs=1e-4)

    eps_v = 0.0001
    v_up = bsm_price(spot, strike, t_years, iv + eps_v, rate, div_yield, "call")
    v_dn = bsm_price(spot, strike, t_years, iv - eps_v, rate, div_yield, "call")
    fd_vega_pct = ((v_up - v_dn) / (2.0 * eps_v)) * 0.01
    assert g_call.vega_per_pct == pytest.approx(fd_vega_pct, abs=1e-4)


def test_equity_index_put_skew_exceeds_upside_call_iv() -> None:
    spot = 500.0
    t_years = 25.0 / 365.0
    atm_iv = 0.18

    iv_otm_put = estimate_skewed_iv(spot, 475.0, t_years, atm_iv, "SPY")
    iv_atm = estimate_skewed_iv(spot, 500.0, t_years, atm_iv, "SPY")
    iv_otm_call = estimate_skewed_iv(spot, 525.0, t_years, atm_iv, "SPY")

    assert iv_otm_put > iv_atm > iv_otm_call


def test_strike_snapping_and_delta_solver() -> None:
    assert snap_strike_to_grid(29.24, 29.0, "SLV") == 29.0
    assert snap_strike_to_grid(29.26, 29.0, "SLV") == 29.5
    assert snap_strike_to_grid(543.7, 540.0, "SPY") == 544.0
    assert snap_strike_to_grid(223.6, 225.0, "AAPL") == 225.0

    strike, greeks, _ = solve_strike_for_delta(
        spot=450.0,
        t_years=21.0 / 365.0,
        target_abs_delta=0.40,
        right="call",
        symbol="QQQ",
        iv_fn=lambda k: estimate_skewed_iv(450.0, k, 21.0 / 365.0, 0.22, "QQQ"),
    )
    assert strike == round(strike)
    assert 0.34 <= greeks.delta <= 0.46


def test_friction_never_fills_at_mid_and_scales_under_2x_stress() -> None:
    fm_1x = FrictionModel(stress_factor=1.0)
    fm_2x = FrictionModel(stress_factor=2.0)

    q = fm_1x.build_quote("SPY", theo_mid=2.50, vix_level=18.0)
    assert q.passes_liquidity_gate
    buy_1x = fm_1x.fill_buy_price(q)
    sell_1x = fm_1x.fill_sell_price(q)
    buy_2x = fm_2x.fill_buy_price(q)
    sell_2x = fm_2x.fill_sell_price(q)

    assert buy_1x > q.mid
    assert sell_1x < q.mid
    assert buy_2x > buy_1x
    assert sell_2x < sell_1x
    assert fm_2x.fee_per_contract == pytest.approx(2.0 * fm_1x.fee_per_contract)
