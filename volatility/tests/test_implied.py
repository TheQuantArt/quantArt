"""Numerical checks for the implied-volatility chart."""

from __future__ import annotations

import math

from qa07.implied import (
    MARKET_PRICE,
    SIGMA_0,
    SIGMA_FORWARD,
    black_scholes_call,
    black_scholes_vega,
    call_price_limit,
    finite_difference_vega,
    implied_volatility,
    newton_iterations,
    newton_step,
    pricing_error,
)
from qa07.payload import iv_payload


def test_zero_volatility_uses_deterministic_limit():
    assert call_price_limit() == 0.0
    assert black_scholes_call(0.0) == 0.0
    assert black_scholes_vega(0.0) == 0.0


def test_forward_price_at_twenty_five_percent_is_near_market():
    price = black_scholes_call(SIGMA_FORWARD)
    assert abs(price - 6.190426413768343) < 1e-12
    assert abs(price - MARKET_PRICE) < 5e-4


def test_vega_matches_finite_difference_and_decimal_units():
    for sigma in (0.10, 0.25, 0.297332071230):
        analytic = black_scholes_vega(sigma)
        numeric = finite_difference_vega(sigma)
        assert analytic > 0.0
        assert abs(analytic - numeric) < 1e-6
        # A 1 percentage-point Vega would be 100 times smaller.
        assert analytic > 1.0


def test_newton_iterations_match_filmed_values():
    rows = newton_iterations(SIGMA_0, n=3)
    assert abs(rows[0]["sigma"] - 0.10) < 1e-15
    assert abs(rows[0]["call"] - 0.9539473918572234) < 1e-12
    assert abs(rows[0]["error"] + 5.236052608142777) < 1e-12
    assert abs(rows[0]["next_sigma"] - 0.297332071230) < 1e-9
    assert abs(rows[0]["next_call"] - 8.03610032) < 1e-7
    assert abs(rows[1]["next_sigma"] - 0.250368539557) < 1e-9
    assert abs(rows[2]["next_sigma"] - 0.249988991886) < 1e-9
    assert f"{rows[0]['next_sigma'] * 100:.2f}" == "29.73"
    assert f"{rows[1]['next_sigma'] * 100:.2f}" == "25.04"
    assert f"{rows[2]['next_sigma'] * 100:.2f}" == "25.00"
    rebuilt = SIGMA_0
    for row in rows:
        nxt = rebuilt - pricing_error(rebuilt) / black_scholes_vega(rebuilt)
        assert abs(nxt - row["next_sigma"]) < 1e-14
        rebuilt = nxt
    assert abs(newton_step(SIGMA_0) - rows[0]["next_sigma"]) < 1e-15


def test_implied_volatility_rounds_to_twenty_five_percent():
    iv = implied_volatility()
    assert abs(iv - 0.249988954633) < 1e-10
    assert abs(iv * 100 - 24.9989) < 5e-5
    assert f"{iv * 100:.2f}" == "25.00"
    assert abs(black_scholes_call(iv) - MARKET_PRICE) < 1e-10


def test_call_curve_is_increasing():
    previous = black_scholes_call(0.0)
    for i in range(1, 501):
        price = black_scholes_call(i / 1000.0)
        assert price >= previous
        if i >= 20:
            assert price > previous
        previous = price


def test_iv_payload_labels_come_from_computed_values():
    payload = iv_payload()
    assert payload["mode"] == "iv"
    assert payload["labels"]["call0"] == "Call price ≈ $0.95"
    assert payload["labels"]["error0"] == "Pricing error ≈ -$5.24"
    assert payload["labels"]["sigma1"] == "σ₁ = 29.73%"
    assert payload["labels"]["call1"] == "Call price ≈ $8.04"
    assert payload["labels"]["sigma2"] == "σ₂ ≈ 25.04%"
    assert payload["labels"]["sigma3"] == "σ₃ ≈ 25.00%"
    assert payload["labels"]["iv"] == "Implied volatility ≈ 25.00%"
    assert payload["iterations"][0]["vega"] > 1.0
    assert math.isclose(payload["market"], 6.19)
