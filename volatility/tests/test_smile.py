"""Checks for the illustrative smile, skew and surface."""

from __future__ import annotations

from qa07.smile import (
    SKEW_IV,
    STRIKES,
    SURFACE_IV,
    black_scholes_flat_price,
    call_price,
    quote_table,
    recover_implied_volatility,
    validate_surface,
)
from qa07.payload import smile_payload


def test_twelve_month_quotes_match_chapter_prices_and_recover_iv():
    rows = quote_table(STRIKES, SKEW_IV, 1.0)
    expected_prices = [23.80, 16.66, 10.74, 6.19, 3.38]
    expected_iv = [0.31, 0.29, 0.27, 0.25, 0.24]
    for row, price, iv in zip(rows, expected_prices, expected_iv):
        assert abs(row["call"] - price) < 0.005
        assert abs(row["implied_vol"] - iv) < 1e-10
        rebuilt = recover_implied_volatility(row["call"], row["strike"], 1.0)
        assert abs(rebuilt - iv) < 1e-10


def test_flat_black_scholes_price_at_strike_100():
    price = black_scholes_flat_price(100.0, 1.0)
    assert abs(price - 9.94764496602258) < 1e-12
    assert f"${price:.2f}" == "$9.95"


def test_surface_passes_static_no_arbitrage_checks():
    report = validate_surface()
    assert report["ok"] is True
    assert report["calendar"] is True
    for maturity, checks in report["slices"].items():
        assert checks["monotonic"]
        assert checks["convex"]
        assert checks["bounds"]
        rows = quote_table(STRIKES, SURFACE_IV[maturity], maturity)
        for row, quoted in zip(rows, SURFACE_IV[maturity]):
            assert abs(row["implied_vol"] - quoted) < 1e-10
            assert abs(call_price(row["strike"], maturity, quoted) - row["call"]) < 1e-12


def test_smile_payload_uses_recovered_quotes():
    payload = smile_payload()
    assert payload["mode"] == "smile"
    assert payload["skew"][3]["callLabel"] == "$6.19"
    assert payload["skew"][3]["ivLabel"] == "25%"
    assert payload["skew"][2]["callLabel"] == "$10.74"
    assert payload["skew"][2]["ivLabel"] == "27%"
    assert payload["flatPrice100Label"] == "$9.95"
    assert payload["slices"]["6m"][2]["ivLabel"] == "26.5%"
    assert len(payload["skewCurve"]["strikes"]) == 81
    assert payload["mesh"]["vols"]
