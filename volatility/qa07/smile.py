"""Illustrative implied-volatility smile, skew and surface.

Quotes are educational, not market data. Call prices are generated from the
quoted volatilities with Black-Scholes, then the implied volatilities are
recovered with Newton-Raphson. The 12-month skew is left unchanged.
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy.interpolate import PchipInterpolator

from qa07.implied import black_scholes_call, black_scholes_vega

S0 = 100.0
R = 0.0
Q = 0.0
T_REF = 1.0
SIGMA_REF = 0.25
STRIKES = (80.0, 90.0, 100.0, 110.0, 120.0)
SKEW_IV = (0.31, 0.29, 0.27, 0.25, 0.24)
SMILE_IV = (0.31, 0.27, 0.25, 0.27, 0.31)
MATURITIES = (0.25, 0.50, 1.00)
SURFACE_IV = {
    0.25: (0.36, 0.31, 0.26, 0.24, 0.23),
    0.50: (0.33, 0.30, 0.265, 0.245, 0.235),
    1.00: (0.31, 0.29, 0.27, 0.25, 0.24),
}


def call_price(strike: float, maturity: float, sigma: float) -> float:
    return black_scholes_call(sigma, s0=S0, k=float(strike), t=float(maturity), r=R, q=Q)


def call_vega(strike: float, maturity: float, sigma: float) -> float:
    return black_scholes_vega(sigma, s0=S0, k=float(strike), t=float(maturity), r=R, q=Q)


def recover_implied_volatility(
    price: float,
    strike: float,
    maturity: float,
    sigma0: float = SIGMA_REF,
    tol: float = 1e-12,
    max_iter: int = 40,
) -> float:
    """Newton-Raphson inversion of Black-Scholes for one quote."""
    target = float(price)
    sigma = float(sigma0)
    for _ in range(int(max_iter)):
        model = call_price(strike, maturity, sigma)
        vega = call_vega(strike, maturity, sigma)
        if vega <= 1e-14:
            raise ValueError("Newton-Raphson needs a positive Vega")
        nxt = sigma - (model - target) / vega
        if nxt <= 0.0:
            nxt = 0.5 * sigma
        if abs(nxt - sigma) < tol:
            return float(nxt)
        sigma = nxt
    return float(sigma)


def quote_row(strike: float, maturity: float, quoted_iv: float) -> Dict[str, float]:
    price = call_price(strike, maturity, quoted_iv)
    recovered = recover_implied_volatility(price, strike, maturity)
    return {
        "strike": float(strike),
        "maturity": float(maturity),
        "quoted_iv": float(quoted_iv),
        "call": float(price),
        "implied_vol": float(recovered),
    }


def quote_table(
    strikes: Sequence[float],
    vols: Sequence[float],
    maturity: float,
) -> List[Dict[str, float]]:
    return [quote_row(k, maturity, sigma) for k, sigma in zip(strikes, vols)]


def pchip_curve(
    strikes: Sequence[float],
    vols: Sequence[float],
    n: int = 81,
) -> Dict[str, List[float]]:
    xs = np.asarray(strikes, dtype=np.float64)
    ys = np.asarray(vols, dtype=np.float64)
    grid = np.linspace(float(xs[0]), float(xs[-1]), int(n))
    curve = PchipInterpolator(xs, ys)(grid)
    return {"strikes": grid.tolist(), "vols": np.asarray(curve, dtype=np.float64).tolist()}


def total_variance(sigma: float, maturity: float) -> float:
    return float(sigma) ** 2 * float(maturity)


def interpolate_total_variance(
    sigma_short: float,
    t_short: float,
    sigma_long: float,
    t_long: float,
    maturity: float,
) -> float:
    """Linear interpolation of total implied variance, then back to volatility."""
    t = float(maturity)
    if t <= 0.0:
        raise ValueError("maturity must be positive")
    weight = (t - float(t_short)) / (float(t_long) - float(t_short))
    w = (1.0 - weight) * total_variance(sigma_short, t_short) + weight * total_variance(
        sigma_long, t_long
    )
    return float(np.sqrt(max(w, 0.0) / t))


def surface_mesh(
    strike_count: int = 41,
    maturity_count: int = 19,
) -> Dict[str, List]:
    strikes = np.linspace(STRIKES[0], STRIKES[-1], int(strike_count))
    maturities = np.linspace(MATURITIES[0], MATURITIES[-1], int(maturity_count))
    slice_curves = {}
    for maturity in MATURITIES:
        rows = quote_table(STRIKES, SURFACE_IV[maturity], maturity)
        slice_curves[maturity] = PchipInterpolator(
            STRIKES, [row["implied_vol"] for row in rows]
        )
    vols = []
    for maturity in maturities:
        if maturity <= MATURITIES[1]:
            left, right = MATURITIES[0], MATURITIES[1]
        else:
            left, right = MATURITIES[1], MATURITIES[2]
        row = []
        for strike in strikes:
            sigma_left = float(slice_curves[left](strike))
            sigma_right = float(slice_curves[right](strike))
            row.append(
                interpolate_total_variance(sigma_left, left, sigma_right, right, float(maturity))
            )
        vols.append(row)
    return {
        "strikes": strikes.tolist(),
        "maturities": maturities.tolist(),
        "vols": vols,
    }


def _is_decreasing(values: Sequence[float], tol: float = 1e-10) -> bool:
    return all(values[i] + tol >= values[i + 1] for i in range(len(values) - 1))


def _is_convex(strikes: Sequence[float], prices: Sequence[float], tol: float = 1e-8) -> bool:
    for i in range(1, len(strikes) - 1):
        left = (strikes[i + 1] - strikes[i]) / (strikes[i + 1] - strikes[i - 1])
        right = (strikes[i] - strikes[i - 1]) / (strikes[i + 1] - strikes[i - 1])
        chord = left * prices[i - 1] + right * prices[i + 1]
        if prices[i] > chord + tol:
            return False
    return True


def check_slice(strikes: Sequence[float], prices: Sequence[float]) -> Dict[str, bool]:
    bounds = all(
        max(S0 - strike, 0.0) - 1e-10 <= price <= S0 + 1e-10
        for strike, price in zip(strikes, prices)
    )
    return {
        "monotonic": _is_decreasing(prices),
        "convex": _is_convex(strikes, prices),
        "bounds": bounds,
    }


def calendar_ok(price_grid: Dict[float, Sequence[float]], tol: float = 1e-10) -> bool:
    ordered = [price_grid[maturity] for maturity in MATURITIES]
    for i in range(len(STRIKES)):
        if not (ordered[0][i] <= ordered[1][i] + tol and ordered[1][i] <= ordered[2][i] + tol):
            return False
    return True


def validate_surface() -> Dict[str, object]:
    report = {"slices": {}, "calendar": False}
    price_grid = {}
    for maturity in MATURITIES:
        rows = quote_table(STRIKES, SURFACE_IV[maturity], maturity)
        prices = [row["call"] for row in rows]
        price_grid[maturity] = prices
        report["slices"][maturity] = check_slice(STRIKES, prices)
    report["calendar"] = calendar_ok(price_grid)
    report["ok"] = report["calendar"] and all(
        item["monotonic"] and item["convex"] and item["bounds"] for item in report["slices"].values()
    )
    return report


def black_scholes_flat_price(strike: float, maturity: float = T_REF) -> float:
    return call_price(strike, maturity, SIGMA_REF)
