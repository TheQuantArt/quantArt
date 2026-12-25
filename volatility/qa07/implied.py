"""Black-Scholes inversion for the implied-volatility chart.

All volatilities are decimals: 25% is stored as 0.25. Vega is the derivative
of the call price with respect to that decimal volatility, so the Newton
update

    sigma_next = sigma - (C_BS(sigma) - C_market) / Vega(sigma)

stays dimensionally consistent.
"""

from __future__ import annotations

import math
from typing import Dict, List

import numpy as np
from scipy.stats import norm

S0 = 100.0
K = 110.0
T = 1.0
R = 0.0
Q = 0.0
MARKET_PRICE = 6.19
SIGMA_MIN = 0.0
SIGMA_MAX = 0.50
SIGMA_FORWARD = 0.25
SIGMA_0 = 0.10
N_GRID = 501
N_ITERATIONS = 3


def _as_float(value: float) -> float:
    return float(value)


def call_price_limit(
    s0: float = S0,
    k: float = K,
    t: float = T,
    r: float = R,
    q: float = Q,
) -> float:
    """Deterministic Black-Scholes call price when volatility is zero."""
    forward = float(s0) * math.exp(-float(q) * float(t))
    strike = float(k) * math.exp(-float(r) * float(t))
    return max(forward - strike, 0.0)


def d1_d2(
    sigma: float,
    s0: float = S0,
    k: float = K,
    t: float = T,
    r: float = R,
    q: float = Q,
) -> tuple:
    vol = float(sigma)
    if vol <= 0.0 or t <= 0.0:
        raise ValueError("d1 and d2 need a positive volatility and maturity")
    sqrt_t = math.sqrt(float(t))
    d1 = (math.log(float(s0) / float(k)) + (float(r) - float(q) + 0.5 * vol * vol) * float(t)) / (
        vol * sqrt_t
    )
    d2 = d1 - vol * sqrt_t
    return d1, d2


def black_scholes_call(
    sigma: float,
    s0: float = S0,
    k: float = K,
    t: float = T,
    r: float = R,
    q: float = Q,
) -> float:
    """European call price. Sigma = 0 uses the deterministic limit."""
    vol = float(sigma)
    if vol < 0.0:
        raise ValueError("volatility must be non-negative")
    if vol == 0.0 or t <= 0.0:
        return call_price_limit(s0, k, t, r, q)
    d1, d2 = d1_d2(vol, s0, k, t, r, q)
    price = float(s0) * math.exp(-float(q) * float(t)) * float(norm.cdf(d1)) - float(k) * math.exp(
        -float(r) * float(t)
    ) * float(norm.cdf(d2))
    return _as_float(price)


def black_scholes_vega(
    sigma: float,
    s0: float = S0,
    k: float = K,
    t: float = T,
    r: float = R,
    q: float = Q,
) -> float:
    """Vega = dC / dσ, with σ in decimal units."""
    vol = float(sigma)
    if vol <= 0.0 or t <= 0.0:
        return 0.0
    d1, _ = d1_d2(vol, s0, k, t, r, q)
    vega = float(s0) * math.exp(-float(q) * float(t)) * float(norm.pdf(d1)) * math.sqrt(float(t))
    return _as_float(vega)


def pricing_error(sigma: float, market: float = MARKET_PRICE) -> float:
    return black_scholes_call(sigma) - float(market)


def newton_step(sigma: float, market: float = MARKET_PRICE) -> float:
    """One Newton-Raphson update. Vega is per unit of decimal volatility."""
    vol = float(sigma)
    vega = black_scholes_vega(vol)
    if vega <= 0.0:
        raise ValueError("Newton-Raphson needs a positive Vega")
    return vol - (black_scholes_call(vol) - float(market)) / vega


def newton_iterations(
    sigma0: float = SIGMA_0,
    n: int = N_ITERATIONS,
    market: float = MARKET_PRICE,
) -> List[Dict[str, float]]:
    rows = []
    sigma = float(sigma0)
    for _ in range(int(n)):
        call = black_scholes_call(sigma)
        vega = black_scholes_vega(sigma)
        nxt = newton_step(sigma, market)
        rows.append(
            {
                "sigma": sigma,
                "call": call,
                "error": call - float(market),
                "vega": vega,
                "next_sigma": nxt,
                "next_call": black_scholes_call(nxt),
                "next_error": black_scholes_call(nxt) - float(market),
            }
        )
        sigma = nxt
    return rows


def implied_volatility(
    market: float = MARKET_PRICE,
    low: float = 1e-8,
    high: float = 2.0,
    tol: float = 1e-14,
) -> float:
    """Bisection inverse of the increasing call-price curve."""
    target = float(market)
    lo = float(low)
    hi = float(high)
    if black_scholes_call(lo) > target or black_scholes_call(hi) < target:
        raise ValueError("market price is outside the searchable volatility range")
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        price = black_scholes_call(mid)
        if abs(price - target) < tol or (hi - lo) < tol:
            return mid
        if price < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def price_curve(n: int = N_GRID) -> Dict[str, np.ndarray]:
    sigmas = np.linspace(SIGMA_MIN, SIGMA_MAX, int(n))
    calls = np.array([black_scholes_call(float(sigma)) for sigma in sigmas], dtype=np.float64)
    vegas = np.array([black_scholes_vega(float(sigma)) for sigma in sigmas], dtype=np.float64)
    errors = calls - MARKET_PRICE
    return {"sigmas": sigmas, "calls": calls, "vegas": vegas, "errors": errors}


def finite_difference_vega(sigma: float, eps: float = 1e-5) -> float:
    vol = float(sigma)
    return (black_scholes_call(vol + eps) - black_scholes_call(vol - eps)) / (2.0 * eps)
