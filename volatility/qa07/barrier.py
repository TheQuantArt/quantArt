"""Illustrative paths for a down-and-out European call.

Both trajectories are deterministic. They start at 100, finish at 120, and
are built from a Brownian bridge so the daily moves look like a financial
time series. Path A stays strictly above the 80 barrier. Path B crosses it
near mid-year, falls into the low 70s, then recovers. Payoffs are expiration
payoffs, not present values.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np

S0 = 100.0
STRIKE = 110.0
BARRIER = 80.0
MATURITY = 1.0
TERMINAL = 120.0
TRADING_DAYS = 252
SEED_A = 9
SEED_B = 8
SIGMA_A = 0.24
SIGMA_B = 0.18
DIP_DEPTH = 0.28
DIP_CENTER = 0.56
DIP_WIDTH = 0.14


def brownian_bridge(
    seed: int,
    sigma: float,
    n: int = TRADING_DAYS,
    s0: float = S0,
    terminal: float = TERMINAL,
) -> np.ndarray:
    """Log-price Brownian bridge pinned at s0 and terminal."""
    n = int(n)
    rng = np.random.default_rng(int(seed))
    dt = 1.0 / float(n)
    shocks = rng.standard_normal(n)
    wiener = np.concatenate([[0.0], np.cumsum(shocks * np.sqrt(dt))])
    time = np.linspace(0.0, 1.0, n + 1)
    log_path = (
        np.log(float(s0))
        + time * (np.log(float(terminal)) - np.log(float(s0)))
        + float(sigma) * (wiener - time * wiener[-1])
    )
    prices = np.exp(log_path)
    prices[0] = float(s0)
    prices[-1] = float(terminal)
    return prices


def _pin_endpoints(prices: np.ndarray, s0: float = S0, terminal: float = TERMINAL) -> np.ndarray:
    values = np.asarray(prices, dtype=np.float64).copy()
    time = np.linspace(0.0, 1.0, values.size)
    log_values = np.log(values)
    log_values = log_values - (1.0 - time) * (log_values[0] - np.log(float(s0)))
    log_values = log_values - time * (log_values[-1] - np.log(float(terminal)))
    pinned = np.exp(log_values)
    pinned[0] = float(s0)
    pinned[-1] = float(terminal)
    return pinned


def path_a() -> np.ndarray:
    """Surviving path: realistic noise, never touches the barrier."""
    prices = brownian_bridge(SEED_A, SIGMA_A)
    if float(prices.min()) <= BARRIER:
        raise ValueError("Path A must remain strictly above the barrier")
    return prices


def path_b() -> np.ndarray:
    """Knock-out path: drawdown through 80 near mid-year, then recovery."""
    base = brownian_bridge(SEED_B, SIGMA_B)
    time = np.linspace(0.0, 1.0, base.size)
    dip = 1.0 - DIP_DEPTH * np.exp(-0.5 * ((time - DIP_CENTER) / DIP_WIDTH) ** 2)
    prices = _pin_endpoints(base * dip)
    crossing = first_crossing(prices, BARRIER)
    if crossing is None:
        raise ValueError("Path B must cross the barrier")
    if not (0.42 <= crossing["time"] <= 0.62):
        raise ValueError("Path B must cross the barrier near mid-year")
    if not (70.0 <= float(prices.min()) <= 75.0):
        raise ValueError("Path B minimum must lie between 70 and 75")
    return prices


def first_crossing(prices: np.ndarray, barrier: float = BARRIER) -> Optional[Dict[str, float]]:
    """First touch or cross of the barrier, interpolated between daily prints."""
    values = np.asarray(prices, dtype=np.float64)
    for index in range(values.size - 1):
        left = float(values[index])
        right = float(values[index + 1])
        if left > barrier and right <= barrier:
            weight = (left - float(barrier)) / (left - right)
            day = float(index) + weight
            return {
                "index": float(index),
                "weight": float(weight),
                "day": day,
                "time": day / float(values.size - 1),
                "price": float(barrier),
            }
        if left <= barrier:
            return {
                "index": float(max(index - 1, 0)),
                "weight": 1.0 if index else 0.0,
                "day": float(index),
                "time": float(index) / float(values.size - 1),
                "price": float(barrier),
            }
    return None


def european_call_payoff(terminal: float = TERMINAL, strike: float = STRIKE) -> float:
    return float(max(float(terminal) - float(strike), 0.0))


def down_and_out_call_payoff(
    prices: np.ndarray,
    strike: float = STRIKE,
    barrier: float = BARRIER,
) -> float:
    values = np.asarray(prices, dtype=np.float64)
    survived = bool(np.min(values) > float(barrier))
    return european_call_payoff(float(values[-1]), strike) if survived else 0.0


def barrier_paths() -> Dict[str, object]:
    surviving = path_a()
    knocked = path_b()
    crossing = first_crossing(knocked, BARRIER)
    if crossing is None:
        raise ValueError("Path B crossing is required")
    return {
        "days": np.arange(TRADING_DAYS + 1, dtype=np.float64),
        "path_a": surviving,
        "path_b": knocked,
        "crossing": crossing,
        "european_a": european_call_payoff(float(surviving[-1])),
        "european_b": european_call_payoff(float(knocked[-1])),
        "barrier_a": down_and_out_call_payoff(surviving),
        "barrier_b": down_and_out_call_payoff(knocked),
    }


def validate_paths() -> Dict[str, object]:
    data = barrier_paths()
    path_a_prices = np.asarray(data["path_a"], dtype=np.float64)
    path_b_prices = np.asarray(data["path_b"], dtype=np.float64)
    crossing = data["crossing"]
    checks = {
        "start_a": abs(float(path_a_prices[0]) - S0) < 1e-12,
        "start_b": abs(float(path_b_prices[0]) - S0) < 1e-12,
        "end_a": abs(float(path_a_prices[-1]) - TERMINAL) < 1e-12,
        "end_b": abs(float(path_b_prices[-1]) - TERMINAL) < 1e-12,
        "path_a_above_barrier": bool(np.min(path_a_prices) > BARRIER),
        "path_b_crosses": crossing is not None and float(np.min(path_b_prices)) <= BARRIER,
        "path_b_midyear": 0.42 <= float(crossing["time"]) <= 0.62,
        "path_b_drawdown": 70.0 <= float(np.min(path_b_prices)) <= 75.0,
        "european_a": abs(float(data["european_a"]) - 10.0) < 1e-12,
        "european_b": abs(float(data["european_b"]) - 10.0) < 1e-12,
        "barrier_a": abs(float(data["barrier_a"]) - 10.0) < 1e-12,
        "barrier_b": abs(float(data["barrier_b"]) - 0.0) < 1e-12,
        "n_obs": int(path_a_prices.size) == TRADING_DAYS + 1,
    }
    checks["ok"] = all(bool(value) for value in checks.values())
    checks["min_a"] = float(np.min(path_a_prices))
    checks["min_b"] = float(np.min(path_b_prices))
    checks["crossing_time"] = float(crossing["time"])
    return checks
