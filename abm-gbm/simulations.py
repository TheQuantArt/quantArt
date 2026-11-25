"""
Exact Brownian motion, ABM and GBM paths for the QuantArt demonstration.

Randomness
----------
Every random number comes from ``standard_normals``. The draws depend only on
the seed, the salt (the "New simulation" counter), the path index and the
number of steps. Drift, volatility and the initial price never enter.

Changing the time horizon does not draw new Gaussians. The same Z is rescaled:

    dB = sqrt(horizon / n_steps) * Z

B is the cumulative sum of those increments and starts at 0.

ABM and GBM are the closed forms. GBM is never stepped with Euler.
"""

from __future__ import annotations

from typing import Dict

import numpy as np

# Parameters used by the filmed presets and by the tests. Keeping them here
# means the button in the app and the unit test cannot drift apart.
LIMIT_PRESET: Dict[str, float] = {
    "s0": 100.0,
    "mu": 0.0,
    "sigma": 45.0,
    "horizon": 5.0,
    "n_paths": 24,
    "n_steps": 252,
}
COMPARE_PRESET: Dict[str, float] = {
    "s0": 100.0,
    "mu": 0.02,
    "sigma": 0.80,
    "horizon": 3.0,
    "n_paths": 16,
    "n_steps": 252,
}
GBM_DEMO: Dict[str, float] = {
    "s0": 100.0,
    "mu": 0.08,
    "sigma": 0.20,
    "horizon": 5.0,
    "n_paths": 12,
    "n_steps": 252,
}

TRADING_DAYS = 252


def standard_normals(
    seed: int,
    n_paths: int,
    n_steps: int,
    salt: int = 0,
) -> np.ndarray:
    """
    i.i.d. standard normal increments, shape ``(n_paths, n_steps)``.

    Each path has its own stream. Asking for more steps or more paths keeps
    every draw that was already produced for this seed and salt.
    """
    n_paths = int(n_paths)
    n_steps = int(n_steps)
    if n_paths < 1 or n_steps < 1:
        raise ValueError("n_paths and n_steps must be at least 1")

    draws = np.empty((n_paths, n_steps), dtype=np.float64)
    for i in range(n_paths):
        seq = np.random.SeedSequence([int(seed), int(salt), i])
        draws[i] = np.random.default_rng(seq).standard_normal(n_steps)
    return draws


def brownian_paths(z: np.ndarray, horizon: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Build standard Brownian motion from Gaussian increments.

    ``dB = sqrt(dt) * Z`` with ``dt = horizon / n_steps``, then
    ``B`` is the cumulative sum, with ``B(0) = 0``.

    Returns ``times`` of shape ``(n_steps + 1,)`` and ``B`` of shape
    ``(n_paths, n_steps + 1)``.
    """
    z = np.asarray(z, dtype=np.float64)
    if z.ndim != 2 or z.shape[0] < 1 or z.shape[1] < 1:
        raise ValueError("z must have shape (n_paths, n_steps)")
    horizon = float(horizon)
    if not np.isfinite(horizon) or horizon <= 0.0:
        raise ValueError("horizon must be a positive finite number")

    n_paths, n_steps = z.shape
    dt = horizon / n_steps
    increments = np.sqrt(dt) * z
    summed = np.cumsum(increments, axis=1)
    paths = np.concatenate(
        [np.zeros((n_paths, 1), dtype=np.float64), summed],
        axis=1,
    )
    times = np.arange(n_steps + 1, dtype=np.float64) * dt
    times[-1] = horizon
    return times, paths


def abm_paths(
    times: np.ndarray,
    brownian: np.ndarray,
    s0: float,
    mu: float,
    sigma: float,
) -> np.ndarray:
    """Arithmetic Brownian motion ``S(t) = S0 + μ t + σ B(t)``.

    ``mu`` and ``sigma`` are absolute (dollars per year, dollars per √year).
    Negative values are kept.
    """
    times, brownian = _aligned(times, brownian)
    return float(s0) + float(mu) * times[None, :] + float(sigma) * brownian


def gbm_paths(
    times: np.ndarray,
    brownian: np.ndarray,
    s0: float,
    mu: float,
    sigma: float,
) -> np.ndarray:
    """Geometric Brownian motion, exact solution.

    ``S(t) = S0 * exp((μ − ½ σ²) t + σ B(t))``.

    ``mu`` and ``sigma`` are annualized proportions (0.08 means 8 percent).
    """
    s0 = float(s0)
    if not np.isfinite(s0) or s0 <= 0.0:
        raise ValueError("S0 must be a positive finite number for GBM")
    times, brownian = _aligned(times, brownian)
    mu = float(mu)
    sigma = float(sigma)
    exponent = (mu - 0.5 * sigma**2) * times[None, :] + sigma * brownian
    return s0 * np.exp(exponent)


def abm_dollar_matched(
    times: np.ndarray,
    brownian: np.ndarray,
    s0: float,
    mu: float,
    sigma: float,
) -> np.ndarray:
    """ABM with the same initial dollar drift and volatility as a GBM.

    ``S(t) = S0 + (μ S0) t + (σ S0) B(t)``.
    """
    s0 = float(s0)
    return abm_paths(times, brownian, s0, mu * s0, sigma * s0)


def stage_paths(
    stage: int,
    times: np.ndarray,
    brownian: np.ndarray,
    s0: float,
    mu: float,
    sigma: float,
) -> np.ndarray:
    """The four construction stages, from ``B(t)`` up to full ABM."""
    stage = int(stage)
    times, brownian = _aligned(times, brownian)
    if stage == 0:
        return np.array(brownian, copy=True)
    if stage == 1:
        return float(s0) + brownian
    if stage == 2:
        return float(s0) + float(sigma) * brownian
    if stage == 3:
        return abm_paths(times, brownian, s0, mu, sigma)
    raise ValueError("stage must be 0, 1, 2 or 3")


def stage_mean(stage: int, times: np.ndarray, s0: float, mu: float) -> np.ndarray:
    """Expected path of a construction stage. ``E[B(t)] = 0``."""
    times = np.asarray(times, dtype=np.float64)
    stage = int(stage)
    if stage == 0:
        return np.zeros_like(times)
    if stage in (1, 2):
        return np.full(times.shape, float(s0), dtype=np.float64)
    if stage == 3:
        return float(s0) + float(mu) * times
    raise ValueError("stage must be 0, 1, 2 or 3")


def gbm_mean(times: np.ndarray, s0: float, mu: float) -> np.ndarray:
    """``E[S(t)] = S0 exp(μ t)`` for geometric Brownian motion."""
    times = np.asarray(times, dtype=np.float64)
    return float(s0) * np.exp(float(mu) * times)


def negative_mask(paths: np.ndarray) -> np.ndarray:
    """True for each path that is strictly negative somewhere on the grid."""
    values = np.asarray(paths, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError("paths must have shape (n_paths, n_times)")
    return np.any(values < 0.0, axis=1)


def count_negative_paths(paths: np.ndarray) -> int:
    """How many paths cross below zero on the discretized time grid."""
    return int(np.sum(negative_mask(paths)))


def rebased_market(prices: np.ndarray) -> np.ndarray:
    """Index a price series so the first observation is 100."""
    prices = np.asarray(prices, dtype=np.float64)
    if prices.ndim != 1 or prices.size < 2:
        raise ValueError("prices must be a 1-D series with at least two points")
    if not np.isfinite(prices).all():
        raise ValueError("prices must be finite")
    if prices[0] == 0.0:
        raise ValueError("cannot rebase a series that starts at 0")
    return 100.0 * prices / prices[0]


def brownian_rebased_for_display(
    brownian: np.ndarray,
    rebased_prices: np.ndarray,
) -> tuple[np.ndarray, float]:
    """
    Shift a Brownian path to 100 and match the size of daily moves.

    The shape stays Brownian (no drift is added). The scale is only a display
    choice so a mathematical path and a market series can share a picture.
    Returns the display path and the scale that was applied to ``B``.
    """
    brownian = np.asarray(brownian, dtype=np.float64)
    rebased_prices = np.asarray(rebased_prices, dtype=np.float64)
    if brownian.shape != rebased_prices.shape or brownian.ndim != 1:
        raise ValueError("brownian and rebased prices must share a 1-D shape")
    if brownian.size < 2:
        raise ValueError("need at least two points")

    step_b = np.diff(brownian)
    step_p = np.diff(rebased_prices)
    std_b = float(np.std(step_b))
    std_p = float(np.std(step_p))
    scale = 0.0 if std_b == 0.0 else std_p / std_b
    return 100.0 + scale * brownian, scale


def _aligned(
    times: np.ndarray,
    brownian: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    times = np.asarray(times, dtype=np.float64)
    brownian = np.asarray(brownian, dtype=np.float64)
    if times.ndim != 1 or brownian.ndim != 2:
        raise ValueError("times must be 1-D and brownian must be 2-D")
    if brownian.shape[1] != times.shape[0]:
        raise ValueError("brownian columns must match the length of times")
    return times, brownian
