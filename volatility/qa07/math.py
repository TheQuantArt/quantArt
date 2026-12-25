"""
Volatility arithmetic for QuantArt Video 7, chapter 2.

Simulation 1 builds two conditioned trajectories. Each path is forced to
start at 100, finish at 110, and match a target sample volatility of log
returns. These are illustrative paths, not unrestricted GBM draws.

Historical volatility on the second chart uses real NVIDIA prices.
It is the rolling sample standard deviation of daily log returns,
annualized with sqrt(252).
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

TRADING_DAYS = 252
S0 = 100.0
S_TERMINAL = 110.0
VOL_A = 0.10
VOL_B = 0.35
SEED_WHAT = 1386

GBM_S0 = 100.0
GBM_MU = 0.08
GBM_SIGMA = 0.20
GBM_SEED = 1863
DEFAULT_WINDOW = 20
WINDOW_CHOICES = (10, 20, 60, 120)


def mean_log_return(s0: float = S0, s_terminal: float = S_TERMINAL, n: int = TRADING_DAYS) -> float:
    """Constant daily log drift that lands exactly on the terminal price."""
    return math.log(float(s_terminal) / float(s0)) / int(n)


def standardize(z: np.ndarray) -> np.ndarray:
    """Center and rescale with the sample standard deviation, ddof=1."""
    values = np.asarray(z, dtype=np.float64)
    if values.ndim != 1 or values.size < 2:
        raise ValueError("z must be a 1-D array with at least two observations")
    scale = float(values.std(ddof=1))
    if scale == 0.0:
        raise ValueError("cannot standardize a constant series")
    return (values - float(values.mean())) / scale


def conditioned_log_returns(
    z: np.ndarray,
    annual_volatility: float,
    s0: float = S0,
    s_terminal: float = S_TERMINAL,
) -> np.ndarray:
    """
    Daily log returns with a fixed sample mean and sample volatility.

        z_standardized = (z - mean(z)) / std(z, ddof=1)
        r = mean_log_return + annual_volatility / sqrt(252) * z_standardized
    """
    z_std = standardize(z)
    n = int(z_std.size)
    drift = mean_log_return(s0, s_terminal, n)
    return drift + float(annual_volatility) / math.sqrt(n) * z_std


def prices_from_log_returns(log_returns: np.ndarray, s0: float = S0) -> np.ndarray:
    """Price path of length n+1, starting at s0 and remaining strictly positive."""
    returns = np.asarray(log_returns, dtype=np.float64)
    if returns.ndim != 1 or returns.size < 1:
        raise ValueError("log_returns must be a non-empty 1-D array")
    prices = np.empty(returns.size + 1, dtype=np.float64)
    prices[0] = float(s0)
    prices[1:] = float(s0) * np.exp(np.cumsum(returns))
    return prices


def annualized_sample_volatility(log_returns: np.ndarray, trading_days: int = TRADING_DAYS) -> float:
    """Sample standard deviation of daily log returns, times sqrt(trading_days)."""
    returns = np.asarray(log_returns, dtype=np.float64)
    return float(returns.std(ddof=1) * math.sqrt(trading_days))


def independent_normals(seed: int, n: int = TRADING_DAYS) -> Tuple[np.ndarray, np.ndarray]:
    """Two independent Gaussian innovation series from one seed."""
    rng = np.random.default_rng(int(seed))
    first = rng.standard_normal(int(n))
    second = rng.standard_normal(int(n))
    return first, second


def what_is_volatility_paths(
    seed: int = SEED_WHAT,
    n: int = TRADING_DAYS,
    vol_a: float = VOL_A,
    vol_b: float = VOL_B,
    s0: float = S0,
    s_terminal: float = S_TERMINAL,
) -> Dict[str, np.ndarray]:
    """
    Two conditioned stock paths with the same start, the same finish, and
    different historical volatilities.
    """
    z_a, z_b = independent_normals(seed, n)
    returns_a = conditioned_log_returns(z_a, vol_a, s0, s_terminal)
    returns_b = conditioned_log_returns(z_b, vol_b, s0, s_terminal)
    prices_a = prices_from_log_returns(returns_a, s0)
    prices_b = prices_from_log_returns(returns_b, s0)
    days = np.arange(n + 1, dtype=np.float64)
    return {
        "days": days,
        "z_a": z_a,
        "z_b": z_b,
        "returns_a": returns_a,
        "returns_b": returns_b,
        "prices_a": prices_a,
        "prices_b": prices_b,
    }


def gbm_path(
    seed: int = GBM_SEED,
    s0: float = GBM_S0,
    mu: float = GBM_MU,
    sigma: float = GBM_SIGMA,
    n: int = TRADING_DAYS,
) -> Dict[str, np.ndarray]:
    """
    Exact geometric Brownian motion on a daily grid.

        S(t+dt) = S(t) exp((mu - sigma^2 / 2) dt + sigma sqrt(dt) Z)
    """
    n = int(n)
    if n < 1:
        raise ValueError("n must be at least 1")
    s0 = float(s0)
    if not math.isfinite(s0) or s0 <= 0.0:
        raise ValueError("S0 must be a positive finite number")
    rng = np.random.default_rng(int(seed))
    z = rng.standard_normal(n)
    dt = 1.0 / TRADING_DAYS
    log_steps = (float(mu) - 0.5 * float(sigma) ** 2) * dt + float(sigma) * math.sqrt(dt) * z
    prices = np.empty(n + 1, dtype=np.float64)
    prices[0] = s0
    prices[1:] = s0 * np.exp(np.cumsum(log_steps))
    log_returns = np.diff(np.log(prices))
    days = np.arange(n + 1, dtype=np.float64)
    return {
        "days": days,
        "z": z,
        "prices": prices,
        "log_returns": log_returns,
        "log_steps": log_steps,
    }


def rolling_historical_volatility(
    log_returns: np.ndarray,
    window: int = DEFAULT_WINDOW,
    trading_days: int = TRADING_DAYS,
) -> np.ndarray:
    """
    Annualized rolling sample volatility.

    The estimate at return index t uses exactly ``window`` daily log returns
    and the sample standard deviation with ddof=1. Values before the first
    complete window are NaN. The first finite value sits at index window-1,
    which is trading day ``window``.
    """
    window = int(window)
    if window < 2:
        raise ValueError("window must be at least 2")
    series = pd.Series(np.asarray(log_returns, dtype=np.float64))
    rolling = series.rolling(window=window, min_periods=window).std(ddof=1)
    return rolling.to_numpy(dtype=np.float64) * math.sqrt(trading_days)


def historical_volatility_simulation(
    seed: int = GBM_SEED,
    window: int = DEFAULT_WINDOW,
    s0: float = GBM_S0,
    mu: float = GBM_MU,
    sigma: float = GBM_SIGMA,
    n: int = TRADING_DAYS,
) -> Dict[str, np.ndarray]:
    """GBM path together with rolling historical volatility."""
    path = gbm_path(seed=seed, s0=s0, mu=mu, sigma=sigma, n=n)
    hist = rolling_historical_volatility(path["log_returns"], window=window)
    path["historical_volatility"] = hist
    path["window"] = np.array([int(window)])
    return path


def largest_move_in_middle(
    log_returns: np.ndarray,
    start_day: int = 70,
    end_day: int = 180,
) -> Dict[str, float]:
    """Largest absolute daily log return between two trading days, inclusive."""
    returns = np.asarray(log_returns, dtype=np.float64)
    start = max(int(start_day), 1)
    end = min(int(end_day), int(returns.size))
    if start > end:
        raise ValueError("empty middle window")
    sl = returns[start - 1 : end]
    offset = int(np.argmax(np.abs(sl)))
    day = start + offset
    value = float(returns[day - 1])
    return {"day": float(day), "log_return": value, "abs_log_return": abs(value)}


def nvidia_log_returns(prices: pd.Series) -> pd.Series:
    """Daily log returns from a price series: log(P_t / P_{t-1})."""
    series = pd.Series(prices, dtype=np.float64)
    return np.log(series / series.shift(1))


def nvidia_historical_volatility(prices: pd.Series, window: int = DEFAULT_WINDOW) -> pd.Series:
    """
    Annualized rolling historical volatility.

        log_returns = log(prices / prices.shift(1))
        historical_volatility = log_returns.rolling(window).std(ddof=1) * sqrt(252)
    """
    window = int(window)
    if window < 2:
        raise ValueError("window must be at least 2")
    log_returns = nvidia_log_returns(prices)
    return log_returns.rolling(window).std(ddof=1) * np.sqrt(TRADING_DAYS)


def padded_range(
    values: np.ndarray,
    pad: float = 0.08,
    floor: Optional[float] = None,
    ceil: Optional[float] = None,
) -> Tuple[float, float]:
    """Fixed axis limits from a finite series, with proportional padding."""
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        raise ValueError("no finite values for axis range")
    lo = float(finite.min())
    hi = float(finite.max())
    if floor is not None:
        lo = min(lo, float(floor))
    if ceil is not None:
        hi = max(hi, float(ceil))
    span = max(hi - lo, 1e-9)
    lo -= pad * span
    hi += pad * span
    return lo, hi
