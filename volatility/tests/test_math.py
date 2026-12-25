"""Numerical checks for Video 7, chapter 2."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from qa07.math import (
    DEFAULT_WINDOW,
    GBM_MU,
    GBM_SEED,
    GBM_SIGMA,
    S0,
    S_TERMINAL,
    SEED_WHAT,
    TRADING_DAYS,
    VOL_A,
    VOL_B,
    annualized_sample_volatility,
    conditioned_log_returns,
    gbm_path,
    historical_volatility_simulation,
    independent_normals,
    largest_move_in_middle,
    mean_log_return,
    prices_from_log_returns,
    rolling_historical_volatility,
    standardize,
    what_is_volatility_paths,
)


def test_conditioned_paths_start_finish_and_return():
    sim = what_is_volatility_paths()
    for key in ("prices_a", "prices_b"):
        prices = sim[key]
        assert prices.shape == (TRADING_DAYS + 1,)
        assert prices[0] == S0
        assert abs(prices[-1] - S_TERMINAL) < 1e-10
        assert np.all(prices > 0.0)
        annual_return = prices[-1] / prices[0] - 1.0
        assert abs(annual_return - 0.10) < 1e-10
    assert sim["returns_a"].shape == (TRADING_DAYS,)
    assert sim["returns_b"].shape == (TRADING_DAYS,)


def test_conditioned_paths_match_target_sample_volatility():
    sim = what_is_volatility_paths()
    vol_a = annualized_sample_volatility(sim["returns_a"])
    vol_b = annualized_sample_volatility(sim["returns_b"])
    assert abs(vol_a - VOL_A) < 1e-12
    assert abs(vol_b - VOL_B) < 1e-12


def test_construction_uses_sample_standardization():
    z_a, z_b = independent_normals(SEED_WHAT)
    z_std = standardize(z_a)
    assert abs(float(z_std.mean())) < 1e-12
    assert abs(float(z_std.std(ddof=1)) - 1.0) < 1e-12
    returns = conditioned_log_returns(z_a, VOL_A)
    expected = mean_log_return() + VOL_A / math.sqrt(TRADING_DAYS) * z_std
    np.testing.assert_allclose(returns, expected, rtol=0.0, atol=1e-15)
    rebuilt = prices_from_log_returns(returns, S0)
    np.testing.assert_allclose(rebuilt, what_is_volatility_paths()["prices_a"])
    assert z_b.shape == z_a.shape
    assert not np.allclose(z_a, z_b)


def test_gbm_uses_constant_sigma_and_exact_discretization():
    path = gbm_path()
    assert path["prices"][0] == 100.0
    assert path["prices"].shape == (TRADING_DAYS + 1,)
    assert np.all(path["prices"] > 0.0)
    dt = 1.0 / TRADING_DAYS
    z = path["z"]
    reconstructed = np.empty_like(path["prices"])
    reconstructed[0] = 100.0
    for t in range(TRADING_DAYS):
        reconstructed[t + 1] = reconstructed[t] * math.exp(
            (GBM_MU - GBM_SIGMA ** 2 / 2.0) * dt + GBM_SIGMA * math.sqrt(dt) * z[t]
        )
    np.testing.assert_allclose(path["prices"], reconstructed, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(path["log_returns"], np.diff(np.log(path["prices"])))


def test_rolling_volatility_window_ddof_and_annualization():
    sim = historical_volatility_simulation(window=DEFAULT_WINDOW)
    hist = sim["historical_volatility"]
    returns = sim["log_returns"]
    assert hist.shape == (TRADING_DAYS,)
    assert np.all(np.isnan(hist[: DEFAULT_WINDOW - 1]))
    assert np.isfinite(hist[DEFAULT_WINDOW - 1])
    first = returns[:DEFAULT_WINDOW]
    expected = float(np.std(first, ddof=1) * math.sqrt(TRADING_DAYS))
    assert abs(hist[DEFAULT_WINDOW - 1] - expected) < 1e-12
    pandas_std = pd.Series(returns).rolling(DEFAULT_WINDOW, min_periods=DEFAULT_WINDOW).std(ddof=1)
    np.testing.assert_allclose(
        hist[DEFAULT_WINDOW - 1 :],
        pandas_std.to_numpy()[DEFAULT_WINDOW - 1 :] * math.sqrt(TRADING_DAYS),
        rtol=0.0,
        atol=1e-12,
    )
    # Population std would be smaller by sqrt((n-1)/n).
    pop = float(np.std(first, ddof=0) * math.sqrt(TRADING_DAYS))
    assert abs(hist[DEFAULT_WINDOW - 1] - pop) > 1e-4


def test_first_volatility_estimate_is_on_day_20():
    hist = rolling_historical_volatility(gbm_path()["log_returns"], window=20)
    first_day = int(np.argmax(np.isfinite(hist))) + 1
    assert first_day == 20
    assert np.isnan(hist[18])
    assert np.isfinite(hist[19])


def test_window_choices_and_middle_move():
    path = gbm_path(seed=GBM_SEED)
    move = largest_move_in_middle(path["log_returns"])
    assert 70 <= move["day"] <= 180
    assert move["abs_log_return"] > 0.04
    for window in (10, 20, 60, 120):
        hist = rolling_historical_volatility(path["log_returns"], window=window)
        assert np.all(np.isnan(hist[: window - 1]))
        assert np.isfinite(hist[window - 1 :]).all()


def test_seeds_are_deterministic():
    a = what_is_volatility_paths(SEED_WHAT)
    b = what_is_volatility_paths(SEED_WHAT)
    np.testing.assert_array_equal(a["prices_a"], b["prices_a"])
    np.testing.assert_array_equal(a["prices_b"], b["prices_b"])
    c = gbm_path(GBM_SEED)
    d = gbm_path(GBM_SEED)
    np.testing.assert_array_equal(c["prices"], d["prices"])
