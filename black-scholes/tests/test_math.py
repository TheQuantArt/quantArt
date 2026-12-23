"""Numerical tests for the Black–Scholes episode."""

from __future__ import annotations

import math

import numpy as np

from qa06.math import (
    K_CALL,
    MU,
    N_STEPS,
    R,
    R_CALL,
    S0_CALL,
    S0_PATH,
    SEED,
    SIGMA,
    SIGMA_CALL,
    T_CALL,
    T_HORIZON,
    THETA,
    black_scholes_call,
    cross_section_mean,
    discounted,
    expectation_curve,
    filmed_call_table,
    gaussian_shocks,
    gbm_from_shocks,
    money,
    norm_cdf,
    norm_pdf,
    path_weights,
    round_half_up,
    self_normalized_mean,
)


def test_filmed_call_prices_match_to_the_cent():
    table = filmed_call_table()
    assert table["base"]["d1_label"] == "1.5451"
    assert table["base"]["d2_label"] == "1.3451"
    expected = {
        "base": "32.60",
        "volatility": "37.85",
        "strike": "17.36",
        "maturity": "38.21",
        "rate": "35.20",
    }
    for name, label in expected.items():
        assert table[name]["price_label"] == label


def test_edges_and_mu_stays_out_of_the_price():
    price, d1, d2 = black_scholes_call(0.0, 100.0, 0.2, 0.05, 1.0)
    assert price == 0.0 and d1 is None and d2 is None
    price, d1, _ = black_scholes_call(127.0, 100.0, 0.2, 0.05, 0.0)
    assert price == 27.0 and d1 is None
    price, d1, _ = black_scholes_call(127.0, 100.0, 0.0, 0.05, 1.0)
    assert d1 is None
    assert abs(price - max(127.0 - 100.0 * math.exp(-0.05), 0.0)) < 1e-12
    # The signature has no mu argument.
    assert "mu" not in black_scholes_call.__code__.co_varnames


def test_measures_and_areas():
    exact_p = S0_PATH * math.exp(MU * T_HORIZON)
    exact_q = S0_PATH * math.exp(R * T_HORIZON)
    assert money(exact_p) == "108.33"
    assert money(discounted(exact_p, R, T_HORIZON)) == "103.05"
    assert money(exact_q) == "105.13"
    assert abs(discounted(exact_q, R, T_HORIZON) - 100.0) < 1e-9
    assert money((math.exp(MU) - 1.0) * 100.0) == "8.33"
    assert abs(THETA - 0.15) < 1e-15
    _, d1, d2 = black_scholes_call(S0_CALL, K_CALL, SIGMA_CALL, R_CALL, T_CALL)
    assert round_half_up(norm_cdf(d2) * 100.0, 2) == "91.07"
    assert round_half_up(norm_cdf(d1) * 100.0, 2) == "93.88"
    a = SIGMA_CALL * math.sqrt(T_CALL)
    z = 0.4
    left = math.exp(-0.5 * a * a + a * z) * norm_pdf(z)
    assert abs(left - norm_pdf(z - a)) < 1e-12


def test_gbm_prefixes_and_shared_shocks():
    z = gaussian_shocks()
    again = gaussian_shocks()
    assert np.array_equal(z, again)
    short = gaussian_shocks(10, N_STEPS, SEED)
    assert np.allclose(z[:10], short)

    times, paths, brownian = gbm_from_shocks(z, S0_PATH, MU, SIGMA)
    _, paths_q, brownian_q = gbm_from_shocks(z, S0_PATH, R, SIGMA)
    assert paths.shape == (10_000, N_STEPS + 1)
    assert np.allclose(paths[:, 0], S0_PATH)
    assert np.all(paths > 0.0)
    assert np.allclose(brownian, brownian_q)
    assert not np.allclose(paths, paths_q)
    rebuilt = S0_PATH * np.exp((MU - 0.5 * SIGMA**2) * times[None, :] + SIGMA * brownian)
    assert np.allclose(paths, rebuilt)

    mean = cross_section_mean(paths)
    assert abs(mean[0] - S0_PATH) < 1e-9
    # A single path's time average is not the cross-sectional terminal mean.
    time_average = float(paths[0].mean())
    assert abs(time_average - float(mean[-1])) > 0.5
    theory = expectation_curve(times, S0_PATH, MU)
    assert money(theory[-1]) == "108.33"
    # Checkpoints are nested prefixes of this one simulation.
    assert abs(float(paths[:10].mean(axis=0)[-1]) - float(paths[:10, -1].mean())) < 1e-9


def test_weights_use_the_full_sample():
    z = gaussian_shocks(500, N_STEPS, SEED)
    _, paths, brownian = gbm_from_shocks(z, S0_PATH, MU, SIGMA)
    weights = path_weights(brownian[:, -1], THETA, T_HORIZON)
    assert np.all(weights > 0.0)
    estimate = self_normalized_mean(weights, paths[:, -1])
    analytic = S0_PATH * math.exp(R)
    assert math.isfinite(estimate)
    assert abs(estimate - analytic) / analytic < 0.05
