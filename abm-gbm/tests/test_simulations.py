"""Unit tests for the ABM / GBM closed forms and the shared Brownian driver."""

from __future__ import annotations

import numpy as np
import pytest

from simulations import (
    COMPARE_PRESET,
    GBM_DEMO,
    LIMIT_PRESET,
    abm_dollar_matched,
    abm_paths,
    brownian_paths,
    brownian_rebased_for_display,
    count_negative_paths,
    gbm_mean,
    gbm_paths,
    negative_mask,
    rebased_market,
    stage_mean,
    stage_paths,
    standard_normals,
)


def test_brownian_starts_at_zero_and_increments_match_scaled_gaussians():
    z = standard_normals(seed=3, n_paths=4, n_steps=5, salt=0)
    horizon = 2.0
    times, brownian = brownian_paths(z, horizon)

    assert times[0] == 0.0
    assert times[-1] == horizon
    assert times.shape == (6,)
    assert brownian.shape == (4, 6)
    np.testing.assert_array_equal(brownian[:, 0], 0.0)

    dt = horizon / 5
    np.testing.assert_allclose(np.diff(brownian, axis=1), np.sqrt(dt) * z)


def test_horizon_rescales_the_same_draws():
    z = standard_normals(seed=1, n_paths=3, n_steps=8, salt=2)
    _, short = brownian_paths(z, 1.0)
    _, long = brownian_paths(z, 4.0)
    # sqrt(4) / sqrt(1) = 2. No new Gaussians are drawn.
    np.testing.assert_allclose(long, 2.0 * short)
    again = standard_normals(seed=1, n_paths=3, n_steps=8, salt=2)
    np.testing.assert_array_equal(z, again)


def test_draws_are_reproducible_and_salt_changes_them():
    base = standard_normals(seed=42, n_paths=2, n_steps=6, salt=0)
    same = standard_normals(seed=42, n_paths=2, n_steps=6, salt=0)
    other_seed = standard_normals(seed=43, n_paths=2, n_steps=6, salt=0)
    other_salt = standard_normals(seed=42, n_paths=2, n_steps=6, salt=1)
    np.testing.assert_array_equal(base, same)
    assert not np.array_equal(base, other_seed)
    assert not np.array_equal(base, other_salt)


def test_longer_request_keeps_the_draws_already_made():
    short = standard_normals(seed=7, n_paths=2, n_steps=5, salt=0)
    long = standard_normals(seed=7, n_paths=4, n_steps=9, salt=0)
    np.testing.assert_array_equal(short, long[:2, :5])


def test_abm_and_gbm_start_at_s0_and_gbm_stays_positive():
    z = standard_normals(seed=42, n_paths=5, n_steps=30, salt=0)
    times, brownian = brownian_paths(z, 1.5)
    np.testing.assert_array_equal(brownian[:, 0], 0.0)

    for s0 in (1.0, 50.0, 123.45):
        abm = abm_paths(times, brownian, s0, mu=3.0, sigma=2.0)
        gbm = gbm_paths(times, brownian, s0, mu=0.07, sigma=0.25)
        np.testing.assert_allclose(abm[:, 0], s0)
        np.testing.assert_allclose(gbm[:, 0], s0)
        assert np.min(gbm) > 0.0


def test_gbm_stays_positive_for_the_filmed_parameters_and_extreme_noise():
    demo = GBM_DEMO
    z = standard_normals(
        seed=42,
        n_paths=int(demo["n_paths"]),
        n_steps=int(demo["n_steps"]),
        salt=0,
    )
    times, brownian = brownian_paths(z, demo["horizon"])
    paths = gbm_paths(times, brownian, demo["s0"], demo["mu"], demo["sigma"])
    np.testing.assert_allclose(paths[:, 0], demo["s0"])
    assert np.min(paths) > 0.0

    extreme = np.full((2, 6), -80.0)
    times_x, brownian_x = brownian_paths(extreme, 1.0)
    wild = gbm_paths(times_x, brownian_x, s0=100.0, mu=0.1, sigma=0.2)
    assert np.min(wild) > 0.0


def test_closed_forms_match_the_formulas():
    z = np.array([[0.5, -1.0, 1.5]], dtype=np.float64)
    times, brownian = brownian_paths(z, 1.0)

    abm = abm_paths(times, brownian, s0=50.0, mu=2.0, sigma=4.0)
    np.testing.assert_allclose(abm, 50.0 + 2.0 * times + 4.0 * brownian)

    gbm = gbm_paths(times, brownian, s0=50.0, mu=0.1, sigma=0.3)
    expected = 50.0 * np.exp((0.1 - 0.5 * 0.3**2) * times + 0.3 * brownian)
    np.testing.assert_allclose(gbm, expected)

    matched = abm_dollar_matched(times, brownian, s0=50.0, mu=0.1, sigma=0.2)
    np.testing.assert_allclose(
        matched,
        50.0 + (0.1 * 50.0) * times + (0.2 * 50.0) * brownian,
    )


def test_same_brownian_driver_is_recoverable_from_both_models():
    z = standard_normals(seed=1, n_paths=5, n_steps=20, salt=0)
    times, brownian = brownian_paths(z, 1.0)
    s0, mu, sigma = 100.0, 0.05, 0.3
    abm = abm_dollar_matched(times, brownian, s0, mu, sigma)
    gbm = gbm_paths(times, brownian, s0, mu, sigma)

    recovered_abm = (abm - s0 - (mu * s0) * times) / (sigma * s0)
    recovered_gbm = (np.log(gbm / s0) - (mu - 0.5 * sigma**2) * times) / sigma
    np.testing.assert_allclose(recovered_abm, brownian)
    np.testing.assert_allclose(recovered_gbm, brownian)
    assert np.min(gbm) > 0.0


def test_changing_drift_or_spot_does_not_require_new_noise():
    z = standard_normals(seed=5, n_paths=4, n_steps=20, salt=0)
    times, brownian = brownian_paths(z, 2.0)
    low = gbm_paths(times, brownian, 80.0, 0.01, 0.25)
    high = gbm_paths(times, brownian, 80.0, 0.04, 0.25)
    expected_ratio = np.broadcast_to(np.exp(0.03 * times), high.shape)
    np.testing.assert_allclose(high / low, expected_ratio)

    cheap = gbm_paths(times, brownian, 50.0, 0.02, 0.2)
    rich = gbm_paths(times, brownian, 150.0, 0.02, 0.2)
    np.testing.assert_allclose(rich, 3.0 * cheap)

    abm_low = abm_paths(times, brownian, 50.0, 1.0, 2.0)
    abm_high = abm_paths(times, brownian, 80.0, 1.0, 2.0)
    np.testing.assert_allclose(abm_high - abm_low, 30.0)


def test_zero_volatility_is_the_deterministic_curve():
    z = standard_normals(seed=0, n_paths=2, n_steps=6, salt=0)
    times, brownian = brownian_paths(z, 1.25)
    flat_abm = abm_paths(times, brownian, 100.0, 4.0, 0.0)
    np.testing.assert_allclose(
        flat_abm,
        np.broadcast_to(100.0 + 4.0 * times, flat_abm.shape),
    )
    flat_gbm = gbm_paths(times, brownian, 100.0, 0.05, 0.0)
    np.testing.assert_allclose(
        flat_gbm,
        np.broadcast_to(100.0 * np.exp(0.05 * times), flat_gbm.shape),
    )


def test_construction_stages_and_their_means():
    z = standard_normals(seed=8, n_paths=2, n_steps=5, salt=0)
    times, brownian = brownian_paths(z, 1.0)

    np.testing.assert_array_equal(stage_paths(0, times, brownian, 5, 5, 5), brownian)

    stage_one = stage_paths(1, times, brownian, 20, 100, 100)
    np.testing.assert_allclose(stage_one, 20.0 + brownian)

    stage_two_a = stage_paths(2, times, brownian, 100, mu=50, sigma=3)
    stage_two_b = stage_paths(2, times, brownian, 100, mu=-4, sigma=3)
    np.testing.assert_array_equal(stage_two_a, stage_two_b)
    np.testing.assert_allclose(stage_two_a, 100.0 + 3.0 * brownian)

    full = stage_paths(3, times, brownian, 10, 2, 4)
    np.testing.assert_allclose(full, abm_paths(times, brownian, 10, 2, 4))

    np.testing.assert_array_equal(stage_mean(0, times, 10, 3), 0.0)
    np.testing.assert_allclose(stage_mean(1, times, 10, 3), 10.0)
    np.testing.assert_allclose(stage_mean(2, times, 10, 3), 10.0)
    np.testing.assert_allclose(stage_mean(3, times, 10, 3), 10.0 + 3.0 * times)
    np.testing.assert_allclose(gbm_mean(times, 10, 0.05), 10.0 * np.exp(0.05 * times))


def test_negative_prices_are_counted_on_the_grid_and_not_clipped():
    paths = np.array(
        [
            [1.0, 2.0, 3.0],
            [1.0, -0.1, 2.0],
            [5.0, 0.0, 1.0],
            [-1.0, -2.0, -3.0],
        ]
    )
    mask = negative_mask(paths)
    np.testing.assert_array_equal(mask, [False, True, False, True])
    assert count_negative_paths(paths) == 2

    z = -np.ones((2, 10))
    times, brownian = brownian_paths(z, 1.0)
    abm = abm_paths(times, brownian, s0=10.0, mu=0.0, sigma=5.0)
    assert count_negative_paths(abm) == 2
    assert float(np.min(abm)) < 0.0
    # The closed form is returned as-is: the minimum is the formula, not a floor.
    np.testing.assert_allclose(np.min(abm), np.min(10.0 + 5.0 * brownian))


def test_filmed_presets_show_the_intended_picture():
    limit = LIMIT_PRESET
    z = standard_normals(
        seed=42,
        n_paths=int(limit["n_paths"]),
        n_steps=int(limit["n_steps"]),
        salt=0,
    )
    times, brownian = brownian_paths(z, limit["horizon"])
    abm = abm_paths(times, brownian, limit["s0"], limit["mu"], limit["sigma"])
    assert count_negative_paths(abm) > 0
    assert float(np.min(abm)) < 0.0

    compare = COMPARE_PRESET
    z = standard_normals(
        seed=42,
        n_paths=int(compare["n_paths"]),
        n_steps=int(compare["n_steps"]),
        salt=0,
    )
    times, brownian = brownian_paths(z, compare["horizon"])
    abm = abm_dollar_matched(
        times, brownian, compare["s0"], compare["mu"], compare["sigma"]
    )
    gbm = gbm_paths(times, brownian, compare["s0"], compare["mu"], compare["sigma"])
    assert count_negative_paths(abm) > 0
    assert float(np.min(abm)) < 0.0
    assert np.min(gbm) > 0.0
    np.testing.assert_allclose(abm[:, 0], compare["s0"])
    np.testing.assert_allclose(gbm[:, 0], compare["s0"])


def test_calm_abm_stays_positive():
    z = standard_normals(seed=42, n_paths=16, n_steps=252, salt=0)
    times, brownian = brownian_paths(z, 1.0)
    paths = abm_paths(times, brownian, s0=100.0, mu=8.0, sigma=6.0)
    assert count_negative_paths(paths) == 0
    assert float(np.min(paths)) > 0.0


def test_terminal_variance_is_the_horizon():
    z = standard_normals(seed=123, n_paths=4000, n_steps=300, salt=0)
    horizon = 2.0
    _, brownian = brownian_paths(z, horizon)
    sample = float(np.var(brownian[:, -1], ddof=1))
    assert abs(sample - horizon) < 0.25


def test_rebase_to_100_matches_daily_variation_without_adding_drift():
    prices = np.array([50.0, 51.0, 49.0, 52.0, 48.0, 53.0])
    rebased = rebased_market(prices)
    assert rebased[0] == 100.0
    np.testing.assert_allclose(rebased, 100.0 * prices / prices[0])

    brownian = np.array([0.0, 0.2, -0.1, 0.4, 0.1, -0.3])
    display, scale = brownian_rebased_for_display(brownian, rebased)
    assert display[0] == 100.0
    assert scale > 0.0
    np.testing.assert_allclose(np.std(np.diff(display)), np.std(np.diff(rebased)))
    # Pure shift and scale of B: the increments stay proportional to B's increments.
    np.testing.assert_allclose(np.diff(display), scale * np.diff(brownian))

    flat, flat_scale = brownian_rebased_for_display(np.zeros(4), rebased[:4])
    assert flat_scale == 0.0
    np.testing.assert_array_equal(flat, np.full(4, 100.0))


def test_rejects_invalid_input():
    with pytest.raises(ValueError):
        standard_normals(seed=0, n_paths=0, n_steps=10)
    with pytest.raises(ValueError):
        brownian_paths(np.zeros((2, 4)), 0.0)
    with pytest.raises(ValueError):
        gbm_paths(np.array([0.0, 1.0]), np.zeros((1, 2)), s0=0.0, mu=0.1, sigma=0.2)
    with pytest.raises(ValueError):
        stage_paths(4, np.array([0.0]), np.zeros((1, 1)), 1.0, 0.0, 1.0)
    with pytest.raises(ValueError):
        rebased_market(np.array([0.0, 1.0, 2.0]))
