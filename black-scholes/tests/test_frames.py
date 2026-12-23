"""The storyboards stay in narration order and the calculator takes move one input."""

from qa06.frames import (
    callback_frames,
    exercise_frames,
    expected_frames,
    maturity_take,
    rate_take,
    slider_values,
    strike_take,
    volatility_take,
)


def test_expected_story_order():
    frames = expected_frames()
    assert frames[0]["n_visible"] == 0
    assert frames[0]["title"] == "One starting price"
    assert any(frame["n_visible"] == 36 and frame["guide"] == 0.5 for frame in frames)
    checkpoints = [frame["mean_n"] for frame in frames if frame["mean_n"] is not None]
    assert checkpoints[:4] == [10, 100, 1000, 10000]
    assert frames[-1]["theory"] is True
    assert frames[-1]["fade"] < 1.0


def test_exercise_reflection_keeps_both_panels_full():
    frames = exercise_frames()
    assert frames[0]["left"] == 0.0 and frames[0]["right"] == 0.0
    assert frames[-1]["left"] == 1.0 and frames[-1]["right"] == 1.0
    assert frames[-1]["formula"] is True


def test_each_calculator_take_changes_one_input():
    base = volatility_take()[0]
    vol = volatility_take()[-1]
    assert vol["sigma"] == 0.40
    assert vol["k"] == base["k"] and vol["t"] == base["t"] and vol["r"] == base["r"]
    strike = strike_take()[-1]
    assert strike["k"] == 120.0 and strike["sigma"] == 0.20
    maturity = maturity_take()[-1]
    assert maturity["t"] == 2.0 and maturity["k"] == 100.0
    rate = rate_take()[-1]
    assert rate["r"] == 0.08 and rate["t"] == 1.0
    callback = callback_frames()[-1]
    assert callback["forecasts"] == 1.0
    assert callback["sigma"] == 0.20
    values = slider_values(vol)
    assert values["call_sigma_pct"] == 40.0
    assert values["call_s0"] == 127.0
