"""Storyboards for the on-screen animations.

Each frame is a plain dict. Dollar amounts are computed at draw time from the
simulation, so a new seed cannot drift away from the labels.
"""

from __future__ import annotations

from typing import Dict, List


def _smooth(step: int, steps: int) -> float:
    if steps <= 1:
        return 1.0
    u = step / (steps - 1)
    return u * u * (3.0 - 2.0 * u)


def expected_frames() -> List[dict]:
    """One point, one path, a sample, the cross-sectional mean, then the expectation."""
    frames: List[dict] = []

    def add(**kwargs) -> None:
        frame = {
            "n_visible": 0,
            "progress": 1.0,
            "alpha": 0.32,
            "fade": 1.0,
            "guide": None,
            "marks": False,
            "mean_dot": False,
            "trace": None,
            "mean_n": None,
            "theory": False,
            "title": "Expected stock price",
        }
        frame.update(kwargs)
        frames.append(frame)

    add(progress=0.0, title="One starting price")
    for step in range(1, 7):
        add(n_visible=1, progress=step / 6.0, alpha=1.0, title="One simulated path")
    for count in (2, 4, 8, 14, 22, 30, 36):
        add(n_visible=count, title="A sample of paths")
    add(n_visible=36, guide=0.5, marks=True, title="At each future date")
    add(n_visible=36, guide=0.5, marks=True, mean_dot=True, title="Average across paths")
    for step in range(1, 7):
        guide = 0.5 + 0.5 * step / 6.0
        add(
            n_visible=36,
            guide=guide,
            marks=True,
            mean_dot=True,
            trace=(0.5, guide),
            title="Average across paths",
        )
    for count, visible in ((10, 10), (100, 36), (1000, 36), (10000, 36)):
        add(
            n_visible=visible,
            mean_n=count,
            title=f"{count:,} paths",
        )
    add(n_visible=36, mean_n=10000, theory=True, title="Expectation")
    add(n_visible=36, mean_n=10000, theory=True, fade=0.22, title="The drift μ")
    return frames


def discount_p_frames() -> List[dict]:
    stages = ("expectation", "expectation", "factor", "result", "compare", "compare")
    return [{"stage": stage} for stage in stages]


def discount_q_frames() -> List[dict]:
    stages = ("expectation", "expectation", "factor", "line", "line")
    return [{"stage": stage} for stage in stages]


def exercise_frames() -> List[dict]:
    frames = [
        {"left": 0.0, "right": 0.0, "formula": False, "title": "Standard normal"},
        {"left": 0.45, "right": 0.0, "formula": False, "title": "Right of −d₂"},
        {"left": 1.0, "right": 0.0, "formula": False, "title": "Right of −d₂"},
        {"left": 1.0, "right": 0.45, "formula": False, "title": "Reflect about zero"},
        {"left": 1.0, "right": 1.0, "formula": False, "title": "Left of +d₂"},
        {"left": 1.0, "right": 1.0, "formula": True, "title": "Probability of exercise"},
    ]
    return frames


def weighted_frames() -> List[dict]:
    frames = [
        {"mode": "reset", "u": 0.0, "title": "The same cutoff −d₂"},
        {"mode": "dashed", "u": 0.0, "title": "Original density"},
        {"mode": "shift", "u": 0.0, "title": "Shift by a = σ√T"},
        {"mode": "shade", "u": 0.0, "title": "Area under the shifted density"},
    ]
    for step in range(0, 5):
        frames.append(
            {
                "mode": "move",
                "u": _smooth(step, 5),
                "title": "Change of variables",
            }
        )
    frames.append({"mode": "formula", "u": 1.0, "title": "The stock term"})
    return frames


def _baseline() -> Dict[str, float]:
    return {"s0": 127.0, "k": 100.0, "sigma": 0.20, "r": 0.05, "t": 1.0, "forecasts": 0.0}


def _take(field: str, start: float, end: float, title: str, steps: int = 7) -> List[dict]:
    frames = []
    base = _baseline()
    hold = {**base, "title": "Chapter example"}
    frames.extend([hold, hold])
    for step in range(steps):
        u = _smooth(step, steps)
        frames.append({**base, field: start + (end - start) * u, "title": title})
    done = {**base, field: end, "title": title}
    frames.extend([done, done])
    return frames


def call_holds() -> List[dict]:
    frame = {**_baseline(), "title": "Chapter example"}
    return [frame, frame, frame, frame]


def volatility_take() -> List[dict]:
    return _take("sigma", 0.20, 0.40, "Volatility")


def strike_take() -> List[dict]:
    return _take("k", 100.0, 120.0, "Strike")


def maturity_take() -> List[dict]:
    return _take("t", 1.0, 2.0, "Maturity")


def rate_take() -> List[dict]:
    return _take("r", 0.05, 0.08, "Risk-free rate")


def callback_frames() -> List[dict]:
    base = {**_baseline(), "title": "Where μ went"}
    frames = [{**base, "title": "Chapter example"}, {**base, "title": "Chapter example"}]
    for level in (0.35, 0.7, 1.0, 1.0):
        frames.append({**base, "forecasts": level})
    return frames


def slider_values(frame: dict) -> dict:
    """Session-state values matching the last frame of a calculator take."""
    return {
        "call_s0": float(frame["s0"]),
        "call_k": float(frame["k"]),
        "call_sigma_pct": float(frame["sigma"] * 100.0),
        "call_t": float(frame["t"]),
        "call_r_pct": float(frame["r"] * 100.0),
        "call_forecast": float(frame.get("forecasts", 0.0)),
    }
