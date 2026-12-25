"""JSON payloads for the client-side animation player."""

from __future__ import annotations

import json
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from qa07.data import load_nvda_prices
from qa07.implied import (
    MARKET_PRICE,
    SIGMA_FORWARD,
    black_scholes_call,
    implied_volatility,
    newton_iterations,
    price_curve,
)
from qa07.barrier import (
    BARRIER,
    STRIKE,
    TERMINAL,
    barrier_paths,
    validate_paths,
)
from qa07.smile import (
    SIGMA_REF,
    SKEW_IV,
    SMILE_IV,
    STRIKES,
    SURFACE_IV,
    T_REF,
    black_scholes_flat_price,
    pchip_curve,
    quote_table,
    surface_mesh,
    validate_surface,
)
from qa07.math import (
    DEFAULT_WINDOW,
    SEED_WHAT,
    nvidia_historical_volatility,
    nvidia_log_returns,
    padded_range,
    what_is_volatility_paths,
)


def _round_list(values, digits: int = 8) -> list:
    out = []
    for value in list(values):
        if value is None or (isinstance(value, float) and value != value) or pd.isna(value):
            out.append(None)
        else:
            out.append(round(float(value), digits))
    return out


def what_payload(seed: int = SEED_WHAT, simultaneous: bool = False, recording: bool = False, speed: float = 1.0) -> Dict[str, Any]:
    sim = what_is_volatility_paths(seed=seed)
    y_min, y_max = padded_range(
        np.concatenate([sim["prices_a"], sim["prices_b"]]),
        pad=0.10,
        floor=100.0,
        ceil=110.0,
    )
    return {
        "mode": "what",
        "days": _round_list(sim["days"], 0),
        "stockA": _round_list(sim["prices_a"]),
        "stockB": _round_list(sim["prices_b"]),
        "yMin": round(float(y_min), 4),
        "yMax": round(float(y_max), 4),
        "simultaneous": bool(simultaneous),
        "recording": bool(recording),
        "speed": float(speed),
    }


def hist_payload(
    window: int = DEFAULT_WINDOW,
    recording: bool = False,
    speed: float = 1.0,
) -> Dict[str, Any]:
    frame, source = load_nvda_prices()
    prices = frame["Close"]
    log_returns = nvidia_log_returns(prices)
    hist = nvidia_historical_volatility(prices, window=window)
    price_min, price_max = padded_range(prices.to_numpy(dtype=np.float64), pad=0.08)
    vol_min, vol_max = padded_range(hist.to_numpy(dtype=np.float64), pad=0.12, floor=0.0)
    vol_min = 0.0
    dates = pd.to_datetime(frame["Date"])
    date_labels = dates.dt.strftime("%Y-%m-%d").tolist()
    tick_count = 6
    last = max(len(date_labels) - 1, 0)
    tick_indices = sorted({int(round(i * last / max(tick_count - 1, 1))) for i in range(tick_count)})
    tick_labels = [dates.iloc[i].strftime("%b %Y") for i in tick_indices]
    return {
        "mode": "hist",
        "dates": date_labels,
        "prices": _round_list(prices.tolist()),
        "histVol": _round_list(hist.tolist()),
        "logReturns": _round_list(log_returns.tolist()),
        "window": int(window),
        "priceMin": round(float(price_min), 4),
        "priceMax": round(float(price_max), 4),
        "volMin": round(float(vol_min), 6),
        "volMax": round(float(vol_max), 6),
        "xTickIndices": tick_indices,
        "xTickLabels": tick_labels,
        "source": "NVIDIA adjusted close, Yahoo Finance",
        "sourceDetail": source,
        "recording": bool(recording),
        "speed": float(speed),
        "durationMs": 20000,
    }


def _pct(sigma: float, digits: int = 2) -> str:
    return f"{float(sigma) * 100:.{digits}f}%"


def _money(value: float) -> str:
    amount = float(value)
    sign = "-" if amount < 0 else ""
    return f"{sign}${abs(amount):.2f}"


def iv_payload(
    recording: bool = False,
    speed: float = 1.0,
    start_stage: int = 1,
) -> Dict[str, Any]:
    curve = price_curve()
    iterations = newton_iterations()
    iv = implied_volatility()
    stage = int(start_stage)
    if stage < 1 or stage > 11:
        raise ValueError("stage must be between 1 and 11")
    calls = curve["calls"]
    errors = curve["errors"]
    first = iterations[0]
    second = iterations[1]
    third = iterations[2]
    return {
        "mode": "iv",
        "recording": bool(recording),
        "speed": float(speed),
        "startStage": stage,
        "market": float(MARKET_PRICE),
        "sigmaForward": float(SIGMA_FORWARD),
        "sigmas": _round_list(curve["sigmas"].tolist(), 8),
        "calls": _round_list(calls.tolist(), 8),
        "vegas": _round_list(curve["vegas"].tolist(), 8),
        "errors": _round_list(errors.tolist(), 8),
        "iv": round(float(iv), 10),
        "ivCall": round(float(black_scholes_call(iv)), 8),
        "forwardCall": round(float(black_scholes_call(SIGMA_FORWARD)), 8),
        "priceMin": 0.0,
        "priceMax": 18.0,
        "errorMin": -8.0,
        "errorMax": 12.0,
        "zoomXMin": 0.247,
        "zoomXMax": 0.253,
        "zoomYMin": -0.04,
        "zoomYMax": 0.05,
        "iterations": [
            {
                "sigma": round(float(row["sigma"]), 10),
                "call": round(float(row["call"]), 8),
                "error": round(float(row["error"]), 8),
                "vega": round(float(row["vega"]), 8),
                "nextSigma": round(float(row["next_sigma"]), 10),
                "nextCall": round(float(row["next_call"]), 8),
                "nextError": round(float(row["next_error"]), 8),
            }
            for row in iterations
        ],
        "labels": {
            "market": _money(MARKET_PRICE),
            "forwardSigma": _pct(SIGMA_FORWARD, 0),
            "question": "?",
            "vega": "Vega = ∂C / ∂σ",
            "sigma0": "σ₀ = " + _pct(first["sigma"], 0),
            "call0": "Call price ≈ " + _money(first["call"]),
            "error0": "Pricing error ≈ " + _money(first["error"]),
            "sigma1": "σ₁ = " + _pct(first["next_sigma"]),
            "call1": "Call price ≈ " + _money(first["next_call"]),
            "sigma2": "σ₂ ≈ " + _pct(second["next_sigma"]),
            "sigma3": "σ₃ ≈ " + _pct(third["next_sigma"]),
            "iv": "Implied volatility ≈ " + _pct(iv),
            "ivPrice": "Black-Scholes price ≈ " + _money(black_scholes_call(iv)),
            "priceAxis": "Call price ($)",
            "errorAxis": "Pricing error ($)",
            "volAxis": "Volatility (%)",
        },
    }


def _iv_label(sigma: float) -> str:
    pct = float(sigma) * 100.0
    if abs(pct - round(pct)) < 1e-8:
        return f"{int(round(pct))}%"
    return f"{pct:.1f}%"


def _quote_payload(rows: List[Dict[str, float]]) -> List[Dict[str, Any]]:
    out = []
    for row in rows:
        out.append(
            {
                "strike": round(float(row["strike"]), 6),
                "maturity": round(float(row["maturity"]), 6),
                "call": round(float(row["call"]), 8),
                "iv": round(float(row["implied_vol"]), 10),
                "callLabel": _money(row["call"]),
                "ivLabel": _iv_label(row["implied_vol"]),
            }
        )
    return out


def smile_payload(
    recording: bool = False,
    speed: float = 1.0,
    start_stage: int = 1,
    highlight: int = 0,
) -> Dict[str, Any]:
    stage = int(start_stage)
    if stage < 1 or stage > 17:
        raise ValueError("stage must be between 1 and 17")
    report = validate_surface()
    if not report["ok"]:
        raise ValueError("illustrative surface failed a static no-arbitrage check")
    skew = quote_table(STRIKES, SKEW_IV, T_REF)
    smile = quote_table(STRIKES, SMILE_IV, T_REF)
    slices = {
        "3m": quote_table(STRIKES, SURFACE_IV[0.25], 0.25),
        "6m": quote_table(STRIKES, SURFACE_IV[0.50], 0.50),
        "12m": quote_table(STRIKES, SURFACE_IV[1.00], 1.00),
    }
    mesh = surface_mesh()
    flat_100 = black_scholes_flat_price(100.0, T_REF)
    highlight_index = int(highlight)
    points = []
    for key, maturity, label in (("3m", 0.25, "3 months"), ("6m", 0.50, "6 months"), ("12m", 1.00, "12 months")):
        for row in slices[key]:
            points.append(
                {
                    "strike": row["strike"],
                    "maturity": maturity,
                    "iv": row["implied_vol"],
                    "label": f"K = ${row['strike']:.0f}    T = {label}    IV = {_iv_label(row['implied_vol'])}",
                }
            )
    if highlight_index < 0 or highlight_index >= len(points):
        highlight_index = 7  # K=100, T=6 months
    return {
        "mode": "smile",
        "recording": bool(recording),
        "speed": float(speed),
        "startStage": stage,
        "highlight": highlight_index,
        "sigmaRef": float(SIGMA_REF),
        "flatPrice100": round(float(flat_100), 8),
        "flatPrice100Label": _money(flat_100),
        "skew": _quote_payload(skew),
        "smile": _quote_payload(smile),
        "slices": {key: _quote_payload(rows) for key, rows in slices.items()},
        "skewCurve": {
            "strikes": [round(float(v), 6) for v in pchip_curve(STRIKES, [r["implied_vol"] for r in skew])["strikes"]],
            "vols": [round(float(v), 8) for v in pchip_curve(STRIKES, [r["implied_vol"] for r in skew])["vols"]],
        },
        "smileCurve": {
            "strikes": [round(float(v), 6) for v in pchip_curve(STRIKES, [r["implied_vol"] for r in smile])["strikes"]],
            "vols": [round(float(v), 8) for v in pchip_curve(STRIKES, [r["implied_vol"] for r in smile])["vols"]],
        },
        "sliceCurves": {
            key: {
                "strikes": [round(float(v), 6) for v in pchip_curve(STRIKES, [r["implied_vol"] for r in rows])["strikes"]],
                "vols": [round(float(v), 8) for v in pchip_curve(STRIKES, [r["implied_vol"] for r in rows])["vols"]],
            }
            for key, rows in slices.items()
        },
        "mesh": {
            "strikes": [round(float(v), 6) for v in mesh["strikes"]],
            "maturities": [round(float(v), 6) for v in mesh["maturities"]],
            "vols": [[round(float(v), 8) for v in row] for row in mesh["vols"]],
        },
        "points": points,
        "xMin": 75.0,
        "xMax": 125.0,
        "yMin": 0.20,
        "yMax": 0.35,
        "zMin": 0.20,
        "zMax": 0.38,
        "tMin": 0.0,
        "tMax": 14.0,
    }


def limits_payload(
    recording: bool = False,
    speed: float = 1.0,
    start_stage: int = 1,
) -> Dict[str, Any]:
    stage = int(start_stage)
    if stage < 1 or stage > 11:
        raise ValueError("stage must be between 1 and 11")
    report = validate_paths()
    if not report["ok"]:
        raise ValueError("illustrative barrier paths failed validation")
    data = barrier_paths()
    skew = quote_table(STRIKES, SKEW_IV, T_REF)
    curve = pchip_curve(STRIKES, [row["implied_vol"] for row in skew])
    iv_110 = next(row["implied_vol"] for row in skew if abs(row["strike"] - 110.0) < 1e-12)
    iv_80 = next(row["implied_vol"] for row in skew if abs(row["strike"] - 80.0) < 1e-12)
    crossing = data["crossing"]
    return {
        "mode": "limits",
        "recording": bool(recording),
        "speed": float(speed),
        "startStage": stage,
        "s0": 100.0,
        "strike": float(STRIKE),
        "barrier": float(BARRIER),
        "terminal": float(TERMINAL),
        "days": _round_list(data["days"], 0),
        "pathA": _round_list(data["path_a"]),
        "pathB": _round_list(data["path_b"]),
        "crossing": {
            "day": round(float(crossing["day"]), 8),
            "time": round(float(crossing["time"]), 8),
            "price": round(float(crossing["price"]), 8),
        },
        "europeanA": float(data["european_a"]),
        "europeanB": float(data["european_b"]),
        "barrierA": float(data["barrier_a"]),
        "barrierB": float(data["barrier_b"]),
        "europeanLabel": "$10",
        "barrierZeroLabel": "$0",
        "skew": _quote_payload(skew),
        "skewCurve": {
            "strikes": [round(float(v), 6) for v in curve["strikes"]],
            "vols": [round(float(v), 8) for v in curve["vols"]],
        },
        "iv110": float(iv_110),
        "iv80": float(iv_80),
        "iv110Label": _iv_label(iv_110),
        "iv80Label": _iv_label(iv_80),
        "xMin": 0.0,
        "xMax": 12.0,
        "yMin": 60.0,
        "yMax": 140.0,
        "kMin": 75.0,
        "kMax": 125.0,
        "vMin": 0.20,
        "vMax": 0.35,
    }


def payload_json(payload: Dict[str, Any]) -> str:
    return json.dumps(payload, separators=(",", ":"))
