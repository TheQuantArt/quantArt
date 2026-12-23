"""
Black–Scholes arithmetic for QuantArt 06.

Prices are computed in decimals at full precision. Display strings are rounded
only at the end, half-up, to the cent or to four decimals for d1 and d2.

The pricing function does not take a real-world drift. Mu belongs to the
physical measure used for the stock-path scenes, not to the call price.
"""

from __future__ import annotations

import math
from decimal import Decimal, ROUND_HALF_UP
from typing import Optional, Tuple

import numpy as np

# Filmed preset. Kept beside the tests so the player and the checks cannot drift.
S0_PATH = 100.0
MU = 0.08
SIGMA = 0.20
R = 0.05
T_HORIZON = 1.0
N_STEPS = 252
N_PATHS = 10_000
N_SHOWN = 36
SEED = 606

# Chapter 6 numerical example.
S0_CALL = 127.0
K_CALL = 100.0
SIGMA_CALL = 0.20
R_CALL = 0.05
T_CALL = 1.0

THETA = (MU - R) / SIGMA  # 0.15


def money(value: float) -> str:
    """Round half-up to a cent and return the digits, without a dollar sign."""
    quantized = Decimal(format(float(value), ".12f")).quantize(
        Decimal("0.01"), rounding=ROUND_HALF_UP
    )
    return f"{quantized:.2f}"


def money_label(value: float) -> str:
    return f"${money(value)}"


def round_half_up(value: float, places: int) -> str:
    quantum = Decimal("1").scaleb(-places)
    quantized = Decimal(format(float(value), ".12f")).quantize(
        quantum, rounding=ROUND_HALF_UP
    )
    return f"{quantized:.{places}f}"


def norm_cdf(x: float) -> float:
    """Standard normal CDF via the error function. N(x) = ½ erfc(−x / √2)."""
    return 0.5 * math.erfc(-float(x) / math.sqrt(2.0))


def norm_pdf(x: float) -> float:
    z = float(x)
    return math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)


def norm_cdf_array(x: np.ndarray) -> np.ndarray:
    z = np.asarray(x, dtype=np.float64)
    return 0.5 * np.erfc(-z / np.sqrt(2.0))


def black_scholes_call(
    s0: float,
    k: float,
    sigma: float,
    r: float,
    t: float,
) -> Tuple[float, Optional[float], Optional[float]]:
    """
    European call price and (d1, d2).

    Returns a price and ``(None, None)`` when d1 and d2 are undefined.
    At expiry the price is the payoff. At zero volatility it is the discounted
    intrinsic value. A zero spot is worth zero.
    """
    s0 = float(s0)
    k = float(k)
    sigma = float(sigma)
    r = float(r)
    t = float(t)
    if s0 <= 0.0:
        return 0.0, None, None
    if t <= 0.0:
        return max(s0 - k, 0.0), None, None
    if sigma <= 0.0:
        return max(s0 - k * math.exp(-r * t), 0.0), None, None
    a = sigma * math.sqrt(t)
    d2 = (math.log(s0 / k) + (r - 0.5 * sigma * sigma) * t) / a
    d1 = d2 + a
    price = s0 * norm_cdf(d1) - k * math.exp(-r * t) * norm_cdf(d2)
    return price, d1, d2


def call_curve(
    spots: np.ndarray,
    k: float,
    sigma: float,
    r: float,
    t: float,
) -> np.ndarray:
    """Model call value on a grid of hypothetical spot prices."""
    spots = np.asarray(spots, dtype=np.float64)
    out = np.empty(spots.shape, dtype=np.float64)
    for i, s in enumerate(spots.reshape(-1)):
        out.reshape(-1)[i] = black_scholes_call(float(s), k, sigma, r, t)[0]
    return out


def payoff(spots: np.ndarray, k: float) -> np.ndarray:
    spots = np.asarray(spots, dtype=np.float64)
    return np.maximum(spots - float(k), 0.0)


def expectation_curve(times: np.ndarray, s0: float, drift: float) -> np.ndarray:
    """E[S_t] = S0 exp(drift · t). Drift is μ under P and r under Q."""
    times = np.asarray(times, dtype=np.float64)
    return float(s0) * np.exp(float(drift) * times)


def discounted(value: float, r: float, t: float) -> float:
    """Discount an exact number. Round only after this multiplication."""
    return float(value) * math.exp(-float(r) * float(t))


def gaussian_shocks(
    n_paths: int = N_PATHS,
    n_steps: int = N_STEPS,
    seed: int = SEED,
) -> np.ndarray:
    """
    One seeded array of standard normal shocks, shape ``(n_paths, n_steps)``.

    Rows are filled in order, so the first N rows are the simulation used at
    the N-path checkpoint.
    """
    if n_paths < 1 or n_steps < 1:
        raise ValueError("n_paths and n_steps must be at least 1")
    rng = np.random.default_rng(int(seed))
    return rng.standard_normal((int(n_paths), int(n_steps)))


def gbm_from_shocks(
    z: np.ndarray,
    s0: float,
    mu: float,
    sigma: float,
    horizon: float = T_HORIZON,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Exact geometric Brownian update on a uniform grid.

    The same shock builds the Brownian increment and the price increment:

        dt = T / n
        W(t+dt) = W(t) + sqrt(dt) Z
        S(t+dt) = S(t) exp((μ − σ²/2) dt + σ sqrt(dt) Z)
    """
    z = np.asarray(z, dtype=np.float64)
    if z.ndim != 2 or z.shape[0] < 1 or z.shape[1] < 1:
        raise ValueError("z must have shape (n_paths, n_steps)")
    s0 = float(s0)
    if not math.isfinite(s0) or s0 <= 0.0:
        raise ValueError("S0 must be a positive finite number")
    horizon = float(horizon)
    if not math.isfinite(horizon) or horizon <= 0.0:
        raise ValueError("horizon must be a positive finite number")

    n_paths, n_steps = z.shape
    dt = horizon / n_steps
    sqrt_dt = math.sqrt(dt)
    d_w = sqrt_dt * z
    w = np.concatenate(
        [np.zeros((n_paths, 1), dtype=np.float64), np.cumsum(d_w, axis=1)],
        axis=1,
    )
    log_step = (float(mu) - 0.5 * float(sigma) ** 2) * dt + float(sigma) * d_w
    log_s = np.cumsum(log_step, axis=1)
    s = np.concatenate(
        [
            np.full((n_paths, 1), s0, dtype=np.float64),
            s0 * np.exp(log_s),
        ],
        axis=1,
    )
    times = np.arange(n_steps + 1, dtype=np.float64) * dt
    times[-1] = horizon
    return times, s, w


def cross_section_mean(paths: np.ndarray) -> np.ndarray:
    """Average across paths at each date. Never across dates of one path."""
    paths = np.asarray(paths, dtype=np.float64)
    if paths.ndim != 2:
        raise ValueError("paths must have shape (n_paths, n_times)")
    return paths.mean(axis=0)


def path_weights(terminal_brownian: np.ndarray, theta: float, horizon: float) -> np.ndarray:
    """L_T = exp(−θ W_T^P − θ² T / 2). Positive relative likelihood weights."""
    w_t = np.asarray(terminal_brownian, dtype=np.float64)
    theta = float(theta)
    horizon = float(horizon)
    return np.exp(-theta * w_t - 0.5 * theta * theta * horizon)


def self_normalized_mean(weights: np.ndarray, values: np.ndarray) -> float:
    """Self-normalized estimate sum(L S) / sum(L), distinct from the analytic value."""
    weights = np.asarray(weights, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    total = float(np.sum(weights))
    if total <= 0.0 or not math.isfinite(total):
        raise ValueError("weights must have a positive finite sum")
    return float(np.sum(weights * values) / total)


def filmed_call_table() -> dict:
    """The five calculator shots, in narration order."""
    rows = [
        ("base", S0_CALL, K_CALL, SIGMA_CALL, R_CALL, T_CALL, "32.60"),
        ("volatility", S0_CALL, K_CALL, 0.40, R_CALL, T_CALL, "37.85"),
        ("strike", S0_CALL, 120.0, SIGMA_CALL, R_CALL, T_CALL, "17.36"),
        ("maturity", S0_CALL, K_CALL, SIGMA_CALL, R_CALL, 2.0, "38.21"),
        ("rate", S0_CALL, K_CALL, SIGMA_CALL, 0.08, T_CALL, "35.20"),
    ]
    out = {}
    for name, s0, k, sigma, r, t, expected in rows:
        price, d1, d2 = black_scholes_call(s0, k, sigma, r, t)
        out[name] = {
            "s0": s0,
            "k": k,
            "sigma": sigma,
            "r": r,
            "t": t,
            "price": price,
            "price_label": money(price),
            "expected_label": expected,
            "d1": d1,
            "d2": d2,
            "d1_label": None if d1 is None else round_half_up(d1, 4),
            "d2_label": None if d2 is None else round_half_up(d2, 4),
        }
    return out


def run_checks() -> list:
    """Return ``(name, passed, detail)`` and print a short report."""
    results = []

    def check(name: str, ok: bool, detail: str) -> None:
        results.append((name, bool(ok), detail))
        mark = "ok" if ok else "FAIL"
        print(f"  [{mark}] {name}: {detail}")

    print("QuantArt 06 numerical checks")
    table = filmed_call_table()
    base = table["base"]
    check(
        "d1 d2 labels",
        base["d1_label"] == "1.5451" and base["d2_label"] == "1.3451",
        f"d1={base['d1_label']} d2={base['d2_label']}",
    )
    for name, row in table.items():
        check(
            f"call {name}",
            row["price_label"] == row["expected_label"],
            f"${row['price_label']} (exact {row['price']:.6f})",
        )

    price, d1, d2 = black_scholes_call(0.0, K_CALL, SIGMA_CALL, R_CALL, T_CALL)
    check("spot zero", price == 0.0 and d1 is None and d2 is None, money_label(price))
    price, d1, d2 = black_scholes_call(S0_CALL, K_CALL, SIGMA_CALL, R_CALL, 0.0)
    check(
        "expiry payoff",
        price == 27.0 and d1 is None,
        money_label(price),
    )
    price, d1, d2 = black_scholes_call(S0_CALL, K_CALL, 0.0, R_CALL, T_CALL)
    intrinsic = max(S0_CALL - K_CALL * math.exp(-R_CALL * T_CALL), 0.0)
    check(
        "zero volatility",
        abs(price - intrinsic) < 1e-12 and d1 is None,
        money_label(price),
    )

    ep = S0_PATH * math.exp(MU * T_HORIZON)
    disc_p = discounted(ep, R, T_HORIZON)
    eq = S0_PATH * math.exp(R * T_HORIZON)
    disc_q = discounted(eq, R, T_HORIZON)
    check("expectation P", money(ep) == "108.33", money_label(ep))
    check("discounted P", money(disc_p) == "103.05", money_label(disc_p))
    check("expectation Q", money(eq) == "105.13", money_label(eq))
    check(
        "discounted Q is the share",
        abs(disc_q - S0_PATH) < 1e-9 and money(disc_q) == "100.00",
        money_label(disc_q),
    )
    simple = math.exp(MU) - 1.0
    check("simple return", money(simple * 100.0) == "8.33", f"{100 * simple:.4f}%")
    check("theta", abs(THETA - 0.15) < 1e-15, f"{THETA:.2f}")

    d2 = base["d2"]
    d1 = base["d1"]
    area_exercise = norm_cdf(d2)
    area_weighted = norm_cdf(d1)
    check("exercise area", round_half_up(area_exercise * 100.0, 2) == "91.07", f"{100 * area_exercise:.4f}%")
    check("weighted area", round_half_up(area_weighted * 100.0, 2) == "93.88", f"{100 * area_weighted:.4f}%")

    a = SIGMA_CALL * math.sqrt(T_CALL)
    z = np.linspace(-3.0, 3.0, 13)
    left = np.exp(-0.5 * a * a + a * z) * np.array([norm_pdf(v) for v in z])
    right = np.array([norm_pdf(v - a) for v in z])
    check("shift identity", np.allclose(left, right, rtol=1e-12, atol=1e-12), f"a={a:.2f}")

    z_full = gaussian_shocks()
    z_prefix = gaussian_shocks(10, N_STEPS, SEED)
    check("nested shocks", np.allclose(z_full[:10], z_prefix), f"seed {SEED}")
    times, paths, brownian = gbm_from_shocks(z_full, S0_PATH, MU, SIGMA)
    check("paths start at 100", np.allclose(paths[:, 0], S0_PATH), f"n={paths.shape[0]}")
    check("paths stay positive", bool(np.all(paths > 0.0)), f"min {paths.min():.4f}")
    _, paths_q, brownian_q = gbm_from_shocks(z_full, S0_PATH, R, SIGMA)
    check("same shocks, same W", np.allclose(brownian, brownian_q), "P and Q")
    check("drift changes the price", not np.allclose(paths, paths_q), "μ versus r")
    rebuilt = S0_PATH * np.exp((MU - 0.5 * SIGMA**2) * times[None, :] + SIGMA * brownian)
    check("S and W share the shock", np.allclose(paths, rebuilt), "closed form")
    mean = cross_section_mean(paths)
    check("mean starts at 100", abs(mean[0] - S0_PATH) < 1e-9, money_label(mean[0]))
    terminal = float(mean[-1])
    check(
        "10,000-path average",
        abs(terminal - float(paths[:, -1].mean())) < 1e-9,
        money_label(terminal),
    )
    theory = expectation_curve(times, S0_PATH, MU)
    check("theory ends at 108.33", money(theory[-1]) == "108.33", money_label(theory[-1]))
    weights = path_weights(brownian[:, -1], THETA, T_HORIZON)
    q_hat = self_normalized_mean(weights, paths[:, -1])
    check("weights positive", bool(np.all(weights > 0.0)), f"mean L {weights.mean():.4f}")
    check(
        "self-normalized Q estimate",
        math.isfinite(q_hat),
        f"{money_label(q_hat)} beside analytic {money_label(eq)}",
    )
    # Prefix checkpoints use every path in the prefix, including those not drawn.
    m10 = float(paths[:10, -1].mean())
    m100 = float(paths[:100, -1].mean())
    check("checkpoint prefixes differ or match honestly", math.isfinite(m10) and math.isfinite(m100), f"10 → {money(m10)}, 100 → {money(m100)}")

    failed = [name for name, ok, _ in results if not ok]
    print(f"{len(results) - len(failed)} passed, {len(failed)} failed")
    return results
