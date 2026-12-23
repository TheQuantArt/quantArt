"""
Black–Scholes — QuantArt
========================
Interactive Streamlit application for the episode on pricing a call.

The charts use the same Plotly white theme as the random-walk and ABM/GBM
episodes. Play and Replay run one animation at a time. Drift, volatility and
S₀ keep the current Brownian draws. New simulation, or the seed, draws new ones.
"""

from __future__ import annotations

import inspect
import math
import time
from typing import Optional, Tuple

import numpy as np
import streamlit as st

from qa06.frames import (
    callback_frames,
    call_holds,
    discount_p_frames,
    discount_q_frames,
    exercise_frames,
    maturity_take,
    rate_take,
    slider_values,
    strike_take,
    volatility_take,
    weighted_frames,
)
from qa06.math import (
    MU,
    N_PATHS,
    N_STEPS,
    R,
    S0_PATH,
    SEED,
    SIGMA,
    black_scholes_call,
    expectation_curve,
    gaussian_shocks,
    gbm_from_shocks,
    money_label,
    round_half_up,
)
from qa06.plots import (
    COLOR_INK,
    call_axis_max,
    figure_call,
    figure_discount,
    PATHS_DRAWN,
    figure_exercise,
    figure_gbm,
    figure_weighted,
)

TAB_LABELS = [
    "Expected price",
    "Discount under P",
    "Discount under Q",
    "Exercise probability",
    "Stock-weighted term",
    "Call price",
]
PATH_TABS = TAB_LABELS[:3]
PATH_N_MAX = 2_000


st.set_page_config(
    page_title="Black–Scholes — QuantArt",
    page_icon="∫",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _init_state() -> None:
    defaults = {
        "presentation": False,
        "seed": SEED,
        "sim_nonce": 0,
        "hold": 0.45,
        "path_s0": S0_PATH,
        "path_mu": int(round(MU * 100)),
        "path_sigma": int(round(SIGMA * 100)),
        "path_n": 100,
        "call_s0": 127.0,
        "call_k": 100.0,
        "call_sigma_pct": 20.0,
        "call_t": 1.0,
        "call_r_pct": 5.0,
        "call_forecast": 0.0,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value
    pending = st.session_state.pop("call_pending", None)
    if pending:
        for key, value in pending.items():
            st.session_state[key] = value


def _apply(**kwargs) -> None:
    for key, value in kwargs.items():
        st.session_state[key] = value


def _new_draw() -> None:
    st.session_state.sim_nonce = int(st.session_state.sim_nonce) + 1


def _reset_call() -> None:
    _apply(
        call_s0=127.0,
        call_k=100.0,
        call_sigma_pct=20.0,
        call_t=1.0,
        call_r_pct=5.0,
        call_forecast=0.0,
    )


def _clear_forecast() -> None:
    st.session_state.call_forecast = 0.0


def keep_main_scroll() -> None:
    """Put the view back when a chart redraw briefly shortens the page."""
    import streamlit.components.v1 as components

    components.html(
        """
        <script>
        (function () {
          const parent = window.parent;
          if (parent.__qaKeepScroll) return;
          parent.__qaKeepScroll = true;
          const main = parent.document.querySelector('[data-testid="stMain"]');
          if (!main) return;
          let y = main.scrollTop;
          main.addEventListener("scroll", function () {
            if (main.scrollTop > 1) y = main.scrollTop;
          }, {passive: true});
          function restore(saved) {
            let tries = 0;
            function tick() {
              const room = main.scrollHeight - main.clientHeight;
              if (room > 4) {
                if (main.scrollTop < 2) main.scrollTop = Math.min(saved, room);
                return;
              }
              if (tries++ < 40) parent.requestAnimationFrame(tick);
            }
            parent.requestAnimationFrame(tick);
          }
          new parent.MutationObserver(function () {
            if (y > 1 && main.scrollTop < 2 && main.scrollHeight <= main.clientHeight + 2) {
              restore(y);
            }
          }).observe(main, {childList: true, subtree: true});
        })();
        </script>
        """,
        height=0,
        width=0,
    )


def inject_css() -> None:
    size = "1.7rem" if st.session_state.presentation else "1.4rem"
    st.markdown(
        f"""
        <style>
          .stApp {{ background: #ffffff; }}
          .stLatex {{ font-size: {size}; }}
          footer {{ visibility: hidden; }}
          h1 {{ letter-spacing: -0.03em; }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def fill_button(owner, label: str, **kwargs):
    params = inspect.signature(owner.button).parameters
    if "width" in params:
        return owner.button(label, width="stretch", **kwargs)
    return owner.button(label, use_container_width=True, **kwargs)


def note(text: str) -> None:
    if not st.session_state.presentation:
        st.caption(text)


def callout(message: str, color: str = COLOR_INK) -> str:
    return (
        "<p style='font-size:1.45rem;font-weight:650;"
        f"color:{color};margin:0.15rem 0 0.7rem'>{message}</p>"
    )


def chart_height() -> int:
    if st.session_state.presentation:
        return 700
    return 560


def chart_config(filename: str) -> dict:
    return {
        "displaylogo": False,
        "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"],
        "toImageButtonOptions": {"format": "png", "filename": filename, "scale": 2},
    }


def show_chart(target, fig, filename: str, height: int, element_key: Optional[str] = None) -> None:
    params = inspect.signature(target.plotly_chart).parameters
    kwargs = {"config": chart_config(filename)}
    if element_key and "key" in params:
        kwargs["key"] = element_key
    if "theme" in params:
        kwargs["theme"] = None
    if "width" in params:
        kwargs["width"] = "stretch"
    else:
        kwargs["use_container_width"] = True
    if "height" in params:
        kwargs["height"] = height
    target.plotly_chart(fig, **kwargs)


def active_seed() -> int:
    seed = int(st.session_state.seed)
    nonce = int(st.session_state.sim_nonce)
    if nonce == 0:
        return seed
    return seed + 1_000_003 * nonce


@st.cache_data(show_spinner=False)
def cached_shocks(seed: int) -> np.ndarray:
    return gaussian_shocks(N_PATHS, N_STEPS, seed)


def path_market():
    s0 = float(st.session_state.path_s0)
    mu = float(st.session_state.path_mu) / 100.0
    sigma = float(st.session_state.path_sigma) / 100.0
    times, paths, _ = gbm_from_shocks(cached_shocks(active_seed()), s0, mu, sigma)
    _, paths_q, _ = gbm_from_shocks(cached_shocks(active_seed()), s0, R, sigma)
    theory = expectation_curve(times, s0, mu)
    theory_q = expectation_curve(times, s0, R)
    means = {n: paths[:n].mean(axis=0) for n in (10, 36, 100, 1000, N_PATHS)}
    return times, paths, paths_q, theory, theory_q, means, s0, mu, sigma


def y_limits(paths, paths_q, theory, theory_q) -> Tuple[float, float]:
    shown = np.vstack([paths[:36], paths_q[:36]])
    lo = min(float(shown.min()), float(theory.min()), float(theory_q.min()), 100.0)
    hi = max(float(shown.max()), float(theory.max()), float(theory_q.max()))
    span = max(hi - lo, 1.0)
    lo -= 0.08 * span
    hi += 0.12 * span
    lo = min(float(np.floor(lo / 10.0) * 10.0), 80.0)
    hi = max(float(np.ceil(hi / 10.0) * 10.0), 140.0)
    return lo, hi


def transport(key: str, n_frames: int) -> Tuple[int, str]:
    slider_key = f"{key}_frame"
    jump_key = f"{key}_jump"
    if jump_key in st.session_state:
        st.session_state[slider_key] = int(st.session_state.pop(jump_key))

    replay, play, back, forward = st.columns(4)
    replay_clicked = replay.button("Replay", key=f"{key}_replay", type="primary")
    play_clicked = play.button("Play", key=f"{key}_play")
    back_clicked = back.button("Step back", key=f"{key}_back")
    forward_clicked = forward.button("Step forward", key=f"{key}_fwd")

    if slider_key not in st.session_state:
        st.session_state[slider_key] = 0
    current = int(st.session_state[slider_key])
    if replay_clicked:
        st.session_state[slider_key] = 0
    elif back_clicked:
        st.session_state[slider_key] = max(0, current - 1)
    elif forward_clicked:
        st.session_state[slider_key] = min(n_frames - 1, current + 1)

    index = st.slider(
        "Frame",
        min_value=0,
        max_value=max(n_frames - 1, 0),
        key=slider_key,
        label_visibility="collapsed" if st.session_state.presentation else "visible",
    )
    if replay_clicked:
        return int(index), "replay"
    if play_clicked:
        return int(index), "play"
    return int(index), "still"


def play_sequence(key: str, frames: list, render_frame) -> None:
    index, mode = transport(key, len(frames))
    chart = st.empty()
    caption = st.empty()

    def draw(i: int) -> None:
        fig, text = render_frame(frames[i])
        show_chart(chart, fig, key, chart_height(), f"{key}-{i}")
        caption.markdown(callout(text), unsafe_allow_html=True)

    if mode == "still":
        draw(index)
        return
    begin = 0 if mode == "replay" or index >= len(frames) - 1 else index
    hold = float(st.session_state.hold)
    for i in range(begin, len(frames)):
        draw(i)
        time.sleep(hold)
    st.session_state[f"{key}_jump"] = len(frames) - 1
    st.rerun()


def gbm_y_range(paths: np.ndarray, theory: np.ndarray) -> Tuple[float, float]:
    """Range from the drawn paths and every prefix average, so N does not move the axes."""
    shown = paths[:PATHS_DRAWN]
    counts = np.arange(1, paths.shape[0] + 1)[:, None]
    prefix = np.cumsum(paths, axis=0) / counts
    lo = min(float(shown.min()), float(theory.min()), float(prefix.min()))
    hi = max(float(shown.max()), float(theory.max()), float(prefix.max()))
    span = max(hi - lo, 1.0)
    lo -= 0.06 * span
    hi += 0.06 * span
    lo = float(np.floor(lo / 10.0) * 10.0)
    hi = float(np.ceil(hi / 10.0) * 10.0)
    if hi <= lo:
        hi = lo + 10.0
    return lo, hi


@st.fragment
def expected_price_panel() -> None:
    """Rerun only this chart when N changes, so the page does not jump upward."""
    if int(st.session_state.get("path_n", 100)) > PATH_N_MAX:
        st.session_state.path_n = PATH_N_MAX
    n = int(
        st.slider(
            "Number of paths",
            min_value=1,
            max_value=PATH_N_MAX,
            step=1,
            key="path_n",
        )
    )
    s0 = float(st.session_state.path_s0)
    mu = float(st.session_state.path_mu) / 100.0
    sigma = float(st.session_state.path_sigma) / 100.0
    times, paths, _ = gbm_from_shocks(cached_shocks(active_seed())[:PATH_N_MAX], s0, mu, sigma)
    theory = expectation_curve(times, s0, mu)
    drawn = paths[: min(n, PATHS_DRAWN)]
    average = paths[:n].mean(axis=0)
    height = chart_height()
    fig = figure_gbm(
        times,
        drawn,
        average,
        theory,
        gbm_y_range(paths, theory),
        height,
        f"{s0:.4f}-{mu:.6f}-{sigma:.6f}-{active_seed()}",
    )
    show_chart(st, fig, "quantart_gbm", height, "quantart_gbm")


def render_expected() -> None:
    st.header("Expected stock price")
    expected_price_panel()


def discount_caption(measure: str, stage: str, s0: float, mu: float) -> Tuple[str, str, Optional[float]]:
    if measure == "P":
        exact = s0 * math.exp(mu)
        discounted = exact * math.exp(-R)
        if stage == "expectation":
            return (
                f"Expectation under P · {money_label(exact)}",
                f"Expectation under P: {money_label(exact)}.",
                None,
            )
        if stage == "factor":
            return (
                "Discount at r = 5%",
                f"{money_label(exact)} × e^(−rT), with r = 5%.",
                None,
            )
        if stage == "result":
            return (
                f"Discounted expectation · {money_label(discounted)}",
                f"Discounted expectation under P: {money_label(discounted)}.",
                None,
            )
        return (
            f"Discounted expectation under P · {money_label(discounted)}",
            (
                f"Discounted expectation under P: {money_label(discounted)}, "
                f"beside the share price {money_label(s0)}."
            ),
            s0,
        )
    exact = s0 * math.exp(R)
    if stage == "expectation":
        return (
            f"Expectation under Q · {money_label(exact)}",
            f"Expectation under Q: {money_label(exact)}. The paths stay random.",
            None,
        )
    if stage == "factor":
        return (
            "Discount at r = 5%",
            f"{money_label(exact)} × e^(−rT).",
            None,
        )
    return (
        f"Discounted expectation under Q · {money_label(s0)}",
        f"Discounted expectation under Q: {money_label(s0)}. The paths stay random.",
        s0,
    )


def render_discount(measure: str) -> None:
    title = "Discounted expectation under P" if measure == "P" else "Discounted expectation under Q"
    st.header(title)
    if measure == "P":
        st.latex(r"e^{-rT}\,\mathrm{E}^{P}[S_T]")
    else:
        st.latex(r"e^{-rT}\,\mathrm{E}^{Q}[S_T]=S_0")
    times, paths, paths_q, theory, theory_q, _, s0, mu, _ = path_market()
    y_range = y_limits(paths, paths_q, theory, theory_q)
    frames = discount_p_frames() if measure == "P" else discount_q_frames()
    used_paths = paths if measure == "P" else paths_q
    used_theory = theory if measure == "P" else theory_q

    def render_frame(frame: dict):
        chart_title, text, line = discount_caption(measure, frame["stage"], s0, mu)
        line_name = "Share price" if measure == "P" else "Discounted expectation under Q"
        fig = figure_discount(
            times,
            used_paths,
            used_theory,
            y_range,
            chart_height(),
            chart_title,
            show_line=line,
            line_name=line_name,
        )
        return fig, text

    play_sequence(f"discount_{measure}", frames, render_frame)
    if measure == "P":
        note("This discounts the real-world expectation at the risk-free rate. It does not recover the share price.")
    else:
        note("Under Q the drift is r. Discounting the exact expectation returns S₀. This shot is separate from the P tab.")


def render_exercise() -> None:
    st.header("Exercise probability")
    st.latex(r"\varphi(z)=\frac{1}{\sqrt{2\pi}}\exp\left(-\frac12 z^2\right)")
    frames = exercise_frames()

    def render_frame(frame: dict):
        fig = figure_exercise(frame, chart_height())
        if frame["formula"]:
            text = "By symmetry, Q(S_T > K) = 1 − N(−d₂) = N(d₂). This is the risk-neutral probability of exercise."
        elif frame["right"] > 0:
            text = "The reflected area sits to the left of +d₂. The area does not change."
        elif frame["left"] > 0:
            text = "The threshold is −d₂. Shade everything to its right."
        else:
            text = "Standard normal density. The chapter example is kept fixed for this picture."
        return fig, text

    play_sequence("exercise", frames, render_frame)
    note("Areas come from the normal CDF. The picture uses S₀ = 127, K = 100, σ = 20%, r = 5%, T = 1.")


def render_weighted() -> None:
    st.header("Stock-weighted term")
    st.latex(r"d_1=d_2+\sigma\sqrt{T}")
    frames = weighted_frames()

    def render_frame(frame: dict):
        fig = figure_weighted(frame, chart_height())
        mode = frame["mode"]
        if mode == "formula":
            text = "After the change of variables the weight is S₀ N(d₁), with d₁ = d₂ + σ√T. This is not the exercise probability."
        elif mode == "move":
            text = "Change of variables u = z − a. The curve recenters and the cutoff moves from −d₂ to −d₁. The shaded area stays the same."
        elif mode == "shade":
            text = "Shade the shifted density to the right of the same cutoff. The shift is a = σ√T."
        elif mode == "shift":
            text = "The original density stays as a dashed outline. The gold curve is φ(z − a)."
        else:
            text = "Reset to the right tail of −d₂ before the shift."
        return fig, text

    play_sequence("weighted", frames, render_frame)
    note("The gold area is the stock-weighted term. Only the blue area in the previous tab is the risk-neutral probability of exercise.")


def call_params_from_state() -> dict:
    return {
        "s0": float(st.session_state.call_s0),
        "k": float(st.session_state.call_k),
        "sigma": float(st.session_state.call_sigma_pct) / 100.0,
        "r": float(st.session_state.call_r_pct) / 100.0,
        "t": float(st.session_state.call_t),
        "forecasts": float(st.session_state.call_forecast),
    }


def render_call() -> None:
    st.header("Call price")
    st.latex(r"C_0=S_0 N(d_1)-K e^{-rT} N(d_2)")
    params = call_params_from_state()
    metrics = st.empty()

    def show_metrics(spot: float, strike: float, sigma: float, rate: float, maturity: float) -> None:
        value, dd1, dd2 = black_scholes_call(spot, strike, sigma, rate, maturity)
        with metrics.container():
            left, middle, right = st.columns(3)
            left.metric("Call price", money_label(value))
            middle.metric("d₁", "—" if dd1 is None else round_half_up(dd1, 4))
            right.metric("d₂", "—" if dd2 is None else round_half_up(dd2, 4))

    row1 = st.columns(3)
    row2 = st.columns(3)
    actions = [
        (row1[0], "Play the example", call_holds, "ex"),
        (row1[1], "Play volatility", volatility_take, "vol"),
        (row1[2], "Play strike", strike_take, "strike"),
        (row2[0], "Play maturity", maturity_take, "mat"),
        (row2[1], "Play the rate", rate_take, "rate"),
        (row2[2], "Play where μ went", callback_frames, "mu"),
    ]
    chosen = None
    for column, label, builder, key in actions:
        if column.button(label, key=f"call_play_{key}"):
            chosen = builder()

    chart = st.empty()
    caption = st.empty()
    y_static = call_axis_max([params])

    def draw(frame: dict, y_max: float, element_key: str) -> None:
        show_metrics(frame["s0"], frame["k"], frame["sigma"], frame["r"], frame["t"])
        fig, text = figure_call(frame, chart_height(), y_max, float(frame.get("forecasts", 0.0)))
        show_chart(chart, fig, "quantart_call", chart_height(), element_key)
        caption.markdown(callout(text), unsafe_allow_html=True)

    if chosen is not None:
        y_max = call_axis_max([chosen[0], chosen[-1]])
        hold = float(st.session_state.hold)
        for step, frame in enumerate(chosen):
            draw(frame, y_max, f"quantart_call_{step}")
            time.sleep(hold)
        st.session_state.call_pending = slider_values(chosen[-1])
        st.rerun()

    draw({**params, "title": "Call price"}, y_static, "quantart_call")
    note("Each play starts from the chapter example and moves one input. Reset restores all five. μ is not among them.")


def sidebar_globals() -> None:
    st.sidebar.title("Controls")
    st.sidebar.caption("Parameters for filming & exploration")
    st.sidebar.checkbox(
        "Presentation mode",
        key="presentation",
        help="Larger charts and fewer notes. Collapse this sidebar for a clean frame.",
    )
    st.sidebar.number_input(
        "Random seed",
        min_value=0,
        max_value=1_000_000,
        step=1,
        key="seed",
        help="New Gaussian draws only when this changes, or when you press New simulation.",
    )
    fill_button(st.sidebar, "New simulation", type="primary", on_click=_new_draw)
    if not st.session_state.presentation:
        st.sidebar.slider(
            "Playback hold (seconds)",
            min_value=0.2,
            max_value=1.2,
            step=0.05,
            key="hold",
        )
        st.sidebar.caption(
            f"Draw {int(st.session_state.sim_nonce)} · seed {int(st.session_state.seed)}. "
            "The camera icon on a chart saves a PNG."
        )


def sidebar_section(active: Optional[str]) -> None:
    show_all = active is None

    def wanted(labels: list) -> bool:
        return show_all or active in labels

    if wanted(PATH_TABS):
        with st.sidebar.expander("Stock paths", expanded=not show_all):
            st.slider("Initial price S₀", 1.0, 400.0, step=1.0, key="path_s0")
            st.slider("Drift μ (% per year)", -20, 40, key="path_mu", help="8 means 0.08 in the formula.")
            st.slider("Volatility σ (% per year)", 0, 80, key="path_sigma", help="20 means 0.20. The same Brownian draws are reused.")
            fill_button(
                st.sidebar,
                "Filmed preset",
                on_click=_apply,
                kwargs={
                    "path_s0": S0_PATH,
                    "path_mu": int(round(MU * 100)),
                    "path_sigma": int(round(SIGMA * 100)),
                    "seed": SEED,
                    "sim_nonce": 0,
                },
                key="preset_paths",
            )
            if not st.session_state.presentation:
                st.caption("Filmed preset: S₀ = 100, μ = 8%, σ = 20%, seed 606.")

    if wanted([TAB_LABELS[5]]):
        with st.sidebar.expander("Call price", expanded=not show_all):
            st.slider("Stock price", 40.0, 200.0, step=0.5, key="call_s0", on_change=_clear_forecast)
            st.slider("Strike", 40.0, 200.0, step=0.5, key="call_k", on_change=_clear_forecast)
            st.slider("Volatility (%)", 0.0, 80.0, step=0.5, key="call_sigma_pct", on_change=_clear_forecast)
            st.slider("Time to maturity (years)", 0.0, 3.0, step=0.05, key="call_t", on_change=_clear_forecast)
            st.slider("Risk-free rate (%)", 0.0, 10.0, step=0.1, key="call_r_pct", on_change=_clear_forecast)
            fill_button(st.sidebar, "Reset example", on_click=_reset_call, key="reset_call")


def make_tabs():
    params = inspect.signature(st.tabs).parameters
    if "on_change" in params:
        return st.tabs(TAB_LABELS, key="active_tab", on_change="rerun")
    return st.tabs(TAB_LABELS)


def _tab_is_open(tab) -> Optional[bool]:
    """True, False, or unknown.

    Streamlit's DeltaGenerator invents attributes through __getattr__, so a
    missing `open` flag must not be read with getattr.
    """
    flag = inspect.getattr_static(tab, "open", None)
    if isinstance(flag, bool):
        return flag
    if isinstance(flag, property):
        value = flag.fget(tab)
        if isinstance(value, bool):
            return value
    return None


def selected_tab(tabs, labels: list) -> Optional[str]:
    saw_unknown = False
    chosen = None
    for tab, label in zip(tabs, labels):
        flag = _tab_is_open(tab)
        if flag is None:
            saw_unknown = True
            break
        if flag:
            chosen = label
    if saw_unknown:
        return None
    return chosen


def render_open_tabs(tabs) -> None:
    renderers = [
        render_expected,
        lambda: render_discount("P"),
        lambda: render_discount("Q"),
        render_exercise,
        render_weighted,
        render_call,
    ]
    for tab, render in zip(tabs, renderers):
        with tab:
            if _tab_is_open(tab) is False:
                continue
            render()


def main() -> None:
    _init_state()
    inject_css()
    sidebar_globals()
    st.title("Black–Scholes")
    if not st.session_state.presentation:
        st.caption(
            "How mathematics prices a call — QuantArt. "
            "Play or Replay runs that tab’s animation. "
            "Step back and forward to hold a frame."
        )
    tabs = make_tabs()
    sidebar_section(selected_tab(tabs, TAB_LABELS))
    render_open_tabs(tabs)
    keep_main_scroll()


if __name__ == "__main__":
    main()
