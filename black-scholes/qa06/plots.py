"""Plotly figures in the same white theme as the earlier QuantArt apps."""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from qa06.math import (
    K_CALL,
    R_CALL,
    S0_CALL,
    SIGMA_CALL,
    T_CALL,
    black_scholes_call,
    call_curve,
    money_label,
    norm_cdf,
    norm_pdf,
    payoff,
    round_half_up,
)

COLOR_SIM = "#2E86AB"
COLOR_THEORY = "#F6AE2D"
COLOR_INK = "#1F2933"
COLOR_GRID = "rgba(128,128,128,0.25)"
FONT = "Segoe UI, Helvetica, Arial, sans-serif"
SHADE = "rgba(46,134,171,0.28)"
GOLD_SHADE = "rgba(246,174,45,0.30)"


def _layout(fig: go.Figure, title: str, height: int, margin_r: int = 28) -> None:
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(family=FONT, size=17, color=COLOR_INK),
        title=dict(text=title, font=dict(size=24), x=0, xanchor="left"),
        height=height,
        margin=dict(l=64, r=margin_r, t=78, b=56),
        hovermode="closest",
        showlegend=False,
        uirevision="quantart-06",
    )
    fig.update_xaxes(
        showgrid=True,
        gridcolor=COLOR_GRID,
        zeroline=False,
        showline=True,
        linecolor="#E6E6E6",
        title_font=dict(size=18),
        tickfont=dict(size=16),
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor=COLOR_GRID,
        zeroline=False,
        showline=True,
        linecolor="#E6E6E6",
        title_font=dict(size=18),
        tickfont=dict(size=16),
    )


PATHS_DRAWN = 50
PATH_FAINT = "rgba(46,134,171,0.20)"
ENDPOINT = "#E24A4A"


def figure_gbm(
    times: np.ndarray,
    paths: np.ndarray,
    average: np.ndarray,
    theory: np.ndarray,
    y_range: Tuple[float, float],
    height: int,
    revision: str,
) -> go.Figure:
    """Light paths, a thick sample average, and the dashed expectation."""
    fig = go.Figure()
    _layout(fig, "", height)
    for index in range(paths.shape[0]):
        fig.add_trace(
            go.Scatter(
                x=times,
                y=paths[index],
                mode="lines",
                line=dict(color=PATH_FAINT, width=1.15),
                name="Simulated paths",
                legendgroup="paths",
                showlegend=index == 0,
                hoverinfo="skip",
            )
        )
    fig.add_trace(
        go.Scatter(
            x=times,
            y=average,
            mode="lines",
            name="Average",
            line=dict(color=COLOR_SIM, width=3.6),
            hovertemplate="t = %{x:.2f}<br>$%{y:.2f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=times,
            y=theory,
            mode="lines",
            name="S₀ exp(μt)",
            line=dict(color=COLOR_THEORY, width=2.6, dash="dash"),
            hovertemplate="t = %{x:.2f}<br>$%{y:.2f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=np.full(paths.shape[0], float(times[-1])),
            y=paths[:, -1],
            mode="markers",
            marker=dict(size=9, color=ENDPOINT, line=dict(width=1, color="white")),
            name="Endpoint",
            showlegend=False,
            cliponaxis=False,
            hovertemplate="$%{y:.2f}<extra></extra>",
        )
    )
    fig.update_layout(
        showlegend=True,
        legend=dict(orientation="h", yanchor="top", y=-0.18, x=0, font=dict(size=15)),
        margin=dict(l=72, t=28, b=78, r=28),
        uirevision=revision,
    )
    fig.update_xaxes(title_text="Time (years)", range=[0.0, float(times[-1])])
    fig.update_yaxes(title_text="Stock price", range=list(y_range), tickprefix="$")
    return fig


def figure_discount(
    times: np.ndarray,
    paths: np.ndarray,
    theory: np.ndarray,
    y_range: Tuple[float, float],
    height: int,
    title: str,
    show_line: Optional[float] = None,
    line_name: str = "",
) -> go.Figure:
    fig = go.Figure()
    _layout(fig, title, height)
    shown = min(36, paths.shape[0])
    for index in range(shown - 1, -1, -1):
        fig.add_trace(
            go.Scatter(
                x=times,
                y=paths[index],
                mode="lines",
                line=dict(color=COLOR_SIM, width=1.4 if index else 2.2),
                opacity=0.55 if index == 0 else 0.22,
                showlegend=False,
                hovertemplate="t = %{x:.2f}<br>$%{y:.2f}<extra></extra>",
            )
        )
    fig.add_trace(
        go.Scatter(
            x=times,
            y=theory,
            mode="lines",
            name="Expectation",
            line=dict(color=COLOR_THEORY, width=3.2),
            hovertemplate="t = %{x:.2f}<br>$%{y:.2f}<extra></extra>",
        )
    )
    if show_line is not None:
        fig.add_hline(
            y=float(show_line),
            line_width=2.4,
            line_dash="dash",
            line_color=COLOR_INK,
            annotation_text=line_name,
            annotation_position="top left",
            annotation_font_size=16,
        )
    fig.update_layout(
        showlegend=True,
        legend=dict(orientation="h", yanchor="top", y=-0.22, x=0, font=dict(size=15)),
        margin=dict(b=88),
    )
    fig.update_xaxes(title_text="Time (years)", range=[0.0, float(times[-1])])
    fig.update_yaxes(title_text="Stock price", range=list(y_range), tickprefix="$")
    return fig


def _density_axis(fig: go.Figure, row: Optional[int] = None, col: Optional[int] = None) -> None:
    kwargs = {}
    if row is not None:
        kwargs["row"] = row
        kwargs["col"] = col
    fig.update_xaxes(range=[-3.6, 3.6], title_text="z", **kwargs)
    fig.update_yaxes(range=[0.0, 0.48], title_text="Density" if col in (None, 1) else "", **kwargs)


def _phi_curve() -> Tuple[np.ndarray, np.ndarray]:
    xs = np.linspace(-3.6, 3.6, 361)
    ys = np.array([norm_pdf(float(x)) for x in xs])
    return xs, ys


def _shade(xs: np.ndarray, ys: np.ndarray, color: str, name: str) -> go.Scatter:
    return go.Scatter(
        x=np.concatenate([xs, xs[::-1]]),
        y=np.concatenate([ys, np.zeros_like(ys)]),
        fill="toself",
        mode="lines",
        line=dict(width=0),
        fillcolor=color,
        name=name,
        hoverinfo="skip",
        showlegend=False,
    )


def figure_exercise(frame: dict, height: int) -> go.Figure:
    _, d1, d2 = black_scholes_call(S0_CALL, K_CALL, SIGMA_CALL, R_CALL, T_CALL)
    del d1
    area = round_half_up(norm_cdf(d2) * 100.0, 2)
    xs, ys = _phi_curve()
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Right of −d₂", "Left of +d₂"),
        horizontal_spacing=0.08,
    )
    _layout(fig, frame["title"], height)
    for col, level, cutoff, side in (
        (1, float(frame["left"]), -d2, "right"),
        (2, float(frame["right"]), d2, "left"),
    ):
        if level > 0.0:
            if side == "right":
                mask = xs >= cutoff
            else:
                mask = xs <= cutoff
            alpha = 0.30 * level
            color = f"rgba(46,134,171,{alpha:.3f})"
            fig.add_trace(_shade(xs[mask], ys[mask], color, "area"), row=1, col=col)
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="lines",
                line=dict(color=COLOR_INK, width=2.4),
                showlegend=False,
                hovertemplate="z = %{x:.2f}<br>%{y:.3f}<extra></extra>",
            ),
            row=1,
            col=col,
        )
        fig.add_vline(x=0.0, line_width=1, line_color="#E6E6E6", row=1, col=col)
        fig.add_vline(x=float(cutoff), line_width=1.6, line_dash="dot", line_color=COLOR_SIM, row=1, col=col)
        if level >= 1.0:
            fig.add_annotation(
                x=1.6 if side == "right" else -1.6,
                y=0.40,
                text=f"{area}%",
                showarrow=False,
                font=dict(size=22, color=COLOR_SIM),
                row=1,
                col=col,
            )
    if frame["formula"]:
        fig.update_layout(
            title=dict(
                text=f"Probability of exercise · N(d₂) = {area}%",
            )
        )
    _density_axis(fig, row=1, col=1)
    _density_axis(fig, row=1, col=2)
    return fig


def figure_weighted(frame: dict, height: int) -> go.Figure:
    _, d1, d2 = black_scholes_call(S0_CALL, K_CALL, SIGMA_CALL, R_CALL, T_CALL)
    a = SIGMA_CALL * np.sqrt(T_CALL)
    area = round_half_up(norm_cdf(d1) * 100.0, 2)
    xs = np.linspace(-3.6, 3.6, 401)
    phi = np.array([norm_pdf(float(x)) for x in xs])
    u = float(frame["u"])
    center = (1.0 - u) * float(a)
    cutoff = -float(d2) - u * float(a)
    shifted = np.array([norm_pdf(float(x) - center) for x in xs])
    mode = frame["mode"]
    fig = go.Figure()
    title = frame["title"]
    if mode == "formula":
        title = f"Stock term · N(d₁) = {area}%"
    _layout(fig, title, height, margin_r=36)

    dashed = mode in {"dashed", "shift", "shade", "move", "formula"}
    fig.add_trace(
        go.Scatter(
            x=xs,
            y=phi,
            mode="lines",
            name="φ(z)",
            line=dict(color=COLOR_INK, width=2.2, dash="dash" if dashed else "solid"),
            opacity=0.45 if dashed else 1.0,
            hovertemplate="z = %{x:.2f}<br>%{y:.3f}<extra></extra>",
        )
    )
    if mode == "reset":
        mask = xs >= -float(d2)
        fig.add_trace(_shade(xs[mask], phi[mask], SHADE, "exercise"))
        fig.add_vline(x=-float(d2), line_dash="dot", line_color=COLOR_SIM, line_width=1.6)
    if mode in {"shade", "move", "formula"}:
        mask = xs >= cutoff
        fig.add_trace(_shade(xs[mask], shifted[mask], GOLD_SHADE, "weighted"))
    if mode in {"shift", "shade", "move", "formula"}:
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=shifted,
                mode="lines",
                name="φ(z − a)",
                line=dict(color=COLOR_THEORY, width=3.0),
                hovertemplate="z = %{x:.2f}<br>%{y:.3f}<extra></extra>",
            )
        )
        fig.add_annotation(
            x=float(center) / 2.0,
            y=0.44,
            text="a = σ√T",
            showarrow=False,
            font=dict(size=18, color=COLOR_THEORY),
        )
        fig.add_vline(x=0.0, line_width=1, line_color="#E6E6E6")
        fig.add_vline(x=float(center), line_width=1.2, line_dash="dot", line_color=COLOR_THEORY)
    if mode in {"shade", "move", "formula"}:
        fig.add_vline(x=float(cutoff), line_dash="dot", line_color=COLOR_SIM, line_width=1.6)
        label = "−d₁" if u > 0.95 else "−d₂"
        fig.add_annotation(
            x=float(cutoff),
            y=0.08,
            text=label,
            showarrow=False,
            font=dict(size=18, color=COLOR_SIM),
            xanchor="right",
        )
        fig.add_annotation(
            x=2.15,
            y=0.40,
            text=f"{area}%",
            showarrow=False,
            font=dict(size=22, color=COLOR_THEORY),
        )
    fig.update_layout(
        showlegend=True,
        legend=dict(orientation="h", yanchor="top", y=-0.22, x=0, font=dict(size=15)),
        margin=dict(b=88),
    )
    fig.update_xaxes(title_text="z", range=[-3.6, 3.6])
    fig.update_yaxes(title_text="Density", range=[0.0, 0.48])
    return fig


def call_inputs_text(params: dict) -> str:
    years = float(params["t"])
    year_label = "1 year" if abs(years - 1.0) < 1e-8 else f"{years:.2f} years"
    return (
        f"S₀ {money_label(params['s0'])} · K {money_label(params['k'])} · "
        f"σ {params['sigma'] * 100:.1f}% · {year_label} · r {params['r'] * 100:.1f}%"
    )


def figure_call(params: dict, height: int, y_max: float, forecasts: float = 0.0) -> Tuple[go.Figure, str]:
    s0 = float(params["s0"])
    k = float(params["k"])
    sigma = float(params["sigma"])
    r = float(params["r"])
    t = float(params["t"])
    price, d1, d2 = black_scholes_call(s0, k, sigma, r, t)
    d1_text = "—" if d1 is None else round_half_up(d1, 4)
    d2_text = "—" if d2 is None else round_half_up(d2, 4)
    spots = np.linspace(40.0, 200.0, 161)
    model = call_curve(spots, k, sigma, r, t)
    intrinsic = payoff(spots, k)
    here = float(price)
    at_expiry = max(s0 - k, 0.0)
    title = (
        f"Call price {money_label(price)}"
        f"<br><span style='font-size:16px'>d₁ = {d1_text} · d₂ = {d2_text}"
        f" · {call_inputs_text(params)}</span>"
    )
    fig = go.Figure()
    _layout(fig, title, height, margin_r=40)
    fig.add_trace(
        go.Scatter(
            x=spots,
            y=intrinsic,
            mode="lines",
            name="Payoff at expiry",
            line=dict(color=COLOR_SIM, width=2.4, dash="dash"),
            hovertemplate="S = %{x:.0f}<br>$%{y:.2f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=spots,
            y=model,
            mode="lines",
            name="Value before expiry",
            line=dict(color=COLOR_THEORY, width=3.2),
            hovertemplate="S = %{x:.0f}<br>$%{y:.2f}<extra></extra>",
        )
    )
    fig.add_vline(x=s0, line_width=1.3, line_dash="dot", line_color=COLOR_INK)
    fig.add_trace(
        go.Scatter(
            x=[s0, s0],
            y=[at_expiry, here],
            mode="markers",
            marker=dict(size=[11, 13], color=[COLOR_SIM, COLOR_THEORY], symbol=["circle", "circle"]),
            showlegend=False,
            hovertemplate="$%{y:.2f}<extra></extra>",
        )
    )
    if forecasts > 0.0:
        fig.add_annotation(
            x=1.0,
            y=1.0,
            xref="paper",
            yref="paper",
            yanchor="bottom",
            text="Forecast drift 12%<br>Forecast drift 2%",
            showarrow=False,
            align="right",
            xanchor="right",
            font=dict(size=16, color=f"rgba(31,41,51,{forecasts:.2f})"),
        )
    fig.update_layout(
        showlegend=True,
        legend=dict(orientation="h", yanchor="top", y=-0.2, x=0, font=dict(size=15)),
        margin=dict(l=78, t=132, b=84, r=36),
    )
    fig.update_xaxes(title_text="Hypothetical stock price", range=[40.0, 200.0], tickprefix="$")
    fig.update_yaxes(title_text="Dollars", range=[0.0, float(y_max)], tickprefix="$")
    sentence = (
        f"Value before expiry {money_label(price)}. "
        f"Payoff at expiry {money_label(at_expiry)}."
    )
    if forecasts > 0.0:
        sentence += " Forecast drift 12% and 2% leave this price unchanged. μ is not an input."
    return fig, sentence


def call_axis_max(param_list: Sequence[dict]) -> float:
    peak = 27.0
    spots = np.linspace(40.0, 200.0, 81)
    for params in param_list:
        model = call_curve(spots, params["k"], params["sigma"], params["r"], params["t"])
        intrinsic = payoff(spots, params["k"])
        peak = max(peak, float(np.max(model)), float(np.max(intrinsic)))
    return max(140.0, float(np.ceil(peak * 1.08 / 10.0) * 10.0))
