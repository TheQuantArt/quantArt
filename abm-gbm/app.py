"""
From Brownian Motion to Stock Prices
====================================
Interactive Streamlit application for filming ABM and GBM.

The charts use the same Plotly white theme and palette as the random-walk
episode. Random draws stay fixed until the seed changes or New simulation
is pressed. The time horizon only rescales those draws.
"""

from __future__ import annotations

import inspect
import io
import re
from datetime import date, timedelta
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from simulations import (
    COMPARE_PRESET,
    GBM_DEMO,
    LIMIT_PRESET,
    TRADING_DAYS,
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

# Palette shared with the random-walk episode.
COLOR_SIM = "#2E86AB"
COLOR_HIST = "#1B998B"
COLOR_THEORY = "#F6AE2D"
COLOR_NEG = "#E94F37"
COLOR_INK = "#1F2933"
COLOR_GRID = "rgba(128,128,128,0.25)"
NEG_FILL = "rgba(233, 79, 55, 0.12)"
PATH_COLORS = [
    "#2E86AB",
    "#1B998B",
    "#6C63FF",
    "#3D5A80",
    "#4C6B8A",
    "#7A6BB5",
    "#2A9D8F",
    "#5C4D7A",
    "#1D7874",
    "#3E6B89",
    "#8E6C88",
    "#246A73",
]

TAB_LABELS = [
    "Brownian vs markets",
    "Building ABM",
    "Limits of ABM",
    "Geometric BM",
    "ABM vs GBM",
]
PERIODS = {
    "6 months": 183,
    "1 year": 365,
    "2 years": 730,
    "5 years": 1825,
    "10 years": 3650,
    "20 years": 7300,
}
DISPLAY_NAMES = {"NVDA": "NVIDIA", "^GSPC": "S&P 500"}
STAGE_BUTTONS = [
    "B(t)",
    "S₀ + B(t)",
    "S₀ + σ B(t)",
    "S₀ + μt + σ B(t)",
]
STAGE_FORMULAS = [
    r"B(t)",
    r"S(t) = S_0 + B(t)",
    r"S(t) = S_0 + \sigma B(t)",
    r"S(t) = S_0 + \mu t + \sigma B(t)",
]
STAGE_NOTES = [
    "Start with the noise. The path is pinned at zero.",
    "Lift every path by the initial price.",
    "Stretch the noise by the absolute volatility σ.",
    "Add a straight drift μt.",
]
_TICKER = re.compile(r"^(?:\^[A-Z][A-Z0-9.\-]{0,9}|[A-Z][A-Z0-9.\-]{0,9})$")

ROOT = Path(__file__).resolve().parent
CACHE_DIR = ROOT / "data_cache"
SAMPLE_DIR = ROOT / "sample_data"

# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="ABM & GBM — QuantArt",
    page_icon="∫",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _init_state() -> None:
    defaults = {
        "seed": 42,
        "sim_nonce": 0,
        "presentation": False,
        "show_titles": True,
        "mkt_ticker": "NVDA",
        "mkt_period": "5 years",
        "mkt_rebase": False,
        "abm_stage": 0,
        "abm_s0": 100.0,
        "abm_sigma": 15.0,
        "abm_mu": 5.0,
        "abm_T": 1.0,
        "abm_paths": 6,
        "abm_steps": 252,
        "abm_show_mean": True,
        "lim_s0": float(LIMIT_PRESET["s0"]),
        "lim_sigma": float(LIMIT_PRESET["sigma"]),
        "lim_mu": float(LIMIT_PRESET["mu"]),
        "lim_T": float(LIMIT_PRESET["horizon"]),
        "lim_paths": int(LIMIT_PRESET["n_paths"]),
        "lim_steps": int(LIMIT_PRESET["n_steps"]),
        "gbm_s0": float(GBM_DEMO["s0"]),
        "gbm_mu_pct": int(round(GBM_DEMO["mu"] * 100)),
        "gbm_sigma_pct": int(round(GBM_DEMO["sigma"] * 100)),
        "gbm_T": float(GBM_DEMO["horizon"]),
        "gbm_paths": int(GBM_DEMO["n_paths"]),
        "gbm_show_mean": True,
        "cmp_s0": 100.0,
        "cmp_mu_pct": 8,
        "cmp_sigma_pct": 25,
        "cmp_T": 2.0,
        "cmp_paths": 10,
        "cmp_independent": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _apply(**kwargs) -> None:
    for key, value in kwargs.items():
        st.session_state[key] = value


def _new_draw() -> None:
    st.session_state.sim_nonce = int(st.session_state.get("sim_nonce", 0)) + 1


def _force_download() -> None:
    st.session_state.force_download = True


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
    """Full-width button, on current and older Streamlit."""
    params = inspect.signature(owner.button).parameters
    if "width" in params:
        return owner.button(label, width="stretch", **kwargs)
    return owner.button(label, use_container_width=True, **kwargs)


def note(text: str) -> None:
    if not st.session_state.presentation:
        st.caption(text)


def callout(message: str, color: str = COLOR_INK) -> None:
    st.markdown(
        (
            "<p style='font-size:1.45rem;font-weight:650;"
            f"color:{color};margin:0.15rem 0 0.7rem'>{message}</p>"
        ),
        unsafe_allow_html=True,
    )


def fmt(value: float) -> str:
    number = float(value)
    if abs(number - round(number)) < 1e-8:
        return str(int(round(number)))
    return f"{number:.4f}".rstrip("0").rstrip(".")


def chart_height(side_by_side: bool = False) -> int:
    if st.session_state.presentation:
        return 640 if side_by_side else 700
    return 500 if side_by_side else 560


def current_draws(n_paths: int, n_steps: int) -> np.ndarray:
    return standard_normals(
        seed=int(st.session_state.seed),
        n_paths=int(n_paths),
        n_steps=int(n_steps),
        salt=int(st.session_state.sim_nonce),
    )


def display_name(ticker: str) -> str:
    return DISPLAY_NAMES.get(ticker, ticker)


# ---------------------------------------------------------------------------
# Market data — cache, sample file, download, or CSV. Never invented prices.
# ---------------------------------------------------------------------------
def clean_ticker(raw: str) -> str:
    ticker = str(raw).strip().upper()
    if not _TICKER.match(ticker):
        raise ValueError("Use a ticker such as NVDA or ^GSPC.")
    return ticker


def _storage_path(ticker: str, period: str, folder: Path) -> Path:
    slug = ticker.replace("^", "IDX-")
    name = f"{slug}_{period.replace(' ', '-')}.csv"
    path = (folder / name).resolve()
    if path.parent != folder.resolve():
        raise ValueError("Invalid cache path.")
    return path


def _clean_prices(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["Date"] = pd.to_datetime(out["Date"], errors="coerce", utc=True).dt.tz_localize(None)
    out["Close"] = pd.to_numeric(out["Close"], errors="coerce")
    out = out.dropna(subset=["Date", "Close"])
    out = out[np.isfinite(out["Close"].to_numpy())]
    out = out[out["Close"] > 0]
    out = out.sort_values("Date").drop_duplicates("Date", keep="last")
    if len(out) > 20_000:
        out = out.iloc[-20_000:]
    if len(out) < 2:
        raise ValueError("Need at least two positive prices.")
    return out.reset_index(drop=True)


def prices_from_user_table(table: pd.DataFrame) -> pd.DataFrame:
    if table is None or len(table) == 0:
        raise ValueError("The file has no rows.")
    frame = table.copy()
    frame.columns = [str(column).strip().lower() for column in frame.columns]
    if "date" not in frame.columns:
        frame = frame.reset_index()
        frame.columns = [str(column).strip().lower() for column in frame.columns]
    if "date" not in frame.columns:
        raise ValueError("The CSV needs a Date column.")
    price_col = next(
        (
            column
            for column in ("adj close", "adjusted close", "close", "price")
            if column in frame.columns
        ),
        None,
    )
    if price_col is None:
        raise ValueError("The CSV needs a Close column.")
    return _clean_prices(
        pd.DataFrame(
            {
                "Date": frame["date"],
                "Close": frame[price_col],
            }
        )
    )


def prices_from_yf(raw: pd.DataFrame) -> pd.DataFrame:
    if raw is None or len(raw) == 0:
        raise ValueError("The download came back empty.")
    data = raw.copy()
    if isinstance(data.columns, pd.MultiIndex):
        levels = [list(data.columns.get_level_values(i)) for i in range(data.columns.nlevels)]
        if "Close" in levels[0]:
            data.columns = levels[0]
        elif "Close" in levels[-1]:
            data.columns = levels[-1]
    if "Close" not in data.columns and "Adj Close" in data.columns:
        data = data.rename(columns={"Adj Close": "Close"})
    if "Close" not in data.columns:
        raise ValueError("The download has no Close column.")
    close = data["Close"]
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]
    table = close.rename("Close").reset_index()
    table.columns = ["Date", "Close"]
    return _clean_prices(table)


def _read_stored(path: Path) -> pd.DataFrame:
    return prices_from_user_table(pd.read_csv(path))


def _write_stored(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, date_format="%Y-%m-%d")


def _download(ticker: str, period: str) -> pd.DataFrame:
    try:
        import yfinance as yf
    except ModuleNotFoundError as exc:
        raise RuntimeError("yfinance is not installed. Upload a CSV instead.") from exc

    if period not in PERIODS:
        raise ValueError("Unknown period.")
    end = date.today()
    start = end - timedelta(days=PERIODS[period])
    try:
        raw = yf.download(
            ticker,
            start=start.isoformat(),
            end=(end + timedelta(days=1)).isoformat(),
            auto_adjust=True,
            progress=False,
            threads=False,
            timeout=20,
        )
    except Exception as exc:
        raise RuntimeError(f"Download failed: {exc}") from exc
    try:
        return prices_from_yf(raw)
    except ValueError as exc:
        raise RuntimeError(f"No usable prices for {ticker}. {exc}") from exc


def load_market(ticker: str, period: str, force: bool) -> Tuple[pd.DataFrame, str]:
    """Return prices and a short source label. Raises if nothing real is available."""
    ticker = clean_ticker(ticker)
    cache = _storage_path(ticker, period, CACHE_DIR)
    sample = _storage_path(ticker, period, SAMPLE_DIR)

    def _cached() -> Optional[Tuple[pd.DataFrame, str]]:
        if cache.exists():
            return _read_stored(cache), "local cache"
        if sample.exists():
            return _read_stored(sample), "saved with the app"
        return None

    if not force:
        stored = _cached()
        if stored is not None:
            return stored

    try:
        frame = _download(ticker, period)
    except Exception:
        stored = _cached()
        if stored is not None:
            data, source = stored
            if force:
                return data, f"{source} — refresh failed"
            return data, source
        raise
    _write_stored(cache, frame)
    return frame, "downloaded"


def prices_from_upload(upload) -> pd.DataFrame:
    payload = upload.getvalue()
    if len(payload) > 2_000_000:
        raise ValueError("That CSV is larger than 2 MB.")
    return prices_from_user_table(pd.read_csv(io.BytesIO(payload)))


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def chart_config(filename: str) -> dict:
    return {
        "displaylogo": False,
        "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"],
        "toImageButtonOptions": {
            "format": "png",
            "filename": filename,
            "scale": 2,
        },
    }


def show_chart(fig: go.Figure, filename: str, height: int) -> None:
    params = inspect.signature(st.plotly_chart).parameters
    kwargs = {"config": chart_config(filename)}
    if "theme" in params:
        kwargs["theme"] = None
    if "width" in params:
        kwargs["width"] = "stretch"
    else:
        kwargs["use_container_width"] = True
    if "height" in params:
        kwargs["height"] = height
    if "on_select" in params:
        kwargs["on_select"] = "ignore"
    if "selection_mode" in params:
        kwargs["selection_mode"] = ()
    st.plotly_chart(fig, **kwargs)


def _empty_figure(height: int) -> go.Figure:
    fig = go.Figure()
    title_size = 26 if st.session_state.presentation else 22
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(family="Segoe UI, Helvetica, Arial, sans-serif", size=17, color=COLOR_INK),
        title=dict(font=dict(size=title_size), x=0, xanchor="left"),
        height=height,
        margin=dict(l=64, r=28, t=78, b=56),
        hovermode="closest",
        showlegend=False,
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
    return fig


def style_figure(
    fig: go.Figure,
    title: str,
    x_title: str,
    y_title: str,
    height: int,
    y_range: Optional[Tuple[float, float]] = None,
    x_range: Optional[Tuple[float, float]] = None,
    show_legend: bool = False,
    hide_y_ticks: bool = False,
) -> None:
    if title:
        fig.update_layout(title=dict(text=title), margin=dict(t=84))
    else:
        fig.update_layout(title=dict(text=""), margin=dict(t=24))
    fig.update_xaxes(title_text=x_title)
    fig.update_yaxes(title_text=y_title)
    if x_range is not None:
        fig.update_xaxes(range=list(x_range))
    if y_range is not None:
        fig.update_yaxes(range=list(y_range))
    if hide_y_ticks:
        fig.update_yaxes(showticklabels=False)
    if show_legend:
        fig.update_layout(
            showlegend=True,
            legend=dict(orientation="h", yanchor="top", y=-0.22, x=0, font=dict(size=15)),
            margin=dict(b=80),
        )
    fig.update_layout(height=height)


def padded_range(*arrays: np.ndarray, include_zero: bool = False, pad: float = 0.06):
    lo = min(float(np.min(values)) for values in arrays)
    hi = max(float(np.max(values)) for values in arrays)
    if include_zero:
        lo = min(lo, 0.0)
        hi = max(hi, 0.0)
    span = max(hi - lo, 1e-6)
    return lo - pad * span, hi + pad * span


def add_series(fig: go.Figure, x, y, name: str, color: str, width: float = 2.5) -> None:
    numeric = np.issubdtype(np.asarray(x).dtype, np.number)
    hover = "t = %{x:.3f}<br>%{y:.2f}<extra></extra>" if numeric else "%{x|%d %b %Y}<br>%{y:.2f}<extra></extra>"
    fig.add_trace(
        go.Scatter(
            x=x,
            y=y,
            mode="lines",
            name=name,
            line=dict(color=color, width=width),
            hovertemplate=hover,
            showlegend=False,
        )
    )


def add_paths(
    fig: go.Figure,
    x,
    paths: np.ndarray,
    mask: Optional[np.ndarray] = None,
    recolor_negative: bool = False,
) -> None:
    n_paths = paths.shape[0]
    if mask is None:
        mask = np.zeros(n_paths, dtype=bool)
    numeric = np.issubdtype(np.asarray(x).dtype, np.number)
    hover = "t = %{x:.3f}<br>%{y:.2f}<extra></extra>" if numeric else "%{y:.2f}<extra></extra>"
    order = list(np.argsort(mask.astype(int)))
    for index in order:
        negative = bool(mask[index])
        if negative and recolor_negative:
            color = COLOR_NEG
            width = 2.6
            opacity = 1.0
        elif recolor_negative:
            # One blue for every path that stays positive, so the red ones read clearly.
            color = COLOR_SIM
            width = 1.7
            opacity = 0.45 if n_paths > 8 else 0.85
        else:
            color = PATH_COLORS[index % len(PATH_COLORS)] if n_paths > 1 else COLOR_SIM
            width = 2.3 if n_paths <= 12 else 1.6
            opacity = 1.0 if n_paths <= 12 else 0.55
        fig.add_trace(
            go.Scatter(
                x=x,
                y=paths[index],
                mode="lines",
                name=f"path {index + 1}",
                line=dict(color=color, width=width),
                opacity=opacity,
                hovertemplate=hover,
                showlegend=False,
            )
        )


def add_expected(fig: go.Figure, x, mean: np.ndarray) -> None:
    numeric = np.issubdtype(np.asarray(x).dtype, np.number)
    hover = "t = %{x:.3f}<br>%{y:.2f}<extra></extra>" if numeric else "%{y:.2f}<extra></extra>"
    fig.add_trace(
        go.Scatter(
            x=x,
            y=mean,
            mode="lines",
            name="expected path",
            line=dict(color=COLOR_THEORY, width=3, dash="dash"),
            hovertemplate=hover,
        )
    )


def add_zero(fig: go.Figure, y0: float) -> None:
    if y0 < 0.0:
        fig.add_hrect(
            y0=y0,
            y1=0.0,
            fillcolor=NEG_FILL,
            line_width=0,
            layer="below",
        )
    fig.add_hline(y=0.0, line_color=COLOR_NEG, line_width=2)


def add_negative_legend(fig: go.Figure) -> None:
    fig.add_trace(
        go.Scatter(
            x=[None],
            y=[None],
            mode="lines",
            name="simulated path",
            line=dict(color=COLOR_SIM, width=2.5),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[None],
            y=[None],
            mode="lines",
            name="goes below zero",
            line=dict(color=COLOR_NEG, width=2.5),
        )
    )


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
def sidebar_globals() -> None:
    st.sidebar.title("Controls")
    st.sidebar.caption("Parameters for filming & exploration")
    st.sidebar.checkbox(
        "Presentation mode",
        key="presentation",
        help="Larger charts and fewer notes. Collapse this sidebar for a clean frame.",
    )
    st.sidebar.checkbox(
        "Show chart titles",
        key="show_titles",
        help="On the first tab, turn this off for the guessing game, then back on to reveal which chart is simulated.",
    )
    st.sidebar.number_input(
        "Random seed",
        min_value=0,
        max_value=1_000_000,
        step=1,
        key="seed",
        help="New Gaussian draws only when this changes, or when you press New simulation.",
    )
    fill_button(
        st.sidebar,
        "New simulation",
        type="primary",
        on_click=_new_draw,
    )
    if not st.session_state.show_titles:
        st.sidebar.caption("Chart titles are hidden.")
    if not st.session_state.presentation:
        st.sidebar.caption(
            f"Draw {int(st.session_state.sim_nonce)} · seed {int(st.session_state.seed)}. "
            "The camera icon on a chart saves a PNG."
        )


def _buttons(pairs: list[tuple[str, dict]]) -> None:
    for label, values in pairs:
        fill_button(
            st.sidebar,
            label,
            on_click=_apply,
            kwargs=values,
            key=f"preset_{label}",
        )


def sidebar_section(active: Optional[str]) -> None:
    show_all = active is None

    def wanted(label: str) -> bool:
        return show_all or active == label

    if wanted(TAB_LABELS[0]):
        with st.sidebar.expander("Brownian vs markets", expanded=not show_all):
            st.text_input("Ticker", key="mkt_ticker", help="Examples: NVDA, ^GSPC, AAPL.")
            st.selectbox("Period", list(PERIODS), key="mkt_period")
            st.checkbox("Rebase to 100", key="mkt_rebase")
            _buttons(
                [
                    (
                        "NVDA · 5 years",
                        {
                            "mkt_ticker": "NVDA",
                            "mkt_period": "5 years",
                            "mkt_rebase": False,
                            "show_titles": True,
                        },
                    ),
                    (
                        "S&P 500 · 10 years",
                        {
                            "mkt_ticker": "^GSPC",
                            "mkt_period": "10 years",
                            "mkt_rebase": False,
                            "show_titles": True,
                        },
                    ),
                    (
                        "Guessing game",
                        {
                            "mkt_ticker": "NVDA",
                            "mkt_period": "5 years",
                            "mkt_rebase": True,
                            "show_titles": False,
                        },
                    ),
                ]
            )
            fill_button(st.sidebar, "Download again", on_click=_force_download)

    if wanted(TAB_LABELS[1]):
        with st.sidebar.expander("Building ABM", expanded=not show_all):
            st.slider("Initial price S₀", 0.0, 400.0, step=1.0, key="abm_s0")
            st.slider(
                "Volatility σ",
                0.0,
                80.0,
                step=1.0,
                key="abm_sigma",
                help="Absolute volatility: dollars per square-root year.",
            )
            st.slider(
                "Drift μ",
                -30.0,
                40.0,
                step=1.0,
                key="abm_mu",
                help="Absolute drift: dollars per year.",
            )
            st.slider(
                "Horizon T (years)",
                0.25,
                10.0,
                step=0.25,
                key="abm_T",
                help="Rescales the current Gaussian draws. It does not roll new ones.",
            )
            st.slider("Paths", 1, 40, key="abm_paths")
            st.slider("Time steps", 20, 500, key="abm_steps")
            st.checkbox("Show expected path", key="abm_show_mean")
            _buttons(
                [
                    (
                        "Classroom values",
                        {
                            "abm_s0": 100.0,
                            "abm_sigma": 15.0,
                            "abm_mu": 5.0,
                            "abm_T": 1.0,
                            "abm_paths": 6,
                            "abm_steps": 252,
                            "abm_show_mean": True,
                        },
                    )
                ]
            )

    if wanted(TAB_LABELS[2]):
        with st.sidebar.expander("Limits of ABM", expanded=not show_all):
            st.slider("Initial price S₀", 1.0, 300.0, step=1.0, key="lim_s0")
            st.slider("Volatility σ", 0.0, 100.0, step=1.0, key="lim_sigma", help="Dollars per square-root year.")
            st.slider("Drift μ", -20.0, 40.0, step=1.0, key="lim_mu", help="Dollars per year.")
            st.slider(
                "Horizon T (years)",
                0.25,
                15.0,
                step=0.25,
                key="lim_T",
                help="Rescales the current Gaussian draws.",
            )
            st.slider("Paths", 1, 40, key="lim_paths")
            st.slider("Time steps", 20, 500, key="lim_steps")
            _buttons(
                [
                    (
                        "Crosses zero",
                        {
                            "lim_s0": float(LIMIT_PRESET["s0"]),
                            "lim_sigma": float(LIMIT_PRESET["sigma"]),
                            "lim_mu": float(LIMIT_PRESET["mu"]),
                            "lim_T": float(LIMIT_PRESET["horizon"]),
                            "lim_paths": int(LIMIT_PRESET["n_paths"]),
                            "lim_steps": int(LIMIT_PRESET["n_steps"]),
                        },
                    ),
                    (
                        "Stays positive",
                        {
                            "lim_s0": 100.0,
                            "lim_sigma": 6.0,
                            "lim_mu": 8.0,
                            "lim_T": 1.0,
                            "lim_paths": 16,
                            "lim_steps": 252,
                        },
                    ),
                ]
            )

    if wanted(TAB_LABELS[3]):
        with st.sidebar.expander("Geometric BM", expanded=not show_all):
            st.slider("Initial price S₀", 1.0, 400.0, step=1.0, key="gbm_s0")
            st.slider(
                "Drift μ (% per year)",
                -20,
                40,
                key="gbm_mu_pct",
                help="8 means 0.08 in the formula.",
            )
            st.slider(
                "Volatility σ (% per year)",
                0,
                100,
                key="gbm_sigma_pct",
                help="20 means 0.20 in the formula.",
            )
            st.slider(
                "Horizon T (years)",
                0.25,
                10.0,
                step=0.25,
                key="gbm_T",
                help="Rescales the same 252 Gaussian draws.",
            )
            st.slider("Paths", 1, 40, key="gbm_paths")
            st.checkbox("Show expected path  E[S(t)] = S₀ exp(μt)", key="gbm_show_mean")
            _buttons(
                [
                    (
                        "Equity fan",
                        {
                            "gbm_s0": float(GBM_DEMO["s0"]),
                            "gbm_mu_pct": int(round(GBM_DEMO["mu"] * 100)),
                            "gbm_sigma_pct": int(round(GBM_DEMO["sigma"] * 100)),
                            "gbm_T": float(GBM_DEMO["horizon"]),
                            "gbm_paths": int(GBM_DEMO["n_paths"]),
                            "gbm_show_mean": True,
                        },
                    ),
                    (
                        "Wild but positive",
                        {
                            "gbm_s0": 100.0,
                            "gbm_mu_pct": 0,
                            "gbm_sigma_pct": 60,
                            "gbm_T": 2.0,
                            "gbm_paths": 16,
                            "gbm_show_mean": False,
                        },
                    ),
                ]
            )

    if wanted(TAB_LABELS[4]):
        with st.sidebar.expander("ABM vs GBM", expanded=not show_all):
            st.slider("Initial price S₀", 1.0, 400.0, step=1.0, key="cmp_s0")
            st.slider("Drift μ (% per year)", -20, 40, key="cmp_mu_pct", help="Used as a decimal in both formulas.")
            st.slider("Volatility σ (% per year)", 1, 100, key="cmp_sigma_pct")
            st.slider(
                "Horizon T (years)",
                0.25,
                10.0,
                step=0.25,
                key="cmp_T",
                help="Rescales the same Brownian paths in both models.",
            )
            st.slider("Paths", 1, 40, key="cmp_paths")
            st.checkbox(
                "Independent vertical scales",
                key="cmp_independent",
                help="Off by default: both charts share a scale that includes zero.",
            )
            _buttons(
                [
                    (
                        "Calm comparison",
                        {
                            "cmp_s0": 100.0,
                            "cmp_mu_pct": 8,
                            "cmp_sigma_pct": 25,
                            "cmp_T": 2.0,
                            "cmp_paths": 10,
                            "cmp_independent": False,
                        },
                    ),
                    (
                        "ABM crosses zero",
                        {
                            "cmp_s0": float(COMPARE_PRESET["s0"]),
                            "cmp_mu_pct": int(round(COMPARE_PRESET["mu"] * 100)),
                            "cmp_sigma_pct": int(round(COMPARE_PRESET["sigma"] * 100)),
                            "cmp_T": float(COMPARE_PRESET["horizon"]),
                            "cmp_paths": int(COMPARE_PRESET["n_paths"]),
                            "cmp_independent": False,
                        },
                    ),
                ]
            )


# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
def _stage_numeric(stage: int, s0: float, mu: float, sigma: float) -> str:
    if stage == 0:
        return r"B(t)"
    if stage == 1:
        return rf"S(t) = {fmt(s0)} + B(t)"
    if stage == 2:
        return rf"S(t) = {fmt(s0)} + {fmt(sigma)}\, B(t)"
    return rf"S(t) = {fmt(s0)} + {fmt(mu)}\, t + {fmt(sigma)}\, B(t)"


def render_market() -> None:
    show = bool(st.session_state.show_titles)
    if show:
        st.header("Brownian motion and market prices")
        st.latex(r"B(0)=0,\qquad dB=\sqrt{\Delta t}\, Z,\quad Z\sim\mathcal{N}(0,1)")

    history = None
    source = ""
    error = None
    force = bool(st.session_state.pop("force_download", False))
    try:
        ticker = clean_ticker(st.session_state.mkt_ticker)
    except ValueError as exc:
        ticker = ""
        error = str(exc)

    if ticker:
        try:
            period = st.session_state.mkt_period
            cache_ready = (
                _storage_path(ticker, period, CACHE_DIR).exists()
                or _storage_path(ticker, period, SAMPLE_DIR).exists()
            )
            if force or not cache_ready:
                with st.spinner(f"Downloading {display_name(ticker)}…"):
                    history, source = load_market(ticker, period, force)
            else:
                history, source = load_market(ticker, period, False)
        except Exception as exc:
            error = str(exc).splitlines()[0][:300]

    left, right = st.columns(2)
    height = chart_height(side_by_side=True)
    ink = COLOR_INK

    if history is not None:
        close = history["Close"].to_numpy(dtype=np.float64)
        dates = history["Date"]
        n_steps = len(close) - 1
        horizon = n_steps / TRADING_DAYS
        _, brownian = brownian_paths(current_draws(1, n_steps), horizon)
        path = brownian[0]
        rebase = bool(st.session_state.mkt_rebase)
        if rebase:
            market_y = rebased_market(close)
            bm_y, scale = brownian_rebased_for_display(path, market_y)
        else:
            market_y = close
            bm_y = path
            scale = None

        name = display_name(ticker) if ticker else "uploaded series"
        start = pd.Timestamp(dates.iloc[0])
        end = pd.Timestamp(dates.iloc[-1])
        detail = source if source == "uploaded CSV" else f"adjusted close · {source}"
        if show and rebase and scale is not None:
            sim_title = (
                "Simulated · standard Brownian motion"
                f"<br><sup>Rebased to 100, daily moves matched ×{scale:.1f} for the picture only</sup>"
            )
            hist_title = (
                f"Historical · {name}"
                f"<br><sup>{start:%b %Y} – {end:%b %Y} · {detail} · rebased to 100</sup>"
            )
            y_bm = "rebased to 100"
            y_hist = "rebased to 100"
        elif show:
            sim_title = (
                "Simulated · standard Brownian motion"
                "<br><sup>Mathematical scale, starts at 0. Not a market price.</sup>"
            )
            hist_title = (
                f"Historical · {name}"
                f"<br><sup>{start:%b %Y} – {end:%b %Y} · {detail}</sup>"
            )
            y_bm = "B(t)"
            y_hist = "price"
        else:
            sim_title = ""
            hist_title = ""
            y_bm = "value"
            y_hist = "value"

        with left:
            fig = _empty_figure(height)
            add_series(fig, dates, bm_y, "series", COLOR_SIM if show else ink)
            style_figure(fig, sim_title, "date", y_bm, height, hide_y_ticks=not show)
            show_chart(fig, "quantart_brownian", height)
        with right:
            fig = _empty_figure(height)
            add_series(fig, dates, market_y, "series", COLOR_HIST if show else ink)
            style_figure(fig, hist_title, "date", y_hist, height, hide_y_ticks=not show)
            show_chart(fig, "quantart_market", height)
        if show:
            note(
                "Blue is simulated. Teal is historical. "
                "Rebase to 100 starts both at 100 and stretches the Brownian path "
                "so the daily moves match. The shape is still plain Brownian motion."
            )
    else:
        _, brownian = brownian_paths(current_draws(1, TRADING_DAYS), 1.0)
        times = np.arange(TRADING_DAYS + 1) / TRADING_DAYS
        with left:
            fig = _empty_figure(height)
            add_series(fig, times, brownian[0], "series", COLOR_SIM if show else ink)
            title = (
                ""
                if not show
                else "Simulated · standard Brownian motion<br><sup>No market series loaded yet.</sup>"
            )
            style_figure(
                fig,
                title,
                "t (years)" if show else "t",
                "B(t)" if show else "value",
                height,
                x_range=(0.0, 1.0),
            )
            show_chart(fig, "quantart_brownian", height)
        with right:
            if error:
                st.error(error)
            st.info(
                "No market prices on this chart. This page will not invent them. "
                "Upload a CSV with Date and Close columns, or press Download again."
            )
            if ticker:
                upload = st.file_uploader(
                    "CSV with Date and Close columns",
                    type=["csv"],
                    key="mkt_upload",
                )
                if upload is not None:
                    try:
                        frame = prices_from_upload(upload)
                        _write_stored(
                            _storage_path(ticker, st.session_state.mkt_period, CACHE_DIR),
                            frame,
                        )
                        st.rerun()
                    except Exception as exc:
                        st.error(str(exc).splitlines()[0][:300])


def render_abm() -> None:
    st.header("Constructing arithmetic Brownian motion")
    stage = int(st.session_state.abm_stage)
    columns = st.columns(4)
    for index, label in enumerate(STAGE_BUTTONS):
        fill_button(
            columns[index],
            label,
            key=f"stage_btn_{index}",
            type="primary" if stage == index else "secondary",
            on_click=_apply,
            kwargs={"abm_stage": index},
        )

    s0 = float(st.session_state.abm_s0)
    mu = float(st.session_state.abm_mu)
    sigma = float(st.session_state.abm_sigma)
    horizon = float(st.session_state.abm_T)
    n_paths = int(st.session_state.abm_paths)
    n_steps = int(st.session_state.abm_steps)

    st.latex(STAGE_FORMULAS[stage])
    numeric = _stage_numeric(stage, s0, mu, sigma)
    if numeric != STAGE_FORMULAS[stage]:
        st.latex(numeric)
    note(STAGE_NOTES[stage])

    times, brownian = brownian_paths(current_draws(n_paths, n_steps), horizon)
    paths = stage_paths(stage, times, brownian, s0, mu, sigma)
    show_mean = bool(st.session_state.abm_show_mean)
    mean = stage_mean(stage, times, s0, mu) if show_mean else None

    arrays = [paths] if mean is None else [paths, mean]
    fig = _empty_figure(chart_height())
    add_paths(fig, times, paths)
    if mean is not None:
        add_expected(fig, times, mean)
    y_title = "B(t)" if stage == 0 else "S(t)"
    style_figure(
        fig,
        f"Stage {stage + 1} of 4",
        "t (years)",
        y_title,
        chart_height(),
        y_range=padded_range(*arrays),
        x_range=(0.0, horizon),
        show_legend=show_mean,
    )
    show_chart(fig, "quantart_abm_stage", chart_height())
    note("μ and σ are absolute: dollars per year, and dollars per square-root year. Moving them keeps the same Brownian paths.")


def render_limits() -> None:
    st.header("The limitations of ABM")
    st.latex(r"S(t) = S_0 + \mu t + \sigma B(t)")

    s0 = float(st.session_state.lim_s0)
    mu = float(st.session_state.lim_mu)
    sigma = float(st.session_state.lim_sigma)
    horizon = float(st.session_state.lim_T)
    n_paths = int(st.session_state.lim_paths)
    n_steps = int(st.session_state.lim_steps)
    note(f"With these numbers: S(t) = {fmt(s0)} + {fmt(mu)} t + {fmt(sigma)} B(t).")

    times, brownian = brownian_paths(current_draws(n_paths, n_steps), horizon)
    paths = abm_paths(times, brownian, s0, mu, sigma)
    mask = negative_mask(paths)
    n_neg = int(np.sum(mask))
    y_range = padded_range(paths, include_zero=True)

    fig = _empty_figure(chart_height())
    add_negative_legend(fig)
    add_paths(fig, times, paths, mask=mask, recolor_negative=True)
    add_zero(fig, y_range[0])
    style_figure(
        fig,
        "Simulated · arithmetic Brownian motion",
        "t (years)",
        "S(t)",
        chart_height(),
        y_range=y_range,
        x_range=(0.0, horizon),
        show_legend=True,
    )
    show_chart(fig, "quantart_abm_limits", chart_height())
    if n_neg == 0:
        callout("Every simulated path stays positive on this time grid.", COLOR_SIM)
    else:
        callout(f"{n_neg} of {n_paths} paths go below zero on this time grid.", COLOR_NEG)
    note("Negative prices are kept. The count uses this time grid only, not the continuous path between steps.")


def render_gbm() -> None:
    st.header("Geometric Brownian motion")
    s0 = float(st.session_state.gbm_s0)
    mu = float(st.session_state.gbm_mu_pct) / 100.0
    sigma = float(st.session_state.gbm_sigma_pct) / 100.0
    horizon = float(st.session_state.gbm_T)
    n_paths = int(st.session_state.gbm_paths)
    n_steps = int(GBM_DEMO["n_steps"])

    st.latex(r"dS(t) = \mu S(t)\, dt + \sigma S(t)\, dB(t)")
    st.latex(
        rf"S(t) = {fmt(s0)}\exp\left(\left({fmt(mu)} - \frac{{1}}{{2}}\cdot {fmt(sigma)}^{{2}}\right)t + {fmt(sigma)}\, B(t)\right)"
    )

    times, brownian = brownian_paths(current_draws(n_paths, n_steps), horizon)
    paths = gbm_paths(times, brownian, s0, mu, sigma)
    lowest = float(np.min(paths))
    callout(f"Every path stays positive. Lowest price on this grid: {lowest:.2f}.", COLOR_SIM)
    show_mean = bool(st.session_state.gbm_show_mean)
    mean = gbm_mean(times, s0, mu) if show_mean else None
    arrays = [paths] if mean is None else [paths, mean]

    fig = _empty_figure(chart_height())
    add_paths(fig, times, paths)
    if mean is not None:
        add_expected(fig, times, mean)
    style_figure(
        fig,
        "Simulated · geometric Brownian motion",
        "t (years)",
        "S(t)",
        chart_height(),
        y_range=padded_range(*arrays),
        x_range=(0.0, horizon),
        show_legend=show_mean,
    )
    show_chart(fig, "quantart_gbm", chart_height())
    note("μ and σ are annualized proportions: 8% is 0.08 in the formula. 252 time steps, rescaled when the horizon changes.")


def render_compare() -> None:
    st.header("ABM and GBM on the same paths")
    st.button("New Brownian paths", type="primary", on_click=_new_draw)

    s0 = float(st.session_state.cmp_s0)
    mu = float(st.session_state.cmp_mu_pct) / 100.0
    sigma = float(st.session_state.cmp_sigma_pct) / 100.0
    horizon = float(st.session_state.cmp_T)
    n_paths = int(st.session_state.cmp_paths)
    n_steps = int(COMPARE_PRESET["n_steps"])
    independent = bool(st.session_state.cmp_independent)

    st.latex(r"S_{\mathrm{ABM}}(t)=S_0+(\mu S_0)\,t+(\sigma S_0)\,B(t)")
    st.latex(
        r"S_{\mathrm{GBM}}(t)=S_0\exp\left(\left(\mu-\tfrac12\sigma^2\right)t+\sigma B(t)\right)"
    )

    times, brownian = brownian_paths(current_draws(n_paths, n_steps), horizon)
    abm = abm_dollar_matched(times, brownian, s0, mu, sigma)
    gbm = gbm_paths(times, brownian, s0, mu, sigma)
    n_neg = count_negative_paths(abm)
    if independent:
        abm_range = padded_range(abm, include_zero=True)
        gbm_range = padded_range(gbm, include_zero=False)
    else:
        abm_range = gbm_range = padded_range(abm, gbm, include_zero=True)

    dollar_drift = mu * s0
    dollar_vol = sigma * s0
    formula_left, formula_right = st.columns(2)
    with formula_left:
        st.latex(rf"S(t) = {fmt(s0)} + {fmt(dollar_drift)}\, t + {fmt(dollar_vol)}\, B(t)")
    with formula_right:
        st.latex(
            rf"S(t) = {fmt(s0)}\exp\left(\left({fmt(mu)}-\frac{{1}}{{2}}\cdot {fmt(sigma)}^{{2}}\right)t + {fmt(sigma)}\, B(t)\right)"
        )
    if n_neg == 0:
        callout(
            f"ABM: every path stays positive on this grid. GBM lowest price: {float(np.min(gbm)):.2f}.",
            COLOR_SIM,
        )
    else:
        callout(
            f"ABM: {n_neg} of {n_paths} paths go below zero. GBM lowest price: {float(np.min(gbm)):.2f}.",
            COLOR_NEG,
        )

    height = chart_height(side_by_side=True)
    left, right = st.columns(2)
    with left:
        fig = _empty_figure(height)
        add_paths(fig, times, abm)
        add_zero(fig, abm_range[0])
        style_figure(
            fig,
            "Simulated · arithmetic Brownian motion",
            "t (years)",
            "S(t)",
            height,
            y_range=abm_range,
            x_range=(0.0, horizon),
        )
        show_chart(fig, "quantart_compare_abm", height)
    with right:
        fig = _empty_figure(height)
        add_paths(fig, times, gbm)
        add_zero(fig, gbm_range[0])
        style_figure(
            fig,
            "Simulated · geometric Brownian motion",
            "t (years)",
            "S(t)",
            height,
            y_range=gbm_range,
            x_range=(0.0, horizon),
        )
        show_chart(fig, "quantart_compare_gbm", height)
    note("Same colors, same Brownian paths. Shared scale is the default. GBM uses the exact exponential, so it cannot print a negative price.")


def make_tabs():
    params = inspect.signature(st.tabs).parameters
    if "on_change" in params:
        return st.tabs(TAB_LABELS, key="active_tab", on_change="rerun")
    return st.tabs(TAB_LABELS)


def selected_tab(tabs, labels: list[str]) -> Optional[str]:
    saw_unknown = False
    chosen = None
    for tab, label in zip(tabs, labels):
        flag = getattr(tab, "open", None)
        if flag is None:
            saw_unknown = True
            break
        if flag:
            chosen = label
    if saw_unknown:
        return None
    return chosen


def render_open_tabs(tabs) -> None:
    renderers = [render_market, render_abm, render_limits, render_gbm, render_compare]
    for tab, render in zip(tabs, renderers):
        with tab:
            flag = getattr(tab, "open", None)
            if flag is False:
                continue
            render()


def main() -> None:
    _init_state()
    inject_css()
    sidebar_globals()
    st.title("From Brownian Motion to Stock Prices")
    if not st.session_state.presentation:
        st.caption(
            "ABM and GBM — QuantArt. "
            "Drift, volatility and S₀ keep the current Brownian paths. "
            "New simulation, or the seed, draws new ones."
        )
    tabs = make_tabs()
    sidebar_section(selected_tab(tabs, TAB_LABELS))
    render_open_tabs(tabs)


if __name__ == "__main__":
    main()
