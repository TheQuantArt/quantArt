"""
Volatility — QuantArt
=====================
Chapter 2 of the volatility episode: what volatility is, and how historical
volatility is estimated with a rolling window.

The charts are drawn in a client-side player so the animation stays smooth
during a screen recording. Mathematical paths are computed in Python.
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

from qa07.data import MarketDataError
from qa07.math import DEFAULT_WINDOW, SEED_WHAT
from qa07.payload import hist_payload, iv_payload, limits_payload, payload_json, smile_payload, what_payload

ROOT = Path(__file__).resolve().parent
PLAYER_HTML = (ROOT / "qa07" / "player.html").read_text(encoding="utf-8")
PLAYER_IV_HTML = (ROOT / "qa07" / "player_iv.html").read_text(encoding="utf-8")
PLAYER_SMILE_HTML = (ROOT / "qa07" / "player_smile.html").read_text(encoding="utf-8")
PLAYER_LIMITS_HTML = (ROOT / "qa07" / "player_limits.html").read_text(encoding="utf-8")

TAB_LABELS = [
    "What is volatility?",
    "Historical volatility",
    "Implied Volatility",
    "Volatility Smile & Skew",
    "The Limits of Black-Scholes",
]

IV_STAGES = [
    "1 · Black-Scholes curve",
    "2 · Forward pricing",
    "3 · Inverse pricing",
    "4 · Vega",
    "5 · Uniqueness",
    "6 · Pricing error",
    "7 · Initial guess",
    "8 · First iteration",
    "9 · Second iteration",
    "10 · Third iteration",
    "11 · Implied volatility",
]

SMILE_STAGES = [
    "1 · Original option",
    "2 · Black-Scholes flat line",
    "3 · Second option, theoretical",
    "3b · Market price, IV unknown",
    "4 · Second implied volatility",
    "5a · Strike 90",
    "5b · Strike 80",
    "5c · Strike 120",
    "5d · Skew curve",
    "6 · Volatility smile",
    "7 · Return to the skew",
    "8 · 3D transition",
    "9a · Six months",
    "9b · Three months",
    "10 · Volatility surface",
    "11 · Explore the surface",
    "12 · Return to one maturity",
]

SMILE_HIGHLIGHTS = [
    "K = 100, T = 6 months",
    "K = 80, T = 3 months",
    "K = 110, T = 12 months",
    "K = 90, T = 6 months",
    "K = 120, T = 3 months",
]

LIMITS_STAGES = [
    "1 · European call",
    "2 · Knock-out barrier",
    "3 · Path A",
    "4 · Path B knock-out",
    "5 · Recovery after knock-out",
    "6 · European call payoff",
    "7 · Down-and-out payoff",
    "8 · Volatility skew",
    "9 · Volatility at the strike",
    "10 · Volatility at the barrier",
    "11 · Final comparison",
]


st.set_page_config(
    page_title="Volatility — QuantArt",
    page_icon="∫",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _init_state() -> None:
    defaults = {
        "recording": False,
        "seed_what": SEED_WHAT,
        "window": DEFAULT_WINDOW,
        "simultaneous": False,
        "speed": 1.0,
        "simulation": TAB_LABELS[0],
        "iv_stage": IV_STAGES[0],
        "smile_stage": SMILE_STAGES[0],
        "smile_highlight": SMILE_HIGHLIGHTS[0],
        "limits_stage": LIMITS_STAGES[0],
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _toggle_recording() -> None:
    st.session_state.recording = not bool(st.session_state.get("recording", False))


def _exit_recording() -> None:
    st.session_state.recording = False


def _select_sim_1() -> None:
    st.session_state.simulation = TAB_LABELS[0]


def _select_sim_2() -> None:
    st.session_state.simulation = TAB_LABELS[1]


def _select_sim_3() -> None:
    st.session_state.simulation = TAB_LABELS[2]


def _select_sim_4() -> None:
    st.session_state.simulation = TAB_LABELS[3]


def _select_sim_5() -> None:
    st.session_state.simulation = TAB_LABELS[4]


def inject_css() -> None:
    recording = bool(st.session_state.recording)
    hide_sidebar = "display: none;" if recording else ""
    hide_header = "display: none;" if recording else ""
    st.markdown(
        f"""
        <style>
          .stApp {{ background: #ffffff; }}
          footer {{ visibility: hidden; }}
          #MainMenu {{ visibility: hidden; }}
          header[data-testid="stHeader"] {{ {hide_header} }}
          [data-testid="stToolbar"] {{ display: none; }}
          [data-testid="stDecoration"] {{ display: none; }}
          [data-testid="stSidebar"] {{ {hide_sidebar} }}
          [data-testid="stSidebarCollapsedControl"] {{ {hide_sidebar} }}
          [data-testid="stExpandSidebarButton"] {{ {hide_sidebar} }}
          [data-testid="stSidebarCollapseButton"] {{ {hide_sidebar} }}
          .block-container {{
            padding-top: {"0.4rem" if recording else "1.4rem"};
            padding-bottom: 0.6rem;
            max-width: 1280px;
          }}
          h1 {{ letter-spacing: -0.03em; }}
          iframe {{ background: #ffffff; }}
          .st-key-nav_toggle, .st-key-nav_exit, .st-key-nav_sim1, .st-key-nav_sim2, .st-key-nav_sim3, .st-key-nav_sim4, .st-key-nav_sim5 {{
            display: none !important;
            height: 0 !important;
            margin: 0 !important;
            padding: 0 !important;
            overflow: hidden !important;
          }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def bind_keyboard() -> None:
    components.html(
        """
        <script>
        (function () {
          const parent = window.parent;
          function visiblePlayer() {
            const frames = parent.document.querySelectorAll("iframe");
            for (const frame of frames) {
              const rect = frame.getBoundingClientRect();
              if (rect.width >= 40 && rect.height >= 40) return frame;
            }
            return null;
          }
          function focusPlayer() {
            const frame = visiblePlayer();
            if (!frame) return;
            try {
              frame.setAttribute("tabindex", "0");
              frame.focus();
              frame.contentWindow.focus();
              const doc = frame.contentDocument;
              if (doc) {
                if (doc.body) doc.body.focus();
                const canvas = doc.getElementById("chart");
                if (canvas) canvas.focus();
              }
            } catch (err) {}
          }
          function expandSidebar() {
            const sidebar = parent.document.querySelector('[data-testid="stSidebar"]');
            if (!sidebar || sidebar.getAttribute("aria-expanded") !== "false") return;
            const button = parent.document.querySelector('[data-testid="stExpandSidebarButton"]');
            if (button) button.click();
          }
          function clickNav(key) {
            const now = Date.now();
            if (parent.__qaNavAt && now - parent.__qaNavAt < 220) return;
            parent.__qaNavAt = now;
            const wrap = parent.document.querySelector(".st-key-" + key);
            const button = wrap ? wrap.querySelector("button") : null;
            if (button) button.click();
            if (key === "nav_exit" || key === "nav_toggle") {
              setTimeout(expandSidebar, 250);
              setTimeout(expandSidebar, 700);
            }
          }
          function handleNav(event) {
            if (event.metaKey || event.ctrlKey || event.altKey) return false;
            const key = event.key;
            if (key === "h" || key === "H") {
              clickNav("nav_toggle");
              return true;
            }
            if (key === "1" || event.code === "Digit1" || event.code === "Numpad1") {
              clickNav("nav_sim1");
              return true;
            }
            if (key === "2" || event.code === "Digit2" || event.code === "Numpad2") {
              clickNav("nav_sim2");
              return true;
            }
            if (key === "3" || event.code === "Digit3" || event.code === "Numpad3") {
              clickNav("nav_sim3");
              return true;
            }
            if (key === "4" || event.code === "Digit4" || event.code === "Numpad4") {
              clickNav("nav_sim4");
              return true;
            }
            if (key === "5" || event.code === "Digit5" || event.code === "Numpad5") {
              clickNav("nav_sim5");
              return true;
            }
            if (key === "Escape" || event.code === "Escape") {
              clickNav("nav_exit");
              expandSidebar();
              return true;
            }
            return false;
          }
          function onParentKey(event) {
            if (event.metaKey || event.ctrlKey || event.altKey) return;
            const tag = (event.target && event.target.tagName) || "";
            const typing = tag === "TEXTAREA" || tag === "SELECT" || (tag === "INPUT" && event.target && event.target.type !== "checkbox");
            const always = event.key === "Escape" || event.code === "Escape" || event.key === "h" || event.key === "H";
            if (typing && !always) return;
            if (handleNav(event)) {
              event.preventDefault();
              return;
            }
            if (typing) return;
            const frame = visiblePlayer();
            if (!frame) return;
            const payload = {
              source: "quantart-keys",
              code: event.code,
              key: event.key,
            };
            try { frame.contentWindow.postMessage(payload, "*"); } catch (err) {}
            try {
              if (typeof frame.contentWindow.qaHandleKey === "function") {
                frame.contentWindow.qaHandleKey(payload);
              }
            } catch (err) {}
            if (event.code === "Space" || event.key === "ArrowRight" || event.key === "ArrowLeft") {
              event.preventDefault();
            }
          }
          if (parent.__qaVolNavHandler) {
            parent.removeEventListener("message", parent.__qaVolNavHandler);
          }
          parent.__qaVolNavHandler = function (event) {
            if (!event.data || event.data.source !== "quantart-nav") return;
            if (event.data.action === "toggle") clickNav("nav_toggle");
            if (event.data.action === "exit") {
              clickNav("nav_exit");
              expandSidebar();
            }
            if (event.data.action === "sim1") clickNav("nav_sim1");
            if (event.data.action === "sim2") clickNav("nav_sim2");
            if (event.data.action === "sim3") clickNav("nav_sim3");
            if (event.data.action === "sim4") clickNav("nav_sim4");
            if (event.data.action === "sim5") clickNav("nav_sim5");
          };
          parent.addEventListener("message", parent.__qaVolNavHandler);
          if (parent.__qaVolKeyHandler) {
            parent.document.removeEventListener("keydown", parent.__qaVolKeyHandler, true);
            parent.removeEventListener("keydown", parent.__qaVolKeyHandler, true);
          }
          parent.__qaVolKeyHandler = onParentKey;
          parent.document.addEventListener("keydown", onParentKey, true);
          parent.addEventListener("keydown", onParentKey, true);
          focusPlayer();
          setTimeout(focusPlayer, 250);
          setTimeout(focusPlayer, 800);
          setTimeout(focusPlayer, 1600);
        })();
        </script>
        """,
        height=0,
        width=0,
    )


def render_player(payload: dict, height: int, template: str = PLAYER_HTML) -> None:
    html = template.replace("__PAYLOAD__", payload_json(payload))
    components.html(html, height=height, scrolling=False)


def sidebar() -> None:
    st.sidebar.title("Controls")
    st.sidebar.checkbox(
        "Recording mode",
        key="recording",
        help="Hide the sidebar, header and notes. Use the keyboard during the take.",
    )
    st.sidebar.radio("Simulation", TAB_LABELS, key="simulation")
    st.sidebar.slider("Speed", min_value=0.25, max_value=3.0, step=0.25, key="speed")
    if st.session_state.simulation == TAB_LABELS[0]:
        st.sidebar.number_input("Seed, first chart", min_value=0, max_value=1_000_000, step=1, key="seed_what")
        st.sidebar.checkbox("Draw both stocks together", key="simultaneous")
    elif st.session_state.simulation == TAB_LABELS[1]:
        st.sidebar.caption("NVIDIA adjusted close, last two years. Rolling window: 20 days.")
    elif st.session_state.simulation == TAB_LABELS[2]:
        st.sidebar.selectbox("Stage", IV_STAGES, key="iv_stage")
    elif st.session_state.simulation == TAB_LABELS[3]:
        st.sidebar.selectbox("Stage", SMILE_STAGES, key="smile_stage")
        st.sidebar.selectbox("Highlighted point", SMILE_HIGHLIGHTS, key="smile_highlight")
    elif st.session_state.simulation == TAB_LABELS[4]:
        st.sidebar.selectbox("Stage", LIMITS_STAGES, key="limits_stage")
    if not st.session_state.recording:
        if st.session_state.simulation == TAB_LABELS[0]:
            st.sidebar.caption(
                "Space play/pause · R reset · arrows step · V reveal. "
                "H recording · 1 / 2 / 3 / 4 / 5 simulations · Esc exit recording. "
                "Filmed seed: 1386."
            )
        elif st.session_state.simulation == TAB_LABELS[1]:
            st.sidebar.caption(
                "Space play/pause · R reset · arrows slide one day · slider to scrub. "
                "H recording · 1 / 2 / 3 / 4 / 5 simulations · Esc exit recording."
            )
        elif st.session_state.simulation == TAB_LABELS[2]:
            st.sidebar.caption(
                "Right arrow next stage · Left previous · Space play/pause · R stage 1. "
                "H recording · 1 / 2 / 3 / 4 / 5 simulations · Esc exit recording."
            )
        elif st.session_state.simulation == TAB_LABELS[3]:
            st.sidebar.caption(
                "Right arrow next step · Left previous · Space play/pause · R start. "
                "Up / Down move the highlighted point. "
                "H recording · 1 / 2 / 3 / 4 / 5 simulations · Esc exit recording."
            )
        else:
            st.sidebar.caption(
                "Right arrow next stage · Left previous · Space play/pause · R start. "
                "H recording · 1 / 2 / 3 / 4 / 5 simulations · Esc exit recording."
            )


def nav_hotkeys() -> None:
    st.button("Toggle recording", key="nav_toggle", on_click=_toggle_recording)
    st.button("Exit recording", key="nav_exit", on_click=_exit_recording)
    st.button("Simulation 1", key="nav_sim1", on_click=_select_sim_1)
    st.button("Simulation 2", key="nav_sim2", on_click=_select_sim_2)
    st.button("Simulation 3", key="nav_sim3", on_click=_select_sim_3)
    st.button("Simulation 4", key="nav_sim4", on_click=_select_sim_4)
    st.button("Simulation 5", key="nav_sim5", on_click=_select_sim_5)


def main() -> None:
    _init_state()
    inject_css()
    nav_hotkeys()
    sidebar()
    if not st.session_state.recording:
        st.title("Volatility")
        if st.session_state.simulation == TAB_LABELS[4]:
            chapter = "Chapter 4"
        elif st.session_state.simulation == TAB_LABELS[3]:
            chapter = "Chapter 3"
        else:
            chapter = "Chapter 2"
        st.caption(chapter + " — QuantArt. Play runs inside the chart. Collapse the sidebar before recording.")
    recording = bool(st.session_state.recording)
    speed = float(st.session_state.speed)
    player_height = 700 if recording else 760
    if st.session_state.simulation == TAB_LABELS[0]:
        render_player(
            what_payload(
                seed=int(st.session_state.seed_what),
                simultaneous=bool(st.session_state.simultaneous),
                recording=recording,
                speed=speed,
            ),
            player_height,
        )
    elif st.session_state.simulation == TAB_LABELS[2]:
        stage_label = str(st.session_state.iv_stage)
        stage_number = IV_STAGES.index(stage_label) + 1 if stage_label in IV_STAGES else 1
        render_player(
            iv_payload(recording=recording, speed=speed, start_stage=stage_number),
            player_height,
            PLAYER_IV_HTML,
        )
    elif st.session_state.simulation == TAB_LABELS[3]:
        stage_label = str(st.session_state.smile_stage)
        stage_number = SMILE_STAGES.index(stage_label) + 1 if stage_label in SMILE_STAGES else 1
        highlight_label = str(st.session_state.smile_highlight)
        highlight_map = {
            "K = 100, T = 6 months": 7,
            "K = 80, T = 3 months": 0,
            "K = 110, T = 12 months": 13,
            "K = 90, T = 6 months": 6,
            "K = 120, T = 3 months": 4,
        }
        render_player(
            smile_payload(
                recording=recording,
                speed=speed,
                start_stage=stage_number,
                highlight=highlight_map.get(highlight_label, 7),
            ),
            player_height,
            PLAYER_SMILE_HTML,
        )
    elif st.session_state.simulation == TAB_LABELS[4]:
        stage_label = str(st.session_state.limits_stage)
        stage_number = LIMITS_STAGES.index(stage_label) + 1 if stage_label in LIMITS_STAGES else 1
        render_player(
            limits_payload(
                recording=recording,
                speed=speed,
                start_stage=stage_number,
            ),
            player_height,
            PLAYER_LIMITS_HTML,
        )
    else:
        try:
            payload = hist_payload(
                window=DEFAULT_WINDOW,
                recording=recording,
                speed=speed,
            )
        except MarketDataError as exc:
            st.error(str(exc))
            bind_keyboard()
            return
        render_player(payload, player_height + 20)
    bind_keyboard()


if __name__ == "__main__":
    main()
