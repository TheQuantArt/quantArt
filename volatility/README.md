# Volatility

Interactive charts for chapters 2, 3 and 4 of the QuantArt episode on **volatility**.
Built with Streamlit, NumPy and Pandas, in the same white theme as the earlier
episodes.

The five visualizations are independent. Choose one in the sidebar. Each animation
runs in the browser, so the picture stays still between frames. Collapse the
sidebar and turn on **Recording mode** before a take.

## Install and run

From this folder:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The app opens in the browser, usually at `http://localhost:8501`.

## What each tab shows

| Simulation | On screen |
|-----|-----------|
| **What is volatility?** | Two stocks start at \$100 and finish at \$110. Stock A is drawn first, then stock B. Both have a 10% annual return. Volatility stays hidden until you reveal it. |
| **Historical volatility** | Real NVIDIA adjusted closes over the last two years. A translucent 20-day window slides forward one trading day at a time. The lower chart draws the annualized 20-day historical volatility. |
| **Implied Volatility** | Black-Scholes call price, inversion, Vega and three Newton-Raphson steps. Each stage waits for the right arrow. |
| **Volatility Smile & Skew** | Illustrative implied volatilities across strikes and maturities, from a flat Black-Scholes line to a skew, a smile and a surface. |
| **The Limits of Black-Scholes** | Two stock paths with the same start and finish. One survives a down-and-out barrier, the other does not. The one-year skew then shows two implied volatilities. |

Filmed seed: **1386** for the two stocks. Historical volatility uses cached NVIDIA prices.

The first successful download is stored in `data_cache/NVDA_2y.csv`. Later runs reuse that file, so the animation stays identical and the app can run offline. If a download fails, the app uses the cache or shows an error. It never substitutes simulated prices.

## Recording controls

| Control | Action |
|---------|--------|
| Play / Pause, or Space | Start or freeze the animation |
| Reset, or R | Return to the first frame |
| Replay | Reset and play |
| Previous / Next, or arrow keys | Jump to the previous or next stage |
| Reveal volatility, or V | Show the hidden volatility numbers on the first chart |
| H | Turn recording mode and the sidebar on or off |
| 1 | Open What is volatility? |
| 2 | Open Historical volatility |
| 3 | Open Implied Volatility |
| 4 | Open Volatility Smile & Skew |
| 5 | Open The Limits of Black-Scholes |
| Right / Left, on the implied-volatility chart | Play the next stage, or return to the previous one |
| Escape | Leave recording mode and restore the sidebar |

The two stocks are conditioned paths: same start, same finish, target sample
volatilities. They are not unrestricted GBM simulations.

## Checks

```bash
pytest -q
```

## Project layout

```
app.py              # Streamlit entry point
qa07/math.py        # Conditioned paths and historical volatility
qa07/implied.py     # Black-Scholes, Vega, Newton-Raphson
qa07/data.py        # NVIDIA download and local cache
qa07/payload.py     # Data sent to the player
qa07/player.html    # Client-side animation
qa07/player_iv.html # Implied-volatility stages
qa07/smile.py       # Illustrative smile, skew and surface
qa07/player_smile.html # Smile and skew stages
qa07/barrier.py     # Down-and-out paths and payoffs
qa07/player_limits.html # Limits of Black-Scholes stages
data_cache/         # Cached NVIDIA prices
tests/
requirements.txt
```
