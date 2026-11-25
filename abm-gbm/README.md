# From Brownian Motion to Stock Prices

Interactive charts for the QuantArt episode on **arithmetic Brownian motion**
and **geometric Brownian motion**. Built with Streamlit, Plotly and NumPy, in
the same white theme as the random-walk episode.

The app is meant for a live recording. Charts and formulas stay large. The
sidebar holds the sliders and can be collapsed for a clean frame.

## Install and run

From this folder:

```bash
pip install -r requirements.txt
streamlit run app.py
```

Python 3.11 or newer is recommended. A virtual environment works the same way:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The app opens in the browser, usually at `http://localhost:8501`.

## What each tab shows

| Tab | On screen |
|-----|-----------|
| **Brownian vs markets** | One standard Brownian path beside NVIDIA or the S&P 500. Pick the ticker and the period. Rebase to 100 for a fair picture. Hide the titles for a guessing game. |
| **Building ABM** | Four stages: \(B(t)\), then \(S_0+B(t)\), then \(S_0+\sigma B(t)\), then \(S_0+\mu t+\sigma B(t)\). |
| **Limits of ABM** | Many arithmetic paths, a red line at zero, and a count of paths that go negative on the time grid. |
| **Geometric BM** | The SDE and the exact solution. Every path stays positive. |
| **ABM vs GBM** | The same Brownian paths in both models, with matching colors. |

ABM on the last tab uses the dollar drift \(\mu S_0\) and the dollar volatility \(\sigma S_0\). GBM uses

\[
S(t)=S_0\exp\left(\left(\mu-\tfrac12\sigma^2\right)t+\sigma B(t)\right).
\]

\(\mu\) and \(\sigma\) there are annualized proportions. A slider at 8% is `0.08` in the formula.

## Random paths while filming

Brownian motion is built from independent standard normals:

\[
dB=\sqrt{\Delta t}\,Z,\qquad Z\sim N(0,1),
\]

and \(B\) is their cumulative sum, starting at 0. ABM and GBM are the closed forms. GBM is not stepped with Euler, so the discretization cannot create a negative price.

Drift, volatility and \(S_0\) do **not** draw new random numbers. The horizon slider keeps the same Gaussians and rescales them with the new \(\Delta t\). Press **New simulation** (or change the seed) for a fresh set of paths. On the last tab, **New Brownian paths** does the same thing.

## Market data

Historical prices come from Yahoo Finance through `yfinance` (adjusted close). The first successful download is saved in `data_cache/`, so the next run works offline. **Download again** refreshes that file. If the download fails and there is no saved file, the chart stays empty and you can upload a CSV with `Date` and `Close` columns. The app does not invent prices.

A few series can also ship in `sample_data/`. Those files are used when the cache is empty and the network is down.

**Rebase to 100** indexes the market series to 100 and shifts the Brownian path to 100, stretching it so the daily moves have the same size. The subtitle says so when the titles are on. The shape is still standard Brownian motion.

## Presets

Each tab has one or two buttons that restore a filmed setting:

- **Guessing game** — NVIDIA, rebased, titles hidden.
- **Crosses zero** — high absolute volatility, long horizon.
- **Stays positive** — a calm arithmetic market.
- **Equity fan** and **Wild but positive** — geometric paths.
- **ABM crosses zero** — the same shocks, with arithmetic paths going negative and geometric paths staying positive.

## Export

Hover a chart and use the camera icon to save a PNG.

## Tests

```bash
pytest -q
```

The tests check that Brownian motion starts at 0, both models start at \(S_0\), GBM stays positive, the closed forms match the formulas, the filmed presets behave as intended, and the same seed repeats.

## Filming notes

1. Collapse the sidebar when the chart should fill the frame. Turn on **Presentation mode** for a taller chart and fewer notes.
2. For the guessing game, press **Guessing game**, then **Show chart titles** when you want the reveal. Blue is simulated, teal is historical.
3. Build ABM one stage button at a time. The gold dashed line is the expected path.
4. Open **Limits of ABM** on **Crosses zero**. The red band is every price below zero. Nothing is clipped.
5. On the last tab, leave **Independent vertical scales** off so both charts share a zero line. Press **ABM crosses zero**, then **New Brownian paths** if you want another draw.
6. Say the seed out loud if you want to reproduce the take. The default seed is 42.

## Project layout

```
app.py             # Streamlit entry point
simulations.py     # Brownian motion, ABM, GBM
tests/             # Closed forms, presets, reproducibility
requirements.txt
README.md
```
