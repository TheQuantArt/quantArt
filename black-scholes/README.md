# Black–Scholes

Interactive charts for the QuantArt episode **Black–Scholes — How Mathematics Prices Options**. Built with Streamlit, Plotly and NumPy, in the same white theme as the random-walk and ABM/GBM episodes.

Press **Play** or **Replay** on a tab to run that animation. **Step back** and **Step forward** hold a single frame. Collapse the sidebar and turn on **Presentation mode** for a cleaner recording. The camera icon on a chart saves a PNG.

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

| Tab | On screen |
|-----|-----------|
| **Expected price** | One chart. Faint paths, the average across the selected paths in thick blue, and \(S_0 e^{\mu t}\) in dashed gold. The slider runs from 1 to 2,000 nested paths. At most 50 paths are drawn; the average uses all of them. |
| **Discount under P** | The same paths. Discounting the real-world expectation at 5% does not return the share price. |
| **Discount under Q** | The same Brownian draws with drift \(r\). Discounting the expectation returns \(S_0\). Play this tab on its own so the result stays off the P tab. |
| **Exercise probability** | The standard normal density, the right tail beyond \(-\mathrm{d}_2\), then its reflection to the left of \(+\mathrm{d}_2\). |
| **Stock-weighted term** | The density shifted by \(a=\sigma\sqrt{T}\), then the change of variables that moves the cutoff to \(-\mathrm{d}_1\). |
| **Call price** | Five inputs, the call price, \(\mathrm{d}_1\), \(\mathrm{d}_2\), the value before expiry, and the payoff at expiry. Each **Play** button runs one chapter example from the baseline. |

The filmed stock-path preset is \(S_0=100\), \(\mu=8\%\), \(\sigma=20\%\), one year, 252 steps, 10,000 paths, seed **606**. Changing \(\mu\), \(\sigma\) or \(S_0\) reuses those Brownian draws. **New simulation**, or a new seed, draws again. **Filmed preset** restores the original draw.

The call example starts at \(S_0=127\), \(K=100\), \(\sigma=20\%\), \(T=1\), \(r=5\%\). **Reset example** restores all five inputs. The price does not use \(\mu\).

## Checks

With the virtual environment activated:

```bash
python3 quantart06_math.py --check
pytest -q
```

## Project layout

```
app.py                 # Streamlit entry point
qa06/math.py           # GBM, normal CDF, Black–Scholes
qa06/frames.py         # Animation storyboards
qa06/plots.py          # Plotly figures
quantart06_math.py     # Numerical checks
tests/
requirements.txt
```
