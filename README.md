# QuantArt

Educational demonstrations for the QuantArt series.

| Episode | Folder |
|---------|--------|
| From Random Walk to Brownian Motion | [`random-walk-brownian`](random-walk-brownian/) |
| From Brownian Motion to Stock Prices — ABM & GBM | [`abm-gbm`](abm-gbm/) |
| Black–Scholes — How Mathematics Prices Options | [`black-scholes`](black-scholes/) |

Each folder is a separate Streamlit app. Open the README in that folder for the full install and run instructions.

```bash
git clone https://github.com/TheQuantArt/quantArt.git
cd quantArt/black-scholes
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Use `quantArt/random-walk-brownian` or `quantArt/abm-gbm` for the earlier episodes.
