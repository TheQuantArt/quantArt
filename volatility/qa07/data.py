"""Real NVIDIA prices for the historical-volatility chart.

The first successful download is written to ``data_cache/NVDA_2y.csv``.
Later runs reuse that file so a recording stays identical and the app
works offline. Simulated prices are never substituted.
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / "data_cache"
CACHE_PATH = CACHE_DIR / "NVDA_2y.csv"
TICKER = "NVDA"
PERIOD = "2y"


class MarketDataError(RuntimeError):
    """Raised when neither a download nor a local cache can provide real prices."""


def _clean_prices(frame: pd.DataFrame) -> pd.DataFrame:
    table = frame.copy()
    if "Date" not in table.columns or "Close" not in table.columns:
        raise MarketDataError("Price table must contain Date and Close.")
    table["Date"] = pd.to_datetime(table["Date"])
    table["Close"] = pd.to_numeric(table["Close"], errors="coerce")
    table = table.dropna(subset=["Date", "Close"])
    table = table.loc[table["Close"] > 0.0]
    table = table.sort_values("Date").drop_duplicates(subset=["Date"], keep="last")
    table = table.reset_index(drop=True)
    if len(table) < 21:
        raise MarketDataError("Need at least 21 NVIDIA prices for a 20-day window.")
    return table[["Date", "Close"]]


def read_cached_prices(path: Path = CACHE_PATH) -> pd.DataFrame:
    if not path.exists():
        raise MarketDataError(f"No cached NVIDIA prices at {path.name}.")
    return _clean_prices(pd.read_csv(path))


def _prices_from_download(raw: pd.DataFrame) -> pd.DataFrame:
    if raw is None or len(raw) == 0:
        raise MarketDataError("The NVIDIA download came back empty.")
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
        raise MarketDataError("The NVIDIA download has no adjusted close.")
    close = data["Close"]
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]
    table = close.rename("Close").reset_index()
    table.columns = ["Date", "Close"]
    return _clean_prices(table)


def download_nvda_prices() -> pd.DataFrame:
    try:
        import yfinance as yf
    except ModuleNotFoundError as exc:
        raise MarketDataError("yfinance is not installed.") from exc
    try:
        raw = yf.download(
            TICKER,
            period=PERIOD,
            auto_adjust=True,
            progress=False,
            threads=False,
            timeout=30,
        )
    except Exception as exc:
        raise MarketDataError(f"NVIDIA download failed: {exc}") from exc
    return _prices_from_download(raw)


def write_cached_prices(frame: pd.DataFrame, path: Path = CACHE_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    stored = frame.copy()
    stored["Date"] = pd.to_datetime(stored["Date"]).dt.strftime("%Y-%m-%d")
    stored.to_csv(path, index=False)


def load_nvda_prices(force_download: bool = False) -> Tuple[pd.DataFrame, str]:
    """
    Return real NVIDIA adjusted closes and a short source label.

    Cached data is preferred so repeated recordings stay identical.
    A download is attempted only when the cache is missing, or when
    ``force_download`` is true. Failure never falls back to simulated prices.
    """
    if not force_download and CACHE_PATH.exists():
        return read_cached_prices(), "local cache"

    try:
        frame = download_nvda_prices()
    except Exception as exc:
        if CACHE_PATH.exists():
            return read_cached_prices(), "local cache"
        raise MarketDataError(
            "Could not download NVIDIA prices and no local cache is available."
        ) from exc

    write_cached_prices(frame)
    return frame, "Yahoo Finance"
