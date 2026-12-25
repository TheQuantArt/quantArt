"""Checks for real NVIDIA prices and 20-day historical volatility."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from qa07.data import CACHE_PATH, MarketDataError, load_nvda_prices, read_cached_prices
from qa07.math import DEFAULT_WINDOW, nvidia_historical_volatility, nvidia_log_returns
from qa07.payload import hist_payload


def test_cached_nvidia_prices_are_real_and_ordered():
    frame = read_cached_prices()
    assert CACHE_PATH.exists()
    assert list(frame.columns) == ["Date", "Close"]
    assert len(frame) >= 21
    assert frame["Date"].is_monotonic_increasing
    assert frame["Close"].gt(0).all()
    span_days = (frame["Date"].iloc[-1] - frame["Date"].iloc[0]).days
    assert 700 <= span_days <= 760


def test_historical_volatility_matches_specified_formula():
    frame = read_cached_prices()
    prices = frame["Close"]
    log_returns = np.log(prices / prices.shift(1))
    expected = log_returns.rolling(20).std(ddof=1) * np.sqrt(252)
    computed = nvidia_historical_volatility(prices, window=20)
    pd.testing.assert_series_equal(nvidia_log_returns(prices), log_returns, check_names=False)
    pd.testing.assert_series_equal(computed, expected, check_names=False)
    assert computed.iloc[:20].isna().all()
    assert np.isfinite(computed.iloc[20])
    first_window = log_returns.iloc[1:21]
    manual = float(first_window.std(ddof=1) * math.sqrt(252))
    assert abs(float(computed.iloc[20]) - manual) < 1e-12
    pop = float(first_window.std(ddof=0) * math.sqrt(252))
    assert abs(float(computed.iloc[20]) - pop) > 1e-4


def test_first_window_covers_twenty_returns_and_twenty_one_prices():
    frame = read_cached_prices()
    prices = frame["Close"]
    window_prices = prices.iloc[0:21]
    assert len(window_prices) == 21
    returns = nvidia_log_returns(prices).iloc[1:21]
    assert len(returns) == 20
    assert returns.notna().all()


def test_load_prefers_local_cache_without_download(monkeypatch):
    def boom(*_args, **_kwargs):
        raise AssertionError("download should not run when the cache exists")

    monkeypatch.setattr("qa07.data.download_nvda_prices", boom)
    frame, source = load_nvda_prices()
    cached = read_cached_prices()
    pd.testing.assert_frame_equal(frame, cached)
    assert source == "local cache"


def test_download_failure_uses_cached_real_prices(monkeypatch, tmp_path):
    cache = tmp_path / "NVDA_2y.csv"
    read_cached_prices().assign(Date=lambda d: d["Date"].dt.strftime("%Y-%m-%d")).to_csv(cache, index=False)

    def fail_download():
        raise MarketDataError("offline")

    monkeypatch.setattr("qa07.data.CACHE_PATH", cache)
    monkeypatch.setattr("qa07.data.download_nvda_prices", fail_download)
    frame, source = load_nvda_prices(force_download=True)
    assert source == "local cache"
    assert len(frame) == len(read_cached_prices())
    assert float(frame["Close"].iloc[0]) == pytest.approx(float(read_cached_prices()["Close"].iloc[0]))


def test_download_failure_without_cache_raises_and_never_simulates(monkeypatch, tmp_path):
    missing = tmp_path / "missing.csv"

    def fail_download():
        raise MarketDataError("offline")

    monkeypatch.setattr("qa07.data.CACHE_PATH", missing)
    monkeypatch.setattr("qa07.data.download_nvda_prices", fail_download)
    with pytest.raises(MarketDataError, match="no local cache"):
        load_nvda_prices(force_download=True)
    assert not missing.exists()


def test_hist_payload_uses_cached_nvidia_prices():
    payload = hist_payload(window=DEFAULT_WINDOW)
    cached = read_cached_prices()
    assert payload["mode"] == "hist"
    assert payload["window"] == 20
    assert payload["durationMs"] == 20000
    assert len(payload["prices"]) == len(cached)
    assert payload["dates"][0] == cached["Date"].iloc[0].strftime("%Y-%m-%d")
    assert payload["dates"][-1] == cached["Date"].iloc[-1].strftime("%Y-%m-%d")
    assert payload["prices"][0] == pytest.approx(float(cached["Close"].iloc[0]), rel=0, abs=1e-6)
    assert payload["histVol"][19] is None
    assert payload["histVol"][20] is not None
    assert payload["volMin"] == 0.0
    assert "Yahoo Finance" in payload["source"]
    assert payload["xTickLabels"]
