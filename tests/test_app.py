"""Smoke tests: the app runs against synthetic files and shows what it should."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from stockpred import browse, data, export


def page(name):
    from stockpred import views

    getattr(views, name)()


def results_files(folder: Path, with_daily: bool) -> None:
    """Small stand-ins for the files in results/."""
    columns = {
        "mae_return": 0.01,
        "direction_accuracy": 0.5,
        "mae_vs_naive": -0.0001,
        "mae_vs_naive_low": -0.001,
        "mae_vs_naive_high": 0.001,
    }
    for name, models in {
        "baselines.csv": [browse.NAIVE, "training mean return"],
        "rnn.csv": ["RNN"],
        "lstm.csv": ["LSTM"],
        "lstm_multivariate.csv": ["multivariate LSTM"],
    }.items():
        pd.DataFrame([{"model": model, **columns} for model in models]).to_csv(folder / name, index=False)
    pd.DataFrame(
        [
            {
                "model": model,
                "qlike": 0.5,
                "qlike_vs_reference": 0.0,
                "qlike_vs_reference_low": -0.01,
                "qlike_vs_reference_high": 0.01,
                "days": 100,
            }
            for model in ["HAR", "HAR with indicators"]
        ]
    ).to_csv(folder / browse.VOLATILITY_RESULT_FILE, index=False)
    if not with_daily:
        return
    dates = pd.bdate_range("2024-01-02", periods=60, name="date")
    rng = np.random.default_rng(0)
    returns = pd.DataFrame(
        {
            "date": dates,
            "previous_close": 100 + rng.normal(0, 1, 60),
            "actual_return": rng.normal(0, 0.01, 60),
            browse.NAIVE: 0.0,
            "multivariate LSTM": 0.001,
        }
    )
    variance = pd.DataFrame(
        {
            "date": dates,
            "actual_variance": rng.uniform(1e-4, 4e-4, 60),
            "HAR": 2e-4,
            "HAR with indicators": 2.5e-4,
        }
    )
    returns.to_csv(folder / export.RETURNS_FILE, index=False)
    variance.to_csv(folder / export.VARIANCE_FILE, index=False)


def start(monkeypatch, tmp_path, prices, page_name="prices_page", with_daily=True) -> AppTest:
    results_files(tmp_path, with_daily)
    monkeypatch.setattr(export, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(data, "load_prices", lambda: prices)
    st.cache_data.clear()
    return AppTest.from_function(page, args=(page_name,), default_timeout=60).run()


def text_of(app: AppTest) -> str:
    return " ".join(element.value for element in [*app.markdown, *app.caption, *app.info, *app.title])


def test_prices_page_shows_the_indicators(monkeypatch, tmp_path, prices):
    app = start(monkeypatch, tmp_path, prices)
    assert not app.exception
    assert "Prices and indicators" in text_of(app)
    assert len(app.get("vega_lite_chart")) == 4  # price, RSI, MACD, volume
    assert "not advice" in text_of(app)


def test_return_page_states_that_nothing_beats_naive(monkeypatch, tmp_path, prices):
    app = start(monkeypatch, tmp_path, prices, page_name="returns_page")
    assert not app.exception
    assert "No model beats the naive forecast" in text_of(app)
    assert len(app.get("vega_lite_chart")) == 1


def test_return_page_without_the_saved_forecasts_says_how_to_make_them(monkeypatch, tmp_path, prices):
    app = start(monkeypatch, tmp_path, prices, with_daily=False, page_name="returns_page")
    assert not app.exception
    assert "python -m stockpred.export" in text_of(app)
    assert len(app.get("vega_lite_chart")) == 0


def test_volatility_page_draws_the_forecasts(monkeypatch, tmp_path, prices):
    app = start(monkeypatch, tmp_path, prices, page_name="volatility_page")
    assert not app.exception
    assert len(app.get("vega_lite_chart")) == 1
    assert "QLIKE" in text_of(app)


def test_the_entry_file_opens_on_the_prices_page(monkeypatch, tmp_path, prices):
    results_files(tmp_path, True)
    monkeypatch.setattr(export, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(data, "load_prices", lambda: prices)
    st.cache_data.clear()
    entry = Path(__file__).resolve().parents[1] / "app" / "main.py"
    app = AppTest.from_file(str(entry), default_timeout=60).run()
    assert not app.exception
    assert "Prices and indicators" in text_of(app)
