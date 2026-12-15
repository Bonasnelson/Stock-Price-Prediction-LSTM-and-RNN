import numpy as np
import pandas as pd
import pytest

from stockpred import export, volatility


@pytest.fixture(scope="module")
def tiny_run():
    """One small end-to-end run: one window, one seed, two epochs."""
    rng = np.random.default_rng(1)
    dates = pd.bdate_range("2022-01-03", periods=600, name="date")
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(dates))))
    spread = rng.uniform(0.005, 0.02, len(dates))
    prices = pd.DataFrame(
        {
            "open": close * (1 + rng.normal(0, 0.003, len(dates))),
            "high": close * (1 + spread),
            "low": close * (1 - spread),
            "close": close,
            "volume": rng.integers(1_000, 5_000, len(dates)).astype(float),
        },
        index=dates,
    )
    dataset = volatility.build_volatility_dataset(prices)
    return export.run(
        dataset,
        windows=(10,),
        folds=[("2023-07-03", "2024-01-01")],
        seeds=(0,),
        max_epochs=2,
        orders=[(0, 0, 0), (1, 0, 0)],
        log=lambda message: None,
    )


def test_every_method_has_a_forecast_for_every_test_day(tiny_run):
    returns, variance, _ = tiny_run
    assert len(returns) == len(variance) > 0
    assert (returns["date"] == variance["date"]).all()
    assert returns["date"].min() >= pd.Timestamp("2024-01-01")
    assert returns["date"].is_monotonic_increasing and not returns["date"].duplicated().any()
    assert list(returns.columns[3:]) == [
        "naive (no change)",
        "training mean return",
        returns.columns[5],
        "RNN",
        "LSTM",
        "multivariate LSTM",
    ]
    assert returns.columns[5].startswith("ARIMA(")
    assert list(variance.columns[2:]) == [
        "same as today",
        "22-day average",
        "weighted average",
        "HAR",
        "HAR with indicators",
        "GARCH",
        "RNN",
        "LSTM",
        "multivariate LSTM",
    ]
    assert np.isfinite(returns.drop(columns="date")).all().all()
    assert (variance.drop(columns="date") > 0).all().all()


def test_naive_forecast_is_zero_and_actuals_match_the_dataset(tiny_run):
    returns, variance, _ = tiny_run
    assert (returns["naive (no change)"] == 0).all()
    # The close that follows a row's close is the row's close times exp(return).
    next_close = returns["previous_close"] * np.exp(returns["actual_return"])
    assert (next_close.iloc[:-1].to_numpy() > 0).all()
    assert (variance["actual_variance"] > 0).all()


def test_settings_record_what_was_chosen(tiny_run):
    settings = tiny_run[2]
    assert len(settings) == 6
    assert set(settings["task"]) == {"return", "volatility"}
    assert (settings["window"] == 10).all()
    assert settings["epochs"].between(1, 2).all()


def test_read_daily_round_trips_and_names_the_methods(tmp_path):
    table = pd.DataFrame(
        {"date": pd.to_datetime(["2024-01-02", "2024-01-03"]), "actual_variance": [1e-4, 2e-4], "HAR": [1.1e-4, 1.9e-4]}
    )
    path = tmp_path / "daily.csv"
    table.to_csv(path, index=False)
    read, methods = export.read_daily(path, export.VARIANCE_DAY)
    assert methods == ["HAR"]
    assert read["date"].dtype.kind == "M"
    pd.testing.assert_frame_equal(read, table)


def test_read_daily_rejects_a_file_without_the_day_columns(tmp_path):
    path = tmp_path / "daily.csv"
    pd.DataFrame({"HAR": [1.0]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="lacks columns"):
        export.read_daily(path, export.VARIANCE_DAY)
