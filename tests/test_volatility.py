import numpy as np
import pandas as pd
import pytest
from arch import arch_model

from stockpred import volatility
from stockpred.windows import split_windows

START, END = "2023-10-02", "2024-03-01"


@pytest.fixture
def dataset(prices):
    return volatility.build_volatility_dataset(prices)


def change_after(prices: pd.DataFrame, date: str) -> pd.DataFrame:
    """A copy with much wilder price ranges from ``date`` on."""
    changed = prices.copy()
    later = changed.index >= date
    changed.loc[later, "high"] *= 1.2
    changed.loc[later, "low"] *= 0.8
    changed.loc[later, "close"] *= 1.05
    return changed


def test_daily_variance_matches_hand_calculation():
    prices = pd.DataFrame(
        {"open": [100.0, 102.0], "high": [101.0, 104.0], "low": [99.0, 101.0], "close": [100.0, 103.0]}
    )
    expected = (
        np.log(102 / 100) ** 2
        + 0.5 * np.log(104 / 101) ** 2
        - (2 * np.log(2) - 1) * np.log(103 / 102) ** 2
    )
    variance = volatility.daily_variance(prices)
    assert np.isnan(variance.iloc[0])
    assert variance.iloc[1] == pytest.approx(expected)


def test_day_without_movement_stays_positive():
    flat = pd.DataFrame({name: [50.0, 50.0] for name in ("open", "high", "low", "close")})
    assert volatility.daily_variance(flat).iloc[1] == volatility.FLOOR


def test_target_is_the_next_days_variance(dataset, prices):
    variance = volatility.daily_variance(prices)
    row = dataset.iloc[10]
    assert row["variance"] == pytest.approx(variance[row.name])
    assert row["target_variance"] == pytest.approx(variance[row["target_date"]])
    assert row["target_log_variance"] == pytest.approx(np.log(variance[row["target_date"]]))


def test_dataset_values_do_not_use_later_days(prices):
    cut = prices.index[400]
    before = volatility.build_volatility_dataset(prices)
    after = volatility.build_volatility_dataset(change_after(prices, cut))
    inputs = [c for c in before.columns if not c.startswith("target")]
    pd.testing.assert_frame_equal(before.loc[before.index < cut, inputs], after.loc[after.index < cut, inputs])


@pytest.mark.parametrize(
    "name",
    ["same as today", "22-day average", "weighted average", "HAR", "HAR with indicators", "GARCH"],
)
def test_forecasts_do_not_use_later_days(prices, dataset, name):
    cut = prices.index[520]
    changed = volatility.build_volatility_dataset(change_after(prices, cut))
    before = volatility.comparison_forecasts(dataset, START, END)[name]
    after = volatility.comparison_forecasts(changed, START, END)[name]
    rows = dataset[(dataset["target_date"] >= START) & (dataset["target_date"] < END)]
    earlier = rows.index < cut
    assert earlier.any() and not earlier.all()
    np.testing.assert_allclose(before[earlier], after[earlier])
    assert not np.allclose(before[~earlier], after[~earlier])


def test_linear_forecast_recovers_an_exact_relationship(dataset):
    exact = dataset.copy()
    exact["target_log_variance"] = 0.5 + 2.0 * exact["rsi_14"] - exact["volume_ratio"]
    exact["target_variance"] = np.exp(exact["target_log_variance"])
    columns = ["rsi_14", "volume_ratio"]
    rows = exact[(exact["target_date"] >= START) & (exact["target_date"] < END)]
    forecast = volatility.linear_forecast(exact, columns, START, END)
    np.testing.assert_allclose(forecast, rows["target_variance"], rtol=1e-6)


def test_garch_recursion_matches_the_library(dataset):
    forecast = volatility.garch_forecast(dataset, START, END)

    def model(values):
        return arch_model(values, mean="Constant", vol="GARCH", p=1, q=1, rescale=False)

    returns = 100 * dataset["log_return"].to_numpy()
    params = model(returns[dataset.index < START]).fit(disp="off").params
    # The library's variance for a day is what we forecast the evening before.
    library = model(returns).fix(params).conditional_volatility ** 2
    is_eval = (dataset["target_date"] >= START) & (dataset["target_date"] < END)
    days = np.flatnonzero(is_eval)
    # Equal up to the one calibration factor.
    ratio = forecast / library[days + 1]
    np.testing.assert_allclose(ratio, ratio[0], rtol=1e-4)


def test_calibration_minimises_qlike():
    actual = np.array([1.0, 2.0, 6.0])
    forecast = np.array([1.0, 1.0, 1.0])
    factor = volatility.calibration(actual, forecast)
    assert factor == pytest.approx(3.0)
    best = volatility.qlike(actual, factor * forecast).mean()
    assert best < volatility.qlike(actual, 0.9 * factor * forecast).mean()
    assert best < volatility.qlike(actual, 1.1 * factor * forecast).mean()


def test_qlike_is_zero_when_exact_and_harsher_on_low_forecasts():
    assert volatility.qlike(2.0, 2.0) == pytest.approx(0.0)
    assert volatility.qlike(2.0, 1.0) > volatility.qlike(2.0, 4.0)


@pytest.mark.parametrize("bad", [0.0, -1.0, np.nan])
def test_qlike_rejects_forecasts_that_are_not_positive(bad):
    with pytest.raises(ValueError):
        volatility.qlike(1.0, bad)


def test_split_uses_log_variance_scaled_on_training_days(dataset):
    split = split_windows(dataset, ["log_variance"], START, END, 10, task="volatility")
    training = dataset.loc[dataset["target_date"] < START, "target_log_variance"]
    assert split.target_scaler.mean == pytest.approx(training.mean())
    np.testing.assert_allclose(
        split.target_scaler.inverse(split.y_eval),
        split.eval_rows["target_log_variance"],
        rtol=1e-5,
    )


def test_network_forecasts_are_calibrated_on_training_days(dataset):
    split = split_windows(dataset, ["log_variance"], START, END, 10, task="volatility")

    class Constant:
        def predict(self, x, verbose=0):
            return np.zeros((len(x), 1))

    forecasts = volatility.network_forecasts(split, [Constant(), Constant()])
    assert forecasts.shape == (len(split.eval_rows), 2)
    # A constant forecast calibrated this way equals the mean training variance.
    np.testing.assert_allclose(forecasts, split.train_rows["target_variance"].mean())


def test_summary_compares_with_the_reference(dataset):
    rows = dataset.iloc[-60:]
    actual = rows["target_variance"].to_numpy()
    summary = volatility.summarise_volatility(rows, actual, reference=2 * actual)
    assert summary["qlike"] == pytest.approx(0.0)
    assert summary["volatility_error_points"] == pytest.approx(0.0)
    assert summary["qlike_vs_reference_high"] < 0
    assert summary["days"] == 60
