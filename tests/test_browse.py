import numpy as np
import pandas as pd
import pytest

from stockpred import browse


def daily_returns_table() -> pd.DataFrame:
    dates = pd.bdate_range("2024-01-02", periods=10, name="date")
    previous = np.linspace(100, 109, 10)
    actual = np.linspace(-0.02, 0.02, 10)
    return pd.DataFrame(
        {
            "date": dates,
            "previous_close": previous,
            "actual_return": actual,
            "naive (no change)": np.zeros(10),
            "LSTM": np.full(10, 0.001),
        }
    )


def test_indicators_use_only_the_past(prices):
    full = browse.indicator_frame(prices)
    early = browse.indicator_frame(prices.iloc[:300])
    pd.testing.assert_frame_equal(full.iloc[:300], early)


def test_indicators_have_the_columns_the_charts_need(prices):
    frame = browse.indicator_frame(prices)
    expected = {"close", "sma_10", "sma_50", "bollinger_upper", "bollinger_lower", "rsi_14", "macd", "macd_signal", "volume"}
    assert expected <= set(frame.columns)
    assert (frame["bollinger_upper"].dropna() >= frame["bollinger_lower"].dropna()).all()


def test_actual_price_follows_from_the_actual_return():
    table = daily_returns_table()
    long = browse.predicted_prices(table, ["naive (no change)"], "2024-01-01", "2024-12-31")
    actual = long[long["series"] == browse.ACTUAL_PRICE]["price"].to_numpy()
    np.testing.assert_allclose(actual, table["previous_close"] * np.exp(table["actual_return"]))


def test_a_zero_return_forecast_is_the_previous_close():
    table = daily_returns_table()
    long = browse.predicted_prices(table, ["naive (no change)"], "2024-01-01", "2024-12-31")
    naive = long[long["series"] == "naive (no change)"]["price"].to_numpy()
    np.testing.assert_allclose(naive, table["previous_close"])


def test_the_date_range_limits_every_series():
    table = daily_returns_table()
    long = browse.predicted_prices(table, ["LSTM"], "2024-01-04", "2024-01-08")
    assert long["date"].min() == pd.Timestamp("2024-01-04")
    assert long["date"].max() == pd.Timestamp("2024-01-08")
    assert long.groupby("series").size().nunique() == 1


def test_volatility_is_shown_in_percent():
    table = pd.DataFrame(
        {
            "date": pd.bdate_range("2024-01-02", periods=3),
            "actual_variance": [0.0001, 0.0004, 0.0009],
            "HAR": [0.0001, 0.0001, 0.0001],
        }
    )
    long = browse.forecast_volatility(table, ["HAR"], "2024-01-01", "2024-12-31")
    actual = long[long["series"] == browse.ACTUAL_VOLATILITY]["volatility"].to_numpy()
    np.testing.assert_allclose(actual, [1.0, 2.0, 3.0])
    np.testing.assert_allclose(long[long["series"] == "HAR"]["volatility"], [1.0, 1.0, 1.0])


def results(low, high) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "model": [browse.NAIVE, "LSTM"],
            "mae_vs_naive": [0.0, (low + high) / 2],
            "mae_vs_naive_low": [0.0, low],
            "mae_vs_naive_high": [0.0, high],
        }
    )


def test_the_naive_row_never_counts_as_beating_itself():
    assert browse.beating_naive(results(-1, 1)) == []


def test_an_interval_that_includes_zero_is_not_a_win():
    assert browse.beating_naive(results(-0.2, 0.1)) == []
    assert "No model beats" in browse.verdict(results(-0.2, 0.1))


def test_an_interval_below_zero_is_a_win():
    assert browse.beating_naive(results(-0.2, -0.1)) == ["LSTM"]
    assert "LSTM" in browse.verdict(results(-0.2, -0.1))


@pytest.mark.parametrize("high, expected", [(0.1, []), (-0.1, ["HAR with indicators"])])
def test_beating_har_needs_an_interval_below_zero(high, expected):
    table = pd.DataFrame(
        {
            "model": ["HAR", "HAR with indicators"],
            "qlike_vs_reference_high": [0.0, high],
        }
    )
    assert browse.beating_har(table) == expected
