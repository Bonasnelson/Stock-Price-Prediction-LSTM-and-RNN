"""Tables behind the Streamlit app: indicators, forecast prices and forecast volatility.

Pure pandas, so they are tested without a browser. ``app/main.py`` only draws them.
"""

import numpy as np
import pandas as pd

from stockpred import evaluate, features

RETURN_RESULT_FILES = ["baselines.csv", "rnn.csv", "lstm.csv", "lstm_multivariate.csv"]
VOLATILITY_RESULT_FILE = "volatility.csv"
ACTUAL_PRICE = "Actual next close"
ACTUAL_VOLATILITY = "Actual (estimate)"
NAIVE = "naive (no change)"


def indicator_frame(prices: pd.DataFrame) -> pd.DataFrame:
    """Close, the overlays and the indicator panels, one row per trading day."""
    close = prices["close"]
    upper, lower = features.bollinger(close)
    macd_line, macd_signal = features.macd(close)
    return pd.DataFrame(
        {
            "close": close,
            "sma_10": features.sma(close, 10),
            "sma_50": features.sma(close, 50),
            "bollinger_upper": upper,
            "bollinger_lower": lower,
            "rsi_14": features.rsi(close),
            "macd": macd_line,
            "macd_signal": macd_signal,
            "volume": prices["volume"],
        }
    )


def _between(table: pd.DataFrame, start, end) -> pd.DataFrame:
    return table[(table["date"] >= pd.Timestamp(start)) & (table["date"] <= pd.Timestamp(end))]


def predicted_prices(table: pd.DataFrame, methods: list[str], start, end) -> pd.DataFrame:
    """Long table (date, series, price): the actual next close and each method's forecast of it."""
    rows = _between(table, start, end)
    actual = rows["previous_close"] * np.exp(rows["actual_return"])
    parts = [pd.DataFrame({"date": rows["date"], "series": ACTUAL_PRICE, "price": actual})]
    for method in methods:
        price = evaluate.price_from_return(rows["previous_close"], rows[method])
        parts.append(pd.DataFrame({"date": rows["date"], "series": method, "price": price}))
    return pd.concat(parts, ignore_index=True)


def forecast_volatility(table: pd.DataFrame, methods: list[str], start, end) -> pd.DataFrame:
    """Long table (date, series, volatility): daily volatility in percent, from each variance."""
    rows = _between(table, start, end)
    parts = [
        pd.DataFrame(
            {"date": rows["date"], "series": ACTUAL_VOLATILITY, "volatility": 100 * np.sqrt(rows["actual_variance"])}
        )
    ]
    for method in methods:
        parts.append(
            pd.DataFrame(
                {"date": rows["date"], "series": method, "volatility": 100 * np.sqrt(rows[method])}
            )
        )
    return pd.concat(parts, ignore_index=True)


def read_return_results(results_dir) -> pd.DataFrame:
    """The return-forecast results of notebooks 03 to 06, one row per model."""
    tables = [pd.read_csv(f"{results_dir}/{name}") for name in RETURN_RESULT_FILES]
    return pd.concat(tables, ignore_index=True)


def beating_naive(results: pd.DataFrame) -> list[str]:
    """Models whose error is below the naive forecast's with an interval that excludes zero."""
    others = results[results["model"] != NAIVE]
    return others.loc[others["mae_vs_naive_high"] < 0, "model"].tolist()


def beating_har(results: pd.DataFrame) -> list[str]:
    """Volatility methods whose QLIKE is below HAR's with an interval that excludes zero."""
    others = results[results["model"] != "HAR"]
    return others.loc[others["qlike_vs_reference_high"] < 0, "model"].tolist()


def verdict(results: pd.DataFrame) -> str:
    """One plain sentence on whether any return forecast beats 'no change'."""
    winners = beating_naive(results)
    if not winners:
        return (
            "No model beats the naive forecast (tomorrow's close equals today's) "
            "by more than the noise: no interval for the error difference lies below zero."
        )
    return "Better than the naive forecast, with an interval that excludes zero: " + ", ".join(winners) + "."
