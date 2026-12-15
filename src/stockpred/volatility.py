"""Daily variance estimates, comparison forecasts and the QLIKE score.

The forecast for a row is always the variance of the next trading day, using
only what is known at that row's close.
"""

import numpy as np
import pandas as pd
from arch import arch_model

from stockpred.evaluate import block_bootstrap_interval
from stockpred.features import FEATURE_COLUMNS, build_dataset
from stockpred.windows import Split

# Guards the logarithm against a day with no price movement at all.
FLOOR = 1e-8
EWMA_DECAY = 0.94  # the usual RiskMetrics value for daily data
HAR_COLUMNS = ["log_variance", "log_variance_week", "log_variance_month"]


def daily_variance(prices: pd.DataFrame) -> pd.Series:
    """Squared overnight return plus the Garman-Klass estimate for the trading day.

    Uses open, high, low and close, so it is far less noisy than the squared
    daily return. The first day has no previous close and is left empty.
    """
    overnight = np.log(prices["open"] / prices["close"].shift())
    high_low = np.log(prices["high"] / prices["low"])
    close_open = np.log(prices["close"] / prices["open"])
    intraday = 0.5 * high_low**2 - (2 * np.log(2) - 1) * close_open**2
    return (overnight**2 + intraday).clip(lower=FLOOR)


def build_volatility_dataset(prices: pd.DataFrame) -> pd.DataFrame:
    """``build_dataset`` plus today's variance, its averages and tomorrow's variance."""
    dataset = build_dataset(prices)
    variance = daily_variance(prices)
    averages = {
        "variance": variance,
        "variance_week": variance.rolling(5).mean(),
        "variance_month": variance.rolling(22).mean(),
        "variance_ewma": variance.ewm(alpha=1 - EWMA_DECAY, adjust=False).mean(),
        "target_variance": variance.shift(-1),
    }
    for name, series in averages.items():
        dataset[name] = series.reindex(dataset.index)
    for name in ("variance", "variance_week", "variance_month"):
        dataset[f"log_{name}"] = np.log(dataset[name])
    dataset["target_log_variance"] = np.log(dataset["target_variance"])
    return dataset.dropna()


def calibration(actual, forecast) -> float:
    """The factor that gives ``factor * forecast`` the lowest mean QLIKE.

    Models fitted on log variance come out too low on average, and GARCH
    measures variance on a slightly different scale. Fit this on training days.
    """
    return float(np.mean(np.asarray(actual) / np.asarray(forecast)))


def qlike(actual, forecast) -> np.ndarray:
    """Loss per day: zero when exact, and harsher on forecasts that are too low."""
    forecast = np.asarray(forecast, dtype=float)
    if not np.all(forecast > 0):
        raise ValueError("variance forecasts must be positive")
    ratio = np.asarray(actual, dtype=float) / forecast
    return ratio - np.log(ratio) - 1


def _periods(dataset: pd.DataFrame, eval_start: str, eval_end: str):
    dates = dataset["target_date"]
    is_train = (dates < eval_start).to_numpy()
    is_eval = ((dates >= eval_start) & (dates < eval_end)).to_numpy()
    if not is_train.any() or not is_eval.any():
        raise ValueError("the split leaves no training or no evaluation days")
    return is_train, is_eval


def linear_forecast(
    dataset: pd.DataFrame, columns: list[str], eval_start: str, eval_end: str
) -> np.ndarray:
    """Least squares on ``columns`` for next day's log variance, fitted before ``eval_start``."""
    is_train, is_eval = _periods(dataset, eval_start, eval_end)
    design = np.column_stack([np.ones(len(dataset)), dataset[columns].to_numpy()])
    target = dataset["target_log_variance"].to_numpy()
    coefficients = np.linalg.lstsq(design[is_train], target[is_train], rcond=None)[0]
    forecast = np.exp(design @ coefficients)
    actual = dataset["target_variance"].to_numpy()
    return forecast[is_eval] * calibration(actual[is_train], forecast[is_train])


def har_forecast(dataset: pd.DataFrame, eval_start: str, eval_end: str) -> np.ndarray:
    """Linear regression on the last day, week and month of log variance."""
    return linear_forecast(dataset, HAR_COLUMNS, eval_start, eval_end)


def har_with_inputs_forecast(
    dataset: pd.DataFrame, eval_start: str, eval_end: str
) -> np.ndarray:
    """HAR plus the latest day's returns, volume and indicators.

    The linear counterpart of the LSTM with indicators, which sees the same inputs.
    """
    return linear_forecast(dataset, HAR_COLUMNS + FEATURE_COLUMNS, eval_start, eval_end)


def garch_forecast(dataset: pd.DataFrame, eval_start: str, eval_end: str) -> np.ndarray:
    """GARCH(1,1) on daily returns, parameters fitted before ``eval_start``."""
    is_train, is_eval = _periods(dataset, eval_start, eval_end)
    returns = 100 * dataset["log_return"].to_numpy()  # arch fits better in percent
    training = returns[dataset.index < eval_start]
    fitted = arch_model(training, mean="Constant", vol="GARCH", p=1, q=1, rescale=False).fit(
        disp="off"
    )
    mu, omega, alpha, beta = (fitted.params[name] for name in ("mu", "omega", "alpha[1]", "beta[1]"))

    # Run the recursion ourselves so that each day only sees its own past.
    forecast = np.empty(len(returns))
    variance = np.var(training)
    for day, value in enumerate(returns):
        variance = omega + alpha * (value - mu) ** 2 + beta * variance
        forecast[day] = variance / 100**2
    actual = dataset["target_variance"].to_numpy()
    return forecast[is_eval] * calibration(actual[is_train], forecast[is_train])


def comparison_forecasts(dataset: pd.DataFrame, eval_start: str, eval_end: str) -> dict:
    """Every non-network forecast for the evaluation days."""
    _, is_eval = _periods(dataset, eval_start, eval_end)
    return {
        "same as today": dataset["variance"].to_numpy()[is_eval],
        "22-day average": dataset["variance_month"].to_numpy()[is_eval],
        "weighted average": dataset["variance_ewma"].to_numpy()[is_eval],
        "HAR": har_forecast(dataset, eval_start, eval_end),
        "HAR with indicators": har_with_inputs_forecast(dataset, eval_start, eval_end),
        "GARCH": garch_forecast(dataset, eval_start, eval_end),
    }


def network_forecasts(split: Split, models: list) -> np.ndarray:
    """Variance forecasts (days x seeds) from networks trained on log variance."""
    if split.task != "volatility":
        raise ValueError("needs a split with task 'volatility'")
    actual = split.train_rows["target_variance"].to_numpy()
    forecasts = []
    for model in models:
        training, evaluation = (
            np.exp(split.target_scaler.inverse(model.predict(x, verbose=0).reshape(-1)))
            for x in (split.x_train, split.x_eval)
        )
        forecasts.append(evaluation * calibration(actual, training))
    return np.column_stack(forecasts)


def summarise_volatility(rows: pd.DataFrame, forecasts, reference) -> dict:
    """Average scores over seeds (one column per seed) and compare with a reference forecast.

    ``qlike_vs_reference`` is the change in mean QLIKE; negative is better. The
    interval reflects which test days were sampled.
    """
    table = np.asarray(forecasts, dtype=float)
    if table.ndim == 1:
        table = table[:, None]
    actual = rows["target_variance"].to_numpy()
    loss = qlike(actual[:, None], table)
    error = np.abs(np.sqrt(table) - np.sqrt(actual)[:, None])
    difference = loss.mean(axis=1) - qlike(actual, reference)
    low, high = block_bootstrap_interval(difference)
    return {
        "qlike": float(loss.mean()),
        "qlike_seed_std": float(loss.mean(axis=0).std()),
        "volatility_error_points": float(100 * error.mean()),
        "qlike_vs_reference": float(difference.mean()),
        "qlike_vs_reference_low": low,
        "qlike_vs_reference_high": high,
        "days": int(len(actual)),
    }
