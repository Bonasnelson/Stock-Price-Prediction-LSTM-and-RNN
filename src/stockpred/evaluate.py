"""Comparisons, metrics and uncertainty."""

import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA


def price_from_return(close, predicted_return):
    """Turn a predicted log return into a predicted next close."""
    return np.asarray(close) * np.exp(np.asarray(predicted_return))


def return_metrics(rows: pd.DataFrame, predicted_return) -> dict:
    """Errors for one set of next-day forecasts.

    A forecast of exactly zero counts as "not up", so the naive forecast has no
    meaningful direction accuracy; compare direction with "always up" instead.
    """
    predicted = np.asarray(predicted_return, dtype=float)
    actual = rows["target_return"].to_numpy()
    close = rows["close"].to_numpy()
    price_error = price_from_return(close, predicted) - price_from_return(close, actual)
    error = predicted - actual
    return {
        "mae_return": float(np.mean(np.abs(error))),
        "rmse_return": float(np.sqrt(np.mean(error**2))),
        "mae_price": float(np.mean(np.abs(price_error))),
        "rmse_price": float(np.sqrt(np.mean(price_error**2))),
        "direction_accuracy": float(np.mean((predicted > 0) == (actual > 0))),
        "share_predicted_up": float(np.mean(predicted > 0)),
    }


def block_bootstrap_interval(
    values, block: int = 20, samples: int = 2000, level: float = 0.95, seed: int = 0
) -> tuple[float, float]:
    """Interval for the mean of a daily series, resampling blocks to keep short-term dependence."""
    values = np.asarray(values, dtype=float)
    block = min(block, len(values))
    rng = np.random.default_rng(seed)
    count = int(np.ceil(len(values) / block))
    starts = rng.integers(0, len(values) - block + 1, size=(samples, count))
    index = (starts[:, :, None] + np.arange(block)).reshape(samples, -1)[:, : len(values)]
    means = values[index].mean(axis=1)
    tail = (1 - level) / 2
    low, high = np.quantile(means, [tail, 1 - tail])
    return float(low), float(high)


def summarise_returns(rows: pd.DataFrame, predictions) -> dict:
    """Average the metrics over seeds (one column per seed) and compare with the naive forecast.

    ``mae_vs_naive`` is the change in mean absolute return error; negative is better.
    The interval reflects which test days were sampled. ``mae_return_seed_std``
    reflects the random initialisation.
    """
    table = np.asarray(predictions, dtype=float)
    if table.ndim == 1:
        table = table[:, None]
    per_seed = pd.DataFrame([return_metrics(rows, column) for column in table.T])
    summary = per_seed.mean().to_dict()
    summary["mae_return_seed_std"] = float(per_seed["mae_return"].std(ddof=0))
    actual = rows["target_return"].to_numpy()
    difference = np.abs(table - actual[:, None]).mean(axis=1) - np.abs(actual)
    summary["mae_vs_naive"] = float(difference.mean())
    summary["mae_vs_naive_low"], summary["mae_vs_naive_high"] = block_bootstrap_interval(difference)
    return summary


def summarise_direction(rows: pd.DataFrame, probabilities) -> dict:
    """Accuracy of up/down forecasts (one column of probabilities per seed)."""
    table = np.asarray(probabilities, dtype=float)
    if table.ndim == 1:
        table = table[:, None]
    actual = rows["target_up"].to_numpy().astype(bool)
    correct = (table > 0.5) == actual[:, None]
    low, high = block_bootstrap_interval(correct.mean(axis=1))
    return {
        "accuracy": float(correct.mean()),
        "accuracy_low": low,
        "accuracy_high": high,
        "accuracy_seed_std": float(correct.mean(axis=0).std()),
        "always_up_accuracy": float(actual.mean()),
        "share_predicted_up": float((table > 0.5).mean()),
        "days": int(len(actual)),
    }


def arima_forecast(
    dataset: pd.DataFrame, eval_start: str, eval_end: str, order: tuple[int, int, int]
) -> tuple[np.ndarray, float]:
    """One-step ARIMA forecasts of ``target_return``, parameters fitted before ``eval_start``.

    Returns the forecasts for the evaluation rows and the training AIC.
    """
    dates = dataset["target_date"]
    is_train = (dates < eval_start).to_numpy()
    is_eval = ((dates >= eval_start) & (dates < eval_end)).to_numpy()
    series = dataset["target_return"].to_numpy()
    fitted = ARIMA(series[is_train], order=order).fit()
    end = np.flatnonzero(is_eval)[-1] + 1
    applied = fitted.apply(series[:end], refit=False)
    return np.asarray(applied.fittedvalues)[is_eval[:end]], float(fitted.aic)
