"""Per-day test-period forecasts, saved for the app.

Repeats the choices made in notebooks 03 to 07 (ARIMA order by AIC, window length
and epochs by rolling validation, five seeds) and writes the forecasts of every
method for every test day. Run it with ``python -m stockpred.export``; it trains
the networks again and takes about fifteen minutes on a CPU.
"""

import numpy as np
import pandas as pd

from stockpred import data, evaluate, experiment, features, volatility
from stockpred.windows import split_windows

RESULTS_DIR = data.DATA_DIR.parent / "results"
RETURNS_FILE = "daily_returns.csv"
VARIANCE_FILE = "daily_variance.csv"
SETTINGS_FILE = "chosen_settings.csv"
# Columns that describe the day; every other column is one method's forecast.
RETURNS_DAY = ["date", "previous_close", "actual_return"]
VARIANCE_DAY = ["date", "actual_variance"]

ARIMA_ORDERS = [(0, 0, 0), (1, 0, 0), (0, 0, 1), (1, 0, 1), (2, 0, 2)]
BASELINE_WINDOW = 30  # the split notebook 03 uses to get the training mean
RETURN_NETWORKS = {
    "RNN": ("rnn", ["log_return"]),
    "LSTM": ("lstm", ["log_return"]),
    "multivariate LSTM": ("lstm", features.FEATURE_COLUMNS),
}
VARIANCE_NETWORKS = {
    "RNN": ("rnn", ["log_variance"]),
    "LSTM": ("lstm", ["log_variance"]),
    "multivariate LSTM": ("lstm", ["log_variance", *features.FEATURE_COLUMNS]),
}


def returns_table(rows: pd.DataFrame, forecasts: dict) -> pd.DataFrame:
    """One row per test day: the day, what happened, and each method's forecast return."""
    table = pd.DataFrame(
        {
            "date": rows["target_date"].to_numpy(),
            "previous_close": rows["close"].to_numpy(),
            "actual_return": rows["target_return"].to_numpy(),
        }
    )
    for name, forecast in forecasts.items():
        table[name] = np.asarray(forecast, dtype=float)
    return table


def variance_table(rows: pd.DataFrame, forecasts: dict) -> pd.DataFrame:
    """One row per test day: the day, the estimated variance, and each method's forecast."""
    table = pd.DataFrame(
        {"date": rows["target_date"].to_numpy(), "actual_variance": rows["target_variance"].to_numpy()}
    )
    for name, forecast in forecasts.items():
        table[name] = np.asarray(forecast, dtype=float)
    return table


def read_daily(path, day_columns: list[str]) -> tuple[pd.DataFrame, list[str]]:
    """Read one of the daily files; returns the table and the names of the methods in it."""
    table = pd.read_csv(path)
    missing = set(day_columns) - set(table.columns)
    if missing:
        raise ValueError(f"{path} lacks columns {sorted(missing)}")
    table["date"] = pd.to_datetime(table["date"])
    return table, [column for column in table.columns if column not in day_columns]


def _network(dataset, kind, columns, task, windows, folds, seeds, max_epochs):
    """Choose the window on the validation folds, then train on everything before the test."""
    choice = experiment.select_window(
        dataset, kind, columns, task=task, windows=windows, folds=folds, max_epochs=max_epochs
    )
    window, epochs = int(choice.window[0]), int(choice.epochs[0])
    result, split, models = experiment.test_forecasts(
        dataset, kind, columns, window, epochs, task=task, seeds=seeds
    )
    return result, split, models, window, epochs


def run(
    dataset: pd.DataFrame,
    windows=experiment.WINDOWS,
    folds=experiment.FOLDS,
    seeds=experiment.SEEDS,
    max_epochs: int = 40,
    orders=ARIMA_ORDERS,
    log=print,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Forecasts for every test day: (returns table, variance table, chosen settings).

    Network forecasts are averages over the seeds. The test period is not used to
    choose anything.
    """
    settings = []

    log("baselines")
    baseline = split_windows(dataset, ["log_return"], *experiment.TEST, BASELINE_WINDOW)
    rows = baseline.eval_rows
    aic = {order: evaluate.arima_forecast(dataset, *experiment.TEST, order)[1] for order in orders}
    order = min(aic, key=aic.get)
    arima, _ = evaluate.arima_forecast(dataset, *experiment.TEST, order)
    returns = {
        "naive (no change)": np.zeros(len(rows)),
        "training mean return": np.full(len(rows), baseline.train_rows["target_return"].mean()),
        f"ARIMA{order}": arima,
    }

    for name, (kind, columns) in RETURN_NETWORKS.items():
        log(f"return forecasts: {name}")
        forecast, split, _, window, epochs = _network(
            dataset, kind, columns, "return", windows, folds, seeds, max_epochs
        )
        if not split.eval_rows["target_date"].equals(rows["target_date"]):
            raise RuntimeError("the networks and the baselines cover different days")
        returns[name] = forecast.mean(axis=1)
        settings.append({"task": "return", "model": name, "window": window, "epochs": epochs})

    log("variance forecasts: comparisons")
    variances = volatility.comparison_forecasts(dataset, *experiment.TEST)
    for name, (kind, columns) in VARIANCE_NETWORKS.items():
        log(f"variance forecasts: {name}")
        _, split, models, window, epochs = _network(
            dataset, kind, columns, "volatility", windows, folds, seeds, max_epochs
        )
        if not split.eval_rows["target_date"].equals(rows["target_date"]):
            raise RuntimeError("the networks and the baselines cover different days")
        variances[name] = volatility.network_forecasts(split, models).mean(axis=1)
        settings.append({"task": "volatility", "model": name, "window": window, "epochs": epochs})

    return (
        returns_table(rows, returns),
        variance_table(rows, variances),
        pd.DataFrame(settings),
    )


def main() -> None:
    results = RESULTS_DIR
    results.mkdir(exist_ok=True)
    dataset = volatility.build_volatility_dataset(data.load_prices())
    returns, variance, settings = run(dataset)
    returns.to_csv(results / RETURNS_FILE, index=False)
    variance.to_csv(results / VARIANCE_FILE, index=False)
    settings.to_csv(results / SETTINGS_FILE, index=False)
    print(f"wrote {RETURNS_FILE}, {VARIANCE_FILE} and {SETTINGS_FILE} to {results.name}/")


if __name__ == "__main__":
    main()
