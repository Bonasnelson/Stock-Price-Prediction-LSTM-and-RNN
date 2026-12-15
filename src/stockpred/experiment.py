"""Rolling validation to choose settings, then the final test-period forecasts."""

import keras
import numpy as np
import pandas as pd

from stockpred.models import build_model, generate_sequences
from stockpred.windows import Split, split_windows

# Expanding training window, one validation year per fold.
FOLDS = [
    ("2021-01-01", "2022-01-01"),
    ("2022-01-01", "2023-01-01"),
    ("2023-01-01", "2024-01-01"),
]
TEST = ("2024-01-01", "2026-12-01")
SEEDS = (0, 1, 2, 3, 4)
WINDOWS = (10, 30, 60)
BATCH_SIZE = 64


def select_window(
    dataset: pd.DataFrame,
    kind: str,
    columns: list[str],
    task: str = "return",
    windows=WINDOWS,
    folds=FOLDS,
    max_epochs: int = 40,
    patience: int = 6,
    seed: int = 0,
) -> pd.DataFrame:
    """Validation loss and best epoch count for each window length, best first.

    The test period is never used here.
    """
    results = []
    for window in windows:
        losses, epochs = [], []
        for start, end in folds:
            split = split_windows(dataset, columns, start, end, window, task)
            keras.utils.set_random_seed(seed)
            model = build_model(kind, window, len(columns), task=task)
            history = model.fit(
                split.x_train,
                split.y_train,
                validation_data=(split.x_eval, split.y_eval),
                epochs=max_epochs,
                batch_size=BATCH_SIZE,
                verbose=0,
                callbacks=[keras.callbacks.EarlyStopping(patience=patience)],
            )
            validation = history.history["val_loss"]
            losses.append(float(np.min(validation)))
            epochs.append(int(np.argmin(validation)) + 1)
        results.append(
            {"window": window, "val_loss": np.mean(losses), "epochs": int(np.median(epochs))}
        )
    return pd.DataFrame(results).sort_values("val_loss", ignore_index=True)


def horizon_errors(split: Split, models: list, steps: int = 20, every: int = 20):
    """Score multi-day sequences started every ``every`` days through the evaluation period.

    Returns mean absolute price error by days ahead, and the start rows with the
    first model's price paths, for plotting. "naive" keeps the price flat; "drift"
    adds the average training return every day, so a model that only learned that
    the price tends to rise scores the same as "drift".
    """
    if split.columns != ["log_return"] or split.task != "return":
        raise ValueError("sequences need a split on ['log_return'] with task 'return'")
    rows = split.eval_rows
    if len(rows) < steps:
        raise ValueError(f"only {len(rows)} evaluation days, fewer than steps={steps}")
    first = np.arange(0, len(rows) - steps + 1, every)
    close = rows["close"].to_numpy()[first, None]
    returns = rows["target_return"].to_numpy()
    actual = close * np.exp(np.cumsum([returns[i : i + steps] for i in first], axis=1))
    paths = [
        close
        * np.exp(
            np.cumsum(
                generate_sequences(
                    model, split.x_eval[first], steps, split.feature_scaler, split.target_scaler
                ),
                axis=1,
            )
        )
        for model in models
    ]
    days = np.arange(1, steps + 1)
    drift = close * np.exp(split.train_rows["target_return"].mean() * days)
    errors = pd.DataFrame(
        {
            "model": np.mean([np.abs(path - actual).mean(axis=0) for path in paths], axis=0),
            "naive": np.abs(close - actual).mean(axis=0),
            "drift": np.abs(drift - actual).mean(axis=0),
        },
        index=pd.RangeIndex(1, steps + 1, name="days_ahead"),
    )
    return errors, first, paths[0]


def test_forecasts(
    dataset: pd.DataFrame,
    kind: str,
    columns: list[str],
    window: int,
    epochs: int,
    task: str = "return",
    seeds=SEEDS,
) -> tuple[np.ndarray, Split, list]:
    """Train on all data before the test period, once per seed.

    Returns forecasts (days x seeds) in real units, the split and the models.
    """
    split = split_windows(dataset, columns, *TEST, window, task)
    forecasts, models = [], []
    for seed in seeds:
        keras.utils.set_random_seed(seed)
        model = build_model(kind, window, len(columns), task=task)
        model.fit(split.x_train, split.y_train, epochs=epochs, batch_size=BATCH_SIZE, verbose=0)
        output = model.predict(split.x_eval, verbose=0).reshape(-1)
        forecasts.append(split.target_scaler.inverse(output))
        models.append(model)
    return np.column_stack(forecasts), split, models
