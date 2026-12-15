"""Date-based splits, scaling and overlapping windows."""

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Scaler:
    """Standardise with the mean and spread of the data it was fitted on."""

    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, values: np.ndarray) -> "Scaler":
        std = np.std(values, axis=0)
        return cls(np.mean(values, axis=0), np.where(std > 0, std, 1.0))

    def transform(self, values):
        return (values - self.mean) / self.std

    def inverse(self, values):
        return values * self.std + self.mean


def make_windows(values: np.ndarray, ends: np.ndarray, window: int) -> np.ndarray:
    """Stack the ``window`` rows ending at (and including) each index in ``ends``."""
    if len(ends) == 0 or ends.min() < window - 1:
        raise ValueError("every window needs enough earlier rows")
    return np.stack([values[end - window + 1 : end + 1] for end in ends]).astype("float32")


@dataclass
class Split:
    x_train: np.ndarray
    y_train: np.ndarray
    x_eval: np.ndarray
    y_eval: np.ndarray
    train_rows: pd.DataFrame
    eval_rows: pd.DataFrame
    feature_scaler: Scaler
    target_scaler: Scaler
    columns: list[str]
    task: str


def split_windows(
    dataset: pd.DataFrame,
    columns: list[str],
    eval_start: str,
    eval_end: str,
    window: int,
    task: str = "return",
) -> Split:
    """Train on everything before ``eval_start``; evaluate on ``[eval_start, eval_end)``.

    Evaluation windows may reach back into the training period for their inputs,
    as they would in real use. Scalers see training rows only.
    """
    if task not in ("return", "up", "volatility"):
        raise ValueError(f"unknown task: {task}")
    dates = dataset["target_date"]
    is_train = (dates < eval_start).to_numpy()
    is_eval = ((dates >= eval_start) & (dates < eval_end)).to_numpy()
    train_ends = np.flatnonzero(is_train)
    train_ends = train_ends[train_ends >= window - 1]
    eval_ends = np.flatnonzero(is_eval)
    eval_ends = eval_ends[eval_ends >= window - 1]
    if len(train_ends) == 0 or len(eval_ends) == 0:
        raise ValueError("the split leaves no training or no evaluation samples")

    values = dataset[columns].to_numpy(dtype=float)
    feature_scaler = Scaler.fit(values[is_train])
    scaled = feature_scaler.transform(values)

    if task == "up":
        target = dataset["target_up"].to_numpy(dtype=float)
        target_scaler = Scaler(np.array(0.0), np.array(1.0))
    else:
        column = "target_return" if task == "return" else "target_log_variance"
        target = dataset[column].to_numpy(dtype=float)
        target_scaler = Scaler.fit(target[is_train])
    scaled_target = target_scaler.transform(target).astype("float32")

    return Split(
        x_train=make_windows(scaled, train_ends, window),
        y_train=scaled_target[train_ends],
        x_eval=make_windows(scaled, eval_ends, window),
        y_eval=scaled_target[eval_ends],
        train_rows=dataset.iloc[train_ends],
        eval_rows=dataset.iloc[eval_ends],
        feature_scaler=feature_scaler,
        target_scaler=target_scaler,
        columns=list(columns),
        task=task,
    )
