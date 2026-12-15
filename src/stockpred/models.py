"""RNN and LSTM models, and multi-day sequence generation."""

import keras
import numpy as np
from keras import layers

from stockpred.windows import Scaler

LAYERS = {"rnn": layers.SimpleRNN, "lstm": layers.LSTM}


def build_model(
    kind: str,
    window: int,
    n_features: int,
    units: int = 32,
    dropout: float = 0.2,
    task: str = "return",
    learning_rate: float = 1e-3,
) -> keras.Model:
    """One recurrent layer and one output: a return, or the chance of a rise."""
    up = task == "up"
    model = keras.Sequential(
        [
            keras.Input((window, n_features)),
            LAYERS[kind](units),
            layers.Dropout(dropout),
            layers.Dense(1, activation="sigmoid" if up else None),
        ]
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate),
        loss="binary_crossentropy" if up else "mse",
    )
    return model


def generate_sequences(
    model,
    starts: np.ndarray,
    steps: int,
    feature_scaler: Scaler,
    target_scaler: Scaler,
) -> np.ndarray:
    """Forecast ``steps`` days ahead by feeding each prediction back as input.

    ``starts`` holds scaled windows of log returns, shape (n, window, 1).
    Returns predicted log returns, shape (n, steps).
    """
    if starts.shape[2] != 1:
        raise ValueError("sequence generation needs a model with only returns as input")
    windows = starts.copy()
    forecasts = np.zeros((len(starts), steps))
    for step in range(steps):
        output = np.asarray(model(windows, training=False)).reshape(-1)
        returns = target_scaler.inverse(output)
        forecasts[:, step] = returns
        scaled = feature_scaler.transform(returns.reshape(-1, 1)).astype("float32")
        windows = np.concatenate([windows[:, 1:, :], scaled[:, None, :]], axis=1)
    return forecasts
