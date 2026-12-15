import numpy as np
import pytest

from stockpred import evaluate, experiment, features, models, windows

START, END = "2023-07-01", "2024-01-01"


def test_make_windows_ends_at_the_requested_row():
    values = np.arange(10).reshape(-1, 1)
    stacked = windows.make_windows(values, np.array([2, 5]), window=3)
    assert stacked.shape == (2, 3, 1)
    assert stacked[1].ravel().tolist() == [3, 4, 5]
    with pytest.raises(ValueError):
        windows.make_windows(values, np.array([1]), window=3)


def test_split_keeps_training_before_evaluation(prices):
    split = windows.split_windows(
        features.build_dataset(prices), features.FEATURE_COLUMNS, START, END, window=10
    )
    assert split.train_rows["target_date"].max() < split.eval_rows["target_date"].min()
    assert split.eval_rows["target_date"].max() < np.datetime64(END)
    assert split.x_train.shape[1:] == (10, len(features.FEATURE_COLUMNS))


def test_later_data_cannot_change_the_training_set(prices):
    """Guards against fitting scalers on evaluation or test rows."""
    changed = prices.copy()
    changed.loc[START:, ["open", "high", "low", "close"]] *= 3
    original, altered = (
        windows.split_windows(
            features.build_dataset(frame), features.FEATURE_COLUMNS, START, END, window=10
        )
        for frame in (prices, changed)
    )
    np.testing.assert_allclose(original.x_train, altered.x_train)
    np.testing.assert_allclose(original.y_train, altered.y_train)


def test_scaler_round_trip_and_constant_column():
    values = np.array([[1.0, 5.0], [3.0, 5.0]])
    scaler = windows.Scaler.fit(values)
    np.testing.assert_allclose(scaler.inverse(scaler.transform(values)), values)


def test_return_metrics_on_a_known_case(prices):
    rows = features.build_dataset(prices).iloc[:50]
    perfect = evaluate.return_metrics(rows, rows["target_return"])
    assert perfect["mae_price"] == pytest.approx(0)
    assert perfect["direction_accuracy"] == 1
    naive = evaluate.summarise_returns(rows, np.zeros(len(rows)))
    assert naive["mae_vs_naive"] == 0


def test_bootstrap_interval_brackets_the_mean():
    values = np.random.default_rng(0).normal(2.0, 1.0, 500)
    low, high = evaluate.block_bootstrap_interval(values)
    assert low < values.mean() < high


def test_arima_forecasts_do_not_see_the_future(prices):
    dataset = features.build_dataset(prices)
    changed = dataset.copy()
    cut = changed.index[changed["target_date"] >= "2023-10-01"]
    changed.loc[cut, "target_return"] += 0.5
    before, _ = evaluate.arima_forecast(dataset, START, END, (1, 0, 0))
    after, _ = evaluate.arima_forecast(changed, START, END, (1, 0, 0))
    rows = dataset[(dataset["target_date"] >= START) & (dataset["target_date"] < END)]
    # The first changed day counts too: its own return is not known when it is forecast.
    first_changed = (rows["target_date"] >= "2023-10-01").to_numpy().argmax()
    np.testing.assert_allclose(before[: first_changed + 1], after[: first_changed + 1])
    assert not np.allclose(before[first_changed + 1 :], after[first_changed + 1 :])


@pytest.mark.parametrize("kind", ["rnn", "lstm"])
def test_model_output_and_sequence_shapes(kind):
    model = models.build_model(kind, window=5, n_features=1, units=4)
    starts = np.zeros((3, 5, 1), dtype="float32")
    assert model(starts).shape == (3, 1)
    scaler = windows.Scaler(np.array(0.0), np.array(1.0))
    assert models.generate_sequences(model, starts, 4, scaler, scaler).shape == (3, 4)


def test_horizon_errors_on_known_prices(prices):
    """A model that predicts no change must score the same as the flat forecast."""
    split = windows.split_windows(
        features.build_dataset(prices), ["log_return"], START, END, window=5
    )
    split.target_scaler = windows.Scaler(np.array(0.0), np.array(0.0))
    model = models.build_model("rnn", window=5, n_features=1, units=4)
    errors, first, paths = experiment.horizon_errors(split, [model], steps=3, every=10)
    np.testing.assert_allclose(errors["model"], errors["naive"])
    assert errors.index.tolist() == [1, 2, 3]
    assert paths.shape == (len(first), 3)
    row = split.eval_rows.iloc[0]
    assert paths[0, 0] == pytest.approx(row["close"])


@pytest.mark.parametrize(
    "columns, task, steps, message",
    [
        (["rsi_14"], "return", 3, "log_return"),
        (["log_return"], "up", 3, "task 'return'"),
        (["log_return"], "return", 500, "fewer than steps"),
    ],
)
def test_horizon_errors_rejects_unusable_splits(prices, columns, task, steps, message):
    split = windows.split_windows(
        features.build_dataset(prices), columns, START, END, window=5, task=task
    )
    with pytest.raises(ValueError, match=message):
        experiment.horizon_errors(split, [], steps=steps)


def test_sequences_need_a_single_input():
    scaler = windows.Scaler(np.array(0.0), np.array(1.0))
    with pytest.raises(ValueError):
        models.generate_sequences(None, np.zeros((1, 5, 2)), 3, scaler, scaler)
