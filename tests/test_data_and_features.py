import numpy as np
import pandas as pd
import pytest

from stockpred import data, features


def test_check_prices_summarises_good_data(prices):
    summary = data.check_prices(prices)
    assert summary["rows"] == 600
    assert summary["first"] == "2022-01-03"
    assert summary["longest_gap_days"] == 3


@pytest.mark.parametrize(
    "damage, message",
    [
        (lambda f: pd.concat([f, f.iloc[[0]]]), "duplicate"),
        (lambda f: f.iloc[::-1], "order"),
        (lambda f: f.assign(close=np.nan), "missing values"),
        (lambda f: f.assign(low=0.0), "positive"),
        (lambda f: f.drop(columns="volume"), "missing columns"),
        (lambda f: f.iloc[0:0], "no rows"),
    ],
)
def test_check_prices_rejects_bad_data(prices, damage, message):
    with pytest.raises(ValueError, match=message):
        data.check_prices(damage(prices))


def test_load_prices_downloads_once_then_reads_the_cache(prices, tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(data, "download_prices", lambda *args: calls.append(args) or prices)
    first = data.load_prices(data_dir=tmp_path)
    second = data.load_prices(data_dir=tmp_path)
    assert len(calls) == 1
    pd.testing.assert_frame_equal(first, second, check_freq=False)


def test_known_indicator_values():
    close = pd.Series([1.0, 2.0, 3.0, 4.0])
    assert features.sma(close, 2).tolist()[1:] == [1.5, 2.5, 3.5]
    volume = pd.Series([10.0, 20.0, 30.0, 40.0])
    assert features.obv(pd.Series([1.0, 2.0, 1.0, 1.0]), volume).tolist() == [0, 20, -10, -10]
    high, low = close + 1, close - 1
    assert features.atr(high, low, close, window=2).iloc[-1] == pytest.approx(2.0)


@pytest.mark.parametrize("step, expected", [(1.0, 100.0), (-1.0, 0.0), (0.0, 50.0)])
def test_rsi_limits(step, expected):
    close = pd.Series(100 + step * np.arange(30))
    assert features.rsi(close).iloc[-1] == pytest.approx(expected)


def test_features_do_not_see_the_future(prices):
    """Cutting off later days must not change any earlier value."""
    full = features.build_features(prices)
    early = features.build_features(prices.iloc[:300])
    pd.testing.assert_frame_equal(full.iloc[:300], early)


def test_labels_are_the_next_days_move(prices):
    dataset = features.build_dataset(prices)
    day = dataset.index[5]
    position = prices.index.get_loc(day)
    today, tomorrow = prices["close"].iloc[position : position + 2]
    assert dataset.loc[day, "target_return"] == pytest.approx(np.log(tomorrow / today))
    assert dataset.loc[day, "target_date"] == prices.index[position + 1]
    assert dataset.loc[day, "target_up"] == int(tomorrow > today)
    assert dataset.index[-1] == prices.index[-2]  # the last day has no next close
    assert not dataset.isna().any().any()
