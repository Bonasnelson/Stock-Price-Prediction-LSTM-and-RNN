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


def test_unfinished_range_is_not_cached(prices, tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(data, "download_prices", lambda *args: calls.append(args) or prices)
    data.load_prices(end="2999-01-01", data_dir=tmp_path)
    data.load_prices(end="2999-01-01", data_dir=tmp_path)
    assert len(calls) == 2
    assert not list(tmp_path.iterdir())


def test_interrupted_write_leaves_no_cache(prices, tmp_path, monkeypatch):
    def write_part_then_stop(frame, path, *args, **kwargs):
        path.write_text("date,open,high,low,close,volume\n")
        raise KeyboardInterrupt

    monkeypatch.setattr(data, "download_prices", lambda *args: prices)
    monkeypatch.setattr(pd.DataFrame, "to_csv", write_part_then_stop)
    with pytest.raises(KeyboardInterrupt):
        data.load_prices(data_dir=tmp_path)
    assert not list(tmp_path.glob("*.csv"))


def test_exponential_average_and_macd_values():
    close = pd.Series([1.0, 2.0, 3.0, 4.0])
    np.testing.assert_allclose(features.ema(close, 3), [np.nan, np.nan, 2.25, 3.125])
    line, signal = features.macd(close, fast=2, slow=3, signal=2)
    np.testing.assert_allclose(line, [np.nan, np.nan, 11 / 36, 85 / 216])
    np.testing.assert_allclose(signal, [np.nan, np.nan, np.nan, 59 / 162])


def test_macd_default_spans():
    """On a steady climb an average lags by (span - 1) / 2, so 12 and 26 differ by 7."""
    line, signal = features.macd(pd.Series(np.arange(500.0)))
    assert line.iloc[-1] == pytest.approx(7.0)
    assert signal.iloc[-1] == pytest.approx(7.0)
    assert signal.first_valid_index() == 25 + 8


def test_bollinger_default_bands():
    upper, lower = features.bollinger(pd.Series(np.arange(1.0, 21.0)))
    spread = 2 * np.sqrt((20**2 - 1) / 12)  # population standard deviation of 1..20
    assert upper.iloc[-1] == pytest.approx(10.5 + spread)
    assert lower.iloc[-1] == pytest.approx(10.5 - spread)


def test_volume_ratio_compares_with_the_20_day_average(prices):
    ratio = features.build_features(prices)["volume_ratio"]
    volume = prices["volume"].to_numpy()
    assert ratio.iloc[-1] == pytest.approx(volume[-1] / volume[-20:].mean())


@pytest.mark.parametrize("quiet", [slice(None), slice(200, 240)])
def test_days_without_volume_are_kept(prices, quiet):
    still = prices.copy()
    still.iloc[quiet, still.columns.get_loc("volume")] = 0.0
    dataset = features.build_dataset(still)
    pd.testing.assert_index_equal(dataset.index, features.build_dataset(prices).index)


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
