"""Technical indicators, model features and labels.

Every value on a date uses only that date and earlier ones.
"""

import numpy as np
import pandas as pd

FEATURE_COLUMNS = [
    "log_return",
    "sma_10_gap",
    "sma_50_gap",
    "rsi_14",
    "macd",
    "macd_signal",
    "bollinger_position",
    "bollinger_width",
    "atr_14",
    "volume_ratio",
    "obv_flow",
]


def sma(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window).mean()


def ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False, min_periods=span).mean()


def rsi(close: pd.Series, window: int = 14) -> pd.Series:
    """Relative strength index, 0 to 100, with exponential (Wilder) smoothing."""
    change = close.diff()
    smoothing = {"alpha": 1 / window, "adjust": False, "min_periods": window}
    gain = change.clip(lower=0).ewm(**smoothing).mean()
    loss = (-change).clip(lower=0).ewm(**smoothing).mean()
    total = gain + loss
    return (100 * gain / total).where(total > 0, 50.0).where(total.notna())


def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
    """MACD line and its signal line, in price units."""
    line = ema(close, fast) - ema(close, slow)
    return line, ema(line, signal)


def bollinger(close: pd.Series, window: int = 20, width: float = 2.0):
    """Upper and lower Bollinger bands."""
    middle = sma(close, window)
    spread = width * close.rolling(window).std(ddof=0)
    return middle + spread, middle - spread


def atr(high: pd.Series, low: pd.Series, close: pd.Series, window: int = 14) -> pd.Series:
    """Average true range, in price units."""
    previous = close.shift()
    true_range = pd.concat(
        [high - low, (high - previous).abs(), (low - previous).abs()], axis=1
    ).max(axis=1)
    return true_range.ewm(alpha=1 / window, adjust=False, min_periods=window).mean()


def obv(close: pd.Series, volume: pd.Series) -> pd.Series:
    """On-balance volume."""
    return (np.sign(close.diff()).fillna(0) * volume).cumsum()


def build_features(prices: pd.DataFrame) -> pd.DataFrame:
    """Indicators rescaled so they do not grow with the price level."""
    close, volume = prices["close"], prices["volume"]
    macd_line, macd_signal = macd(close)
    upper, lower = bollinger(close)
    band = upper - lower
    features = pd.DataFrame(index=prices.index)
    features["log_return"] = np.log(close / close.shift())
    features["sma_10_gap"] = close / sma(close, 10) - 1
    features["sma_50_gap"] = close / sma(close, 50) - 1
    features["rsi_14"] = rsi(close) / 100
    features["macd"] = macd_line / close
    features["macd_signal"] = macd_signal / close
    features["bollinger_position"] = ((close - lower) / band).where(band > 0, 0.5).where(band.notna())
    features["bollinger_width"] = band / close
    features["atr_14"] = atr(prices["high"], prices["low"], close) / close
    # A stretch with no trading gets a neutral value. Leaving it undefined would drop
    # those days and join days that are not next to each other.
    volume_ratio = volume / sma(volume, 20)
    features["volume_ratio"] = volume_ratio.mask(volume.rolling(20).max() == 0, 1.0)
    obv_flow = obv(close, volume).diff(10) / volume.rolling(10).sum()
    features["obv_flow"] = obv_flow.mask(volume.rolling(10).max() == 0, 0.0)
    return features[FEATURE_COLUMNS]


def build_dataset(prices: pd.DataFrame) -> pd.DataFrame:
    """Features on each date plus what happened on the next trading day.

    ``target_return`` is the log return from this close to the next one and
    ``target_date`` is the date of that next close. Splits are made on
    ``target_date`` so that a training label never comes from a later period.
    """
    dataset = build_features(prices)
    dataset["close"] = prices["close"]
    dataset["target_return"] = dataset["log_return"].shift(-1)
    dataset["target_date"] = prices.index.to_series().shift(-1)
    dataset = dataset.replace([np.inf, -np.inf], np.nan).dropna()
    dataset["target_up"] = (dataset["target_return"] > 0).astype(int)
    return dataset
