"""Download, cache and check daily price data."""

from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
TICKER = "AAPL"
START = "2010-01-01"
END = "2026-12-01"  # exclusive, so the data ends with November 2026
COLUMNS = ["open", "high", "low", "close", "volume"]


def download_prices(ticker: str = TICKER, start: str = START, end: str = END) -> pd.DataFrame:
    """Daily prices from Yahoo Finance, adjusted for splits and dividends."""
    import yfinance as yf

    raw = yf.download(
        ticker, start=start, end=end, auto_adjust=True, progress=False, multi_level_index=False
    )
    if raw is None or raw.empty:
        raise RuntimeError(f"Yahoo Finance returned no data for {ticker}")
    frame = raw.rename(columns=str.lower)[COLUMNS]
    frame.index = pd.DatetimeIndex(frame.index).tz_localize(None)
    frame.index.name = "date"
    return frame


def check_prices(frame: pd.DataFrame) -> dict:
    """Reject unusable data; return a short summary of usable data."""
    missing_columns = set(COLUMNS) - set(frame.columns)
    if missing_columns:
        raise ValueError(f"missing columns: {sorted(missing_columns)}")
    if frame.empty:
        raise ValueError("no rows")
    if frame.index.has_duplicates:
        raise ValueError("duplicate dates")
    if not frame.index.is_monotonic_increasing:
        raise ValueError("dates are not in order")
    if frame[COLUMNS].isna().any().any():
        raise ValueError("missing values")
    if (frame[["open", "high", "low", "close"]] <= 0).any().any():
        raise ValueError("prices must be positive")
    if (frame["volume"] < 0).any():
        raise ValueError("volume must not be negative")
    gaps = frame.index.to_series().diff().dt.days
    return {
        "rows": len(frame),
        "first": frame.index[0].date().isoformat(),
        "last": frame.index[-1].date().isoformat(),
        "longest_gap_days": int(gaps.max()) if len(frame) > 1 else 0,
        "zero_volume_days": int((frame["volume"] == 0).sum()),
    }


def load_prices(
    ticker: str = TICKER,
    start: str = START,
    end: str = END,
    data_dir: Path = DATA_DIR,
    refresh: bool = False,
) -> pd.DataFrame:
    """Read the cached file, downloading it first if needed.

    A range that has not finished yet is downloaded every time and never cached,
    because a cached copy would miss the days that come later.
    """
    path = Path(data_dir) / f"{ticker}_{start}_{end}.csv"
    finished = pd.Timestamp(end) < pd.Timestamp.today().normalize()
    if finished and path.exists() and not refresh:
        frame = pd.read_csv(path, index_col="date", parse_dates=["date"])
        check_prices(frame)
        return frame
    frame = download_prices(ticker, start, end)
    check_prices(frame)
    if finished:
        path.parent.mkdir(parents=True, exist_ok=True)
        # Write beside the target and swap, so an interrupted run leaves no partial cache.
        temporary = path.with_name(path.name + ".tmp")
        frame.to_csv(temporary)
        temporary.replace(path)
    return frame
