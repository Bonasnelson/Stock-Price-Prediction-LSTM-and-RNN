import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def prices() -> pd.DataFrame:
    """Synthetic daily prices; no network and no real data."""
    rng = np.random.default_rng(1)
    dates = pd.bdate_range("2022-01-03", periods=600, name="date")
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(dates))))
    return pd.DataFrame(
        {
            "open": close * 0.999,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": rng.integers(1_000, 5_000, len(dates)).astype(float),
        },
        index=dates,
    )
