"""Returns-based volatility features: they mean the same at any share price, and never look ahead."""

import numpy as np
import pandas as pd
import pytest

from app.ml.features.registry import feature_registry
from app.ml.features.technical import REALIZED_VOL, add_realized_volatility, add_technical_features


@pytest.fixture
def prices():
    close = 100 * np.cumprod(1 + np.random.default_rng(1).normal(0, 0.02, 400))
    return pd.DataFrame({
        "date": pd.bdate_range("2024-01-01", periods=400), "open": close, "high": close * 1.01, "low": close * 0.99,
        "close": close, "volume": 1e6,
    })


def test_a_split_changes_nothing(prices):
    split = prices.assign(**{c: prices[c] / 20 for c in ("open", "high", "low", "close")})
    now, then = (add_realized_volatility(p)[REALIZED_VOL].dropna() for p in (prices, split))
    pd.testing.assert_frame_equal(now, then)
    assert now["rv_60"].iloc[-1] == pytest.approx(0.02 * np.sqrt(252), rel=0.25)  # the volatility the prices were made with


def test_the_range_estimator_reads_the_highs_and_lows(prices):
    day = np.log(1.01 / 0.99) / np.sqrt(4 * np.log(2))
    assert add_realized_volatility(prices)["range_vol_20"].iloc[-1] == pytest.approx(day * np.sqrt(252))


def test_later_days_do_not_change_earlier_features(prices):
    known = add_technical_features(prices.iloc[:300])[REALIZED_VOL].iloc[-1]
    later = add_technical_features(prices)[REALIZED_VOL].iloc[299]
    pd.testing.assert_series_equal(known, later, check_names=False)


def test_the_group_can_be_trained_on():
    assert feature_registry.get_feature_names(["realized_vol"]) == REALIZED_VOL
