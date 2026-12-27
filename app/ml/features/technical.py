from __future__ import annotations

"""
Technical Indicators

Adds technical analysis features to OHLCV data.
All features use only past data (no future leakage).
"""

import numpy as np
import pandas as pd

REALIZED_VOL = ["rv_5", "rv_20", "rv_60", "range_vol_5", "range_vol_20"]


def add_realized_volatility(df: pd.DataFrame) -> pd.DataFrame:
    """
    Annualized volatility of the last week, month and quarter, from the closes and from each day's high-low range.

    These are the inputs of a HAR model (Corsi 2009). volatility_5 and atr_14 are in dollars, so a model trained while a
    share cost $5 misreads them at $300; these mean the same at any price and for any stock.
    """
    returns = df["close"].pct_change()
    day_variance = np.log(df["high"] / df["low"]) ** 2 / (4 * np.log(2))  # Parkinson 1980
    year = np.sqrt(252)
    return df.assign(
        **{f"rv_{n}": returns.rolling(n).std() * year for n in (5, 20, 60)},
        **{f"range_vol_{n}": np.sqrt(day_variance.rolling(n).mean()) * year for n in (5, 20)},
    )


def add_technical_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add technical indicators to OHLCV dataframe.

    Assumes:
    - df contains columns: date, open, high, low, close, volume
    - df is time-series data for ONE ticker
    - NO future data leakage (uses only past data)

    Returns:
    - DataFrame with new feature columns
    """
    df = df.copy()
    df = df.sort_values("date").reset_index(drop=True)

    # ===== Moving Averages =====
    df["ma_5"] = df["close"].rolling(window=5).mean()
    df["ma_10"] = df["close"].rolling(window=10).mean()
    df["ma_20"] = df["close"].rolling(window=20).mean()
    df["ma_50"] = df["close"].rolling(window=50).mean()

    # ===== Exponential Moving Averages =====
    df["ema_12"] = df["close"].ewm(span=12, adjust=False).mean()
    df["ema_26"] = df["close"].ewm(span=26, adjust=False).mean()

    # ===== MACD =====
    df["macd"] = df["ema_12"] - df["ema_26"]
    df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()
    df["macd_hist"] = df["macd"] - df["macd_signal"]

    # ===== Volatility =====
    df["volatility_5"] = df["close"].rolling(window=5).std()
    df["volatility_20"] = df["close"].rolling(window=20).std()

    # ===== Bollinger Bands =====
    df["bb_middle"] = df["ma_20"]
    df["bb_std"] = df["close"].rolling(window=20).std()
    df["bb_upper"] = df["bb_middle"] + 2 * df["bb_std"]
    df["bb_lower"] = df["bb_middle"] - 2 * df["bb_std"]
    df["bb_width"] = (df["bb_upper"] - df["bb_lower"]) / df["bb_middle"]
    df["bb_position"] = (df["close"] - df["bb_lower"]) / (
        df["bb_upper"] - df["bb_lower"]
    )

    # ===== RSI (Relative Strength Index) =====
    delta = df["close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(window=14).mean()
    avg_loss = loss.rolling(window=14).mean()
    rs = avg_gain / avg_loss
    df["rsi_14"] = 100 - (100 / (1 + rs))

    # ===== Stochastic Oscillator =====
    low_14 = df["low"].rolling(window=14).min()
    high_14 = df["high"].rolling(window=14).max()
    df["stoch_k"] = 100 * (df["close"] - low_14) / (high_14 - low_14)
    df["stoch_d"] = df["stoch_k"].rolling(window=3).mean()

    # ===== Average True Range (ATR) =====
    high_low = df["high"] - df["low"]
    high_close = abs(df["high"] - df["close"].shift(1))
    low_close = abs(df["low"] - df["close"].shift(1))
    true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    df["atr_14"] = true_range.rolling(window=14).mean()

    # ===== Volume Features =====
    df["volume_ma_20"] = df["volume"].rolling(window=20).mean()
    df["volume_ratio"] = df["volume"] / df["volume_ma_20"]

    # ===== Price Features =====
    df["returns_1d"] = df["close"].pct_change(1)
    df["returns_5d"] = df["close"].pct_change(5)
    df["returns_20d"] = df["close"].pct_change(20)

    # ===== Price Position =====
    df["price_vs_ma20"] = (df["close"] - df["ma_20"]) / df["ma_20"]
    df["price_vs_ma50"] = (df["close"] - df["ma_50"]) / df["ma_50"]

    # ===== V5 cross-sectional factors (relative quantities, comparable across
    # names; the absolute-level factors above are weak in a cross-section) =====
    # Momentum
    df["returns_60d"] = df["close"].pct_change(60)
    df["mom_accel"] = df["returns_5d"] - df["returns_20d"]          # momentum acceleration
    df["mom_12_1"] = df["close"].shift(21) / df["close"].shift(252) - 1.0  # 12-1 momentum
    # Liquidity
    df["dollar_volume"] = df["close"] * df["volume"]
    df["amihud_illiq"] = df["returns_1d"].abs() / (df["dollar_volume"] + 1.0)
    # Downside risk
    df["downside_vol_20"] = df["returns_1d"].clip(upper=0).rolling(20).std()
    # 52-week price position
    high_252 = df["high"].rolling(252, min_periods=60).max()
    low_252 = df["low"].rolling(252, min_periods=60).min()
    df["dist_52w_high"] = df["close"] / high_252 - 1.0
    df["dist_52w_low"] = df["close"] / low_252 - 1.0

    # Clean up intermediate columns
    df = df.drop(columns=["bb_std"], errors="ignore")

    return add_realized_volatility(df)


# Feature group definitions for DatasetBuilder
FEATURE_GROUPS = {
    "ta_basic": [
        "ma_5",
        "ma_10",
        "ma_20",
        "ema_12",
        "ema_26",
    ],
    "ta_advanced": [
        "macd",
        "macd_signal",
        "macd_hist",
        "stoch_k",
        "stoch_d",
    ],
    "momentum": [
        "rsi_14",
        "returns_1d",
        "returns_5d",
        "returns_20d",
    ],
    "volatility": [
        "volatility_5",
        "volatility_20",
        "atr_14",
        "bb_upper",
        "bb_lower",
        "bb_width",
        "bb_position",
    ],
    "volume": [
        "volume_ma_20",
        "volume_ratio",
    ],
    "price_position": [
        "price_vs_ma20",
        "price_vs_ma50",
    ],
    "realized_vol": REALIZED_VOL,
    # Legacy group for backward compatibility
    "technical": [
        "ma_5",
        "ma_20",
        "ema_12",
        "ema_26",
        "macd",
        "rsi_14",
        "volatility_20",
    ],
}

# All available features
ALL_FEATURES = list(set(feat for group in FEATURE_GROUPS.values() for feat in group))
