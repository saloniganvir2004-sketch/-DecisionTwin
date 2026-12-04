"""Technical indicators for DecisionTwin market analysis."""

import numpy as np
import pandas as pd


def calculate_technical_indicators(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate moving averages, RSI, and MACD from OHLCV data."""

    if data is None or data.empty or "Close" not in data.columns:
        raise ValueError("Input must contain a non-empty Close price column.")

    result = data.copy()
    close = pd.to_numeric(result["Close"], errors="coerce")

    if close.isna().all() or (close.dropna() <= 0).any():
        raise ValueError("Closing prices must contain valid positive values.")

    result["SMA_20"] = close.rolling(window=20, min_periods=20).mean()
    result["SMA_50"] = close.rolling(window=50, min_periods=50).mean()
    result["EMA_12"] = close.ewm(span=12, adjust=False).mean()
    result["EMA_26"] = close.ewm(span=26, adjust=False).mean()

    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    result["RSI_14"] = 100 - (100 / (1 + rs))
    result.loc[(avg_loss == 0) & (avg_gain > 0), "RSI_14"] = 100
    result.loc[(avg_gain == 0) & (avg_loss == 0), "RSI_14"] = 50

    result["MACD"] = result["EMA_12"] - result["EMA_26"]
    result["MACD_Signal"] = result["MACD"].ewm(
        span=9, adjust=False
    ).mean()
    result["MACD_Histogram"] = result["MACD"] - result["MACD_Signal"]

    result["Trend_Signal"] = np.select(
        [
            (result["SMA_20"] > result["SMA_50"]),
            (result["SMA_20"] < result["SMA_50"]),
        ],
        ["Bullish", "Bearish"],
        default="Neutral",
    )

    return result
