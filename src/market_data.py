"""Market data retrieval for DecisionTwin using Alpha Vantage."""

import os
from datetime import date

import pandas as pd
import requests


def fetch_market_data(
    ticker: str,
    start_date: date,
    end_date: date,
) -> pd.DataFrame:
    """Fetch and validate daily OHLCV data from Alpha Vantage."""

    ticker = ticker.strip().upper()

    if not ticker:
        raise ValueError("Please provide a valid stock ticker.")

    if start_date >= end_date:
        raise ValueError("The end date must be after the start date.")

    api_key = os.getenv("ALPHA_VANTAGE_API_KEY")

    if not api_key:
        # Load .env without requiring an additional dependency.
        env_path = os.path.join(os.getcwd(), ".env")
        if os.path.exists(env_path):
            with open(env_path, encoding="utf-8") as env_file:
                for line in env_file:
                    key, separator, value = line.strip().partition("=")
                    if separator and key == "ALPHA_VANTAGE_API_KEY":
                        api_key = value.strip().strip('"').strip("'")
                        break

    if not api_key:
        raise RuntimeError(
            "Alpha Vantage API key not found. Add "
            "ALPHA_VANTAGE_API_KEY to your local .env file."
        )

    # Convert Yahoo-style Indian ticker notation to Alpha Vantage notation.
    if ticker.endswith(".NS") or ticker.endswith(".BO"):
        ticker = ticker.rsplit(".", 1)[0] + ".BSE"

    try:
        response = requests.get(
            "https://www.alphavantage.co/query",
            params={
                "function": "TIME_SERIES_DAILY",
                "symbol": ticker,
                "outputsize": "compact",
                "apikey": api_key,
            },
            timeout=30,
        )
        response.raise_for_status()
        payload = response.json()
    except (requests.RequestException, ValueError) as exc:
        raise RuntimeError(
            f"Unable to retrieve Alpha Vantage market data: {exc}"
        ) from exc

    series_key = "Time Series (Daily)"

    if series_key not in payload:
        message = (
            payload.get("Error Message")
            or payload.get("Information")
            or payload.get("Note")
            or "The provider returned no historical price series."
        )
        raise RuntimeError(f"Alpha Vantage response: {message}")

    data = pd.DataFrame.from_dict(
        payload[series_key], orient="index"
    ).rename(
        columns={
            "1. open": "Open",
            "2. high": "High",
            "3. low": "Low",
            "4. close": "Close",
            "5. volume": "Volume",
        }
    )

    required = ["Open", "High", "Low", "Close", "Volume"]
    missing = [column for column in required if column not in data.columns]

    if missing:
        raise ValueError(f"Market data is missing columns: {missing}")

    for column in required:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    data.index = pd.to_datetime(data.index, errors="coerce")
    data.index.name = "Date"
    data = data.loc[
        (data.index.date >= start_date)
        & (data.index.date < end_date)
    ]
    data = data.dropna(subset=required).sort_index()

    if data.empty:
        raise ValueError(
            f"No valid historical records for {ticker} between "
            f"{start_date} and {end_date}. Check the ticker and dates."
        )

    prices = data[["Open", "High", "Low", "Close"]]

    if (prices <= 0).any().any():
        raise ValueError("Market data contains non-positive prices.")

    if (data["Volume"] < 0).any():
        raise ValueError("Market data contains negative trading volume.")

    if (data["High"] < data["Low"]).any():
        raise ValueError("Market data contains invalid high/low values.")

    return data[required].copy()


def calculate_market_metrics(data: pd.DataFrame) -> dict:
    """Calculate basic historical market metrics."""

    if data is None or data.empty or "Close" not in data:
        raise ValueError("Valid closing-price data is required.")

    close = data["Close"].dropna()

    if len(close) < 2:
        raise ValueError("At least two closing prices are required.")

    daily_returns = close.pct_change().dropna()
    running_peak = close.cummax()
    drawdown = close / running_peak - 1

    return {
        "latest_close": float(close.iloc[-1]),
        "period_return_pct": float(
            (close.iloc[-1] / close.iloc[0] - 1) * 100
        ),
        "annualized_volatility_pct": float(
            daily_returns.std(ddof=1) * (252 ** 0.5) * 100
        ) if len(daily_returns) > 1 else 0.0,
        "maximum_drawdown_pct": float(drawdown.min() * 100),
        "observations": int(len(close)),
    }
