"""Fundamental analysis using Alpha Vantage company overview data."""

import json
import os
from pathlib import Path

import requests


def _get_api_key():
    """Read the API key from the environment or local .env file."""
    key = os.getenv("ALPHA_VANTAGE_API_KEY")
    if key:
        return key

    env_file = Path(__file__).resolve().parent.parent / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            name, separator, value = line.partition("=")
            if separator and name.strip() == "ALPHA_VANTAGE_API_KEY":
                return value.strip().strip('"').strip("'")

    raise RuntimeError(
        "Alpha Vantage API key not found. Configure it in the local .env file."
    )


def fetch_company_overview(ticker: str) -> dict:
    """Retrieve company profile and reported fundamental metrics."""
    ticker = ticker.strip().upper()

    if not ticker:
        raise ValueError("Enter a company ticker.")

    # Alpha Vantage company-overview symbols are commonly supplied
    # without exchange suffixes.
    symbol = ticker.split(".")[0]

    try:
        response = requests.get(
            "https://www.alphavantage.co/query",
            params={
                "function": "OVERVIEW",
                "symbol": symbol,
                "apikey": _get_api_key(),
            },
            timeout=30,
        )
        response.raise_for_status()
        payload = response.json()
    except (requests.RequestException, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Unable to retrieve company data: {exc}") from exc

    if not payload.get("Name"):
        message = (
            payload.get("Information")
            or payload.get("Note")
            or payload.get("Error Message")
            or "The provider returned no company overview for this symbol."
        )
        raise RuntimeError(f"Alpha Vantage: {message}")

    return payload
