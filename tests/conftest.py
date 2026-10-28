"""DecisionTwin - Test Fixtures.

Provides small, deterministic synthetic datasets for unit testing without
touching raw production or staging data.
"""

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def synthetic_retail_df() -> pd.DataFrame:
    """Fixture containing a small representative synthetic retail dataset."""
    data = [
        # Normal invoice 10001 with 2 line items
        {
            "InvoiceNo": "10001",
            "StockCode": "ITEM_A",
            "Description": "Product Alpha",
            "Quantity": 5,
            "InvoiceDate": "2023-01-01 10:00:00",
            "UnitPrice": 10.0,
            "CustomerID": 12345,
            "Country": "United Kingdom",
        },
        {
            "InvoiceNo": "10001",
            "StockCode": "ITEM_B",
            "Description": "Product Beta",
            "Quantity": 2,
            "InvoiceDate": "2023-01-01 10:00:00",
            "UnitPrice": 15.0,
            "CustomerID": 12345,
            "Country": "United Kingdom",
        },
        # Exact duplicate of row 0
        {
            "InvoiceNo": "10001",
            "StockCode": "ITEM_A",
            "Description": "Product Alpha",
            "Quantity": 5,
            "InvoiceDate": "2023-01-01 10:00:00",
            "UnitPrice": 10.0,
            "CustomerID": 12345,
            "Country": "United Kingdom",
        },
        # Cancellation invoice C10002
        {
            "InvoiceNo": "C10002",
            "StockCode": "ITEM_A",
            "Description": "Product Alpha - Returned",
            "Quantity": -1,
            "InvoiceDate": "2023-01-02 11:30:00",
            "UnitPrice": 10.0,
            "CustomerID": 12345,
            "Country": "United Kingdom",
        },
        # Guest checkout with missing CustomerID
        {
            "InvoiceNo": "10003",
            "StockCode": "ITEM_C",
            "Description": "Product Gamma",
            "Quantity": 1,
            "InvoiceDate": "2023-01-03 14:00:00",
            "UnitPrice": 25.0,
            "CustomerID": None,
            "Country": "France",
        },
        # Inventory write-off (damaged goods, no C prefix, price 0)
        {
            "InvoiceNo": "10004",
            "StockCode": "ITEM_D",
            "Description": "Damaged items",
            "Quantity": -4,
            "InvoiceDate": "2023-01-04 09:15:00",
            "UnitPrice": 0.0,
            "CustomerID": None,
            "Country": "United Kingdom",
        },
        # Accounting bad debt adjustment (negative unit price)
        {
            "InvoiceNo": "A10005",
            "StockCode": "B",
            "Description": "Adjust bad debt",
            "Quantity": 1,
            "InvoiceDate": "2023-01-05 16:00:00",
            "UnitPrice": -50.0,
            "CustomerID": None,
            "Country": "United Kingdom",
        },
    ]
    return pd.DataFrame(data)


@pytest.fixture
def synthetic_daily_series() -> pd.DataFrame:
    """Fixture with 90 days of synthetic daily sales data for ML and uncertainty testing."""
    rng = np.random.default_rng(42)
    dates = pd.date_range(start="2023-01-01", periods=90, freq="D")
    base_level = 1000.0
    trend = np.linspace(0, 300, 90)
    day_of_week_effect = np.array([50, 70, 80, 100, 150, 200, 40])
    seasonal = np.array([day_of_week_effect[d.weekday()] for d in dates])
    noise = rng.normal(0, 50, 90)

    net_rev = base_level + trend + seasonal + noise
    return pd.DataFrame({
        "Date": dates,
        "NetRevenue": np.round(net_rev, 2),
        "GrossRevenue": np.round(net_rev + 50, 2),
        "RefundAmount": np.full(90, 50.0),
        "Orders": rng.integers(20, 60, size=90),
        "Quantity": rng.integers(100, 300, size=90),
    })
