"""Tests for data_validation module."""

import pandas as pd
import pytest

from src.data_validation import (
    audit_customer_id_revenue,
    clean_dataset_with_rationale,
    validate_dataset,
)


def test_missing_columns_validation():
    """Verify that datasets lacking expected columns fail validation and report missing fields."""
    incomplete_df = pd.DataFrame({
        "InvoiceNo": ["10001"],
        "StockCode": ["ITEM_A"],
        "Quantity": [1],
    })

    report = validate_dataset(incomplete_df)
    assert not report.is_valid
    assert "Description" in report.missing_columns
    assert "InvoiceDate" in report.missing_columns
    assert "UnitPrice" in report.missing_columns


def test_repeated_invoices_not_treated_as_duplicates(synthetic_retail_df):
    """Verify that multiple line items sharing the same InvoiceNo are recognized as valid line items, not duplicates."""
    report = validate_dataset(synthetic_retail_df)
    assert report.is_valid
    assert report.exact_duplicate_rows == 1
    assert report.unique_invoices == 5
    assert report.invoices_with_multiple_items >= 1


def test_clean_dataset_with_rationale_immutability(synthetic_retail_df):
    """Verify cleaning does NOT mutate the original raw DataFrame in-place."""
    raw_copy_before = synthetic_retail_df.copy(deep=True)
    cleaned_df, audit = clean_dataset_with_rationale(synthetic_retail_df)

    pd.testing.assert_frame_equal(synthetic_retail_df, raw_copy_before)
    assert len(cleaned_df) == len(synthetic_retail_df) - 1
    assert audit["exact_duplicates_removed"] == 1


def test_clean_dataset_idempotency(synthetic_retail_df):
    """Verify that cleaning is idempotent: running it repeatedly produces identical results."""
    cleaned_1, audit_1 = clean_dataset_with_rationale(synthetic_retail_df)
    cleaned_2, audit_2 = clean_dataset_with_rationale(synthetic_retail_df)

    pd.testing.assert_frame_equal(cleaned_1, cleaned_2)
    assert audit_1["cleaned_rows"] == audit_2["cleaned_rows"]


def test_preservation_of_guest_customers(synthetic_retail_df):
    """Verify that missing customer IDs are preserved (tagged as Guest) rather than dropped."""
    cleaned_df, audit = clean_dataset_with_rationale(synthetic_retail_df, impute_guest_customers=True)
    guest_rows = cleaned_df[cleaned_df["CustomerID"] == "Guest"]
    assert len(guest_rows) == 3


def test_audit_customer_id_revenue_no_missing():
    """Verify dynamic CustomerID audit when zero records are missing."""
    complete_df = pd.DataFrame({
        "InvoiceNo": ["1001", "1002"],
        "StockCode": ["A", "B"],
        "Quantity": [10, 5],
        "UnitPrice": [2.0, 4.0],
        "CustomerID": [123, 456],
    })
    audit = audit_customer_id_revenue(complete_df)
    assert audit["missing_count"] == 0
    assert audit["missing_percentage"] == 0.0
    assert audit["missing_revenue_gbp"] == 0.0
    assert "No CustomerID values are missing" in audit["summary_text"]


def test_audit_customer_id_revenue_with_missing(synthetic_retail_df):
    """Verify dynamic CustomerID revenue calculation computes actual numbers, not hardcoded ~25%."""
    audit = audit_customer_id_revenue(synthetic_retail_df)
    assert audit["missing_count"] == 3
    assert audit["missing_percentage"] > 0
    # synthetic_retail_df has missing IDs on:
    # row 4: Qty=1, Price=25 -> 25
    # row 5: Qty=-4, Price=0 -> 0
    # row 6: Qty=1, Price=-50 -> -50
    # Net missing rev = 25 - 50 = -25.0
    assert audit["missing_revenue_gbp"] == -25.0
    assert "missing records" in audit["summary_text"]
    assert "25%" not in audit["summary_text"]  # Must not contain hardcoded 25%


def test_empty_dataframe_validation():
    """Verify empty dataframe validation returns structured invalid report without crashing."""
    empty_df = pd.DataFrame()
    report = validate_dataset(empty_df)
    assert not report.is_valid
    assert report.total_raw_rows == 0
    assert "Dataset is empty." in report.warnings
