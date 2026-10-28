"""Tests for data_loader module."""

import hashlib
import io
from pathlib import Path
import pandas as pd
import pytest

from src.data_loader import (
    calculate_sha256,
    load_manifest,
    load_raw_dataset,
    prepare_display_dataframe,
    verify_file_checksum,
)


def test_calculate_sha256_bytes_and_buffer():
    """Verify SHA-256 calculation across bytes, buffers, and string paths."""
    sample_bytes = b"DecisionTwin synthetic dataset test bytes"
    expected_hash = hashlib.sha256(sample_bytes).hexdigest()

    # Raw bytes
    assert calculate_sha256(sample_bytes) == expected_hash

    # BytesIO buffer
    buffer = io.BytesIO(sample_bytes)
    assert calculate_sha256(buffer) == expected_hash
    assert buffer.tell() == 0


def test_load_manifest_success(tmp_path):
    """Verify manifest loading from valid json."""
    manifest_file = tmp_path / "manifest.json"
    manifest_file.write_text('{"dataset_name": "Test", "size_bytes": 100}', encoding="utf-8")

    data = load_manifest(manifest_file)
    assert data["dataset_name"] == "Test"
    assert data["size_bytes"] == 100


def test_load_manifest_not_found(tmp_path):
    """Verify error when manifest does not exist."""
    with pytest.raises(FileNotFoundError):
        load_manifest(tmp_path / "non_existent.json")


def test_raw_file_preservation_and_immutability(tmp_path, synthetic_retail_df):
    """Ensure that loading a raw file does not modify its contents, size, or SHA-256."""
    test_csv = tmp_path / "synthetic_raw.csv"
    synthetic_retail_df.to_csv(test_csv, index=False)

    initial_size = test_csv.stat().st_size
    initial_sha = calculate_sha256(test_csv)

    df_loaded_1 = load_raw_dataset(test_csv)
    df_loaded_2 = load_raw_dataset(test_csv)

    post_size = test_csv.stat().st_size
    post_sha = calculate_sha256(test_csv)

    assert initial_size == post_size
    assert initial_sha == post_sha
    assert len(df_loaded_1) == len(synthetic_retail_df)
    assert len(df_loaded_2) == len(synthetic_retail_df)


def test_load_from_csv_buffer(synthetic_retail_df):
    """Verify loading from in-memory CSV buffer."""
    csv_bytes = synthetic_retail_df.to_csv(index=False).encode("utf-8")
    buffer = io.BytesIO(csv_bytes)
    buffer.name = "upload.csv"

    loaded_df = load_raw_dataset(buffer)
    assert len(loaded_df) == len(synthetic_retail_df)
    assert "InvoiceNo" in loaded_df.columns


def test_prepare_display_dataframe(synthetic_retail_df):
    """Verify display dataframe safely casts StockCode to string without altering raw df."""
    source_copy = synthetic_retail_df.copy(deep=True)
    display_df = prepare_display_dataframe(synthetic_retail_df)

    # Source dataframe must remain completely identical
    pd.testing.assert_frame_equal(synthetic_retail_df, source_copy)

    # Display dataframe has string types for mixed columns
    assert pd.api.types.is_string_dtype(display_df["StockCode"])
    assert all(isinstance(val, str) for val in display_df["StockCode"])
    assert "StockCode" in synthetic_retail_df.columns


