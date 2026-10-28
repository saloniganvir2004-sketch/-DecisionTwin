"""DecisionTwin - Data Loader Module.

Responsible for safely, immutably loading data from files (Excel/CSV)
or in-memory file buffers with SHA-256 checksum verification.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import BinaryIO, Union
import zipfile

import pandas as pd

DEFAULT_RAW_PATH = Path("data/raw/Online Retail.xlsx")
DEFAULT_ZIP_PATH = Path("data/raw/online_retail.zip")
DEFAULT_MANIFEST_PATH = Path("data/manifest.json")

EXPECTED_COLUMNS = [
    "InvoiceNo",
    "StockCode",
    "Description",
    "Quantity",
    "InvoiceDate",
    "UnitPrice",
    "CustomerID",
    "Country",
]


def calculate_sha256(source: Union[str, Path, BinaryIO, bytes]) -> str:
    """Compute SHA-256 hex digest of a file path, file buffer, or raw bytes."""
    sha256_hash = hashlib.sha256()

    if isinstance(source, (str, Path)):
        with open(source, "rb") as f:
            for byte_block in iter(lambda: f.read(65536), b""):
                sha256_hash.update(byte_block)
    elif isinstance(source, bytes):
        sha256_hash.update(source)
    else:
        # Assumed BinaryIO / file-like buffer
        current_pos = source.tell()
        source.seek(0)
        for byte_block in iter(lambda: source.read(65536), b""):
            sha256_hash.update(byte_block)
        source.seek(current_pos)

    return sha256_hash.hexdigest()


def load_manifest(manifest_path: Union[str, Path] = DEFAULT_MANIFEST_PATH) -> dict:
    """Load the dataset manifest json file."""
    path = Path(manifest_path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset manifest not found at: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def verify_file_checksum(
    file_path: Union[str, Path],
    expected_sha256: str,
) -> bool:
    """Check if the given file matches the expected SHA-256 checksum."""
    actual = calculate_sha256(file_path)
    return actual.lower() == expected_sha256.lower()


def load_raw_dataset(
    source: Union[str, Path, BinaryIO] = DEFAULT_RAW_PATH,
    nrows: int | None = None,
) -> pd.DataFrame:
    """Safely load the raw dataset into a DataFrame without modifying the source.

    Supports Excel (.xlsx, .xls) and CSV (.csv) formats from paths or buffer objects.
    Extracts from zip if zip path is provided.
    """
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            # If default .xlsx is absent, check if zip archive exists and unpack
            if path == DEFAULT_RAW_PATH and DEFAULT_ZIP_PATH.is_file():
                with zipfile.ZipFile(DEFAULT_ZIP_PATH, "r") as z:
                    z.extractall(DEFAULT_RAW_PATH.parent)

        if not path.exists():
            raise FileNotFoundError(
                f"Dataset file not found at: {path}. "
                "Please download the official UCI Online Retail dataset to data/raw/Online Retail.xlsx"
            )

        suffix = path.suffix.lower()
        if suffix in [".xlsx", ".xls"]:
            df = pd.read_excel(path, engine="openpyxl", nrows=nrows)
        elif suffix == ".csv":
            df = pd.read_csv(path, nrows=nrows)
        elif suffix == ".zip":
            with zipfile.ZipFile(path, "r") as zf:
                excel_files = [f for f in zf.namelist() if f.endswith((".xlsx", ".xls"))]
                if not excel_files:
                    raise ValueError(f"No Excel file found inside archive: {path}")
                with zf.open(excel_files[0]) as ef:
                    df = pd.read_excel(ef, engine="openpyxl", nrows=nrows)
        else:
            raise ValueError(f"Unsupported file format: {suffix}. Supported: .xlsx, .xls, .csv, .zip")
    else:
        # Buffer-based loading (Streamlit UploadedFile or BytesIO)
        name = getattr(source, "name", "").lower()
        if name.endswith(".csv"):
            df = pd.read_csv(source, nrows=nrows)
        elif name.endswith((".xlsx", ".xls")):
            df = pd.read_excel(source, engine="openpyxl", nrows=nrows)
        else:
            # Try reading as excel first, then fallback to csv
            try:
                df = pd.read_excel(source, engine="openpyxl", nrows=nrows)
            except Exception:
                source.seek(0)
                df = pd.read_csv(source, nrows=nrows)

    # Return pure copy
    return df.copy(deep=True)


def prepare_display_dataframe(df: pd.DataFrame, max_rows: int | None = None) -> pd.DataFrame:
    """Produce a presentation-safe copy of the DataFrame for Streamlit/PyArrow rendering.

    Fixes mixed-type StockCode and CustomerID columns to avoid PyArrow serialization errors,
    without altering any underlying raw data.
    """
    display_df = df.head(max_rows).copy(deep=True) if max_rows is not None else df.copy(deep=True)
    if "StockCode" in display_df.columns:
        display_df["StockCode"] = display_df["StockCode"].astype(str)
    if "CustomerID" in display_df.columns:
        display_df["CustomerID"] = display_df["CustomerID"].astype(str).replace({"nan": "Guest", "<NA>": "Guest", "None": "Guest"})
    if "InvoiceNo" in display_df.columns:
        display_df["InvoiceNo"] = display_df["InvoiceNo"].astype(str)
    if "Description" in display_df.columns:
        display_df["Description"] = display_df["Description"].fillna("No Description").astype(str)
    if "Country" in display_df.columns:
        display_df["Country"] = display_df["Country"].astype(str)
    return display_df
