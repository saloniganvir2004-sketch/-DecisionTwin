"""DecisionTwin - Data Validation & Integrity Module.

Provides deterministic data validation, duplicate analysis, schema checks,
cancellation audits, dynamic CustomerID revenue impact calculation, and
transparent cleaning with documented business rationales.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from src.data_loader import EXPECTED_COLUMNS


@dataclass
class ValidationReport:
    """Structured report detailing dataset integrity and quality metrics."""

    is_valid: bool
    total_raw_rows: int
    exact_duplicate_rows: int
    duplicate_percentage: float
    unique_invoices: int
    invoices_with_multiple_items: int
    max_items_per_invoice: int
    avg_items_per_invoice: float
    missing_values: Dict[str, int]
    missing_percentages: Dict[str, float]
    cancellation_rows: int
    non_cancellation_negative_qty_rows: int
    negative_unit_price_rows: int
    zero_unit_price_rows: int
    zero_qty_rows: int
    date_min: Optional[str]
    date_max: Optional[str]
    unparseable_dates: int
    customer_id_audit: Dict[str, Any] = field(default_factory=dict)
    missing_columns: List[str] = field(default_factory=list)
    unexpected_columns: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Convert report to dictionary representation."""
        return asdict(self)


def audit_customer_id_revenue(df: pd.DataFrame) -> Dict[str, Any]:
    """Calculate the exact transactional and revenue impact of records with missing CustomerID.

    Does not assume missing IDs are guest checkouts unless validated.
    Explicitly computes the exact revenue contribution rather than using hardcoded estimates.
    """
    total_rows = len(df)
    if total_rows == 0 or "CustomerID" not in df.columns:
        return {
            "has_customer_id_col": "CustomerID" in df.columns,
            "missing_count": 0,
            "missing_percentage": 0.0,
            "missing_revenue_gbp": 0.0,
            "total_revenue_gbp": 0.0,
            "revenue_share_pct": 0.0,
            "summary_text": "CustomerID column is not present in the dataset." if "CustomerID" not in df.columns else "Dataset is empty.",
        }

    missing_mask = df["CustomerID"].isnull() | df["CustomerID"].astype(str).str.strip().isin(["", "nan", "<NA>", "None"])
    missing_count = int(missing_mask.sum())
    missing_pct = round((missing_count / total_rows) * 100, 2)

    # Compute actual revenue contribution if Quantity and UnitPrice exist
    missing_rev = 0.0
    total_rev = 0.0
    rev_share_pct = 0.0

    if "Quantity" in df.columns and "UnitPrice" in df.columns:
        qty = pd.to_numeric(df["Quantity"], errors="coerce").fillna(0)
        price = pd.to_numeric(df["UnitPrice"], errors="coerce").fillna(0.0)
        line_total = qty * price
        total_rev = float(line_total.sum())
        missing_rev = float(line_total[missing_mask].sum())
        if total_rev != 0.0:
            rev_share_pct = round((missing_rev / total_rev) * 100, 2)

    if missing_count == 0:
        summary_text = "No CustomerID values are missing in the uploaded dataset."
    else:
        summary_text = (
            f"CustomerID has {missing_count:,} missing records ({missing_pct}% of total rows). "
            f"These unassigned transactions represent £{missing_rev:,.2f} ({rev_share_pct}% of net calculated revenue). "
            "They are retained to preserve legitimate transaction volume and prevent severe revenue underestimation."
        )

    return {
        "has_customer_id_col": True,
        "missing_count": missing_count,
        "missing_percentage": missing_pct,
        "missing_revenue_gbp": round(missing_rev, 2),
        "total_revenue_gbp": round(total_rev, 2),
        "revenue_share_pct": rev_share_pct,
        "summary_text": summary_text,
    }


def validate_dataset(
    df: pd.DataFrame,
    expected_columns: Optional[List[str]] = None,
) -> ValidationReport:
    """Validate DataFrame integrity without altering the input.

    Inspects schema, exact duplicates, invoice cardinality, cancellation patterns,
    negative values, and date ranges.
    """
    if expected_columns is None:
        expected_columns = EXPECTED_COLUMNS

    actual_columns = list(df.columns)
    missing_cols = [c for c in expected_columns if c not in actual_columns]
    unexpected_cols = [c for c in actual_columns if c not in expected_columns]

    total_rows = len(df)
    warnings: List[str] = []

    if total_rows == 0:
        return ValidationReport(
            is_valid=False,
            total_raw_rows=0,
            exact_duplicate_rows=0,
            duplicate_percentage=0.0,
            unique_invoices=0,
            invoices_with_multiple_items=0,
            max_items_per_invoice=0,
            avg_items_per_invoice=0.0,
            missing_values={},
            missing_percentages={},
            cancellation_rows=0,
            non_cancellation_negative_qty_rows=0,
            negative_unit_price_rows=0,
            zero_unit_price_rows=0,
            zero_qty_rows=0,
            date_min=None,
            date_max=None,
            unparseable_dates=0,
            customer_id_audit=audit_customer_id_revenue(df),
            missing_columns=missing_cols,
            unexpected_columns=unexpected_cols,
            warnings=["Dataset is empty."],
        )

    # 1. Exact duplicates across all columns
    exact_duplicates = int(df.duplicated().sum())
    dup_pct = round((exact_duplicates / total_rows) * 100, 3)
    if exact_duplicates > 0:
        warnings.append(
            f"Found {exact_duplicates:,} exact duplicate rows ({dup_pct}%). "
            "These are identical across all columns (not merely repeated invoice IDs)."
        )

    # 2. Missing values
    missing_vals = {col: int(df[col].isnull().sum()) for col in actual_columns}
    missing_pcts = {
        col: round((count / total_rows) * 100, 2)
        for col, count in missing_vals.items()
    }

    # Dynamic CustomerID Audit
    cust_audit = audit_customer_id_revenue(df)
    if cust_audit["missing_count"] > 0:
        warnings.append(cust_audit["summary_text"])

    # 3. Invoice inspection
    if "InvoiceNo" in df.columns:
        inv_str = df["InvoiceNo"].astype(str).str.strip()
        unique_invoices = int(inv_str.nunique())
        invoice_counts = inv_str.value_counts()
        multiple_item_invoices = int((invoice_counts > 1).sum())
        max_items = int(invoice_counts.max()) if not invoice_counts.empty else 0
        avg_items = round(float(invoice_counts.mean()), 2) if not invoice_counts.empty else 0.0

        cancellation_mask = inv_str.str.startswith(("C", "c"))
        cancellation_rows = int(cancellation_mask.sum())
    else:
        unique_invoices = 0
        multiple_item_invoices = 0
        max_items = 0
        avg_items = 0.0
        cancellation_rows = 0
        cancellation_mask = pd.Series([False] * total_rows, index=df.index)

    # 4. Quantities
    if "Quantity" in df.columns:
        qty_numeric = pd.to_numeric(df["Quantity"], errors="coerce").fillna(0)
        neg_qty_mask = qty_numeric < 0
        non_canc_neg_qty = int((neg_qty_mask & ~cancellation_mask).sum())
        zero_qty = int((qty_numeric == 0).sum())
        if non_canc_neg_qty > 0:
            warnings.append(
                f"Found {non_canc_neg_qty:,} negative quantity rows without 'C' prefix. "
                "These represent internal inventory write-offs or damaged goods."
            )
    else:
        non_canc_neg_qty = 0
        zero_qty = 0

    # 5. UnitPrice
    if "UnitPrice" in df.columns:
        price_numeric = pd.to_numeric(df["UnitPrice"], errors="coerce").fillna(0)
        neg_price_rows = int((price_numeric < 0).sum())
        zero_price_rows = int((price_numeric == 0).sum())
        if neg_price_rows > 0:
            warnings.append(
                f"Found {neg_price_rows} negative unit prices. "
                "These correspond to accounting debt adjustments."
            )
    else:
        neg_price_rows = 0
        zero_price_rows = 0

    # 6. Dates
    unparseable_dates = 0
    date_min = None
    date_max = None
    if "InvoiceDate" in df.columns:
        parsed_dates = pd.to_datetime(df["InvoiceDate"], errors="coerce")
        unparseable_dates = int(parsed_dates.isnull().sum()) - int(df["InvoiceDate"].isnull().sum())
        valid_dates = parsed_dates.dropna()
        if not valid_dates.empty:
            date_min = str(valid_dates.min())
            date_max = str(valid_dates.max())

    is_valid = len(missing_cols) == 0

    return ValidationReport(
        is_valid=is_valid,
        total_raw_rows=total_rows,
        exact_duplicate_rows=exact_duplicates,
        duplicate_percentage=dup_pct,
        unique_invoices=unique_invoices,
        invoices_with_multiple_items=multiple_item_invoices,
        max_items_per_invoice=max_items,
        avg_items_per_invoice=avg_items,
        missing_values=missing_vals,
        missing_percentages=missing_pcts,
        cancellation_rows=cancellation_rows,
        non_cancellation_negative_qty_rows=non_canc_neg_qty,
        negative_unit_price_rows=neg_price_rows,
        zero_unit_price_rows=zero_price_rows,
        zero_qty_rows=zero_qty,
        date_min=date_min,
        date_max=date_max,
        unparseable_dates=unparseable_dates,
        customer_id_audit=cust_audit,
        missing_columns=missing_cols,
        unexpected_columns=unexpected_cols,
        warnings=warnings,
    )


def clean_dataset_with_rationale(
    raw_df: pd.DataFrame,
    drop_exact_duplicates: bool = True,
    impute_guest_customers: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Deterministically clean a raw DataFrame copy while maintaining full auditability.

    Principles:
    1. Input raw_df is strictly unmodified.
    2. Repeated calls are idempotent.
    3. No transaction or cancellation is silently removed.
    4. Business rationales and dynamically computed counts/revenues are explicitly recorded.
    """
    df = raw_df.copy(deep=True)
    raw_count = len(df)
    rationales: List[Dict[str, Any]] = []

    # 1. Exact duplicates handling
    exact_duplicates_count = int(df.duplicated().sum())
    if drop_exact_duplicates and exact_duplicates_count > 0:
        df = df.drop_duplicates().reset_index(drop=True)
        rationales.append({
            "action": "Deduplicate exact duplicates",
            "records_affected": exact_duplicates_count,
            "business_rationale": (
                "Identical rows across all columns represent repeated logging or transmission "
                "re-tries. Removed to avoid double-counting sales."
            ),
        })
    else:
        rationales.append({
            "action": "Retain exact duplicates",
            "records_affected": 0,
            "business_rationale": "Exact duplicates preserved as requested.",
        })

    # 2. Type casting and trimming
    if "InvoiceNo" in df.columns:
        df["InvoiceNo"] = df["InvoiceNo"].astype(str).str.strip()
    if "StockCode" in df.columns:
        df["StockCode"] = df["StockCode"].astype(str).str.strip()
    if "Description" in df.columns:
        df["Description"] = df["Description"].astype(str).str.strip()
    if "Country" in df.columns:
        df["Country"] = df["Country"].astype(str).str.strip()
    if "Quantity" in df.columns:
        df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce").fillna(0).astype(int)
    if "UnitPrice" in df.columns:
        df["UnitPrice"] = pd.to_numeric(df["UnitPrice"], errors="coerce").fillna(0.0).astype(float)
    if "InvoiceDate" in df.columns:
        df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")

    # 3. Line Total Calculation
    if "Quantity" in df.columns and "UnitPrice" in df.columns:
        df["LineTotal"] = (df["Quantity"] * df["UnitPrice"]).round(2)

    # 4. Categorize Cancellations vs Adjustments
    if "InvoiceNo" in df.columns and "Quantity" in df.columns:
        is_canc = df["InvoiceNo"].str.startswith(("C", "c"))
        df["IsCancellation"] = is_canc

        is_adj = (df["Quantity"] < 0) & (~is_canc)
        df["IsAdjustment"] = is_adj

        is_bad_debt = df["UnitPrice"] < 0
        df["IsAccountingAdjustment"] = is_bad_debt

        rationales.append({
            "action": "Flag cancellations and adjustments",
            "records_affected": int(is_canc.sum() + is_adj.sum() + is_bad_debt.sum()),
            "business_rationale": (
                "Cancellations (InvoiceNo with 'C') and adjustments (damaged items, bad debt) "
                "are preserved and tagged with boolean flags (IsCancellation, IsAdjustment, "
                "IsAccountingAdjustment) so simulation and revenue models can handle refunds "
                "without data loss."
            ),
        })

    # 5. CustomerID Treatment (Dynamic Revenue Impact)
    if "CustomerID" in df.columns:
        missing_customers = int(df["CustomerID"].isnull().sum())
        if impute_guest_customers and missing_customers > 0:
            # Dynamically calculate the revenue share of missing CustomerID records
            if "LineTotal" in df.columns:
                missing_rev = float(df[df["CustomerID"].isnull()]["LineTotal"].sum())
                total_rev = float(df["LineTotal"].sum())
                rev_pct = round((missing_rev / total_rev) * 100, 1) if total_rev != 0 else 0.0
                rev_desc = f", representing £{missing_rev:,.2f} ({rev_pct}%) of net calculated transaction volume"
            else:
                rev_desc = ""

            df["CustomerID"] = df["CustomerID"].astype(object).fillna("Guest")
            rationales.append({
                "action": "Preserve unassigned CustomerIDs",
                "records_affected": missing_customers,
                "business_rationale": (
                    f"{missing_customers:,} transactions lacked registered Customer IDs{rev_desc}. "
                    "Retained as 'Guest' to maintain legitimate retail transactions and sales "
                    "volume without arbitrary deletion."
                ),
            })

    cleaned_count = len(df)
    audit_summary = {
        "raw_rows": raw_count,
        "cleaned_rows": cleaned_count,
        "exact_duplicates_removed": exact_duplicates_count if drop_exact_duplicates else 0,
        "unique_invoices": int(df["InvoiceNo"].nunique()) if "InvoiceNo" in df.columns else 0,
        "rationales": rationales,
    }

    return df, audit_summary
