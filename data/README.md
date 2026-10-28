# DecisionTwin — Data Directory

## Dataset: UCI Online Retail

- **Official Source**: [UCI Machine Learning Repository: Online Retail](https://archive.ics.uci.edu/dataset/352/online+retail)
- **Direct Download URL**: `https://archive.ics.uci.edu/static/public/352/online+retail.zip`
- **Location**: `data/raw/Online Retail.xlsx` (immutable raw file, excluded from Git)
- **Manifest**: `data/manifest.json`

## Manual Download Instructions

If automated download is unavailable or blocked by network policies:
1. Open [UCI Online Retail Dataset](https://archive.ics.uci.edu/dataset/352/online+retail) in your browser.
2. Download the `online+retail.zip` archive or directly download from `https://archive.ics.uci.edu/static/public/352/online+retail.zip`.
3. Extract `Online Retail.xlsx`.
4. Place `Online Retail.xlsx` into `data/raw/Online Retail.xlsx`.
5. Verify the SHA-256 checksum:
   ```bash
   shasum -a 256 "data/raw/Online Retail.xlsx"
   # Expected: 43465a06f2ccf7c8b5bd2892bc7defb52f97487934fe93b16ae4c3936424676d
   ```

## Schema & Column Definitions

| Column | Type | Description |
| :--- | :--- | :--- |
| `InvoiceNo` | String / Object | 6-digit transaction identifier. Codes starting with `C` denote cancellations. Repeated invoice numbers are expected because an invoice contains multiple line items. |
| `StockCode` | String / Object | Unique product/item identifier. Display copies must be explicitly cast to string to avoid mixed-type Arrow issues. |
| `Description` | String / Object | Product description / nominal item name. |
| `Quantity` | Integer | Units per line item. Negative values indicate cancellations (`C` invoices) or inventory adjustments. |
| `InvoiceDate` | Datetime | Timestamp of transaction generation (`%Y-%m-%d %H:%M:%S`). |
| `UnitPrice` | Float | Unit price in GBP (£). Values `<= 0` denote accounting adjustments or administrative write-offs. |
| `CustomerID` | Float / String | Unique 5-digit customer ID. Missing values indicate guest / unregistered checkouts. |
| `Country` | String | Country of client residence. |

## Integrity & Immutability Rules

1. **Raw Immutability**: The raw file in `data/raw/` is treated as strictly read-only and never modified in place.
2. **Transaction Key**: Because each invoice contains multiple products, `InvoiceNo` alone is not a primary key. Repeated `InvoiceNo` values are valid line items. Exact duplicate rows (identical across all columns) are tracked separately and not silently deleted without audit reporting.
3. **Cancellations & Adjustments**: Negative quantities and unit prices are preserved and categorized with explicit business rationale rather than silently purged.
4. **Deterministic Cleaning**: All data processing pipelines operate purely functionally on copies, ensuring idempotency and repeatability.
