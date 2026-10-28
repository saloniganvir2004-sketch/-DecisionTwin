"""DecisionTwin - Business KPI & Analytics Module.

Provides descriptive, cohort, and trend analytics on validated retail datasets.
Calculations strictly distinguish Gross Revenue, Refunds/Cancellations, and Net Revenue.
Includes lightweight Plotly visualization builders adhering to the DecisionTwin light theme.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# Official DecisionTwin Light Palette
THEME = {
    "sea_blue": "#6BB7C8",
    "dark_peach": "#D98F79",
    "mint_green": "#A8DCC3",
    "blush_pink": "#F2B8C6",
    "bg_color": "#FAF8F5",
    "card_bg": "#FFFFFF",
    "text_dark": "#293744",
    "grid_color": "#E9E5DE",
}


def compute_baseline_kpis(df: pd.DataFrame) -> Dict[str, Any]:
    """Calculate core high-level business metrics from cleaned retail data.

    Treatment of Cancellations:
    - Gross Revenue: Total sales from non-cancellation orders (Quantity > 0, UnitPrice > 0).
    - Refund Amount: Total value returned/cancelled (Quantity < 0 or Invoice starting with C).
    - Net Revenue: Gross Revenue - absolute refund value.
    - Orders: Distinct non-cancellation invoices.
    - Cancellations: Distinct cancellation invoices.
    """
    if df.empty:
        return {
            "gross_revenue": 0.0,
            "refund_amount": 0.0,
            "net_revenue": 0.0,
            "total_orders": 0,
            "cancelled_orders": 0,
            "cancellation_rate_pct": 0.0,
            "unique_customers": 0,
            "total_items_sold": 0,
            "avg_order_value": 0.0,
        }

    # LineTotal calculation if missing
    if "LineTotal" in df.columns:
        line_total = df["LineTotal"]
    else:
        line_total = (df["Quantity"] * df["UnitPrice"]).round(2)

    if "IsCancellation" in df.columns:
        is_canc = df["IsCancellation"]
    elif "InvoiceNo" in df.columns:
        is_canc = df["InvoiceNo"].astype(str).str.startswith(("C", "c"))
    else:
        is_canc = pd.Series([False] * len(df), index=df.index)

    # Positive sales vs refunds
    gross_mask = (~is_canc) & (line_total > 0)
    refund_mask = is_canc | (line_total < 0)

    gross_revenue = float(line_total[gross_mask].sum())
    refund_amount = float(abs(line_total[refund_mask].sum()))
    net_revenue = gross_revenue - refund_amount

    inv_series = df["InvoiceNo"].astype(str) if "InvoiceNo" in df.columns else pd.Series(range(len(df)))
    total_orders = int(inv_series[~is_canc].nunique())
    cancelled_orders = int(inv_series[is_canc].nunique())
    total_invoices = total_orders + cancelled_orders
    cancellation_rate = round((cancelled_orders / total_invoices * 100), 2) if total_invoices > 0 else 0.0

    unique_customers = int(df["CustomerID"].nunique()) if "CustomerID" in df.columns else 0
    total_items_sold = int(df.loc[gross_mask, "Quantity"].sum()) if "Quantity" in df.columns else 0
    avg_order_value = round(net_revenue / total_orders, 2) if total_orders > 0 else 0.0

    return {
        "gross_revenue": round(gross_revenue, 2),
        "refund_amount": round(refund_amount, 2),
        "net_revenue": round(net_revenue, 2),
        "total_orders": total_orders,
        "cancelled_orders": cancelled_orders,
        "cancellation_rate_pct": cancellation_rate,
        "unique_customers": unique_customers,
        "total_items_sold": total_items_sold,
        "avg_order_value": avg_order_value,
    }


def compute_monthly_trends(df: pd.DataFrame) -> pd.DataFrame:
    """Compute monthly aggregated financial and operational metrics."""
    if df.empty or "InvoiceDate" not in df.columns:
        return pd.DataFrame(columns=[
            "YearMonth", "Period", "GrossRevenue", "RefundAmount", "NetRevenue", "OrdersCount", "CancellationsCount"
        ])

    df_copy = df.copy()
    if not pd.api.types.is_datetime64_any_dtype(df_copy["InvoiceDate"]):
        df_copy["InvoiceDate"] = pd.to_datetime(df_copy["InvoiceDate"], errors="coerce")
    df_copy = df_copy.dropna(subset=["InvoiceDate"])

    if df_copy.empty:
        return pd.DataFrame()

    df_copy["YearMonth"] = df_copy["InvoiceDate"].dt.to_period("M")
    df_copy["Period"] = df_copy["YearMonth"].astype(str)

    if "LineTotal" not in df_copy.columns:
        df_copy["LineTotal"] = (df_copy["Quantity"] * df_copy["UnitPrice"]).round(2)

    if "IsCancellation" in df_copy.columns:
        is_canc = df_copy["IsCancellation"]
    else:
        is_canc = df_copy["InvoiceNo"].astype(str).str.startswith(("C", "c"))

    df_copy["GrossRev"] = df_copy["LineTotal"].where((~is_canc) & (df_copy["LineTotal"] > 0), 0.0)
    df_copy["RefundRev"] = df_copy["LineTotal"].where(is_canc | (df_copy["LineTotal"] < 0), 0.0).abs()

    grouped = df_copy.groupby("Period").agg(
        GrossRevenue=("GrossRev", "sum"),
        RefundAmount=("RefundRev", "sum"),
        OrdersCount=("InvoiceNo", lambda s: s[~is_canc.loc[s.index]].nunique()),
        CancellationsCount=("InvoiceNo", lambda s: s[is_canc.loc[s.index]].nunique()),
    ).reset_index()

    grouped["GrossRevenue"] = grouped["GrossRevenue"].round(2)
    grouped["RefundAmount"] = grouped["RefundAmount"].round(2)
    grouped["NetRevenue"] = (grouped["GrossRevenue"] - grouped["RefundAmount"]).round(2)

    return grouped


def get_top_products(
    df: pd.DataFrame,
    top_n: int = 10,
    by: str = "NetRevenue",
) -> pd.DataFrame:
    """Retrieve top performing products by NetRevenue or UnitsSold."""
    if df.empty or "StockCode" not in df.columns:
        return pd.DataFrame()

    df_copy = df.copy()
    if "LineTotal" not in df_copy.columns:
        df_copy["LineTotal"] = (df_copy["Quantity"] * df_copy["UnitPrice"]).round(2)

    grouped = df_copy.groupby("StockCode").agg(
        Description=("Description", lambda s: s.dropna().iloc[0] if not s.dropna().empty else "Unknown"),
        UnitsSold=("Quantity", lambda s: s[s > 0].sum()),
        UnitsReturned=("Quantity", lambda s: abs(s[s < 0].sum())),
        NetRevenue=("LineTotal", "sum"),
        TransactionCount=("InvoiceNo", "count"),
    ).reset_index()

    grouped["NetRevenue"] = grouped["NetRevenue"].round(2)
    grouped["NetUnits"] = grouped["UnitsSold"] - grouped["UnitsReturned"]
    grouped["StockCode"] = grouped["StockCode"].astype(str)

    sort_col = "NetRevenue" if by == "NetRevenue" else "UnitsSold"
    return grouped.sort_values(by=sort_col, ascending=False).head(top_n).reset_index(drop=True)


def get_country_breakdown(df: pd.DataFrame, top_n: int = 8) -> pd.DataFrame:
    """Calculate geographical distribution of net revenue and orders."""
    if df.empty or "Country" not in df.columns:
        return pd.DataFrame()

    df_copy = df.copy()
    if "LineTotal" not in df_copy.columns:
        df_copy["LineTotal"] = (df_copy["Quantity"] * df_copy["UnitPrice"]).round(2)

    grouped = df_copy.groupby("Country").agg(
        NetRevenue=("LineTotal", "sum"),
        Orders=("InvoiceNo", "nunique"),
        Customers=("CustomerID", "nunique"),
    ).reset_index()

    grouped["NetRevenue"] = grouped["NetRevenue"].round(2)
    total_rev = grouped["NetRevenue"].sum()
    grouped["RevenueSharePct"] = ((grouped["NetRevenue"] / total_rev) * 100).round(2) if total_rev > 0 else 0.0

    return grouped.sort_values(by="NetRevenue", ascending=False).head(top_n).reset_index(drop=True)


def generate_business_attention_alerts(df: pd.DataFrame) -> List[Dict[str, str]]:
    """Synthesize data-driven operational alerts from the actual dataset."""
    alerts: List[Dict[str, str]] = []
    if df.empty:
        return alerts

    kpis = compute_baseline_kpis(df)

    # 1. Cancellation rate alert
    canc_rate = kpis["cancellation_rate_pct"]
    if canc_rate > 10.0:
        alerts.append({
            "level": "warning",
            "title": f"Elevated Cancellation Rate ({canc_rate}%)",
            "message": (
                f"{kpis['cancelled_orders']:,} cancellation invoices recorded against "
                f"{kpis['total_orders']:,} completed orders. Return management protocol recommended."
            ),
        })
    elif canc_rate > 0:
        alerts.append({
            "level": "info",
            "title": f"Cancellation Rate ({canc_rate}%)",
            "message": "Cancellation and refund ratios remain within expected e-commerce parameters (<10%).",
        })

    # 2. Guest checkout exposure
    if "CustomerID" in df.columns:
        missing_cust = df["CustomerID"].isin(["Guest", "nan", None]).sum() + df["CustomerID"].isnull().sum()
        guest_pct = round(missing_cust / len(df) * 100, 1) if len(df) > 0 else 0
        if guest_pct > 20:
            alerts.append({
                "level": "attention",
                "title": f"Guest Checkout Share ({guest_pct}%)",
                "message": (
                    f"{guest_pct}% of transactions lack registered customer loyalty IDs. "
                    "Converting guests via post-purchase incentives represents immediate LTV upside."
                ),
            })

    # 3. Country concentration risk
    if "Country" in df.columns:
        country_df = get_country_breakdown(df, top_n=2)
        if not country_df.empty:
            top_country = country_df.iloc[0]["Country"]
            top_share = country_df.iloc[0]["RevenueSharePct"]
            if top_share > 70:
                alerts.append({
                    "level": "warning",
                    "title": f"Geographic Concentration ({top_country}: {top_share}%)",
                    "message": (
                        f"{top_country} generates {top_share}% of total net revenue. "
                        "Regional supply chain shocks pose an outsized dependency risk."
                    ),
                })

    return alerts


# ---------------------------------------------------------------------------
# PLOTLY LIGHT-THEME VISUALIZATION BUILDERS
# ---------------------------------------------------------------------------

def apply_plotly_theme(fig: go.Figure, title: str = "", height: int = 360) -> go.Figure:
    """Apply consistent light-theme typography, margins, and palette to Plotly figures."""
    fig.update_layout(
        title={
            "text": f"<b>{title}</b>" if title else "",
            "font": {"size": 15, "color": THEME["text_dark"], "family": "Inter, sans-serif"},
            "x": 0.01,
            "xanchor": "left",
        },
        paper_bgcolor=THEME["card_bg"],
        plot_bgcolor=THEME["card_bg"],
        font={"color": THEME["text_dark"], "family": "Inter, sans-serif", "size": 12},
        height=height,
        margin={"l": 40, "r": 20, "t": 45, "b": 40},
        hoverlabel={"bgcolor": "#FFFFFF", "font_size": 12, "font_color": THEME["text_dark"]},
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "right",
            "x": 1,
            "font": {"size": 11},
        },
    )
    fig.update_xaxes(
        showgrid=True,
        gridwidth=1,
        gridcolor=THEME["grid_color"],
        zeroline=False,
        linecolor=THEME["grid_color"],
    )
    fig.update_yaxes(
        showgrid=True,
        gridwidth=1,
        gridcolor=THEME["grid_color"],
        zeroline=False,
        linecolor=THEME["grid_color"],
    )
    return fig


def plot_monthly_revenue_trend(monthly_df: pd.DataFrame) -> go.Figure:
    """Create a Plotly bar chart for Monthly Net Revenue vs Refunds."""
    fig = go.Figure()
    if monthly_df.empty:
        return apply_plotly_theme(fig, "Monthly Revenue Trend (No Data)")

    fig.add_trace(go.Bar(
        x=monthly_df["Period"],
        y=monthly_df["NetRevenue"],
        name="Net Revenue (£)",
        marker_color=THEME["sea_blue"],
        hovertemplate="Period: %{x}<br>Net Revenue: £%{y:,.2f}<extra></extra>",
    ))
    fig.add_trace(go.Bar(
        x=monthly_df["Period"],
        y=monthly_df["RefundAmount"],
        name="Refunds/Returns (£)",
        marker_color=THEME["blush_pink"],
        hovertemplate="Period: %{x}<br>Refunds: £%{y:,.2f}<extra></extra>",
    ))
    fig.update_layout(barmode="group")
    return apply_plotly_theme(fig, "Monthly Net Revenue & Refunds (£)")


def plot_order_trends(monthly_df: pd.DataFrame) -> go.Figure:
    """Create a line chart tracking Completed Orders vs Cancellations."""
    fig = go.Figure()
    if monthly_df.empty:
        return apply_plotly_theme(fig, "Order Volume Trend (No Data)")

    fig.add_trace(go.Scatter(
        x=monthly_df["Period"],
        y=monthly_df["OrdersCount"],
        mode="lines+markers",
        name="Completed Orders",
        line={"color": THEME["sea_blue"], "width": 3},
        marker={"size": 6},
        hovertemplate="Period: %{x}<br>Completed Orders: %{y:,}<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=monthly_df["Period"],
        y=monthly_df["CancellationsCount"],
        mode="lines+markers",
        name="Cancellations ('C')",
        line={"color": THEME["dark_peach"], "width": 2, "dash": "dot"},
        marker={"size": 5},
        hovertemplate="Period: %{x}<br>Cancellations: %{y:,}<extra></extra>",
    ))
    return apply_plotly_theme(fig, "Monthly Order & Cancellation Volume")


def plot_product_ranking(products_df: pd.DataFrame) -> go.Figure:
    """Create a horizontal bar chart of top products by Net Revenue."""
    fig = go.Figure()
    if products_df.empty:
        return apply_plotly_theme(fig, "Top Products (No Data)")

    df_sorted = products_df.sort_values(by="NetRevenue", ascending=True)
    # Shorten description for readability
    short_labels = [
        f"{row['StockCode']}: {str(row['Description'])[:22]}..."
        for _, row in df_sorted.iterrows()
    ]

    fig.add_trace(go.Bar(
        y=short_labels,
        x=df_sorted["NetRevenue"],
        orientation="h",
        marker_color=THEME["mint_green"],
        hovertemplate="Product: %{y}<br>Net Revenue: £%{x:,.2f}<extra></extra>",
    ))
    return apply_plotly_theme(fig, "Top 10 Products by Net Revenue (£)")


def plot_country_comparison(country_df: pd.DataFrame) -> go.Figure:
    """Create a bar chart comparing regional revenue."""
    fig = go.Figure()
    if country_df.empty:
        return apply_plotly_theme(fig, "Country Comparison (No Data)")

    fig.add_trace(go.Bar(
        x=country_df["Country"],
        y=country_df["NetRevenue"],
        marker_color=THEME["dark_peach"],
        hovertemplate="Country: %{x}<br>Net Revenue: £%{y:,.2f}<extra></extra>",
    ))
    return apply_plotly_theme(fig, "Regional Net Revenue Distribution (£)")


def plot_conformal_forecast_chart(
    historical_daily: pd.DataFrame,
    test_forecast_df: pd.DataFrame,
    conf_level: float = 0.90,
) -> go.Figure:
    """Plot historical test actuals against ML predictions and shaded conformal intervals."""
    fig = go.Figure()

    # Recent historical test window
    fig.add_trace(go.Scatter(
        x=test_forecast_df["Date"],
        y=test_forecast_df["NetRevenue"],
        mode="lines+markers",
        name="Actual Net Revenue",
        line={"color": THEME["text_dark"], "width": 2},
        marker={"size": 5},
    ))

    # ML Forecast
    fig.add_trace(go.Scatter(
        x=test_forecast_df["Date"],
        y=test_forecast_df["Predicted_NetRevenue"],
        mode="lines",
        name="ML Model Forecast",
        line={"color": THEME["sea_blue"], "width": 3},
    ))

    # Baseline Forecast
    if "Baseline_Predicted" in test_forecast_df.columns:
        fig.add_trace(go.Scatter(
            x=test_forecast_df["Date"],
            y=test_forecast_df["Baseline_Predicted"],
            mode="lines",
            name="7-Day Rolling Baseline",
            line={"color": "#9E9E9E", "width": 1.5, "dash": "dash"},
        ))

    # Conformal Prediction Bands
    if "Lower_Bound" in test_forecast_df.columns and "Upper_Bound" in test_forecast_df.columns:
        fig.add_trace(go.Scatter(
            x=test_forecast_df["Date"],
            y=test_forecast_df["Upper_Bound"],
            mode="lines",
            line={"width": 0},
            showlegend=False,
            hoverinfo="skip",
        ))
        fig.add_trace(go.Scatter(
            x=test_forecast_df["Date"],
            y=test_forecast_df["Lower_Bound"],
            mode="lines",
            line={"width": 0},
            fill="tonexty",
            fillcolor="rgba(107, 183, 200, 0.20)",
            name=f"{int(conf_level * 100)}% Conformal Interval",
        ))

    return apply_plotly_theme(fig, f"Chronological Sales Forecast & {int(conf_level*100)}% Conformal Prediction Bounds", height=400)


def plot_simulation_distributions(scenarios: Dict[str, Any]) -> go.Figure:
    """Plot comparative Monte Carlo simulated outcome distributions."""
    fig = go.Figure()
    colors = [THEME["sea_blue"], THEME["dark_peach"], THEME["mint_green"], THEME["blush_pink"]]

    for i, (name, outcome) in enumerate(scenarios.items()):
        vals = outcome.simulated_values
        if not vals:
            continue
        c = colors[i % len(colors)]
        fig.add_trace(go.Box(
            y=vals,
            name=name,
            marker_color=c,
            boxmean=True,
            hovertemplate=f"Scenario: {name}<br>Simulated Revenue: £%{{y:,.2f}}<extra></extra>",
        ))

    return apply_plotly_theme(fig, "Simulated Net Revenue Distributions (Monte Carlo)", height=380)
