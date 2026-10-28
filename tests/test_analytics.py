"""Tests for analytics module."""

import pandas as pd
import pytest

from src.analytics import (
    compute_baseline_kpis,
    compute_monthly_trends,
    generate_business_attention_alerts,
    get_country_breakdown,
    get_top_products,
    plot_conformal_forecast_chart,
    plot_country_comparison,
    plot_monthly_revenue_trend,
    plot_order_trends,
    plot_product_ranking,
    plot_simulation_distributions,
)
from src.decision_engine import SimulationOutcome


def test_compute_baseline_kpis(synthetic_retail_df):
    """Verify calculation of Gross Revenue, Refunds, Net Revenue, and Order Counts."""
    kpis = compute_baseline_kpis(synthetic_retail_df)

    assert "gross_revenue" in kpis
    assert "refund_amount" in kpis
    assert "net_revenue" in kpis
    # Net revenue must equal gross - refund
    assert round(kpis["net_revenue"], 2) == round(kpis["gross_revenue"] - kpis["refund_amount"], 2)
    assert kpis["total_orders"] >= 1
    assert kpis["cancelled_orders"] >= 1


def test_compute_monthly_trends(synthetic_retail_df):
    """Verify aggregation of monthly revenue and order patterns."""
    monthly = compute_monthly_trends(synthetic_retail_df)
    assert not monthly.empty
    assert "Period" in monthly.columns
    assert "NetRevenue" in monthly.columns
    assert "OrdersCount" in monthly.columns


def test_get_top_products(synthetic_retail_df):
    """Verify top product ranking by Net Revenue."""
    top_p = get_top_products(synthetic_retail_df, top_n=5)
    assert not top_p.empty
    assert "StockCode" in top_p.columns
    assert "NetRevenue" in top_p.columns
    # Ensure StockCode is string
    assert all(isinstance(sc, str) for sc in top_p["StockCode"])


def test_get_country_breakdown(synthetic_retail_df):
    """Verify geographical breakdown calculation."""
    geo = get_country_breakdown(synthetic_retail_df, top_n=5)
    assert not geo.empty
    assert "Country" in geo.columns
    assert "NetRevenue" in geo.columns
    assert "RevenueSharePct" in geo.columns


def test_generate_business_attention_alerts(synthetic_retail_df):
    """Verify synthesis of data-driven business alerts."""
    alerts = generate_business_attention_alerts(synthetic_retail_df)
    assert isinstance(alerts, list)
    if alerts:
        assert "level" in alerts[0]
        assert "title" in alerts[0]
        assert "message" in alerts[0]


def test_plotly_chart_generation(synthetic_retail_df):
    """Verify that Plotly figures are created with light theme properties without runtime errors."""
    monthly = compute_monthly_trends(synthetic_retail_df)
    fig_rev = plot_monthly_revenue_trend(monthly)
    fig_ord = plot_order_trends(monthly)
    assert fig_rev.layout.paper_bgcolor == "#FFFFFF"
    assert fig_ord.layout.paper_bgcolor == "#FFFFFF"

    top_p = get_top_products(synthetic_retail_df)
    fig_prod = plot_product_ranking(top_p)
    assert fig_prod is not None

    geo = get_country_breakdown(synthetic_retail_df)
    fig_geo = plot_country_comparison(geo)
    assert fig_geo is not None

    # Simulation distributions
    dummy_scenarios = {
        "StatusQuo": SimulationOutcome(
            scenario_name="StatusQuo",
            expected_revenue=100.0,
            median_revenue=100.0,
            std_dev=5.0,
            var_95=92.0,
            cvar_95=90.0,
            p25=97.0,
            p75=103.0,
            prob_target_met=80.0,
            prob_underperform_baseline=20.0,
            expected_regret=5.0,
            simulated_values=[95.0, 100.0, 105.0],
        )
    }
    fig_sim = plot_simulation_distributions(dummy_scenarios)
    assert fig_sim is not None
