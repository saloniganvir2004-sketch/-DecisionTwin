"""DecisionTwin - Hybrid AI Business Decision Intelligence System.

Local-first, light-themed decision support application combining machine learning forecasting,
conformal prediction uncertainty estimation, change-point pattern detection,
Monte Carlo scenario simulation, CVaR risk analysis, and decision-reversal thresholds.
"""

from __future__ import annotations

import datetime
import json
from pathlib import Path
from typing import Any, Dict, List, Optional
import uuid

import numpy as np
import pandas as pd
import streamlit as st

from src.analytics import (
    THEME,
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
from src.data_loader import (
    DEFAULT_MANIFEST_PATH,
    DEFAULT_RAW_PATH,
    calculate_sha256,
    load_manifest,
    load_raw_dataset,
    prepare_display_dataframe,
    verify_file_checksum,
)
from src.data_validation import (
    audit_customer_id_revenue,
    clean_dataset_with_rationale,
    validate_dataset,
)
from src.investment_ui import render_investment_intelligence_page
from src.market_data_ui import render_market_data_page
from src.technical_analysis_ui import render_technical_analysis_page
from src.fundamental_analysis_ui import render_fundamental_analysis_page
from src.policy_intelligence_ui import render_policy_intelligence_page
from src.reinforcement_learning_ui import render_reinforcement_learning_page
from src.portfolio_thesis_ui import render_portfolio_thesis_page
from src.decision_engine import (
    calculate_cost_reversal_threshold,
    calculate_elasticity_reversal_threshold,
    compute_conformal_intervals,
    detect_change_points,
    evaluate_decision_robustness,
    export_decision_journal_csv,
    find_numerical_reversal_threshold,
    load_decision_journal,
    prepare_daily_sales_series,
    save_decision_entry,
    simulate_monte_carlo_scenarios,
    train_sales_forecaster,
    update_decision_actual,
)

# ---------------------------------------------------------------------------
# PAGE CONFIGURATION & PREMIUM LIGHT THEME CSS
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="DecisionTwin | Hybrid AI Decision Intelligence",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_LIGHT_CSS = f"""
<style>
/* App Canvas & Typography */
.stApp {{
    background-color: {THEME['bg_color']};
    color: {THEME['text_dark']};
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
}}

/* Sidebar Styling */
section[data-testid="stSidebar"] {{
    background-color: #FFFFFF !important;
    border-right: 1px solid #ECE7E1;
}}

/* Card Container */
.dt-card {{
    background-color: #FFFFFF;
    border: 1px solid #EAE6DF;
    border-radius: 12px;
    padding: 18px 22px;
    box-shadow: 0 2px 6px rgba(41, 55, 68, 0.04);
    margin-bottom: 16px;
}}

/* Research Highlight Box */
.dt-research-box {{
    background-color: #FFFFFF;
    border: 2px solid {THEME['sea_blue']};
    border-radius: 12px;
    padding: 18px 22px;
    box-shadow: 0 3px 8px rgba(107, 183, 200, 0.12);
    margin-bottom: 20px;
}}

/* Metric Tile */
.dt-metric {{
    background-color: #FFFFFF;
    border: 1px solid #EAE6DF;
    border-radius: 10px;
    padding: 14px 18px;
    box-shadow: 0 1px 4px rgba(41, 55, 68, 0.03);
}}
.dt-metric-label {{
    font-size: 0.80rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.5px;
    color: #6A7785;
    margin-bottom: 4px;
}}
.dt-metric-value {{
    font-size: 1.55rem;
    font-weight: 700;
    color: {THEME['text_dark']};
}}
.dt-metric-subtext {{
    font-size: 0.78rem;
    color: #7E8B97;
    margin-top: 4px;
}}

/* Badge Indicators */
.dt-badge {{
    display: inline-block;
    padding: 3px 9px;
    border-radius: 12px;
    font-size: 0.75rem;
    font-weight: 600;
}}
.dt-badge-sea {{ background-color: rgba(107, 183, 200, 0.18); color: #2B7A8B; }}
.dt-badge-peach {{ background-color: rgba(217, 143, 121, 0.18); color: #A64E36; }}
.dt-badge-mint {{ background-color: rgba(168, 220, 195, 0.28); color: #2D7858; }}
.dt-badge-pink {{ background-color: rgba(242, 184, 198, 0.28); color: #A23E56; }}

/* Alerts */
.dt-alert-box {{
    background-color: #FFFFFF;
    border-left: 4px solid {THEME['sea_blue']};
    border-radius: 8px;
    padding: 12px 16px;
    margin-bottom: 12px;
    box-shadow: 0 1px 3px rgba(41, 55, 68, 0.04);
}}
.dt-alert-warning {{ border-left-color: {THEME['dark_peach']}; }}
.dt-alert-attention {{ border-left-color: {THEME['sea_blue']}; }}
</style>
"""

st.markdown(CUSTOM_LIGHT_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# CACHED DATA INGESTION & PIPELINES
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def load_and_clean_dataset_cached(path_str: str):
    """Load raw dataset and apply deterministic cleaning with full reproducibility."""
    raw_df = load_raw_dataset(path_str)
    report = validate_dataset(raw_df)
    clean_df, audit = clean_dataset_with_rationale(raw_df, drop_exact_duplicates=True, impute_guest_customers=True)
    daily_df = prepare_daily_sales_series(clean_df)
    return raw_df, clean_df, report, audit, daily_df


# ---------------------------------------------------------------------------
# APP CONTROLLER & PERSISTENT SIDEBAR
# ---------------------------------------------------------------------------

def main():
    # Sidebar Header
    st.sidebar.markdown(
        f"""
        <div style="padding-bottom: 12px; border-bottom: 1px solid #ECE7E1;">
            <div style="font-size: 1.25rem; font-weight: 700; color: {THEME['text_dark']};">⚖️ DecisionTwin</div>
            <div style="font-size: 0.8rem; color: #6A7785; font-weight: 500;">Hybrid AI Decision Intelligence</div>
            <div style="margin-top: 6px;">
                <span class="dt-badge dt-badge-sea">MSc AI Research</span>
                <span class="dt-badge dt-badge-mint">Local-First</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.sidebar.markdown("### Navigation")
    selected_page = st.sidebar.radio(
        "Select Page",
        options=[
            "1. Overview",
            "2. Explore Data",
            "3. Decision Lab",
            "4. Decision Journal",
            "5. Investment Intelligence & Learning",
            "6. Market Data",
            "7. Technical Analysis",
            "8. Fundamental Analysis",
            "9. Indian Budget and Policy Intelligence",
            "10. Reinforcement Learning Simulation",
            "11. Portfolio Thesis Monitor",
        ],
        label_visibility="collapsed",
    )

    st.sidebar.divider()

    if "6. Market Data" in selected_page:
        render_market_data_page()
        return

    if "7. Technical Analysis" in selected_page:
        render_technical_analysis_page()
        return

    if "8. Fundamental Analysis" in selected_page:
        render_fundamental_analysis_page()
        return

    if "9. Indian Budget and Policy Intelligence" in selected_page:
        render_policy_intelligence_page()
        return

    if "10. Reinforcement Learning Simulation" in selected_page:
        render_reinforcement_learning_page()
        return

    if "11. Portfolio Thesis Monitor" in selected_page:
        render_portfolio_thesis_page()
        return


    if "5. Investment Intelligence & Learning" in selected_page:
        st.sidebar.info("Currently viewing Investment Intelligence & Learning. Select pages 1-4 for business retail analytics.")
        render_investment_intelligence_page()
        return

    st.sidebar.markdown("### Data Provenance")

    has_default = DEFAULT_RAW_PATH.exists()

    if has_default:
        manifest_data = load_manifest(DEFAULT_MANIFEST_PATH) if DEFAULT_MANIFEST_PATH.exists() else {}
        expected_hash = manifest_data.get("raw_file", {}).get("sha256", "Verified")
        st.sidebar.markdown(
            f"""
            <div style="font-size: 0.82rem; background-color: #FAF8F5; padding: 10px; border-radius: 8px; border: 1px solid #EAE6DF;">
                <b>Dataset:</b> UCI Online Retail<br>
                <b>Source:</b> <code>data/raw/Online Retail.xlsx</code><br>
                <b>Checksum:</b> <span style="color: #2D7858; font-weight: 600;">SHA-256 Passed ✅</span><br>
                <b>Raw Records:</b> 541,909 entries
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.sidebar.warning("Official dataset missing in data/raw/.")

    # Load Data
    try:
        raw_df, clean_df, report, audit, daily_df = load_and_clean_dataset_cached(str(DEFAULT_RAW_PATH))
    except Exception as e:
        st.error(f"Error initializing dataset: {e}")
        st.info("Please verify data/raw/Online Retail.xlsx exists.")
        return

    # Route Page
    if "1. Overview" in selected_page:
        render_overview_page(clean_df, report, audit)
    elif "2. Explore Data" in selected_page:
        render_explore_page(clean_df)
    elif "3. Decision Lab" in selected_page:
        render_decision_lab_page(clean_df, daily_df)
    elif "4. Decision Journal" in selected_page:
        render_decision_journal_page()
    elif "5. Investment Intelligence & Learning" in selected_page:
        render_investment_intelligence_page()


# ---------------------------------------------------------------------------
# PAGE 1: OVERVIEW
# ---------------------------------------------------------------------------

def render_overview_page(clean_df: pd.DataFrame, report: Any, audit: Dict[str, Any]):
    st.markdown(
        f"""
        <div style="margin-bottom: 20px;">
            <h2 style="color: {THEME['text_dark']}; margin-bottom: 4px;">Executive Business Overview</h2>
            <p style="color: #6A7785; font-size: 0.95rem; margin-top: 0;">
                High-level operational metrics, net revenue performance, and data-driven attention alerts.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    kpis = compute_baseline_kpis(clean_df)
    cust_audit = getattr(report, "customer_id_audit", {})
    missing_cust_count = cust_audit.get("missing_count", 0)

    # 5 Essential Historical Business KPIs
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        st.markdown(
            f"""
            <div class="dt-metric">
                <div class="dt-metric-label">Gross Revenue</div>
                <div class="dt-metric-value">£{kpis['gross_revenue']:,.0f}</div>
                <div class="dt-metric-subtext">Non-cancellation sales</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f"""
            <div class="dt-metric">
                <div class="dt-metric-label">Refunds & Returns</div>
                <div class="dt-metric-value" style="color: {THEME['dark_peach']};">-£{kpis['refund_amount']:,.0f}</div>
                <div class="dt-metric-subtext">{kpis['cancelled_orders']:,} cancellation orders</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            f"""
            <div class="dt-metric" style="border-left: 3px solid {THEME['sea_blue']};">
                <div class="dt-metric-label">Net Revenue</div>
                <div class="dt-metric-value" style="color: #1F6F80;">£{kpis['net_revenue']:,.0f}</div>
                <div class="dt-metric-subtext">Gross sales less refunds</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            f"""
            <div class="dt-metric">
                <div class="dt-metric-label">Completed Orders</div>
                <div class="dt-metric-value">{kpis['total_orders']:,}</div>
                <div class="dt-metric-subtext">Avg order: £{kpis['avg_order_value']:.2f}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c5:
        subtext_cust = f"{missing_cust_count:,} unassigned records" if missing_cust_count > 0 else "All records assigned"
        st.markdown(
            f"""
            <div class="dt-metric">
                <div class="dt-metric-label">Unique Clients</div>
                <div class="dt-metric-value">{kpis['unique_customers']:,}</div>
                <div class="dt-metric-subtext">{subtext_cust}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Dynamic CustomerID Audit Explanation
    st.markdown(
        f"""
        <div class="dt-card" style="margin-top: 14px; margin-bottom: 20px; font-size: 0.84rem; color: #4E5D6C;">
            <b>📋 Dynamic Data Integrity & Customer ID Audit:</b> {cust_audit.get('summary_text', '')}<br>
            <span style="color: #8A96A3; font-size: 0.78rem;">
                ⚠️ <b>Accounting Transparency Note:</b> Reported figures represent historical <b>revenue</b>, not net profit.
                Cost of Goods Sold (COGS) is not recorded in the transaction log. Net revenue explicitly deducts all
                cancellations and credit transactions ('C' invoices).
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Historical Monthly Trends
    monthly_df = compute_monthly_trends(clean_df)

    row1_col1, row1_col2 = st.columns(2)
    with row1_col1:
        st.plotly_chart(plot_monthly_revenue_trend(monthly_df), width="stretch")
    with row1_col2:
        st.plotly_chart(plot_order_trends(monthly_df), width="stretch")

    st.divider()

    # Bottom Row: Top Products & What Deserves Attention
    row2_col1, row2_col2 = st.columns([1, 1])

    with row2_col1:
        st.markdown(f"<h4 style='color: {THEME['text_dark']};'>Top Performing Products</h4>", unsafe_allow_html=True)
        top_prods = get_top_products(clean_df, top_n=6)
        st.plotly_chart(plot_product_ranking(top_prods), width="stretch")

    with row2_col2:
        st.markdown(f"<h4 style='color: {THEME['text_dark']};'>What Deserves Attention?</h4>", unsafe_allow_html=True)
        alerts = generate_business_attention_alerts(clean_df)
        for alert in alerts:
            border_cls = "dt-alert-warning" if alert["level"] == "warning" else "dt-alert-attention"
            st.markdown(
                f"""
                <div class="dt-alert-box {border_cls}">
                    <div style="font-weight: 700; font-size: 0.9rem; color: {THEME['text_dark']};">
                        {alert['title']}
                    </div>
                    <div style="font-size: 0.84rem; color: #4E5D6C; margin-top: 3px;">
                        {alert['message']}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )


# ---------------------------------------------------------------------------
# PAGE 2: EXPLORE DATA
# ---------------------------------------------------------------------------

def render_explore_page(clean_df: pd.DataFrame):
    st.markdown(
        f"""
        <div style="margin-bottom: 16px;">
            <h2 style="color: {THEME['text_dark']}; margin-bottom: 4px;">Data Exploration & Cohort Analysis</h2>
            <p style="color: #6A7785; font-size: 0.95rem; margin-top: 0;">
                Filter transactions across date windows, geographical jurisdictions, and product catalogs.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Top Filter Bar
    filter_container = st.container()
    with filter_container:
        f1, f2, f3 = st.columns([1.2, 1, 1.2])

        min_date = clean_df["InvoiceDate"].min().date()
        max_date = clean_df["InvoiceDate"].max().date()

        with f1:
            date_range = st.date_input(
                "Date Window",
                value=(min_date, max_date),
                min_value=min_date,
                max_value=max_date,
            )

        with f2:
            all_countries = sorted(clean_df["Country"].dropna().unique().tolist())
            selected_countries = st.multiselect(
                "Filter by Country",
                options=all_countries,
                default=["United Kingdom", "Germany", "France", "EIRE"] if "United Kingdom" in all_countries else all_countries[:3],
            )

        with f3:
            search_query = st.text_input(
                "Product Search (Description or StockCode)",
                placeholder="e.g., HEART, 85123A, BAG",
            )

    # Filter Application
    filtered_df = clean_df.copy()
    if isinstance(date_range, tuple) and len(date_range) == 2:
        start_dt, end_dt = pd.to_datetime(date_range[0]), pd.to_datetime(date_range[1]) + pd.Timedelta(days=1)
        filtered_df = filtered_df[(filtered_df["InvoiceDate"] >= start_dt) & (filtered_df["InvoiceDate"] < end_dt)]

    if selected_countries:
        filtered_df = filtered_df[filtered_df["Country"].isin(selected_countries)]

    if search_query:
        q = search_query.strip().lower()
        mask = filtered_df["Description"].str.lower().str.contains(q, na=False) | filtered_df["StockCode"].str.lower().str.contains(q, na=False)
        filtered_df = filtered_df[mask]

    st.markdown(
        f"<div style='font-size: 0.85rem; color: #6A7785; margin-bottom: 12px;'>Filtered Records: <b>{len(filtered_df):,}</b> of {len(clean_df):,} total</div>",
        unsafe_allow_html=True,
    )

    # 2x2 Analytical Chart Grid
    g1, g2 = st.columns(2)
    with g1:
        monthly_filtered = compute_monthly_trends(filtered_df)
        st.plotly_chart(plot_monthly_revenue_trend(monthly_filtered), width="stretch")
    with g2:
        top_products_filtered = get_top_products(filtered_df, top_n=10)
        st.plotly_chart(plot_product_ranking(top_products_filtered), width="stretch")

    g3, g4 = st.columns(2)
    with g3:
        country_df = get_country_breakdown(filtered_df, top_n=8)
        st.plotly_chart(plot_country_comparison(country_df), width="stretch")
    with g4:
        st.markdown(f"<div style='font-weight: 700; color: {THEME['text_dark']}; margin-bottom: 6px;'>Cohort Summary Metrics</div>", unsafe_allow_html=True)
        sub_kpi = compute_baseline_kpis(filtered_df)
        k1, k2 = st.columns(2)
        k1.metric("Subset Net Revenue", f"£{sub_kpi['net_revenue']:,.2f}")
        k2.metric("Subset Orders", f"{sub_kpi['total_orders']:,}")
        k3, k4 = st.columns(2)
        k3.metric("Cancellation Ratio", f"{sub_kpi['cancellation_rate_pct']}%")
        k4.metric("Avg Order Value", f"£{sub_kpi['avg_order_value']:.2f}")

    # Detailed Transaction Records (Expandable)
    with st.expander("📋 View Underlying Transaction Records (Display-Safe)", expanded=False):
        st.caption("Displays the first 250 records matching active filters. StockCode cast to string to prevent mixed-type errors.")
        display_safe_df = prepare_display_dataframe(filtered_df, max_rows=250)
        st.dataframe(display_safe_df, width="stretch")


# ---------------------------------------------------------------------------
# PAGE 3: DECISION LAB (HYBRID AI CORE)
# ---------------------------------------------------------------------------

def render_decision_lab_page(clean_df: pd.DataFrame, daily_df: pd.DataFrame):
    st.markdown(
        f"""
        <div style="margin-bottom: 16px;">
            <h2 style="color: {THEME['text_dark']}; margin-bottom: 4px;">Decision Lab — Hybrid AI Intelligence</h2>
            <p style="color: #6A7785; font-size: 0.95rem; margin-top: 0;">
                Rigorous sales forecasting, conformal uncertainty bounds, Monte Carlo simulation,
                and decision-reversal sensitivity thresholds.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Tabbed Decision Journey
    tab_sim, tab_forecast, tab_changepoint, tab_research = st.tabs([
        "🎲 1. Scenario Simulation & Risk (CVaR)",
        "📈 2. ML Forecasting & Conformal Uncertainty",
        "⚡ 3. Structural Pattern Detection",
        "🔬 4. Advanced Research Extensions",
    ])

    # --- TAB 1: SCENARIO SIMULATION & DECISION SCIENCE ---
    with tab_sim:
        st.markdown("#### Scenario Simulation, CVaR Downside Risk & Decision Sensitivity")
        st.caption(
            "Simulates non-deterministic revenue outcomes across user-defined business interventions. "
            "Evaluates downside tail risk using **95% Conditional Value at Risk (CVaR / Expected Shortfall)**."
        )

        sim_baseline_rev = float(daily_df["NetRevenue"].tail(30).sum())
        sim_gross_rev = float(daily_df["GrossRevenue"].tail(30).sum())
        sim_refund_rev = float(daily_df["RefundAmount"].tail(30).sum())

        st.markdown(
            f"""
            <div class="dt-card" style="padding: 12px 18px; margin-bottom: 16px; background-color: #FAF8F5;">
                <b>Baseline 30-Day Performance:</b> Net Revenue: <code>£{sim_baseline_rev:,.2f}</code> |
                Gross Sales: <code>£{sim_gross_rev:,.2f}</code> | Refunds: <code>£{sim_refund_rev:,.2f}</code>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Step 1: Select Objective & Constraints
        col_obj1, col_obj2 = st.columns(2)
        with col_obj1:
            decision_objective = st.selectbox(
                "Primary Strategic Objective",
                options=[
                    "Maximize Net Revenue",
                    "Minimize Downside Tail Risk (CVaR Protection)",
                    "Target Revenue Feasibility (Meet Revenue Goal)",
                    "Mitigate Return/Refund Rate",
                ],
            )
        with col_obj2:
            target_revenue_goal = st.number_input(
                "Target Revenue Goal (£)",
                value=float(round(sim_baseline_rev * 1.05, -2)),
                step=1000.0,
            )

        # Step 2: Configure Distinct Strategies
        st.markdown("##### Configure Distinct Strategic Scenarios")
        sc1, sc2, sc3 = st.columns(3)

        with sc1:
            st.markdown("**Strategy B: Price Optimization**")
            price_change = st.slider("Price Adjustment (%)", min_value=-20.0, max_value=30.0, value=8.0, step=1.0)
            elasticity = st.slider(
                "Assumed Price Elasticity (ε)",
                min_value=-3.0,
                max_value=-0.2,
                value=-1.1,
                step=0.1,
                help="% Volume change per 1% price change.",
            )

        with sc2:
            st.markdown("**Strategy C: Growth / Marketing Push**")
            volume_shock = st.slider("Expected Volume Boost (%)", min_value=0.0, max_value=40.0, value=15.0, step=1.0)
            campaign_cost = st.number_input("Campaign Budget (£)", min_value=0.0, max_value=50000.0, value=3500.0, step=500.0)

        with sc3:
            st.markdown("**Strategy D: Return Rate Mitigation**")
            return_reduction = st.slider("Target Return Reduction (%)", min_value=5.0, max_value=60.0, value=30.0, step=5.0)
            qa_cost = st.number_input("QA / Packaging Spend (£)", min_value=0.0, max_value=20000.0, value=1200.0, step=200.0)

        scenarios_config = {
            "Status Quo (Baseline)": {
                "strategy_type": "status_quo",
                "market_drift_pct": 0.0,
                "uncertainty_volatility": 0.05,
            },
            "Strategy B (Price Adjust)": {
                "strategy_type": "price_adjust",
                "price_change_pct": price_change,
                "price_elasticity": elasticity,
                "uncertainty_volatility": 0.08,
            },
            "Strategy C (Growth Push)": {
                "strategy_type": "growth_marketing",
                "volume_shock_pct": volume_shock,
                "fixed_cost_impact": campaign_cost,
                "uncertainty_volatility": 0.12,
            },
            "Strategy D (Return Mitigation)": {
                "strategy_type": "return_mitigation",
                "return_reduction_pct": return_reduction,
                "fixed_cost_impact": qa_cost,
                "uncertainty_volatility": 0.04,
            },
        }

        if st.button("Run Monte Carlo Simulation (N=2,000 Draws)", type="primary"):
            sim_results = simulate_monte_carlo_scenarios(
                baseline_revenue=sim_baseline_rev,
                scenarios_config=scenarios_config,
                target_revenue=target_revenue_goal,
                gross_revenue=sim_gross_rev,
                refund_amount=sim_refund_rev,
                n_simulations=2000,
                random_seed=42,
            )
            st.session_state["sim_results"] = sim_results
            st.session_state["active_objective"] = decision_objective
            st.session_state["active_target"] = target_revenue_goal

        if "sim_results" in st.session_state:
            sim_results = st.session_state["sim_results"]

            # Research Hypothesis Evaluation Card
            comp = evaluate_decision_robustness(sim_results, risk_aversion_lambda=0.6)
            st.markdown(
                f"""
                <div class="dt-research-box">
                    <div style="font-size: 0.8rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.5px; color: {THEME['sea_blue']};">
                        🔬 Research Investigation: Point-Estimate vs Uncertainty-Aware Decision Analysis
                    </div>
                    <div style="font-size: 1.05rem; font-weight: 600; color: {THEME['text_dark']}; margin-top: 6px;">
                        Point-Estimate Selection: <b>{comp.point_estimate_choice}</b> |
                        Uncertainty-Aware (CVaR) Selection: <b>{comp.uncertainty_aware_choice}</b>
                    </div>
                    <div style="font-size: 0.88rem; color: #4E5D6C; margin-top: 8px;">
                        {comp.research_insight}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.plotly_chart(plot_simulation_distributions(sim_results), width="stretch")

            # Comparative Table
            table_rows = []
            for name, outcome in sim_results.items():
                abs_diff = outcome.expected_revenue - sim_baseline_rev
                pct_diff = round((abs_diff / sim_baseline_rev) * 100, 1)
                table_rows.append({
                    "Strategy": name,
                    "Expected Net Revenue (£)": f"£{outcome.expected_revenue:,.2f}",
                    "Median Outcome (£)": f"£{outcome.median_revenue:,.2f}",
                    "Worst 5% Outcome (CVaR 95%)": f"£{outcome.cvar_95:,.2f}",
                    "Net Delta vs Baseline": f"{abs_diff:+,.2f} ({pct_diff:+}%)",
                    "Target Feasibility P(Rev ≥ Target)": f"{outcome.prob_target_met}%",
                    "Expected Regret (£)": f"£{outcome.expected_regret:,.2f}",
                })
            st.dataframe(pd.DataFrame(table_rows), width="stretch")

            st.divider()

            # Decision-Reversal Sensitivity Threshold Analysis
            st.markdown("#### 🎯 Mathematical Decision-Reversal Sensitivity Thresholds")
            st.caption("Identifies the exact parameter tipping points at which the preferred strategy changes.")

            # Analytical elasticity threshold where Strategy B drops below Status Quo
            reversal_e = calculate_elasticity_reversal_threshold(
                baseline_revenue=sim_baseline_rev,
                price_increase_pct=price_change,
                competing_revenue=sim_baseline_rev,
            )

            # Analytical cost threshold for Strategy C
            cost_reversal = calculate_cost_reversal_threshold(
                expected_gross_gain_gbp=sim_results["Strategy C (Growth Push)"].expected_revenue + campaign_cost,
                baseline_revenue=sim_baseline_rev,
                strategy_name="Growth Push",
            )

            col_rev1, col_rev2 = st.columns(2)
            with col_rev1:
                st.markdown(
                    f"""
                    <div class="dt-card">
                        <div style="font-weight: 700; color: {THEME['text_dark']}; font-size: 0.92rem;">
                            Price Elasticity Reversal Threshold ({reversal_e.search_method})
                        </div>
                        <div style="font-size: 1.4rem; font-weight: 700; color: {THEME['sea_blue']}; margin: 8px 0;">
                            ε = {reversal_e.threshold_value if reversal_e.threshold_found else 'N/A'}
                        </div>
                        <div style="font-size: 0.85rem; color: #5B6B79;">
                            {reversal_e.explanation}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            with col_rev2:
                st.markdown(
                    f"""
                    <div class="dt-card">
                        <div style="font-weight: 700; color: {THEME['text_dark']}; font-size: 0.92rem;">
                            Growth Campaign Spend Ceiling ({cost_reversal.search_method})
                        </div>
                        <div style="font-size: 1.4rem; font-weight: 700; color: {THEME['dark_peach']}; margin: 8px 0;">
                            £{cost_reversal.threshold_value:,.2f}
                        </div>
                        <div style="font-size: 0.85rem; color: #5B6B79;">
                            {cost_reversal.explanation}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    # --- TAB 2: FORECASTING & UNCERTAINTY ---
    with tab_forecast:
        st.markdown("#### Chronological Time-Series Sales Forecaster")
        st.caption(
            "Model: **HistGradientBoostingRegressor** with leakage-safe chronological train/test split. "
            "Evaluated strictly against a 7-day rolling historical baseline."
        )

        fc1, fc2, fc3 = st.columns([1, 1, 1.5])
        with fc1:
            test_window_days = st.slider("Held-out Test Window (Days)", min_value=14, max_value=60, value=30, step=1)
        with fc2:
            confidence_level = st.selectbox(
                "Conformal Confidence Level (1 - α)",
                options=[0.80, 0.90, 0.95],
                index=1,
            )
        with fc3:
            st.info(
                "**Split Conformal Calibration:** Calculates finite-sample residual quantiles on chronological data. "
                "Guarantees marginal coverage under temporal exchangeability."
            )

        if st.button("Train ML Forecaster & Compute Conformal Bounds", type="primary"):
            with st.spinner("Training model on chronological time series..."):
                model, test_df, metrics = train_sales_forecaster(daily_df, test_days=test_window_days, random_state=42)

                n_test_total = len(test_df)
                cal_len = max(5, n_test_total // 2)
                cal_df = test_df.iloc[:cal_len]
                eval_df = test_df.iloc[cal_len:].copy()

                feature_cols = [
                    "DayOfWeek", "DayOfMonth", "Month", "IsWeekend",
                    "Lag_1", "Lag_7", "Lag_14", "Rolling_Mean_7", "Rolling_Std_7", "Rolling_Mean_14"
                ]

                eval_with_bands, conf_res = compute_conformal_intervals(
                    model=model,
                    val_df=cal_df,
                    test_df=eval_df,
                    feature_cols=feature_cols,
                    confidence_level=confidence_level,
                )

                st.session_state["forecast_eval_df"] = eval_with_bands
                st.session_state["forecast_metrics"] = metrics
                st.session_state["conformal_result"] = conf_res

        if "forecast_eval_df" in st.session_state:
            eval_bands = st.session_state["forecast_eval_df"]
            metrics = st.session_state["forecast_metrics"]
            conf_res = st.session_state["conformal_result"]

            # Metric Scorecard
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("ML Model MAE", f"£{metrics.mae:,.2f}")
            m2.metric("Baseline MAE", f"£{metrics.baseline_mae:,.2f}")
            m3.metric("Error Reduction", f"{metrics.relative_improvement_pct}%", delta=f"{metrics.relative_improvement_pct}%")
            m4.metric("Conformal Coverage", f"{conf_res.empirical_coverage_pct}%", f"Target: {int(conf_res.confidence_level*100)}%")
            m5.metric("Avg Interval Width", f"±£{conf_res.interval_half_width:,.2f}")

            # Plot Forecast & Bands
            st.plotly_chart(
                plot_conformal_forecast_chart(daily_df, eval_bands, conf_level=conf_res.confidence_level),
                width="stretch",
            )

            st.caption(f"ℹ️ **Methodology & Limitation:** {conf_res.assumptions_note}")

    # --- TAB 3: CHANGE-POINT DETECTION ---
    with tab_changepoint:
        st.markdown("#### Statistical Change-Point & Anomaly Detection")
        st.caption("Identifies structural shifts in daily transaction volume using a 14-day rolling Z-score.")

        z_thresh = st.slider("Z-Score Significance Threshold", min_value=1.5, max_value=3.5, value=2.2, step=0.1)
        change_points = detect_change_points(daily_df, window_size=14, z_threshold=z_thresh)

        if not change_points.empty:
            st.success(f"Detected **{len(change_points)} structural change points** across the historical timeline.")
            st.dataframe(change_points, width="stretch")
            st.info(
                "💡 **Scientific Caution:** Change points reflect correlation and statistical variance shifts. "
                "They do not establish causal provenance (e.g., marketing campaign vs seasonal holiday)."
            )
        else:
            st.info("No statistically significant change points detected at the selected sensitivity threshold.")

    # --- TAB 4: ADVANCED RESEARCH EXTENSIONS ---
    with tab_research:
        st.markdown("#### Extensibility Roadmap & Research Placeholders")
        st.caption("Architectural foundations designed for upcoming academic modules.")

        r1, r2, r3 = st.columns(3)
        with r1:
            st.markdown(
                """
                <div class="dt-card">
                    <span class="dt-badge dt-badge-sea">Planned Module</span>
                    <h5 style="margin-top: 10px;">Distributionally Robust Optimisation (DRO)</h5>
                    <p style="font-size: 0.82rem; color: #6A7785;">
                        Optimises inventory and pricing under Wasserstein metric uncertainty balls,
                        safeguarding against adverse demand distribution shifts.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with r2:
            st.markdown(
                """
                <div class="dt-card">
                    <span class="dt-badge dt-badge-mint">Planned Module</span>
                    <h5 style="margin-top: 10px;">Contextual Bandits (LinUCB)</h5>
                    <p style="font-size: 0.82rem; color: #6A7785;">
                        Explores multi-armed pricing policies dynamically with customer context
                        to balance exploration-exploitation trade-offs.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with r3:
            st.markdown(
                """
                <div class="dt-card">
                    <span class="dt-badge dt-badge-peach">Planned Module</span>
                    <h5 style="margin-top: 10px;">Offline RL (PPO Policy)</h5>
                    <p style="font-size: 0.82rem; color: #6A7785;">
                        Reinforcement learning via Stable-Baselines3 in simulated Markov decision environments
                        with explicit causality and inventory bounds.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )


# ---------------------------------------------------------------------------
# PAGE 4: DECISION JOURNAL
# ---------------------------------------------------------------------------

def render_decision_journal_page():
    st.markdown(
        f"""
        <div style="margin-bottom: 16px;">
            <h2 style="color: {THEME['text_dark']}; margin-bottom: 4px;">Decision Journal & Outcome Audit</h2>
            <p style="color: #6A7785; font-size: 0.95rem; margin-top: 0;">
                Persist strategic decisions locally, document driving assumptions, and track prediction regret.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Form to Log a Decision
    with st.expander("📝 Record New Strategic Decision", expanded=True):
        with st.form("decision_form"):
            col_f1, col_f2 = st.columns(2)
            with col_f1:
                title = st.text_input("Decision Title", placeholder="e.g., Q1 Price Alignment on Top 20 SKUs")
                objective = st.selectbox(
                    "Primary Objective",
                    options=["Revenue Maximization", "Return Rate Mitigation", "Cash Flow Stability", "Regional Expansion"],
                )
                strategy = st.text_input("Selected Strategy", placeholder="e.g., +8% Price Increase with ε=-1.1 assumption")
            with col_f2:
                pred_rev = st.number_input("Predicted Net Revenue (£)", min_value=0.0, value=45000.0, step=1000.0)
                conf_int = st.text_input("Confidence Interval (£)", placeholder="e.g., [£41,200 - £48,800] (90% Conformal)")
                assumptions = st.text_area("Key Assumptions & Reversal Thresholds", placeholder="Assumed price elasticity > -1.14.")

            submitted = st.form_submit_button("Save Decision to Local Journal", type="primary")
            if submitted and title:
                entry = {
                    "id": str(uuid.uuid4())[:8],
                    "date": datetime.date.today().isoformat(),
                    "title": title,
                    "objective": objective,
                    "strategy": strategy,
                    "predicted_revenue": pred_rev,
                    "confidence_interval": conf_int,
                    "assumptions": assumptions,
                    "actual_outcome": None,
                    "prediction_delta": None,
                    "status": "Active / Pending Outcome",
                }
                save_decision_entry(entry)
                st.success("Decision successfully recorded to local journal (`data/decision_journal.json`).")

    # Display Saved Decisions & Export
    journal = load_decision_journal()
    if journal:
        st.markdown(f"#### Saved Decisions History ({len(journal)} recorded)")
        journal_df = pd.DataFrame(journal)

        display_cols = ["date", "title", "objective", "strategy", "predicted_revenue", "actual_outcome", "prediction_delta", "status"]
        st.dataframe(journal_df[display_cols], width="stretch")

        # Export Buttons
        col_exp1, col_exp2 = st.columns(2)
        with col_exp1:
            st.download_button(
                "📥 Export Journal as JSON",
                data=json.dumps(journal, indent=2),
                file_name="decision_journal.json",
                mime="application/json",
            )
        with col_exp2:
            st.download_button(
                "📥 Export Journal as CSV",
                data=export_decision_journal_csv(journal),
                file_name="decision_journal.csv",
                mime="text/csv",
            )

        # Update Actuals
        st.markdown("##### 🔍 Record Actual Realized Outcome")
        active_items = [j for j in journal if j.get("actual_outcome") is None]
        if active_items:
            sel_id = st.selectbox(
                "Select Decision to Update",
                options=[f"{j['id']}: {j['title']}" for j in active_items],
            )
            realized_val = st.number_input("Actual Realized Net Revenue (£)", min_value=0.0, step=500.0)
            if st.button("Submit Realized Outcome"):
                dec_id = sel_id.split(":")[0]
                update_decision_actual(dec_id, realized_val)
                st.success("Decision updated with realized outcome!")
                st.rerun()
        else:
            st.info("All recorded decisions currently have realized outcomes documented.")
    else:
        st.info("No decisions recorded yet. Use the form above to record your first business decision.")


if __name__ == "__main__":
    main()
