"""Streamlit UI for company fundamental analysis."""

import pandas as pd
import streamlit as st

from src.fundamental_analysis import fetch_company_overview


def _format_number(value, prefix="", suffix=""):
    """Format reported numeric values and clearly label missing data."""
    if value is None or str(value).strip() in ("", "None", "-", "None reported"):
        return "Not available"

    try:
        number = float(value)
        if not pd.notna(number):
            return "Not available"
        return f"{prefix}{number:,.2f}{suffix}"
    except (ValueError, TypeError):
        return str(value)


def render_fundamental_analysis_page():
    st.title("🏢 Fundamental Analysis")
    st.caption("Assess the business behind the ticker using reported company data.")

    ticker = st.text_input(
        "Company ticker",
        value="RELIANCE.BSE",
        help="Enter a company symbol supported by Alpha Vantage.",
    )

    if st.button("Fetch Fundamental Data", type="primary"):
        try:
            with st.spinner("Retrieving company overview..."):
                company = fetch_company_overview(ticker)

            st.success(f"Retrieved company overview for {company['Name']}.")

            st.subheader(company["Name"])
            st.write(
                f"**Ticker:** {ticker.upper()}  |  "
                f"**Sector:** {company.get('Sector') or 'Not available'}  |  "
                f"**Industry:** {company.get('Industry') or 'Not available'}"
            )

            st.caption(
                "Source: Alpha Vantage Company Overview. "
                "Values reflect provider-reported information; reporting "
                "dates may differ by metric."
            )

            st.subheader("Valuation and Market Size")
            c1, c2, c3 = st.columns(3)
            c1.metric("Market Capitalization",
                      _format_number(company.get("MarketCapitalization")))
            c2.metric("P/E Ratio", _format_number(company.get("PERatio")))
            c3.metric("Price-to-Book",
                      _format_number(company.get("PriceToBookRatio")))

            st.subheader("Profitability and Growth")
            c1, c2, c3 = st.columns(3)
            c1.metric("Revenue (TTM)",
                      _format_number(company.get("RevenueTTM")))
            c2.metric("Profit Margin",
                      _format_number(company.get("ProfitMargin")))
            c3.metric("Earnings per Share",
                      _format_number(company.get("EPS")))

            st.subheader("Financial Health")
            c1, c2, c3 = st.columns(3)
            c1.metric("Return on Equity",
                      _format_number(company.get("ReturnOnEquityTTM")))
            c2.metric("Debt-to-Equity",
                      _format_number(company.get("DebtToEquityRatio")))
            c3.metric("Dividend Yield",
                      _format_number(company.get("DividendYield")))

            st.subheader("Company Profile")
            st.write(company.get("Description") or "Description not available.")

            st.subheader("Reported Fundamentals")
            rows = [
                {"Metric": key, "Reported value": value}
                for key, value in company.items()
                if value not in (None, "")
            ]
            st.dataframe(pd.DataFrame(rows), use_container_width=True)

            st.download_button(
                "Download Company Fundamentals (CSV)",
                data=pd.DataFrame(rows).to_csv(index=False).encode("utf-8"),
                file_name=f"{ticker.upper().replace('.', '_')}_fundamentals.csv",
                mime="text/csv",
            )

            st.info(
                "For educational research only, not personalized investment "
                "advice. Verify exchange, currency, reporting period and "
                "data freshness before interpreting the figures."
            )

        except Exception as exc:
            st.error(f"Fundamental analysis failed: {exc}")
