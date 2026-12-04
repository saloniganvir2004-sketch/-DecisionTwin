"""Streamlit interface for DecisionTwin market data."""

from datetime import date, timedelta

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.market_data import fetch_market_data, calculate_market_metrics


def render_market_data_page():
    st.title("📈 Market Data Intelligence")
    st.caption(
        "Historical stock-market data, price trends, and risk metrics."
    )

    st.info(
        "Data is retrieved from Yahoo Finance when available. "
        "Prices are historical and may be delayed; this is not financial advice."
    )

    with st.form("market_data_form"):
        ticker = st.text_input(
            "Company ticker",
            value="RELIANCE.NS",
            help="Examples: RELIANCE.NS, TCS.NS, INFY.NS, HDFCBANK.NS",
        ).strip().upper()

        col1, col2 = st.columns(2)

        with col1:
            start_date = st.date_input(
                "Start date",
                value=date.today() - timedelta(days=365),
                max_value=date.today(),
            )

        with col2:
            end_date = st.date_input(
                "End date",
                value=date.today(),
                max_value=date.today(),
            )

        submitted = st.form_submit_button(
            "Fetch Market Data",
            type="primary",
            use_container_width=True,
        )

    if not submitted:
        st.markdown("### Supported ticker examples")
        st.write(
            "- Reliance Industries: `RELIANCE.NS`\n"
            "- Tata Consultancy Services: `TCS.NS`\n"
            "- Infosys: `INFY.NS`\n"
            "- HDFC Bank: `HDFCBANK.NS`"
        )
        st.caption(
            "Ticker availability depends on the data provider. "
            "These examples are not a guarantee of availability."
        )
        return

    if not ticker:
        st.error("Enter a stock ticker.")
        return

    if start_date >= end_date:
        st.error("The end date must be after the start date.")
        return

    try:
        with st.spinner(f"Fetching historical data for {ticker}..."):
            data = fetch_market_data(ticker, start_date, end_date)
            metrics = calculate_market_metrics(data)

        st.success(
            f"Retrieved {len(data):,} historical records for {ticker}."
        )
        st.caption(
            f"Source: Yahoo Finance via yfinance | "
            f"Requested period: {start_date} to {end_date} | "
            f"Retrieved through: {data.index[-1]}"
        )

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Latest Close", f"{metrics['latest_close']:,.2f}")
        c2.metric("Period Return", f"{metrics['period_return_pct']:.2f}%")
        c3.metric(
            "Annualized Volatility",
            f"{metrics['annualized_volatility_pct']:.2f}%",
        )
        c4.metric(
            "Maximum Drawdown",
            f"{metrics['maximum_drawdown_pct']:.2f}%",
        )

        st.subheader(f"{ticker} — Historical Closing Price")

        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=data.index,
                y=data["Close"],
                mode="lines",
                name="Adjusted closing price",
            )
        )
        fig.update_layout(
            xaxis_title="Date",
            yaxis_title="Price (provider currency)",
            hovermode="x unified",
            template="plotly_white",
        )
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Historical OHLCV Data")
        st.dataframe(
            data.sort_index(ascending=False),
            use_container_width=True,
        )

        st.download_button(
            "Download Historical Data (CSV)",
            data=data.to_csv(index=True).encode("utf-8"),
            file_name=f"{ticker.replace('.', '_')}_historical_data.csv",
            mime="text/csv",
        )

    except Exception as exc:
        st.error(f"Market-data retrieval failed: {exc}")
        st.warning(
            "Check your internet connection, ticker symbol, date range, "
            "and Yahoo Finance availability. No synthetic prices are shown."
        )
