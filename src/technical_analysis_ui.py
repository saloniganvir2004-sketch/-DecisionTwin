"""Streamlit interface for technical analysis."""

import streamlit as st
import plotly.graph_objects as go

from src.market_data import fetch_market_data
from src.technical_analysis import calculate_technical_indicators


def render_technical_analysis_page():
    st.title("📊 Technical Analysis")
    st.caption(
        "Historical technical indicators for research and educational use. "
        "Signals are not guaranteed investment recommendations."
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        ticker = st.text_input("Stock ticker", value="RELIANCE.NS")

    with col2:
        start_date = st.date_input(
            "Start date",
            value=__import__("datetime").date(2025, 1, 1),
        )

    with col3:
        end_date = st.date_input(
            "End date",
            value=__import__("datetime").date.today(),
        )

    if st.button("Run Technical Analysis", type="primary"):
        try:
            with st.spinner("Fetching historical prices and calculating indicators..."):
                data = fetch_market_data(ticker, start_date, end_date)
                result = calculate_technical_indicators(data)

            st.success(
                f"Analysis completed for {ticker.upper()}: "
                f"{len(result)} historical records."
            )

            latest = result.iloc[-1]

            m1, m2, m3 = st.columns(3)
            m1.metric("Latest Close", f"₹{latest['Close']:,.2f}")
            m2.metric(
                "RSI (14)",
                f"{latest['RSI_14']:.2f}"
                if not __import__("pandas").isna(latest["RSI_14"])
                else "Calculating",
            )
            m3.metric("Trend", str(latest["Trend_Signal"]))

            st.subheader("Closing Price and Moving Averages")

            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=result.index, y=result["Close"],
                mode="lines", name="Closing Price"
            ))
            fig.add_trace(go.Scatter(
                x=result.index, y=result["SMA_20"],
                mode="lines", name="SMA 20"
            ))
            fig.add_trace(go.Scatter(
                x=result.index, y=result["SMA_50"],
                mode="lines", name="SMA 50"
            ))
            st.plotly_chart(fig, use_container_width=True)

            st.subheader("RSI — Relative Strength Index")
            rsi_fig = go.Figure()
            rsi_fig.add_trace(go.Scatter(
                x=result.index, y=result["RSI_14"],
                mode="lines", name="RSI 14"
            ))
            rsi_fig.add_hline(y=70, line_dash="dash")
            rsi_fig.add_hline(y=30, line_dash="dash")
            rsi_fig.update_yaxes(range=[0, 100])
            st.plotly_chart(rsi_fig, use_container_width=True)

            st.subheader("MACD")
            macd_fig = go.Figure()
            macd_fig.add_trace(go.Scatter(
                x=result.index, y=result["MACD"],
                mode="lines", name="MACD"
            ))
            macd_fig.add_trace(go.Scatter(
                x=result.index, y=result["MACD_Signal"],
                mode="lines", name="Signal"
            ))
            st.plotly_chart(macd_fig, use_container_width=True)

            st.subheader("Indicator Data")
            st.dataframe(result.tail(30), use_container_width=True)

            st.download_button(
                "Download Technical Analysis CSV",
                data=result.to_csv(index=True).encode("utf-8"),
                file_name=f"{ticker.upper()}_technical_analysis.csv",
                mime="text/csv",
            )

            st.info(
                "Interpretation: RSI above 70 may indicate overbought conditions; "
                "RSI below 30 may indicate oversold conditions. Moving averages "
                "and MACD describe historical patterns, not guaranteed future prices."
            )

        except Exception as exc:
            st.error(f"Technical analysis failed: {exc}")
