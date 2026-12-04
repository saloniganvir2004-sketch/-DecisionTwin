"""Streamlit interface for Indian Budget and Policy Intelligence."""

import pandas as pd
import streamlit as st

from src.policy_intelligence import (
    get_policy_sources,
    classify_policy_topic,
)


def render_policy_intelligence_page():
    st.title("🇮🇳 Indian Budget and Policy Intelligence")
    st.caption(
        "Explore official Indian budget documents, monetary policy, "
        "financial regulations, and economic indicators."
    )

    st.info(
        "This page provides links to official policy sources. "
        "It does not claim that documents have been fetched or that "
        "the latest policy changes have been verified."
    )

    sources = get_policy_sources()

    st.subheader("Policy Intelligence Explorer")

    topic = st.selectbox(
        "Select an intelligence area",
        [
            "Union Budget",
            "Monetary Policy",
            "Market Regulation",
            "Economic Indicators",
            "All Policy Sources",
        ],
    )

    query = st.text_input(
        "What policy topic do you want to explore?",
        placeholder="e.g., fiscal deficit, repo rate, investor protection",
    )

    if query.strip():
        detected_category = classify_policy_topic(query)
        st.write(f"**Topic classification:** {detected_category}")

    filtered_sources = (
        sources
        if topic == "All Policy Sources"
        else [item for item in sources if item["category"] == topic]
    )

    st.subheader("Official Government and Regulatory Sources")

    for source in filtered_sources:
        with st.container(border=True):
            st.markdown(f"### {source['name']}")
            st.write(f"**Authority:** {source['authority']}")
            st.write(source["description"])
            st.write(f"**Category:** {source['category']}")
            st.write(
                f"**Verification status:** "
                f"{source['verification_status']}"
            )
            st.caption(source["content_status"])
            st.link_button(
                "Open Official Source",
                source["url"],
            )

    st.subheader("Source Directory")

    directory = pd.DataFrame([
        {
            "Authority": source["authority"],
            "Category": source["category"],
            "Source": source["name"],
            "URL": source["url"],
            "Status": source["verification_status"],
        }
        for source in sources
    ])

    st.dataframe(directory, use_container_width=True, hide_index=True)

    st.download_button(
        "Download Policy Source Directory",
        data=directory.to_csv(index=False).encode("utf-8"),
        file_name="indian_policy_source_directory.csv",
        mime="text/csv",
    )

    st.warning(
        "Policy implications require review of the relevant official "
        "document, its publication date, and its reporting period. "
        "Links alone are not evidence that a policy has changed."
    )
