"""Portfolio Thesis Monitor Streamlit interface."""

from datetime import date, timedelta

import streamlit as st

from src.portfolio_thesis import (
    STATUSES,
    add_thesis,
    load_theses,
    thesis_summary,
    update_thesis,
)


def render_portfolio_thesis_page():
    st.title("📊 Portfolio Thesis Monitor")
    st.subheader("Track the thesis, not only price")
    st.write(
        "Record why a position was opened, what evidence supports the thesis, "
        "and which conditions would invalidate it."
    )

    st.info(
        "Thesis assessments are based on manually recorded observations. "
        "This page does not automatically verify fundamentals, fetch live prices, "
        "or provide investment recommendations."
    )

    theses = load_theses()

    st.subheader("1. Record an investment thesis")
    with st.expander("Add a position and its thesis", expanded=not bool(theses)):
        with st.form("portfolio_thesis_form"):
            col1, col2 = st.columns(2)

            with col1:
                company = st.text_input("Company / asset name")
                ticker = st.text_input("Ticker / identifier")
                entry_price = st.number_input(
                    "Entry price (₹ per unit)",
                    min_value=0.01,
                    value=100.0,
                    step=1.0,
                )
                position_size = st.number_input(
                    "Position size (units)",
                    min_value=0.01,
                    value=1.0,
                    step=1.0,
                )

            with col2:
                review_date = st.date_input(
                    "Next review date",
                    value=date.today() + timedelta(days=30),
                )
                status_note = st.selectbox(
                    "Initial thesis status",
                    options=["Intact", "Needs Review"],
                )

            thesis = st.text_area(
                "Investment thesis",
                placeholder="Why was this position opened?",
            )
            assumptions = st.text_area(
                "Key assumptions",
                placeholder="What must remain true for the thesis to hold?",
            )
            evidence = st.text_area(
                "Evidence / indicators to monitor",
                placeholder="Which reported metrics or observations should be reviewed?",
            )
            invalidation = st.text_area(
                "Thesis invalidation conditions",
                placeholder="What observable developments would weaken or invalidate the thesis?",
            )

            submitted = st.form_submit_button(
                "Save investment thesis",
                type="primary",
            )

            if submitted:
                if not company.strip() or not thesis.strip():
                    st.error("Enter at least a company/asset name and investment thesis.")
                else:
                    saved = add_thesis(
                        company=company,
                        ticker=ticker,
                        entry_price=entry_price,
                        position_size=position_size,
                        thesis=thesis,
                        assumptions=assumptions,
                        evidence_to_monitor=evidence,
                        invalidation_conditions=invalidation,
                        review_date=review_date,
                    )
                    if status_note != "Intact":
                        update_thesis(saved["id"], status=status_note)
                    st.success(f"Saved thesis {saved['id']} locally.")
                    st.rerun()

    theses = load_theses()

    st.subheader("2. Portfolio thesis overview")
    if not theses:
        st.info("No investment theses recorded yet. Add one above to begin monitoring.")
        return

    counts = {
        status: sum(t.get("status") == status for t in theses)
        for status in STATUSES
    }

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Tracked positions", len(theses))
    c2.metric("Intact", counts["Intact"])
    c3.metric("Needs review", counts["Needs Review"])
    c4.metric("Invalidated", counts["Invalidated"])

    st.dataframe(thesis_summary(theses), use_container_width=True, hide_index=True)

    st.download_button(
        "Download portfolio thesis register (CSV)",
        data=thesis_summary(theses).to_csv(index=False).encode("utf-8"),
        file_name="portfolio_thesis_register.csv",
        mime="text/csv",
    )

    st.subheader("3. Review a thesis")
    options = {
        f'{t["id"]} — {t["company"]} ({t.get("ticker") or "No ticker"})': t
        for t in theses
    }
    selected_label = st.selectbox("Select a tracked thesis", list(options))
    selected = options[selected_label]

    with st.container(border=True):
        st.markdown(f"### {selected['company']} · {selected['id']}")
        st.markdown("**Investment thesis**")
        st.write(selected.get("investment_thesis", "Not recorded"))
        st.markdown("**Key assumptions**")
        st.write(selected.get("key_assumptions") or "Not recorded")
        st.markdown("**Evidence to monitor**")
        st.write(selected.get("evidence_to_monitor") or "Not recorded")
        st.markdown("**Invalidation conditions**")
        st.write(selected.get("invalidation_conditions") or "Not recorded")
        st.caption(
            f"Entry price: ₹{selected.get('entry_price', 0):,.2f} · "
            f"Position size: {selected.get('position_size', 0):,.2f} units · "
            f"Next review: {selected.get('review_date', 'Not set')}"
        )

    st.markdown("#### Record a review observation")
    with st.form("portfolio_thesis_review_form"):
        new_status = st.selectbox(
            "Thesis assessment",
            options=STATUSES,
            index=STATUSES.index(selected.get("status", "Intact")),
        )
        observation = st.text_area(
            "Latest observation / evidence",
            value=selected.get("latest_observation", ""),
            placeholder="Record what was observed and where the evidence came from.",
        )
        price_note = st.text_input(
            "Separate price note",
            value=selected.get("price_note", ""),
            placeholder="Optional manually observed price or price movement",
        )
        review_notes = st.text_area(
            "Review rationale",
            value=selected.get("review_notes", ""),
            placeholder="Explain how the evidence relates to the thesis and invalidation conditions.",
        )
        next_review = st.date_input(
            "Next review date",
            value=date.fromisoformat(selected["review_date"])
            if selected.get("review_date")
            else date.today() + timedelta(days=30),
        )
        review_submitted = st.form_submit_button("Save thesis review")

        if review_submitted:
            update_thesis(
                selected["id"],
                status=new_status,
                latest_observation=observation,
                observation_date=date.today().isoformat(),
                price_note=price_note,
                review_notes=review_notes,
                review_date=next_review.isoformat(),
            )
            st.success("Thesis review saved locally.")
            st.rerun()

    st.caption(
        "Status labels represent recorded human assessments; the system does not "
        "independently determine whether a thesis is valid."
    )
