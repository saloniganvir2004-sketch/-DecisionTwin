"""DecisionTwin: Investment Intelligence & Learning UI Component.

Integrates:
1. Investment learning dashboard and 15-topic education cards.
2. Regulatory knowledge search (RAG) with verifiable citations and empty/error states.
3. Financial goal and multi-factor risk-profile questionnaire with input validation.
4. Explainable risk profile results (Conservative, Moderate, Growth-oriented).
5. Prominent risk mismatch alerts with consequences and guidance.
6. Explainable, risk-aware educational suggestions (downsides, liquidity, horizon, citations).
7. Privacy-preserving temporary session state and instant questionnaire reset.
"""

from __future__ import annotations

import streamlit as st

from src.analytics import THEME
from src.investment_risk_profiler import (
    AssessmentStatus,
    CapacityForLoss,
    EducationalProfileCategory,
    EmergencyFundStatus,
    HighCostDebtStatus,
    InvestmentExperience,
    InvestmentHorizon,
    InvestmentObjective,
    LiquidityNeed,
    RiskAssessmentReport,
    RiskTolerance,
    UserResponses,
    assess_investment_profile,
)
from src.regulatory_knowledge import (
    RegulatoryRAG,
    get_all_education_topics,
    get_education_topic,
)


@st.cache_resource
def get_cached_rag() -> RegulatoryRAG:
    """Initialize and cache the local regulatory RAG system."""
    return RegulatoryRAG()


def init_questionnaire_session_state() -> None:
    """Initialize temporary session state keys for the questionnaire."""
    defaults = {
        "dt_goal_objective": InvestmentObjective.LONG_TERM_GROWTH.value,
        "dt_goal_horizon": InvestmentHorizon.MORE_THAN_FIVE_YEARS.value,
        "dt_goal_liquidity": LiquidityNeed.LOW.value,
        "dt_risk_tolerance": RiskTolerance.MODERATE.value,
        "dt_risk_capacity": CapacityForLoss.HIGH.value,
        "dt_emergency_fund": EmergencyFundStatus.THREE_TO_SIX_MONTHS.value,
        "dt_high_cost_debt": HighCostDebtStatus.NONE.value,
        "dt_experience": InvestmentExperience.INTERMEDIATE.value,
        "dt_existing_exposure": "",
        "dt_essential_expenses_affected": False,
        "dt_rag_query": "",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def reset_questionnaire() -> None:
    """Clear and reset questionnaire session state cleanly."""
    reset_vals = {
        "dt_goal_objective": InvestmentObjective.CAPITAL_PRESERVATION.value,
        "dt_goal_horizon": InvestmentHorizon.ONE_TO_THREE_YEARS.value,
        "dt_goal_liquidity": LiquidityNeed.MEDIUM.value,
        "dt_risk_tolerance": RiskTolerance.LOW.value,
        "dt_risk_capacity": CapacityForLoss.UNSURE_OR_UNDISCLOSED.value,
        "dt_emergency_fund": EmergencyFundStatus.UNDISCLOSED.value,
        "dt_high_cost_debt": HighCostDebtStatus.UNDISCLOSED.value,
        "dt_experience": InvestmentExperience.NOVICE.value,
        "dt_existing_exposure": "",
        "dt_essential_expenses_affected": False,
        "dt_rag_query": "",
    }
    for k, v in reset_vals.items():
        st.session_state[k] = v


def render_investment_intelligence_page() -> None:
    """Render the primary Investment Intelligence & Learning view."""
    init_questionnaire_session_state()
    rag = get_cached_rag()

    # Page Header Banner
    st.markdown(
        f"""
        <div class="dt-card" style="border-left: 5px solid {THEME['sea_blue']};">
            <div style="font-size: 1.5rem; font-weight: 700; color: {THEME['text_dark']};">
                📚 Investment Intelligence & Regulatory Learning
            </div>
            <div style="font-size: 0.88rem; color: #5A6774; margin-top: 4px;">
                Verified investor education grounded in official Reserve Bank of India (RBI), 
                Securities and Exchange Board of India (SEBI), and DICGC statutory standards.
            </div>
            <div style="margin-top: 8px;">
                <span class="dt-badge dt-badge-sea">Local-First RAG</span>
                <span class="dt-badge dt-badge-mint">RBI & SEBI Grounded</span>
                <span class="dt-badge dt-badge-peach">Suitability Guardrails</span>
                <span class="dt-badge dt-badge-pink">Privacy-Preserving</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Sub-Navigation Tabs
    tab_learn, tab_goal, tab_risk, tab_summary = st.tabs([
        "📖 1. Learn & Explore",
        "🎯 2. Understand Your Goal",
        "⚖️ 3. Assess Your Risk Factors",
        "📋 4. Review Your Learning Summary",
    ])

    # -----------------------------------------------------------------------
    # TAB 1: LEARN & EXPLORE (RAG SEARCH & TOPIC CARDS)
    # -----------------------------------------------------------------------
    with tab_learn:
        st.markdown("### 🔍 Regulatory Knowledge Search (RAG)")
        st.caption(
            "Ask questions regarding Indian financial regulations, investor rights, banking protections, "
            "and market risks. Answers are grounded in local verified official documents."
        )

        col_q, col_btn = st.columns([4, 1])
        with col_q:
            user_query = st.text_input(
                "Enter your regulatory or investment question:",
                placeholder="e.g. What is the deposit insurance limit under DICGC? or What are derivatives risks?",
                key="rag_query_input",
                value=st.session_state.get("dt_rag_query", ""),
            )
        with col_btn:
            st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
            search_submitted = st.button("Search Knowledge Base", type="primary", use_container_width=True)

        st.markdown("**Suggested Questions:**")
        chip_cols = st.columns(4)
        sample_queries = [
            "What is deposit insurance under DICGC?",
            "What are the suitability requirements under SEBI?",
            "What percentage of retail traders lose money in F&O?",
            "What is the difference between RBI and SEBI?",
        ]
        for i, sq in enumerate(sample_queries):
            with chip_cols[i]:
                if st.button(f"🔎 {sq}", key=f"chip_{i}", use_container_width=True):
                    user_query = sq
                    st.session_state["dt_rag_query"] = sq
                    search_submitted = True

        if search_submitted or user_query:
            if user_query.strip():
                with st.spinner("Retrieving verified regulatory evidence..."):
                    answer = rag.answer_question(user_query.strip())

                if answer.is_sufficient_evidence:
                    st.success("✅ Grounded Evidence Found in Official Regulatory Corpus")
                    st.markdown(f"**Answer:**\n\n{answer.answer_text}")

                    if answer.regulatory_facts:
                        with st.expander("🏛️ Binding Regulatory Facts & Direction Circulars", expanded=True):
                            for fact in answer.regulatory_facts:
                                st.markdown(f"- {fact}")

                    if answer.educational_explanations:
                        with st.expander("📘 Investor Education Guidance", expanded=False):
                            for edu in answer.educational_explanations:
                                st.markdown(f"- {edu}")

                    st.markdown("##### 📜 Official Citations & Provenance")
                    for cit in answer.citations:
                        st.markdown(
                            f"- **[{cit.regulator}] {cit.document_title}** ({cit.section_reference})\n"
                            f"  *Verification Status:* `{cit.verification_status}` | "
                            f"[Official Source Link]({cit.official_url})"
                        )
                else:
                    st.warning("⚠️ Insufficient Regulatory Evidence in Verified Knowledge Base")
                    st.markdown(answer.answer_text)
                    if answer.educational_explanations:
                        for note in answer.educational_explanations:
                            st.info(note)
                    if answer.missing_evidence_notes:
                        st.markdown(f"**Next Steps:** {answer.missing_evidence_notes}")

                st.caption(f"🔒 {answer.safeguard_disclaimer}")
            else:
                st.info("Please enter a query or click one of the suggested question chips above.")
            st.divider()

        # Topic Catalog Explorer
        st.markdown("### 📚 Comprehensive Investor Education Catalog")
        all_topics = get_all_education_topics()
        topic_options = {t["topic_key"]: t["title"] for t in all_topics}

        selected_key = st.selectbox(
            "Select an Investor Education Topic to Study:",
            options=list(topic_options.keys()),
            format_func=lambda k: topic_options[k],
        )

        topic = get_education_topic(selected_key)
        if topic:
            st.markdown(
                f"""
                <div class="dt-card">
                    <div style="font-size: 1.3rem; font-weight: 700; color: {THEME['text_dark']};">
                        {topic['title']}
                    </div>
                    <div style="margin-top: 4px; margin-bottom: 12px;">
                        <span class="dt-badge dt-badge-sea">{topic['category']}</span>
                    </div>
                    <div style="font-size: 0.95rem; line-height: 1.6; color: {THEME['text_dark']};">
                        {topic['plain_explanation']}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            col1, col2 = st.columns(2)
            with col1:
                st.markdown("#### 💡 Why It Matters")
                st.write(topic["why_it_matters"])

                st.markdown("#### 🔍 Real-World Example")
                st.info(topic["simple_example"])

                st.markdown("#### 🚫 Common Misconceptions")
                st.warning(topic["common_misconceptions"])

            with col2:
                st.markdown("#### ⚠️ Primary Risks")
                st.error(topic["main_risks"])

                st.markdown("#### ❓ Questions to Ask Before Deciding")
                for q in topic["decision_questions"]:
                    st.markdown(f"- **{q}**")

                st.markdown("#### 🏛️ Official Regulatory Citations")
                for cit in topic["official_citations"]:
                    st.markdown(
                        f"- **[{cit.get('regulator', 'SEBI/RBI')}] {cit['document_title']}** "
                        f"({cit.get('section', 'General')}) — [Official Link]({cit['official_url']})"
                    )

    # -----------------------------------------------------------------------
    # TAB 2: UNDERSTAND YOUR GOAL
    # -----------------------------------------------------------------------
    with tab_goal:
        st.markdown("### 🎯 Step 1: Define Your Financial Goal and Constraints")
        st.caption(
            "Articulate your objective, planned timeframe, and liquidity requirements. "
            "DecisionTwin evaluates whether these elements are structurally harmonious."
        )

        col_g1, col_g2 = st.columns(2)

        with col_g1:
            obj_options = [e.value for e in InvestmentObjective]
            current_obj = st.session_state.get("dt_goal_objective", obj_options[0])
            obj_idx = obj_options.index(current_obj) if current_obj in obj_options else 0
            sel_obj = st.selectbox(
                "A. Primary Investment Objective",
                options=obj_options,
                index=obj_idx,
                help="What is the primary role of this capital in your broader financial life?",
            )
            st.session_state["dt_goal_objective"] = sel_obj

            horizon_options = [e.value for e in InvestmentHorizon]
            current_hor = st.session_state.get("dt_goal_horizon", horizon_options[1])
            hor_idx = horizon_options.index(current_hor) if current_hor in horizon_options else 0
            sel_hor = st.selectbox(
                "B. Planned Investment Time Horizon",
                options=horizon_options,
                index=hor_idx,
                help="How long can this capital remain deployed before you need it?",
            )
            st.session_state["dt_goal_horizon"] = sel_hor

        with col_g2:
            liq_options = [e.value for e in LiquidityNeed]
            current_liq = st.session_state.get("dt_goal_liquidity", liq_options[1])
            liq_idx = liq_options.index(current_liq) if current_liq in liq_options else 0
            sel_liq = st.selectbox(
                "C. Unexpected Liquidity Access Needs",
                options=liq_options,
                index=liq_idx,
                help="Could unexpected life events force you to withdraw this money prematurely?",
            )
            st.session_state["dt_goal_liquidity"] = sel_liq

            st.markdown(
                """
                <div class="dt-research-box" style="margin-top: 10px;">
                    <strong>ℹ️ Regulatory Principles on Horizon & Liquidity:</strong><br>
                    Under SEBI Regulation 16(a), investment horizon is an essential input, but time alone 
                    does not guarantee suitability. Short horizons combined with volatile growth assets expose 
                    investors to sequence-of-returns drawdowns where capital must be withdrawn at a loss.
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.info("💡 Next: Proceed to **'3. Assess Your Risk Factors'** tab to evaluate tolerance and capacity for loss.")

    # -----------------------------------------------------------------------
    # TAB 3: ASSESS YOUR RISK FACTORS
    # -----------------------------------------------------------------------
    with tab_risk:
        st.markdown("### ⚖️ Step 2: Assess Risk Tolerance vs. Capacity for Loss")
        st.caption(
            "SEBI suitability rules mandate distinguishing emotional willingness to accept risk (tolerance) "
            "from actual financial ability to absorb capital loss without hardship (capacity)."
        )

        col_r1, col_r2 = st.columns(2)

        with col_r1:
            tol_options = [e.value for e in RiskTolerance]
            current_tol = st.session_state.get("dt_risk_tolerance", tol_options[1])
            tol_idx = tol_options.index(current_tol) if current_tol in tol_options else 0
            sel_tol = st.selectbox(
                "D. Risk Tolerance (Reaction to a 20–30% Market Drop)",
                options=tol_options,
                index=tol_idx,
                help="Measures your psychological and emotional comfort with interim market volatility.",
            )
            st.session_state["dt_risk_tolerance"] = sel_tol

            cap_options = [e.value for e in CapacityForLoss]
            current_cap = st.session_state.get("dt_risk_capacity", cap_options[1])
            cap_idx = cap_options.index(current_cap) if current_cap in cap_options else 0
            sel_cap = st.selectbox(
                "E. Capacity for Loss (Impact on Essential Living Needs)",
                options=cap_options,
                index=cap_idx,
                help="Measures your balance sheet solvency constraint: would a loss affect rent, food, or loan payments?",
            )
            st.session_state["dt_risk_capacity"] = sel_cap

            exp_options = [e.value for e in InvestmentExperience]
            current_exp = st.session_state.get("dt_experience", exp_options[0])
            exp_idx = exp_options.index(current_exp) if current_exp in exp_options else 0
            sel_exp = st.selectbox(
                "F. Investment Experience & Capital Market Literacy",
                options=exp_options,
                index=exp_idx,
            )
            st.session_state["dt_experience"] = sel_exp

        with col_r2:
            st.markdown("##### Optional Financial Health Factors")
            st.caption("High-level checks to protect financial solvency. No private numbers requested.")

            em_options = [e.value for e in EmergencyFundStatus]
            current_em = st.session_state.get("dt_emergency_fund", em_options[0])
            em_idx = em_options.index(current_em) if current_em in em_options else 0
            sel_em = st.selectbox(
                "G. Liquid Emergency Savings Buffer",
                options=em_options,
                index=em_idx,
            )
            st.session_state["dt_emergency_fund"] = sel_em

            debt_options = [e.value for e in HighCostDebtStatus]
            current_debt = st.session_state.get("dt_high_cost_debt", debt_options[0])
            debt_idx = debt_options.index(current_debt) if current_debt in debt_options else 0
            sel_debt = st.selectbox(
                "H. High-Cost Outstanding Debt (>12–15% Interest)",
                options=debt_options,
                index=debt_idx,
            )
            st.session_state["dt_high_cost_debt"] = sel_debt

            sel_essential = st.checkbox(
                "Do essential living expenses rely on the capital being invested?",
                value=st.session_state.get("dt_essential_expenses_affected", False),
                help="Check if a loss in this capital would jeopardize food, rent, medicine, or debt repayments.",
            )
            st.session_state["dt_essential_expenses_affected"] = sel_essential

            sel_exposure = st.text_input(
                "I. Existing Concentration (Optional Note)",
                value=st.session_state.get("dt_existing_exposure", ""),
                placeholder="e.g. 70% in real estate, 20% in bank FDs, 10% in equities",
            )
            st.session_state["dt_existing_exposure"] = sel_exposure

        st.info("💡 Next: Proceed to **'4. Review Your Learning Summary'** to view your analysis, conflicts, and citations.")

    # -----------------------------------------------------------------------
    # TAB 4: REVIEW YOUR LEARNING SUMMARY
    # -----------------------------------------------------------------------
    with tab_summary:
        st.markdown("### 📋 Step 3: Transparent Assessment & Learning Summary")

        try:
            user_resp = UserResponses(
                objective=InvestmentObjective(st.session_state["dt_goal_objective"]),
                horizon=InvestmentHorizon(st.session_state["dt_goal_horizon"]),
                liquidity_need=LiquidityNeed(st.session_state["dt_goal_liquidity"]),
                risk_tolerance=RiskTolerance(st.session_state["dt_risk_tolerance"]),
                capacity_for_loss=CapacityForLoss(st.session_state["dt_risk_capacity"]),
                emergency_fund=EmergencyFundStatus(st.session_state["dt_emergency_fund"]),
                high_cost_debt=HighCostDebtStatus(st.session_state["dt_high_cost_debt"]),
                experience=InvestmentExperience(st.session_state["dt_experience"]),
                existing_exposure=st.session_state.get("dt_existing_exposure"),
                essential_expenses_affected=st.session_state.get("dt_essential_expenses_affected", False),
            )
        except Exception:
            user_resp = UserResponses()

        report = assess_investment_profile(user_resp)

        # Top Status & Educational Profile Category Banner
        if report.status == AssessmentStatus.COMPLETE:
            st.success(
                f"✅ **Assessment Status: Complete & Harmonious** | Educational Profile: **{report.profile_category.value}**"
            )
        elif report.status == AssessmentStatus.CONFLICT_FLAGGED:
            st.warning(
                f"⚠️ **Assessment Status: Conflicts & Tensions Detected** | Solvency-Guarded Profile: **{report.profile_category.value}**"
            )
        else:
            st.info("ℹ️ **Assessment Status: Insufficient Information** — Essential questions remain unanswered.")

        # Key Inputs Review Tiles
        col_m1, col_m2, col_m3, col_m4 = st.columns(4)
        with col_m1:
            st.metric("Objective", user_resp.objective.name.replace("_", " ").title() if user_resp.objective else "N/A")
        with col_m2:
            st.metric("Horizon", user_resp.horizon.name.replace("_", " ").title() if user_resp.horizon else "N/A")
        with col_m3:
            st.metric("Risk Tolerance", user_resp.risk_tolerance.name.replace("_", " ").title() if user_resp.risk_tolerance else "N/A")
        with col_m4:
            st.metric("Loss Capacity", user_resp.capacity_for_loss.name.replace("_", " ").title() if user_resp.capacity_for_loss else "N/A")

        # Conflicts & Mismatch Warnings
        if report.conflicts_and_tensions:
            st.markdown("#### 🚨 Risk Mismatch Warnings & Solvency Safeguards")
            for conf in report.conflicts_and_tensions:
                st.error(f"**Attention Required:** {conf}")

        # Core Decision Support Observations
        st.markdown("#### 🔍 Core Decision-Support Observations")
        for obs in report.summary_observations:
            st.markdown(f"- {obs}")

        # Explainable Educational Suggestions
        if report.educational_suggestions:
            st.markdown(f"#### 💡 Explainable Educational Suggestions ({report.profile_category.value})")
            st.caption("Illustrative category-level asset allocations aligned with your stated parameters. Not personalized securities advice.")
            for sug in report.educational_suggestions:
                with st.expander(f"📌 {sug.category_title}", expanded=True):
                    st.markdown(f"**Why this aligns:** {sug.suitable_reasoning}")
                    st.markdown(f"**Downside risks to consider:** {sug.potential_downsides}")
                    st.markdown(f"**Liquidity parameters:** {sug.liquidity_considerations}")
                    st.markdown(f"**Recommended investment horizon:** `{sug.relevant_time_horizon}`")
                    st.markdown(f"**Verified regulatory basis:** *{sug.supporting_regulatory_source}*")

        # Recommended Educational Topics
        if report.suggested_educational_topics:
            st.markdown("#### 📖 Recommended Topics to Study Next")
            suggested_cols = st.columns(len(report.suggested_educational_topics))
            for idx, top_key in enumerate(report.suggested_educational_topics):
                top_obj = get_education_topic(top_key)
                if top_obj:
                    with suggested_cols[idx % len(suggested_cols)]:
                        st.info(f"**{top_obj['title']}**\n\n_{top_obj['category']}_")

        # Verified Regulatory Citations
        if report.relevant_regulatory_citations:
            st.markdown("#### 🏛️ Supporting Verified Regulatory Authorities")
            for cit in report.relevant_regulatory_citations:
                st.markdown(
                    f"- **{cit.get('title', cit.get('source_id'))}** ({cit.get('section', 'General')}) — "
                    f"[Official Source Document]({cit['url']})"
                )

        # Transparent Scoring Breakdown
        with st.expander("🔬 View Transparent Scoring Logic & Inputs Evaluated", expanded=False):
            st.json(report.scoring_breakdown)

        st.divider()

        # Reset Controls
        col_res1, col_res2 = st.columns([3, 1])
        with col_res1:
            st.caption(report.legal_disclaimer)
        with col_res2:
            if st.button("🔄 Reset Questionnaire", use_container_width=True):
                reset_questionnaire()
                st.rerun()
