"""Integration tests verifying Streamlit routing and end-to-end investment intelligence workflow.

Verifies:
- Clean module imports of all new regulatory and investment subsystems.
- Safe handling when regulatory knowledge base is empty or missing.
- Verification that existing business analytics functionality remains intact.
- Registration of '5. Investment Intelligence & Learning' in app.py navigation.
- Dynamic questionnaire updates reacting to user input changes.
- Safe session state handling and questionnaire reset.
- Headless Streamlit AppTest simulation of Page 5 without runtime exceptions.
"""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
import pandas as pd
import pytest

from src.analytics import compute_baseline_kpis
from src.investment_risk_profiler import (
    AssessmentStatus,
    CapacityForLoss,
    EducationalProfileCategory,
    InvestmentHorizon,
    InvestmentObjective,
    LiquidityNeed,
    RiskTolerance,
    UserResponses,
    assess_investment_profile,
)
from src.investment_ui import reset_questionnaire
from src.regulatory_ingestion import RegulatoryKnowledgeBase
from src.regulatory_knowledge import RegulatoryRAG


def test_new_modules_import_successfully():
    """Verify all new modules import cleanly without dependency errors."""
    import src.regulatory_ingestion as ri
    import src.regulatory_knowledge as rk
    import src.investment_risk_profiler as irp
    import src.investment_ui as iui

    assert hasattr(ri, "RegulatoryKnowledgeBase")
    assert hasattr(rk, "RegulatoryRAG")
    assert hasattr(irp, "assess_investment_profile")
    assert hasattr(iui, "render_investment_intelligence_page")


def test_missing_knowledge_base_safe_error_handling():
    """Verify system remains stable when knowledge base is completely empty or missing."""
    with tempfile.TemporaryDirectory() as empty_dir:
        empty_kb = RegulatoryKnowledgeBase(base_dir=Path(empty_dir))
        empty_rag = RegulatoryRAG(kb=empty_kb)

        # Retrieval against empty index returns empty results without crashing
        results = empty_rag.retrieve("What is deposit insurance?")
        assert results == []

        # Question answering returns honest insufficient evidence
        ans = empty_rag.answer_question("What is deposit insurance?")
        assert ans.is_sufficient_evidence is False
        assert "insufficient verified regulatory evidence" in ans.answer_text.lower()


def test_existing_analytics_functionality_preserved():
    """Verify that existing DecisionTwin analytics computation is unaffected."""
    sample_df = pd.DataFrame({
        "InvoiceNo": ["536365", "C536366"],
        "UnitPrice": [2.55, 3.75],
        "Quantity": [6, -1],
        "Revenue": [15.30, -3.75],
        "IsCancellation": [False, True],
        "InvoiceDate": [pd.Timestamp("2010-12-01"), pd.Timestamp("2010-12-01")],
        "Description": ["Product A", "Product B"],
        "StockCode": ["85123A", "85123B"],
        "Country": ["United Kingdom", "United Kingdom"],
    })
    kpis = compute_baseline_kpis(sample_df)
    assert kpis["gross_revenue"] == 15.30
    assert kpis["refund_amount"] == 3.75
    assert kpis["net_revenue"] == 11.55


def test_app_navigation_options_include_investment_page():
    """Verify app.py explicitly registers '5. Investment Intelligence & Learning'."""
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    app_code = app_path.read_text(encoding="utf-8")

    assert "5. Investment Intelligence & Learning" in app_code
    assert "render_investment_intelligence_page" in app_code


def test_questionnaire_dynamic_reaction():
    """Verify changing user answers dynamically alters risk classifications and warnings."""
    # Aggressive goal with low loss capacity -> Conflict flagged
    resp1 = UserResponses(
        objective=InvestmentObjective.LONG_TERM_GROWTH,
        horizon=InvestmentHorizon.MORE_THAN_FIVE_YEARS,
        liquidity_need=LiquidityNeed.LOW,
        risk_tolerance=RiskTolerance.HIGH,
        capacity_for_loss=CapacityForLoss.VERY_LOW,
    )
    report1 = assess_investment_profile(resp1)
    assert report1.status == AssessmentStatus.CONFLICT_FLAGGED
    assert report1.profile_category == EducationalProfileCategory.CONSERVATIVE
    assert len(report1.conflicts_and_tensions) > 0

    # Conservative goal with short horizon -> Harmonious Complete
    resp2 = UserResponses(
        objective=InvestmentObjective.CAPITAL_PRESERVATION,
        horizon=InvestmentHorizon.LESS_THAN_ONE_YEAR,
        liquidity_need=LiquidityNeed.HIGH,
        risk_tolerance=RiskTolerance.VERY_LOW,
        capacity_for_loss=CapacityForLoss.VERY_LOW,
    )
    report2 = assess_investment_profile(resp2)
    assert report2.status == AssessmentStatus.COMPLETE
    assert report2.profile_category == EducationalProfileCategory.CONSERVATIVE
    assert len(report2.conflicts_and_tensions) == 0


def test_reset_questionnaire_state(monkeypatch):
    """Verify reset_questionnaire restores defaults into session state."""
    mock_session = {
        "dt_goal_objective": "Custom Objective",
        "dt_goal_horizon": "Custom Horizon",
        "dt_rag_query": "Some query",
    }
    import streamlit as st
    monkeypatch.setattr(st, "session_state", mock_session)

    reset_questionnaire()
    assert mock_session["dt_goal_objective"] == InvestmentObjective.CAPITAL_PRESERVATION.value
    assert mock_session["dt_rag_query"] == ""
    assert mock_session["dt_risk_capacity"] == CapacityForLoss.UNSURE_OR_UNDISCLOSED.value


def test_streamlit_app_page_5_end_to_end_render():
    """Verify Streamlit app renders Page 5 cleanly with tabs, search, and form inputs without exceptions."""
    os.environ["STREAMLIT_BROWSER_GATHER_USAGE_STATS"] = "false"
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=35)
    at.run()
    assert len(at.exception) == 0, f"App execution threw exceptions: {at.exception}"

    # Navigate to Investment Intelligence & Learning
    for r in at.sidebar.radio:
        if "5. Investment Intelligence & Learning" in r.options:
            r.set_value("5. Investment Intelligence & Learning")
            break

    at.run()
    assert len(at.exception) == 0, f"Page 5 threw exceptions: {at.exception}"
    assert len(at.tabs) == 4
    tab_labels = [t.label for t in at.tabs]
    assert any("Learn" in l for l in tab_labels)
    assert any("Goal" in l for l in tab_labels)
    assert any("Risk" in l for l in tab_labels)
    assert any("Summary" in l for l in tab_labels)
