"""Unit tests for Phase 2: Investment Risk Profiling & Education Engine.

Verifies:
- Complete questionnaire model covering all required dimensions.
- Independent evaluation of risk tolerance vs capacity for loss.
- Score boundaries and repeatable scoring.
- Detection of all 5 risk mismatch scenarios:
  1. High risk tolerance with very low financial capacity.
  2. Short investment horizon (<1 yr) with high volatility exposure.
  3. Insufficient emergency savings (<3 months).
  4. Essential expenses funded from volatile capital.
  5. Guaranteed high return promises / fallacies.
- Explainable educational profile classifications: Conservative, Moderate, Growth-oriented.
- Explainable educational suggestions with liquidity and horizon notes.
- Proper handling of incomplete or missing information.
"""

from __future__ import annotations

import pytest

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
    compute_numerical_scores,
)


def test_incomplete_responses_returns_insufficient_information():
    """Verify that omitting required questions returns INSUFFICIENT_INFORMATION with missing fields."""
    empty_resp = UserResponses()
    report = assess_investment_profile(empty_resp)
    assert report.status == AssessmentStatus.INSUFFICIENT_INFORMATION
    assert report.profile_category == EducationalProfileCategory.UNCLASSIFIED
    assert len(report.unanswered_factors) >= 4
    assert "Investment Objective" in report.unanswered_factors
    assert "Regulation 17(e)" in " ".join(report.summary_observations)


def test_score_boundaries_and_repeatability():
    """Verify transparent score calculation across boundaries and repeatability."""
    resp = UserResponses(
        objective=InvestmentObjective.LONG_TERM_GROWTH,
        horizon=InvestmentHorizon.MORE_THAN_FIVE_YEARS,
        liquidity_need=LiquidityNeed.LOW,
        risk_tolerance=RiskTolerance.HIGH,
        capacity_for_loss=CapacityForLoss.HIGH,
    )
    tol1, cap1, hor1 = compute_numerical_scores(resp)
    tol2, cap2, hor2 = compute_numerical_scores(resp)

    assert tol1 == 10 and tol1 == tol2
    assert cap1 == 10 and cap1 == cap2
    assert hor1 == 10 and hor1 == hor2

    # Low boundary
    low_resp = UserResponses(
        horizon=InvestmentHorizon.LESS_THAN_ONE_YEAR,
        risk_tolerance=RiskTolerance.VERY_LOW,
        capacity_for_loss=CapacityForLoss.VERY_LOW,
    )
    tol_l, cap_l, hor_l = compute_numerical_scores(low_resp)
    assert tol_l == 1
    assert cap_l == 1
    assert hor_l == 1


def test_mismatch_scenario_1_high_tolerance_low_capacity():
    """Verify detection when user has high psychological risk tolerance but very low capacity for loss."""
    conflicted = UserResponses(
        objective=InvestmentObjective.LONG_TERM_GROWTH,
        horizon=InvestmentHorizon.MORE_THAN_FIVE_YEARS,
        liquidity_need=LiquidityNeed.LOW,
        risk_tolerance=RiskTolerance.HIGH,
        capacity_for_loss=CapacityForLoss.VERY_LOW,  # Critical bottleneck
        emergency_fund=EmergencyFundStatus.THREE_TO_SIX_MONTHS,
        high_cost_debt=HighCostDebtStatus.NONE,
    )
    report = assess_investment_profile(conflicted)
    assert report.status == AssessmentStatus.CONFLICT_FLAGGED
    assert report.profile_category == EducationalProfileCategory.CONSERVATIVE  # Capped by capacity
    assert any("High Psychological Risk Tolerance vs. Very Low Capacity" in c for c in report.conflicts_and_tensions)
    assert any("SEBI-CIRC-RISK-PROFILING-2020" in c["source_id"] for c in report.relevant_regulatory_citations)


def test_mismatch_scenario_2_short_horizon_high_volatility():
    """Verify detection of mismatch between short horizon (<1 yr) and aggressive growth goals."""
    mismatched = UserResponses(
        objective=InvestmentObjective.LONG_TERM_GROWTH,
        horizon=InvestmentHorizon.LESS_THAN_ONE_YEAR,
        liquidity_need=LiquidityNeed.HIGH,
        risk_tolerance=RiskTolerance.HIGH,
        capacity_for_loss=CapacityForLoss.HIGH,
    )
    report = assess_investment_profile(mismatched)
    assert report.status == AssessmentStatus.CONFLICT_FLAGGED
    assert any("Horizon-Volatility Mismatch" in c for c in report.conflicts_and_tensions)
    assert report.profile_category == EducationalProfileCategory.CONSERVATIVE


def test_mismatch_scenario_3_insufficient_emergency_savings():
    """Verify warning when emergency reserves cover less than 3 months of expenses."""
    no_emergency = UserResponses(
        objective=InvestmentObjective.LONG_TERM_GROWTH,
        horizon=InvestmentHorizon.THREE_TO_FIVE_YEARS,
        liquidity_need=LiquidityNeed.LOW,
        risk_tolerance=RiskTolerance.MODERATE,
        capacity_for_loss=CapacityForLoss.MODERATE,
        emergency_fund=EmergencyFundStatus.LESS_THAN_3_MONTHS,
    )
    report = assess_investment_profile(no_emergency)
    assert report.status == AssessmentStatus.CONFLICT_FLAGGED
    assert any("Emergency Reserve Deficit" in c for c in report.conflicts_and_tensions)


def test_mismatch_scenario_4_essential_expenses_affected():
    """Verify warning when essential household expenses are funded from volatile money."""
    affected = UserResponses(
        objective=InvestmentObjective.LONG_TERM_GROWTH,
        horizon=InvestmentHorizon.THREE_TO_FIVE_YEARS,
        liquidity_need=LiquidityNeed.LOW,
        risk_tolerance=RiskTolerance.MODERATE,
        capacity_for_loss=CapacityForLoss.MODERATE,
        essential_expenses_affected=True,
    )
    report = assess_investment_profile(affected)
    assert report.status == AssessmentStatus.CONFLICT_FLAGGED
    assert any("Severe Solvency Hazard" in c for c in report.conflicts_and_tensions)


def test_mismatch_scenario_5_guaranteed_high_returns():
    """Verify alert when user selects seeking guaranteed high returns."""
    fallacy = UserResponses(
        objective=InvestmentObjective.GUARANTEED_HIGH_RETURNS,
        horizon=InvestmentHorizon.THREE_TO_FIVE_YEARS,
        liquidity_need=LiquidityNeed.LOW,
        risk_tolerance=RiskTolerance.HIGH,
        capacity_for_loss=CapacityForLoss.HIGH,
    )
    report = assess_investment_profile(fallacy)
    assert report.status == AssessmentStatus.CONFLICT_FLAGGED
    assert any("Economic Fallacy" in c for c in report.conflicts_and_tensions)


def test_harmonious_growth_profile_and_suggestions():
    """Verify clean classification for growth profile and generation of explainable suggestions."""
    growth = UserResponses(
        objective=InvestmentObjective.LONG_TERM_GROWTH,
        horizon=InvestmentHorizon.MORE_THAN_FIVE_YEARS,
        liquidity_need=LiquidityNeed.LOW,
        risk_tolerance=RiskTolerance.HIGH,
        capacity_for_loss=CapacityForLoss.HIGH,
        emergency_fund=EmergencyFundStatus.MORE_THAN_SIX_MONTHS,
        high_cost_debt=HighCostDebtStatus.NONE,
        experience=InvestmentExperience.EXPERIENCED,
    )
    report = assess_investment_profile(growth)
    assert report.status == AssessmentStatus.COMPLETE
    assert report.profile_category == EducationalProfileCategory.GROWTH_ORIENTED
    assert len(report.conflicts_and_tensions) == 0
    assert len(report.educational_suggestions) > 0
    sug_titles = [s.category_title for s in report.educational_suggestions]
    assert any("Broad-Market Index Funds" in t for t in sug_titles)


def test_harmonious_conservative_profile_and_suggestions():
    """Verify clean classification for conservative profile with capital preservation."""
    conservative = UserResponses(
        objective=InvestmentObjective.CAPITAL_PRESERVATION,
        horizon=InvestmentHorizon.LESS_THAN_ONE_YEAR,
        liquidity_need=LiquidityNeed.HIGH,
        risk_tolerance=RiskTolerance.VERY_LOW,
        capacity_for_loss=CapacityForLoss.VERY_LOW,
        emergency_fund=EmergencyFundStatus.MORE_THAN_SIX_MONTHS,
        high_cost_debt=HighCostDebtStatus.NONE,
    )
    report = assess_investment_profile(conservative)
    assert report.status == AssessmentStatus.COMPLETE
    assert report.profile_category == EducationalProfileCategory.CONSERVATIVE
    assert len(report.educational_suggestions) > 0
    sug_titles = [s.category_title for s in report.educational_suggestions]
    assert any("Bank Deposits" in t for t in sug_titles)
