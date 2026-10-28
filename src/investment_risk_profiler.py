"""DecisionTwin: Financial Goal Questionnaire and Investment Risk Assessment Engine.

Implements transparent, privacy-respecting financial goal analysis and risk factor assessment.
Distinguishes psychological risk tolerance from financial capacity for loss, enforces
horizon and liquidity alignment, detects explicit risk mismatches, generates explainable
educational suggestions (Conservative, Moderate, Growth-oriented), protects user privacy
without persisting personal data, and grounds guidance in verified regulatory principles.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple


class InvestmentObjective(str, Enum):
    CAPITAL_PRESERVATION = "Capital Preservation (Protect existing funds with minimal risk)"
    LONG_TERM_GROWTH = "Long-Term Growth (Wealth accumulation over years)"
    REGULAR_INCOME = "Regular Income (Generate steady periodic cash distributions)"
    KNOWN_FUTURE_EXPENSE = "Saving for a Known Future Expense (e.g. tuition, down payment, wedding)"
    EDUCATION_ONLY = "General Investment Education (Exploring concepts without deploying capital)"
    GUARANTEED_HIGH_RETURNS = "Seeking Guaranteed High Returns (>15% risk-free)"
    OTHER = "Other / Undefined Goal"


class InvestmentHorizon(str, Enum):
    LESS_THAN_ONE_YEAR = "Less than 1 year (Short term)"
    ONE_TO_THREE_YEARS = "1 to 3 years (Short to medium term)"
    THREE_TO_FIVE_YEARS = "3 to 5 years (Medium term)"
    MORE_THAN_FIVE_YEARS = "More than 5 years (Long term)"


class LiquidityNeed(str, Enum):
    HIGH = "High (May need unexpected emergency access within 0–6 months)"
    MEDIUM = "Medium (May need partial withdrawals within 1–2 years)"
    LOW = "Low (Capital can remain untouched for the full planned horizon)"


class RiskTolerance(str, Enum):
    """Psychological willingness to accept market fluctuations."""
    VERY_LOW = "Panic / Sell immediately to prevent further loss"
    LOW = "Anxious / Hold nervously and monitor daily"
    MODERATE = "Calm / Understand fluctuations are normal and do not alter plan"
    HIGH = "Opportunistic / View market declines as a buying opportunity"


class CapacityForLoss(str, Enum):
    """Financial ability to absorb permanent or short-term loss without affecting essential needs."""
    VERY_LOW = "Severe / Catastrophic (Would impair rent, food, healthcare, or loan commitments)"
    MODERATE = "Manageable (Would require reducing discretionary lifestyle spending; essentials safe)"
    HIGH = "Minimal / Zero impact (Well-cushioned; essentials and commitments completely protected)"
    UNSURE_OR_UNDISCLOSED = "Unsure / Prefer not to disclose"


class EmergencyFundStatus(str, Enum):
    LESS_THAN_3_MONTHS = "Less than 3 months of essential expenses"
    THREE_TO_SIX_MONTHS = "3 to 6 months of essential expenses"
    MORE_THAN_SIX_MONTHS = "More than 6 months of essential expenses"
    UNDISCLOSED = "Prefer not to disclose"


class HighCostDebtStatus(str, Enum):
    NONE = "No outstanding high-cost debt (Credit cards / personal loans cleared)"
    HAS_DEBT = "Has outstanding high-cost debt (>12-15% interest)"
    UNDISCLOSED = "Prefer not to disclose"


class InvestmentExperience(str, Enum):
    NOVICE = "Novice (Savings accounts and bank fixed deposits only)"
    INTERMEDIATE = "Intermediate (Mutual funds, SIPs, gold, insurance)"
    EXPERIENCED = "Experienced (Direct stocks, corporate bonds, active business investments)"


class EducationalProfileCategory(str, Enum):
    CONSERVATIVE = "Conservative"
    MODERATE = "Moderate"
    GROWTH_ORIENTED = "Growth-oriented"
    UNCLASSIFIED = "Unclassified (Incomplete Information)"


class AssessmentStatus(str, Enum):
    COMPLETE = "COMPLETE"
    INSUFFICIENT_INFORMATION = "INSUFFICIENT_INFORMATION"
    CONFLICT_FLAGGED = "CONFLICT_FLAGGED"


@dataclass
class UserResponses:
    """User questionnaire answers stored strictly in temporary session memory."""
    objective: Optional[InvestmentObjective] = None
    horizon: Optional[InvestmentHorizon] = None
    liquidity_need: Optional[LiquidityNeed] = None
    risk_tolerance: Optional[RiskTolerance] = None
    capacity_for_loss: Optional[CapacityForLoss] = None
    emergency_fund: Optional[EmergencyFundStatus] = EmergencyFundStatus.UNDISCLOSED
    high_cost_debt: Optional[HighCostDebtStatus] = HighCostDebtStatus.UNDISCLOSED
    experience: Optional[InvestmentExperience] = InvestmentExperience.NOVICE
    existing_exposure: Optional[str] = None
    essential_expenses_affected: Optional[bool] = False

    def is_complete_for_profiling(self) -> Tuple[bool, List[str]]:
        missing: List[str] = []
        if self.objective is None:
            missing.append("Investment Objective")
        if self.horizon is None:
            missing.append("Investment Horizon")
        if self.liquidity_need is None:
            missing.append("Liquidity Needs")
        if self.risk_tolerance is None:
            missing.append("Risk Tolerance (Willingness to bear risk)")
        if self.capacity_for_loss is None or self.capacity_for_loss == CapacityForLoss.UNSURE_OR_UNDISCLOSED:
            missing.append("Capacity for Loss (Financial ability to absorb loss)")
        return (len(missing) == 0, missing)


@dataclass
class EducationalSuggestion:
    """Explainable educational suggestion aligned with user profile."""
    category_title: str
    suitable_reasoning: str
    potential_downsides: str
    liquidity_considerations: str
    relevant_time_horizon: str
    supporting_regulatory_source: str


@dataclass
class RiskAssessmentReport:
    """Transparent assessment output with structured observations and learning recommendations."""
    status: AssessmentStatus
    profile_category: EducationalProfileCategory
    summary_observations: List[str]
    conflicts_and_tensions: List[str]
    unanswered_factors: List[str]
    suggested_educational_topics: List[str]
    educational_suggestions: List[EducationalSuggestion]
    relevant_regulatory_citations: List[Dict[str, str]]
    scoring_breakdown: Dict[str, Any]
    legal_disclaimer: str = (
        "DECISION SUPPORT & EDUCATIONAL NOTICE: This assessment is an automated decision-support "
        "and educational exercise. It does NOT constitute SEBI-registered investment advice under the "
        "SEBI (Investment Advisers) Regulations, 2013, nor does it establish legal suitability or "
        "recommend specific securities, stocks, or mutual fund schemes."
    )


def compute_numerical_scores(responses: UserResponses) -> Tuple[int, int, int]:
    """Calculate transparent component scores for tolerance (0-10), capacity (0-10), and horizon (0-10)."""
    # Tolerance score (willingness)
    tolerance_map = {
        RiskTolerance.VERY_LOW: 1,
        RiskTolerance.LOW: 4,
        RiskTolerance.MODERATE: 7,
        RiskTolerance.HIGH: 10,
    }
    tol_score = tolerance_map.get(responses.risk_tolerance, 0) if responses.risk_tolerance else 0

    # Capacity score (financial ability)
    capacity_map = {
        CapacityForLoss.VERY_LOW: 1,
        CapacityForLoss.MODERATE: 6,
        CapacityForLoss.HIGH: 10,
    }
    cap_score = capacity_map.get(responses.capacity_for_loss, 0) if responses.capacity_for_loss else 0

    # Horizon score (duration)
    horizon_map = {
        InvestmentHorizon.LESS_THAN_ONE_YEAR: 1,
        InvestmentHorizon.ONE_TO_THREE_YEARS: 4,
        InvestmentHorizon.THREE_TO_FIVE_YEARS: 7,
        InvestmentHorizon.MORE_THAN_FIVE_YEARS: 10,
    }
    hor_score = horizon_map.get(responses.horizon, 0) if responses.horizon else 0

    return tol_score, cap_score, hor_score


def assess_investment_profile(responses: UserResponses) -> RiskAssessmentReport:
    """Evaluate financial goal, horizon, liquidity, tolerance, and loss capacity transparently.
    
    Guarantees:
    1. Distinguishes psychological risk tolerance from financial capacity for loss.
    2. Identifies missing information and returns INSUFFICIENT_INFORMATION status if incomplete.
    3. Detects and flags 5 explicit risk mismatch scenarios:
       - High tolerance + Low capacity
       - Short horizon + High volatility exposure
       - Insufficient emergency savings
       - Essential expenses funded from volatile capital
       - Seeking guaranteed high returns
    4. Computes explainable educational profile classification: Conservative, Moderate, Growth-oriented.
    5. Recommends explainable educational suggestions and verified citations.
    """
    is_complete, missing_fields = responses.is_complete_for_profiling()

    observations: List[str] = []
    conflicts: List[str] = []
    suggested_topics: List[str] = []
    suggestions: List[EducationalSuggestion] = []
    citations: List[Dict[str, str]] = []

    # If critical information is missing or undisclosed
    if not is_complete:
        observations.append(
            f"The assessment cannot provide a reliable evaluation because {len(missing_fields)} "
            f"essential dimension(s) remain unanswered or undisclosed: {', '.join(missing_fields)}."
        )
        observations.append(
            "Under SEBI (Investment Advisers) Regulations Regulation 17(e), where a client provides "
            "insufficient information, advisers must decline to establish suitability. DecisionTwin follows "
            "this principle by withholding profile classifications until mandatory inputs are supplied."
        )
        suggested_topics.extend(["understanding_investing", "risk_and_return"])
        citations.append({
            "source_id": "SEBI-REG-IA-2013",
            "title": "SEBI (Investment Advisers) Regulations, 2013",
            "section": "Regulation 17(e) Insufficient Client Information",
            "url": "https://www.sebi.gov.in/legal/regulations/jan-2013/securities-and-exchange-board-of-india-investment-advisers-regulations-2013_24151.html"
        })
        return RiskAssessmentReport(
            status=AssessmentStatus.INSUFFICIENT_INFORMATION,
            profile_category=EducationalProfileCategory.UNCLASSIFIED,
            summary_observations=observations,
            conflicts_and_tensions=conflicts,
            unanswered_factors=missing_fields,
            suggested_educational_topics=suggested_topics,
            educational_suggestions=[],
            relevant_regulatory_citations=citations,
            scoring_breakdown={
                "method": "Multi-Factor Rule Engine",
                "status": "Incomplete Inputs",
                "missing_inputs": missing_fields,
                "limitation": "No classification computed without essential risk factors."
            }
        )

    tol_score, cap_score, hor_score = compute_numerical_scores(responses)

    # -----------------------------------------------------------------------
    # MISMATCH SCENARIO 1: Guaranteed High Returns Fallacy
    # -----------------------------------------------------------------------
    if responses.objective == InvestmentObjective.GUARANTEED_HIGH_RETURNS:
        conflicts.append(
            "Economic Fallacy / Fraud Alert: Seeking 'Guaranteed High Returns (>15% risk-free)' violates fundamental "
            "financial economics. Risk-free benchmark yields in India are set by sovereign debt (6.5–7.2%). Any entity "
            "promising high returns with zero risk is operating an unregistered Ponzi scheme or violating SEBI regulations."
        )
        suggested_topics.extend(["risk_and_return", "fraud_awareness"])
        citations.append({
            "source_id": "SEBI-CIRC-RISK-PROFILING-2020",
            "title": "SEBI Circular on Guidelines for Investment Advisers",
            "section": "Section 2.2 Assured Return Prohibition",
            "url": "https://www.sebi.gov.in/legal/circulars/sep-2020/guidelines-for-investment-advisers_47640.html"
        })

    # -----------------------------------------------------------------------
    # MISMATCH SCENARIO 2: High Tolerance vs Very Low Capacity for Loss
    # -----------------------------------------------------------------------
    is_low_capacity = responses.capacity_for_loss == CapacityForLoss.VERY_LOW
    is_high_tolerance = responses.risk_tolerance in [RiskTolerance.MODERATE, RiskTolerance.HIGH]

    if is_low_capacity:
        observations.append(
            "Low Capacity for Loss: A capital loss would directly affect essential household expenses, "
            "rent, medical needs, or debt obligations. In financial planning, capacity for loss represents your "
            "actual balance sheet solvency constraint."
        )
        suggested_topics.append("risk_and_return")

    if is_low_capacity and is_high_tolerance:
        conflicts.append(
            "Critical Conflict: High Psychological Risk Tolerance vs. Very Low Capacity for Loss. "
            "You report emotional willingness to accept market swings, but an actual financial loss would impair "
            "your essential living needs. Under SEBI Circular SEBI/HO/IMD/DF1/CIR/P/2020/182, financial capacity "
            "to absorb loss must strictly override emotional willingness. You cannot safely take high investment risk."
        )
        citations.append({
            "source_id": "SEBI-CIRC-RISK-PROFILING-2020",
            "title": "SEBI Circular on Guidelines for Investment Advisers",
            "section": "Section 1.2 Distinction Between Risk Tolerance and Capacity for Loss",
            "url": "https://www.sebi.gov.in/legal/circulars/sep-2020/guidelines-for-investment-advisers_47640.html"
        })

    # -----------------------------------------------------------------------
    # MISMATCH SCENARIO 3: Short Horizon with High Volatility Exposure
    # -----------------------------------------------------------------------
    if responses.horizon == InvestmentHorizon.LESS_THAN_ONE_YEAR:
        observations.append(
            "Short Investment Horizon (<1 Year): Short-term horizons provide insufficient time for equity "
            "or volatile markets to recover from interim drawdowns. Capital preservation and high liquidity must take precedence."
        )
        suggested_topics.append("liquidity")
        suggested_topics.append("bank_deposits_protections")
        citations.append({
            "source_id": "DICGC-ACT-DEPOSIT-INSURANCE",
            "title": "DICGC Guide to Deposit Insurance",
            "section": "Deposit Safety Limits",
            "url": "https://www.dicgc.org.in/FD_A-GuideToDepositInsurance.html"
        })
        if responses.objective in [InvestmentObjective.LONG_TERM_GROWTH] or responses.risk_tolerance == RiskTolerance.HIGH:
            conflicts.append(
                "Horizon-Volatility Mismatch: You indicated a short horizon ('Less than 1 year') alongside an aggressive "
                "growth or high-risk exposure. Equities experience significant sequence-of-returns drawdown risk over "
                "periods shorter than 3-5 years."
            )
    elif responses.horizon in [InvestmentHorizon.THREE_TO_FIVE_YEARS, InvestmentHorizon.MORE_THAN_FIVE_YEARS]:
        observations.append(
            "Multi-Year Horizon (3+ Years): A multi-year horizon provides runway to absorb market volatility "
            "and benefit from compound economic growth across diversified asset classes."
        )
        suggested_topics.append("investment_horizon")
        suggested_topics.append("diversification")

    # -----------------------------------------------------------------------
    # MISMATCH SCENARIO 4: Insufficient Emergency Savings
    # -----------------------------------------------------------------------
    if responses.emergency_fund == EmergencyFundStatus.LESS_THAN_3_MONTHS:
        conflicts.append(
            "Emergency Reserve Deficit: Having less than 3 months of emergency expenses leaves you vulnerable "
            "to sudden life events, forcing distress liquidation of volatile investments at market troughs."
        )
        suggested_topics.append("bank_deposits_protections")
        citations.append({
            "source_id": "RBI-EDU-FINANCIAL-AWARENESS",
            "title": "RBI Financial Awareness & Emergency Buffer Guidelines",
            "section": "Section 1: Financial Education",
            "url": "https://rbi.org.in/FinancialEducation/FinancialAwarenessMessages.aspx"
        })

    # -----------------------------------------------------------------------
    # MISMATCH SCENARIO 5: Essential Expenses Funded from Volatile Investments
    # -----------------------------------------------------------------------
    if responses.essential_expenses_affected:
        conflicts.append(
            "Severe Solvency Hazard: Committing capital to volatile investments when essential living expenses "
            "(rent, groceries, child education, EMI debt) depend on that capital risks bankruptcy. Volatile assets "
            "must only be funded with surplus discretionary capital."
        )

    # High-cost debt drag
    if responses.high_cost_debt == HighCostDebtStatus.HAS_DEBT:
        conflicts.append(
            "High-Cost Debt Precedence: Carrying high-cost revolving debt (such as credit card balances at 36–42% APR "
            "or personal loans at 14–18%) mathematically outperforms almost any market investment. Clearing high-cost debt "
            "provides a guaranteed risk-free return equal to the interest saved."
        )
        suggested_topics.append("fraud_awareness")
        citations.append({
            "source_id": "RBI-DIR-DIGITAL-LENDING-2022",
            "title": "RBI Guidelines on Digital Lending & Borrowing Costs",
            "section": "Key Fact Statement & APR",
            "url": "https://www.rbi.org.in/Scripts/NotificationUser.aspx?Id=12382&Mode=0"
        })

    # Liquidity check
    if responses.liquidity_need == LiquidityNeed.HIGH:
        observations.append(
            "High Liquidity Need: You may need access within 0–6 months. Assets with exit loads, lock-ins, "
            "or price volatility (like equities, real estate, or closed-ended funds) pose high liquidity risk."
        )
        suggested_topics.append("liquidity")

    # Novice experience check
    if responses.experience == InvestmentExperience.NOVICE:
        observations.append(
            "Novice Investor Profile: Focus on foundational literacy, understanding expense ratios (TER), "
            "diversification, and avoiding high-risk leveraged instruments (F&O)."
        )
        suggested_topics.extend(["mutual_funds", "etfs", "derivatives_and_leverage"])
        citations.append({
            "source_id": "SEBI-STUDY-DERIVATIVES-2024",
            "title": "SEBI Study on Retail F&O Losses (93% Net Loss Rate)",
            "section": "Executive Summary",
            "url": "https://www.sebi.gov.in/reports-and-statistics/research/sep-2024/study-on-equity-f-and-o_86981.html"
        })

    # -----------------------------------------------------------------------
    # PROFILE CLASSIFICATION LOGIC (Conservative, Moderate, Growth-oriented)
    # -----------------------------------------------------------------------
    # Solvency constraint: If capacity is VERY_LOW, profile is capped at Conservative
    if is_low_capacity or responses.horizon == InvestmentHorizon.LESS_THAN_ONE_YEAR:
        profile_cat = EducationalProfileCategory.CONSERVATIVE
    elif (
        responses.capacity_for_loss == CapacityForLoss.HIGH
        and responses.risk_tolerance in [RiskTolerance.MODERATE, RiskTolerance.HIGH]
        and responses.horizon in [InvestmentHorizon.THREE_TO_FIVE_YEARS, InvestmentHorizon.MORE_THAN_FIVE_YEARS]
        and responses.liquidity_need != LiquidityNeed.HIGH
    ):
        profile_cat = EducationalProfileCategory.GROWTH_ORIENTED
    else:
        profile_cat = EducationalProfileCategory.MODERATE

    # -----------------------------------------------------------------------
    # EXPLAINABLE EDUCATIONAL SUGGESTIONS
    # -----------------------------------------------------------------------
    if profile_cat == EducationalProfileCategory.CONSERVATIVE:
        suggestions.append(
            EducationalSuggestion(
                category_title="Liquid Bank Deposits & T-Bills",
                suitable_reasoning="Prioritizes principal protection, guaranteed par value, and immediate solvency safety.",
                potential_downsides="Negative real returns after accounting for income tax and inflation.",
                liquidity_considerations="High immediate liquidity via UPI/netbanking with DICGC insurance up to ₹5 Lakh.",
                relevant_time_horizon="0 to 12 months.",
                supporting_regulatory_source="DICGC Act (Deposit Insurance Limit ₹5,00,000) & RBI Retail Direct",
            )
        )
        suggestions.append(
            EducationalSuggestion(
                category_title="Short-Duration High-Grade Debt Funds",
                suitable_reasoning="Provides low-volatility debt market exposure suitable for 1-3 year conservative horizons.",
                potential_downsides="Subject to interest rate shifts and fund expense ratios.",
                liquidity_considerations="T+1 or T+2 redemption settlement.",
                relevant_time_horizon="1 to 3 years.",
                supporting_regulatory_source="SEBI Mutual Fund Categorization Guidelines",
            )
        )
    elif profile_cat == EducationalProfileCategory.MODERATE:
        suggestions.append(
            EducationalSuggestion(
                category_title="Hybrid Asset Allocation (Balanced Funds)",
                suitable_reasoning="Combines debt safety buffers with equity participation to offset inflation while dampening swings.",
                potential_downsides="Moderate equity market volatility during economic contractions.",
                liquidity_considerations="Standard open-ended mutual fund liquidity with potential exit loads within 12 months.",
                relevant_time_horizon="3 to 5 years.",
                supporting_regulatory_source="SEBI Guidelines on Hybrid Mutual Fund Schemes",
            )
        )
        suggestions.append(
            EducationalSuggestion(
                category_title="Sovereign Gold Bonds & Government Debt",
                suitable_reasoning="Diversifies currency and inflation risks with sovereign credit safety.",
                potential_downsides="Sovereign gold bonds feature 8-year maturity (exit windows from year 5).",
                liquidity_considerations="Secondary exchange trading exists but can have wider bid-ask spreads.",
                relevant_time_horizon="5+ years.",
                supporting_regulatory_source="RBI Sovereign Gold Bond Framework",
            )
        )
    else:  # GROWTH_ORIENTED
        suggestions.append(
            EducationalSuggestion(
                category_title="Broad-Market Index Funds & ETFs (Nifty 50 / Sensex)",
                suitable_reasoning="Captures long-term corporate wealth compounding with minimal expense ratios (TER) and instant diversification.",
                potential_downsides="Significant market volatility; drawdowns of 20-40% occur during cyclical bear markets.",
                liquidity_considerations="High on-exchange liquidity; capital should remain untouched during bear markets.",
                relevant_time_horizon="5+ years.",
                supporting_regulatory_source="SEBI Investor Guide to Mutual Funds and Index Investing",
            )
        )
        suggestions.append(
            EducationalSuggestion(
                category_title="Diversified Multi-Cap / Flexi-Cap Mutual Funds",
                suitable_reasoning="Provides active allocation across large, mid, and small-cap growth companies.",
                potential_downsides="Higher fund management fees and fund manager tracking risk.",
                liquidity_considerations="Open-ended mutual fund redemption (T+2).",
                relevant_time_horizon="7+ years.",
                supporting_regulatory_source="SEBI Scheme Categorization and Risk-o-meter Regulations",
            )
        )

    # Always ensure general charter citation is attached
    if not citations:
        citations.append({
            "source_id": "SEBI-EDU-INVESTOR-CHARTER",
            "title": "SEBI Investor Charter in Securities Market",
            "section": "Rights and Responsibilities",
            "url": "https://investor.sebi.gov.in/investor-charter.html"
        })

    status = AssessmentStatus.CONFLICT_FLAGGED if conflicts else AssessmentStatus.COMPLETE
    unique_topics = list(dict.fromkeys(suggested_topics))

    scoring_breakdown = {
        "method": "Multi-Factor Constraint Logic (Non-Black-Box)",
        "scores": {
            "risk_tolerance_score": tol_score,
            "loss_capacity_score": cap_score,
            "horizon_score": hor_score,
        },
        "score_boundaries": {
            "tolerance_scale": "1 (Very Low / Panic) to 10 (High / Opportunistic)",
            "capacity_scale": "1 (Severe Loss Impairment) to 10 (Minimal / Solvency Protected)",
            "horizon_scale": "1 (<1 Year) to 10 (>5 Years)",
        },
        "factors_influencing_classification": [
            f"Financial Capacity for Loss: Score {cap_score}/10",
            f"Psychological Risk Tolerance: Score {tol_score}/10",
            f"Investment Time Horizon: Score {hor_score}/10",
            f"Capacity Precedence Constraint: {'Active (Capacity caps profile at Conservative)' if is_low_capacity else 'Inactive'}"
        ],
        "conflict_count": len(conflicts),
        "limitations": [
            "Classification is qualitative and rule-based for educational guidance only.",
            "Does not evaluate real-time tax liabilities, property titles, or personal net worth.",
            "Does not recommend specific stock tickers or named fund schemes."
        ]
    }

    return RiskAssessmentReport(
        status=status,
        profile_category=profile_cat,
        summary_observations=observations,
        conflicts_and_tensions=conflicts,
        unanswered_factors=[],
        suggested_educational_topics=unique_topics,
        educational_suggestions=suggestions,
        relevant_regulatory_citations=citations,
        scoring_breakdown=scoring_breakdown,
    )
