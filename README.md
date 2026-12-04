# DecisionTwin

**Hybrid AI Business Decision Intelligence & Regulatory Investment Education System**
*MSc AI & Data Analytics Research Project*

DecisionTwin is an open-source, local-first decision simulation, business analytics, and investor education platform. It combines time-series machine learning, conformal prediction uncertainty estimation, statistical change-point detection, Monte Carlo scenario simulation, Conditional Value at Risk (CVaR) optimization, and decision-reversal sensitivity thresholds with a verified Indian regulatory knowledge base (RBI, SEBI, DICGC) and transparent investment risk profiling.

Strictly local-first: **Zero cloud dependencies, zero paid APIs, zero external LLM API costs.**

## Dashboard Preview

![DecisionTwin Dashboard](assets/dashboard-overview.png)

## Project Ownership

**Developer:** Saloni Ganvir
**Academic Program:** MSc Artificial Intelligence & Data Analytics
**Institution:** Amity University Noida


---

## Visual Identity & Color Palette

DecisionTwin adheres to an accessible, high-contrast light theme:
- **Sea Blue**: `#6BB7C8` (Primary brand & forecast bands)
- **Dark Peach**: `#D98F79` (Downside risk, alert highlights, cancellations)
- **Mint Green**: `#A8DCC3` (Growth scenarios, positive contribution)
- **Blush Pink**: `#F2B8C6` (Refunds & return volumes)
- **Warm Off-White**: `#FAF8F5` (Canvas background)
- **Dark Slate**: `#293744` (Typography & structural axes)

---

## Information Architecture (5 Core Pages)

1. **Overview**
   - Verified dataset provenance (UCI Online Retail dataset, 541,909 rows, SHA-256 verified).
   - 5 essential business KPIs: Gross Revenue, Refunds/Cancellations, Net Revenue, Orders Count, Active Customers.
   - Monthly Net Revenue vs Refunds and Order Volume charts.
   - Top products by volume and net revenue.
   - "What Deserves Attention?": Data-driven alerts (cancellation rate, guest checkout share, geographic concentration).

2. **Explore Data**
   - Interactive multi-dimensional filtering by date window, country, and product keywords.
   - 2x2 analytical grid: Revenue trends, product rankings, country share, and order size distributions.
   - Display-safe transaction browser (StockCode mixed-type cast for Arrow stability).

3. **Decision Lab (Hybrid AI Core)**
   - **Machine Learning Sales Forecasting**: `HistGradientBoostingRegressor` evaluated chronologically (zero future-leakage) against a 7-day rolling historical baseline. Reports MAE, RMSE, and WAPE.
   - **Conformal Prediction Uncertainty**: Split conformal calibration providing finite-sample valid prediction intervals at specified confidence levels (e.g. 90%).
   - **Structural Change-Point Detection**: Identifies mean and variance shifts in daily transaction volumes.
   - **Monte Carlo Scenario Simulation**: Simulates non-deterministic revenue interventions ($N=2,000$ draws, reproducible seed).
   - **Downside Risk (CVaR)**: Evaluates 95% Value at Risk (VaR) and 95% Conditional Value at Risk (CVaR / Expected Shortfall).
   - **Decision-Reversal Sensitivity Threshold**: Automatically computes the exact tipping point where price elasticity or campaign cost breaks even with Status Quo.
   - **Research Extensions Roadmap**: Architectural stubs for DRO, Contextual Bandits (LinUCB), and Offline RL (PPO).

4. **Decision Journal**
   - Form to persist strategic choices, driving assumptions, and predicted intervals locally to `data/decision_journal.json`.
   - Historical decision log with status indicators.
   - Post-decision outcome tracking to compare realized results against predicted intervals and evaluate decision regret.

5. **Investment Intelligence & Learning (New)**
   - **Local Regulatory Knowledge Retrieval (RAG)**: Searchable interface backed by verified official publications from RBI, SEBI, and DICGC. Returns traceable passages with verified URLs, publication dates, and explicit verification status (`VERIFIED_CURRENT`).
   - **15+ Topic Comprehensive Investor Education Catalog**: Structured explanations, why it matters, main risks, real-world examples, misconceptions, decision questions, and regulatory citations covering Foundations, Risk Management, Economics, Banking & Debt, Securities Markets, Alternative Investments, High-Risk Instruments (F&O 93% loss study), and Fraud Awareness.
   - **Multi-Factor Risk Profiling Questionnaire**: Evaluates financial goal, investment horizon, unexpected liquidity needs, psychological risk tolerance, and balance-sheet capacity for loss.
   - **Risk Mismatch Detection**: Identifies 5 critical solvency hazards:
     1. High risk tolerance vs. very low loss capacity (enforcing capacity precedence per SEBI circular).
     2. Short horizon (<1 year) combined with volatile equity growth goals.
     3. Insufficient emergency reserves (<3 months).
     4. Essential living expenses funded from volatile capital.
     5. Guaranteed high-return fallacies and Ponzi scheme alerts.
   - **Explainable Educational Suggestions**: Generates transparent suggestions categorized as Conservative, Moderate, or Growth-oriented with explicit downside risks, liquidity parameters, and supporting regulatory sources.
   - **Privacy-Preserving Reset**: All personal answers reside strictly in Streamlit session state and can be instantly cleared via the interactive Reset button.

---

## Regulatory Knowledge Base Structure

The local knowledge base resides in `knowledge_base/`:
```
knowledge_base/
├── regulatory_index.json         # Master index of registered official documents
├── regulatory_rules.json         # Traceable rules mapped to source references
├── ingestion_errors.jsonl        # Log of parsing, validation, or network errors
├── rbi/                          # Extracted text of official RBI circulars & directions
├── sebi/                         # Extracted text of SEBI regulations & research studies
├── sources/                      # Reserved for raw source downloads
├── regulations/                  # Statutory regulatory texts
└── education/                    # Public investor education handbooks
```

### Registered Official Sources
1. `DICGC-ACT-DEPOSIT-INSURANCE`: DICGC Guide to Deposit Insurance Limits (₹5 Lakh per depositor).
2. `RBI-DIR-DIGITAL-LENDING-2022`: RBI Guidelines on Digital Lending & Key Fact Statements (KFS).
3. `RBI-EDU-FINANCIAL-AWARENESS`: RBI Financial Awareness & Cyber Fraud Messages.
4. `SEBI-REG-IA-2013`: SEBI (Investment Advisers) Regulations, 2013 (Regulation 16 & 17 Suitability).
5. `SEBI-CIRC-RISK-PROFILING-2020`: SEBI Circular on IA Guidelines & Risk Profiling.
6. `SEBI-STUDY-DERIVATIVES-2024`: SEBI Research Report on Retail F&O Losses (93% Net Loss Rate).
7. `SEBI-EDU-INVESTOR-CHARTER`: SEBI Investor Charter in Securities Market & SCORES.
8. `SEBI-CIRC-UNREG-FINFLUENCERS-2024`: SEBI Measures on Unregistered Finfluencers.
9. `SEBI-EDU-MUTUAL-FUNDS`: SEBI Investor Guide to Mutual Funds, ETFs, and Asset Allocation.

### Updating Regulatory Documents

To ingest or update a regulatory source, use `src/regulatory_ingestion.py`:
```python
from src.regulatory_ingestion import RegulatoryKnowledgeBase

kb = RegulatoryKnowledgeBase()
new_source = {
    "document_id": "SEBI-REG-SAMPLE-2026",
    "title": "SEBI Updated Regulations",
    "regulator": "SEBI",
    "document_type": "BINDING_REGULATION",
    "official_url": "https://www.sebi.gov.in/legal/sample.html",
    "publication_date": "2026-01-15",
    "last_checked_date": "2026-10-28",
    "verification_status": "VERIFIED_CURRENT",
    "relevant_topics": ["suitability", "disclosure"],
    "extracted_text_path": "sebi/sample.txt",
    "applicable_limitations": "Applies to registered entities.",
}
# Ingest local verified text (rejects overwriting VERIFIED_CURRENT with unverified content)
ok, msg = kb.ingest_document(new_source, "Clean extracted official text...")
```

---

## Setup & Run Instructions

### 1. Environment Setup

```bash
cd ~/Projects/DecisionTwin
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install openpyxl
```

### 2. Dataset Setup

The official **UCI Online Retail dataset** is kept in `data/raw/`:
```bash
# Verify file integrity
shasum -a 256 "data/raw/Online Retail.xlsx"
# Expected: 43465a06f2ccf7c8b5bd2892bc7defb52f97487934fe93b16ae4c3936424676d
```

### 3. Run Automated Tests

The complete test suite contains **67 tests (verified passing)** across 8 test suites and runs in ~11 seconds:
```bash
python -m pytest tests/ -q
```
Coverage:
- `tests/test_analytics.py`: 6 passed
- `tests/test_data_loader.py`: 6 passed
- `tests/test_data_validation.py`: 8 passed
- `tests/test_decision_engine.py`: 11 passed
- `tests/test_regulatory_kb.py`: 11 passed
- `tests/test_regulatory_rag.py`: 9 passed
- `tests/test_risk_profiler.py`: 9 passed
- `tests/test_app_integration.py`: 7 passed

### 4. Launch the Streamlit Application

```bash
streamlit run app.py
```
Open `http://localhost:8501` in your browser.

---

## Important Disclaimers & Regulatory Limitations

- **Educational & Decision-Support Notice**: DecisionTwin provides decision-support analysis and general financial education. It does **NOT** provide personalized investment recommendations, securities advice, or buy/sell calls for specific equity shares, debt securities, or mutual fund schemes.
- **Not a Registered Investment Adviser**: DecisionTwin is an academic research application and is not registered with the Securities and Exchange Board of India (SEBI) as an Investment Adviser (IA) or Research Analyst (RA), nor is it affiliated with the Reserve Bank of India (RBI).
- **Prohibition of Guaranteed Returns**: In accordance with SEBI Regulations and economic reality, market-linked investments carry risk of loss and cannot guarantee returns or capital preservation.
- **Privacy Assurance**: DecisionTwin does not persist personal financial questionnaire answers to disk or external databases. Answers are stored in temporary Streamlit session state and can be cleared at any time.
