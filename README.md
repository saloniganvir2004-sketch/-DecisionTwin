# DecisionTwin

**Hybrid AI Business Decision Intelligence System**  
*MSc AI & Data Analytics Research Project*

DecisionTwin is an open-source, local-first decision simulation and risk-aware intelligence platform designed for small-to-medium retail operations. It combines time-series machine learning, conformal prediction uncertainty estimation, statistical change-point detection, Monte Carlo scenario simulation, Conditional Value at Risk (CVaR) optimization, and decision-reversal sensitivity thresholds.

Strictly local-first: **Zero cloud dependencies, zero paid APIs, zero external LLM API costs.**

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

## Information Architecture (4 Core Pages)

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

---

## Setup & Run Instructions

### 1. Environment Setup

```bash
# Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install pinned dependencies
pip install -r requirements.txt
```

### 2. Dataset Setup

The official **UCI Online Retail dataset** is downloaded and kept immutable in `data/raw/`:

```bash
# Verify file integrity
shasum -a 256 "data/raw/Online Retail.xlsx"
# Expected: 43465a06f2ccf7c8b5bd2892bc7defb52f97487934fe93b16ae4c3936424676d
```

### 3. Run Automated Tests

All 24 automated tests use synthetic fixtures and run in under 3 seconds:

```bash
pytest tests/ -v
```

### 4. Launch the Streamlit Application

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.
