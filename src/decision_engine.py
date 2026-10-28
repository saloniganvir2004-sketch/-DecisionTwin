"""DecisionTwin - Hybrid AI Business Decision Intelligence Engine.

Combines chronological ML sales forecasting, conformal prediction uncertainty estimation,
statistical change-point detection, Monte Carlo scenario simulation, Conditional Value at Risk (CVaR),
decision-reversal sensitivity thresholds, and research-grade decision robustness evaluation.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

DEFAULT_JOURNAL_PATH = Path("data/decision_journal.json")


@dataclass
class ForecastMetrics:
    """Evaluation metrics for time-series forecasting."""

    mae: float
    wape: float
    rmse: float
    baseline_mae: float
    baseline_wape: float
    relative_improvement_pct: float
    train_size: int
    test_size: int


@dataclass
class ConformalResult:
    """Conformal prediction uncertainty estimation results."""

    confidence_level: float
    interval_half_width: float
    empirical_coverage_pct: float
    mean_interval_width: float
    calibration_size: int
    assumptions_note: str


@dataclass
class SimulationOutcome:
    """Monte Carlo scenario simulation outcome with risk and regret metrics."""

    scenario_name: str
    expected_revenue: float
    median_revenue: float
    std_dev: float
    var_95: float  # Value at Risk at 95% (5th percentile)
    cvar_95: float  # Conditional Value at Risk at 95% (Expected Shortfall)
    p25: float
    p75: float
    prob_target_met: float
    prob_underperform_baseline: float
    expected_regret: float
    simulated_values: List[float] = field(default_factory=list)


@dataclass
class DecisionComparison:
    """Research evaluation comparing point-estimate decisions vs uncertainty-aware decisions."""

    point_estimate_choice: str
    uncertainty_aware_choice: str
    choices_diverge: bool
    point_estimate_expected: float
    point_estimate_cvar: float
    uncertainty_aware_expected: float
    uncertainty_aware_cvar: float
    research_insight: str


@dataclass
class ReversalThresholdResult:
    """Result of analytical or numerical decision-reversal threshold search."""

    parameter_name: str
    current_value: float
    threshold_value: Optional[float]
    strategy_preferred_below: str
    strategy_preferred_above: str
    search_method: str  # "Analytical Formula" or "Numerical Bisection"
    threshold_found: bool
    explanation: str


# ---------------------------------------------------------------------------
# 1. TIME SERIES PREPARATION & FORECASTING
# ---------------------------------------------------------------------------

def prepare_daily_sales_series(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate retail line items into a continuous daily sales time series.

    Computes Net Revenue (Gross Revenue - Refunds), Order Count, and Units Sold.
    Missing calendar dates are filled with zero revenue to avoid temporal gaps.
    """
    if df.empty or "InvoiceDate" not in df.columns:
        return pd.DataFrame(columns=["Date", "GrossRevenue", "RefundAmount", "NetRevenue", "Orders", "Quantity"])

    df_clean = df.copy()
    if not pd.api.types.is_datetime64_any_dtype(df_clean["InvoiceDate"]):
        df_clean["InvoiceDate"] = pd.to_datetime(df_clean["InvoiceDate"], errors="coerce")
    df_clean = df_clean.dropna(subset=["InvoiceDate"])

    if "LineTotal" not in df_clean.columns:
        df_clean["LineTotal"] = (df_clean["Quantity"] * df_clean["UnitPrice"]).round(2)

    if "IsCancellation" in df_clean.columns:
        is_canc = df_clean["IsCancellation"]
    elif "InvoiceNo" in df_clean.columns:
        is_canc = df_clean["InvoiceNo"].astype(str).str.startswith(("C", "c"))
    else:
        is_canc = pd.Series([False] * len(df_clean), index=df_clean.index)

    df_clean["Date"] = df_clean["InvoiceDate"].dt.floor("D")
    df_clean["GrossRev"] = df_clean["LineTotal"].where((~is_canc) & (df_clean["LineTotal"] > 0), 0.0)
    df_clean["RefundRev"] = df_clean["LineTotal"].where(is_canc | (df_clean["LineTotal"] < 0), 0.0).abs()
    df_clean["OrderInv"] = df_clean["InvoiceNo"].where(~is_canc, np.nan)

    daily = df_clean.groupby("Date").agg(
        GrossRevenue=("GrossRev", "sum"),
        RefundAmount=("RefundRev", "sum"),
        NetRevenue=("LineTotal", "sum"),
        Orders=("OrderInv", "nunique"),
        Quantity=("Quantity", "sum"),
    ).reset_index()

    # Reindex over the full daily range
    if not daily.empty:
        full_idx = pd.date_range(start=daily["Date"].min(), end=daily["Date"].max(), freq="D")
        daily = daily.set_index("Date").reindex(full_idx, fill_value=0.0).reset_index()
        daily = daily.rename(columns={"index": "Date"})

    daily["NetRevenue"] = daily["NetRevenue"].round(2)
    daily["GrossRevenue"] = daily["GrossRevenue"].round(2)
    daily["RefundAmount"] = daily["RefundAmount"].round(2)
    daily["Orders"] = daily["Orders"].astype(int)
    daily["Quantity"] = daily["Quantity"].astype(int)

    return daily


def build_time_features(daily_df: pd.DataFrame) -> pd.DataFrame:
    """Construct leakage-safe lag and calendar features for time-series modeling."""
    df_feat = daily_df.copy()
    try:
        df_feat["DayOfWeek"] = df_feat["Date"].dt.day_of_week
    except AttributeError:
        df_feat["DayOfWeek"] = df_feat["Date"].dt.dayofweek

    df_feat["DayOfMonth"] = df_feat["Date"].dt.day
    df_feat["Month"] = df_feat["Date"].dt.month
    df_feat["IsWeekend"] = df_feat["DayOfWeek"].isin([5, 6]).astype(int)

    # Strictly historical lags
    df_feat["Lag_1"] = df_feat["NetRevenue"].shift(1)
    df_feat["Lag_7"] = df_feat["NetRevenue"].shift(7)
    df_feat["Lag_14"] = df_feat["NetRevenue"].shift(14)

    # Rolling statistics shifted by 1 to prevent target leakage
    df_feat["Rolling_Mean_7"] = df_feat["NetRevenue"].shift(1).rolling(7, min_periods=1).mean()
    df_feat["Rolling_Std_7"] = df_feat["NetRevenue"].shift(1).rolling(7, min_periods=1).std().fillna(0.0)
    df_feat["Rolling_Mean_14"] = df_feat["NetRevenue"].shift(1).rolling(14, min_periods=1).mean()

    return df_feat.dropna().reset_index(drop=True)


def train_sales_forecaster(
    daily_df: pd.DataFrame,
    test_days: int = 30,
    random_state: int = 42,
) -> Tuple[HistGradientBoostingRegressor, pd.DataFrame, ForecastMetrics]:
    """Train a leakage-safe chronological ML sales forecaster with baseline comparison.

    Uses HistGradientBoostingRegressor (LightGBM algorithm).
    Chronological validation strictly prevents future-to-past data leakage.
    """
    df_feat = build_time_features(daily_df)
    if len(df_feat) < test_days + 14:
        raise ValueError("Insufficient time-series history to train and validate forecaster.")

    feature_cols = [
        "DayOfWeek", "DayOfMonth", "Month", "IsWeekend",
        "Lag_1", "Lag_7", "Lag_14", "Rolling_Mean_7", "Rolling_Std_7", "Rolling_Mean_14"
    ]

    # Chronological Split (No random splitting)
    split_idx = len(df_feat) - test_days
    train_df = df_feat.iloc[:split_idx]
    test_df = df_feat.iloc[split_idx:].copy()

    X_train = train_df[feature_cols]
    y_train = train_df["NetRevenue"]
    X_test = test_df[feature_cols]
    y_test = test_df["NetRevenue"]

    # Model training
    model = HistGradientBoostingRegressor(
        max_iter=150,
        learning_rate=0.05,
        random_state=random_state,
        min_samples_leaf=5,
    )
    model.fit(X_train, y_train)

    # Predictions
    test_df["Predicted_NetRevenue"] = model.predict(X_test).round(2)
    test_df["Baseline_Predicted"] = test_df["Rolling_Mean_7"].round(2)

    # Metrics
    mae = float(mean_absolute_error(y_test, test_df["Predicted_NetRevenue"]))
    rmse = float(np.sqrt(mean_squared_error(y_test, test_df["Predicted_NetRevenue"])))
    denom = float(np.sum(np.abs(y_test)))
    wape = round(float(np.sum(np.abs(y_test - test_df["Predicted_NetRevenue"])) / denom * 100), 2) if denom > 0 else 0.0

    b_mae = float(mean_absolute_error(y_test, test_df["Baseline_Predicted"]))
    b_wape = round(float(np.sum(np.abs(y_test - test_df["Baseline_Predicted"])) / denom * 100), 2) if denom > 0 else 0.0

    improvement = round(((b_mae - mae) / b_mae * 100), 2) if b_mae > 0 else 0.0

    metrics = ForecastMetrics(
        mae=round(mae, 2),
        wape=wape,
        rmse=round(rmse, 2),
        baseline_mae=round(b_mae, 2),
        baseline_wape=b_wape,
        relative_improvement_pct=improvement,
        train_size=len(train_df),
        test_size=len(test_df),
    )

    return model, test_df, metrics


# ---------------------------------------------------------------------------
# 2. CONFORMAL PREDICTION UNCERTAINTY ESTIMATION
# ---------------------------------------------------------------------------

def compute_conformal_intervals(
    model: HistGradientBoostingRegressor,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: List[str],
    confidence_level: float = 0.90,
) -> Tuple[pd.DataFrame, ConformalResult]:
    """Calculate Split Conformal Prediction intervals around ML predictions.

    Guarantees finite-sample marginal coverage on held-out data under exchangeability.
    """
    alpha = 1.0 - confidence_level

    # 1. Non-conformity scores on calibration set
    val_preds = model.predict(val_df[feature_cols])
    val_residuals = np.abs(val_df["NetRevenue"].values - val_preds)

    n_cal = len(val_residuals)
    if n_cal == 0:
        raise ValueError("Calibration set is empty.")

    # Conformal quantile calculation with finite-sample correction
    k = int(np.ceil((n_cal + 1) * (1.0 - alpha)))
    k = min(max(k, 1), n_cal)
    interval_half_width = float(np.sort(val_residuals)[k - 1])

    # 2. Apply to test predictions
    test_out = test_df.copy()
    preds = test_out["Predicted_NetRevenue"].values
    lower_bound = np.maximum(0.0, preds - interval_half_width)
    upper_bound = preds + interval_half_width

    test_out["Lower_Bound"] = lower_bound.round(2)
    test_out["Upper_Bound"] = upper_bound.round(2)

    # 3. Empirical coverage on test set
    actuals = test_out["NetRevenue"].values
    covered = (actuals >= lower_bound) & (actuals <= upper_bound)
    empirical_coverage = round(float(np.mean(covered) * 100), 2)
    mean_width = round(float(np.mean(upper_bound - lower_bound)), 2)

    result = ConformalResult(
        confidence_level=confidence_level,
        interval_half_width=round(interval_half_width, 2),
        empirical_coverage_pct=empirical_coverage,
        mean_interval_width=mean_width,
        calibration_size=n_cal,
        assumptions_note=(
            "Conformal validity relies on exchangeability between calibration and test distributions. "
            "Coverage is not guaranteed under structural economic shocks or unobserved distribution shifts."
        ),
    )

    return test_out, result


# ---------------------------------------------------------------------------
# 3. STATISTICAL CHANGE-POINT DETECTION
# ---------------------------------------------------------------------------

def detect_change_points(
    daily_df: pd.DataFrame,
    window_size: int = 14,
    z_threshold: float = 2.5,
) -> pd.DataFrame:
    """Detect structural shifts in daily revenue using rolling statistical deviation.

    Identifies significant changes in moving mean/volatility compared to historical baseline.
    Flags indicate correlation/pattern shifts, not proven causal drivers.
    """
    if len(daily_df) < window_size * 2:
        return pd.DataFrame()

    df_cp = daily_df.copy()
    rolling_mean = df_cp["NetRevenue"].rolling(window=window_size).mean()
    rolling_std = df_cp["NetRevenue"].rolling(window=window_size).std().replace(0, np.nan)

    # Shifted comparison window
    baseline_mean = df_cp["NetRevenue"].shift(window_size).rolling(window=window_size).mean()

    z_scores = (rolling_mean - baseline_mean) / rolling_std
    df_cp["Shift_ZScore"] = z_scores.fillna(0.0)

    # Flag change points
    is_change = np.abs(df_cp["Shift_ZScore"]) >= z_threshold
    df_cp["IsChangePoint"] = is_change

    changes = df_cp[df_cp["IsChangePoint"]].copy()
    changes["Direction"] = np.where(changes["Shift_ZScore"] > 0, "Upward Surge", "Downward Contraction")
    changes["Magnitude_GBP"] = (changes["NetRevenue"] - baseline_mean.loc[changes.index]).round(2)

    return changes[["Date", "NetRevenue", "Direction", "Magnitude_GBP", "Shift_ZScore"]]


# ---------------------------------------------------------------------------
# 4. MONTE CARLO SCENARIO SIMULATION & RISK (CVaR)
# ---------------------------------------------------------------------------

def simulate_monte_carlo_scenarios(
    baseline_revenue: float,
    scenarios_config: Dict[str, Dict[str, float]],
    target_revenue: float,
    gross_revenue: Optional[float] = None,
    refund_amount: Optional[float] = None,
    n_simulations: int = 2000,
    random_seed: int = 42,
) -> Dict[str, SimulationOutcome]:
    """Execute reproducible Monte Carlo simulations for multiple strategic scenarios.

    Evaluates Expected Revenue, Median, 95% VaR, 95% CVaR (Expected Shortfall),
    Probability of Meeting Target, Probability of Underperforming Baseline, and Expected Regret.

    Cost of Goods Sold is marked as unavailable/assumed; outputs represent Simulated Net Revenue.
    """
    rng = np.random.default_rng(random_seed)
    results: Dict[str, SimulationOutcome] = {}
    scenario_matrix: Dict[str, np.ndarray] = {}

    gross_rev = gross_revenue if gross_revenue is not None else baseline_revenue * 1.05
    refund_rev = refund_amount if refund_amount is not None else max(0.0, gross_rev - baseline_revenue)

    # Step 1: Generate simulation arrays for each scenario
    for name, cfg in scenarios_config.items():
        stype = cfg.get("strategy_type", "price_adjust")
        uncertainty_std = max(0.01, cfg.get("uncertainty_volatility", 0.08))
        shocks = rng.normal(loc=1.0, scale=uncertainty_std, size=n_simulations)

        if stype == "status_quo":
            drift = cfg.get("market_drift_pct", 0.0) / 100.0
            simulated_rev = baseline_revenue * (1.0 + drift) * shocks

        elif stype == "price_adjust":
            price_change = cfg.get("price_change_pct", 0.0) / 100.0
            elasticity = cfg.get("price_elasticity", -1.0)
            # Quantity response: max(0.05, 1 + elasticity * price_change)
            qty_mult = max(0.05, 1.0 + elasticity * price_change)
            price_mult = 1.0 + price_change
            simulated_rev = baseline_revenue * price_mult * qty_mult * shocks

        elif stype == "growth_marketing":
            volume_boost = cfg.get("volume_shock_pct", 0.0) / 100.0
            spend = max(0.0, cfg.get("fixed_cost_impact", 0.0))
            simulated_rev = (baseline_revenue * (1.0 + volume_boost) * shocks) - spend

        elif stype == "return_mitigation":
            return_reduction_pct = cfg.get("return_reduction_pct", 0.0) / 100.0
            qa_cost = max(0.0, cfg.get("fixed_cost_impact", 0.0))
            improved_refunds = refund_rev * (1.0 - return_reduction_pct)
            net_base = gross_rev - improved_refunds
            simulated_rev = (net_base * shocks) - qa_cost

        else:
            # Generic fallback
            simulated_rev = baseline_revenue * shocks

        # Clamp revenue to non-negative
        simulated_rev = np.maximum(0.0, simulated_rev)
        scenario_matrix[name] = simulated_rev

    # Step 2: Compute cross-scenario regret matrix
    # Best outcome across all strategies for each simulation run i:
    all_runs = np.array(list(scenario_matrix.values()))  # Shape: (n_scenarios, n_simulations)
    best_per_run = np.max(all_runs, axis=0)

    # Step 3: Compute individual scenario metrics
    for name, sim_rev in scenario_matrix.items():
        mean_rev = float(np.mean(sim_rev))
        med_rev = float(np.median(sim_rev))
        std_rev = float(np.std(sim_rev))

        # 95% Value at Risk (5th percentile)
        var_95 = float(np.percentile(sim_rev, 5))
        # 95% Conditional Value at Risk (CVaR / Expected Shortfall below 5th percentile)
        cvar_mask = sim_rev <= var_95
        cvar_95 = float(np.mean(sim_rev[cvar_mask])) if np.any(cvar_mask) else var_95

        p25 = float(np.percentile(sim_rev, 25))
        p75 = float(np.percentile(sim_rev, 75))

        prob_target = float(np.mean(sim_rev >= target_revenue) * 100.0)
        prob_underperform = float(np.mean(sim_rev < baseline_revenue) * 100.0)

        # Regret for this scenario: E[max_s(R_s) - R_this]
        regret_array = best_per_run - sim_rev
        expected_regret = float(np.mean(regret_array))

        results[name] = SimulationOutcome(
            scenario_name=name,
            expected_revenue=round(mean_rev, 2),
            median_revenue=round(med_rev, 2),
            std_dev=round(std_rev, 2),
            var_95=round(var_95, 2),
            cvar_95=round(cvar_95, 2),
            p25=round(p25, 2),
            p75=round(p75, 2),
            prob_target_met=round(prob_target, 1),
            prob_underperform_baseline=round(prob_underperform, 1),
            expected_regret=round(expected_regret, 2),
            simulated_values=sim_rev.tolist(),
        )

    return results


# ---------------------------------------------------------------------------
# 5. RESEARCH EVALUATION: POINT ESTIMATE VS UNCERTAINTY-AWARE DECISION
# ---------------------------------------------------------------------------

def evaluate_decision_robustness(
    sim_results: Dict[str, SimulationOutcome],
    risk_aversion_lambda: float = 0.5,
) -> DecisionComparison:
    """Investigate the core research question:

    'Does uncertainty-aware decision simulation produce more robust business decisions
    than conventional point-estimate-based what-if analysis under changing market conditions?'
    """
    if not sim_results:
        return DecisionComparison(
            point_estimate_choice="None",
            uncertainty_aware_choice="None",
            choices_diverge=False,
            point_estimate_expected=0.0,
            point_estimate_cvar=0.0,
            uncertainty_aware_expected=0.0,
            uncertainty_aware_cvar=0.0,
            research_insight="No simulation results available.",
        )

    # 1. Point-Estimate Choice: Maximize Expected Value
    point_choice = max(sim_results.keys(), key=lambda k: sim_results[k].expected_revenue)

    # 2. Uncertainty-Aware Choice: Maximize Risk-Adjusted CVaR Score
    # Score = Expected_Revenue - lambda * (Expected_Revenue - CVaR_95)
    def risk_adjusted_score(k: str) -> float:
        res = sim_results[k]
        downside_penalty = max(0.0, res.expected_revenue - res.cvar_95)
        return res.expected_revenue - (risk_aversion_lambda * downside_penalty)

    robust_choice = max(sim_results.keys(), key=risk_adjusted_score)

    diverge = point_choice != robust_choice
    pe_res = sim_results[point_choice]
    ra_res = sim_results[robust_choice]

    if diverge:
        insight = (
            f"⚡ Core Research Hypothesis Observed: Conventional point-estimate analysis selects '{point_choice}' "
            f"(Expected: £{pe_res.expected_revenue:,.2f}), ignoring its severe downside risk (CVaR: £{pe_res.cvar_95:,.2f}). "
            f"In contrast, the uncertainty-aware model selects '{robust_choice}' because it offers superior tail-risk protection "
            f"(CVaR: £{ra_res.cvar_95:,.2f}, +£{ra_res.cvar_95 - pe_res.cvar_95:,.2f} higher downside floor) and lower regret."
        )
    else:
        insight = (
            f"Both point-estimate and uncertainty-aware criteria agree on '{point_choice}'. "
            f"Expected Revenue is £{pe_res.expected_revenue:,.2f} with 95% CVaR of £{pe_res.cvar_95:,.2f}."
        )

    return DecisionComparison(
        point_estimate_choice=point_choice,
        uncertainty_aware_choice=robust_choice,
        choices_diverge=diverge,
        point_estimate_expected=pe_res.expected_revenue,
        point_estimate_cvar=pe_res.cvar_95,
        uncertainty_aware_expected=ra_res.expected_revenue,
        uncertainty_aware_cvar=ra_res.cvar_95,
        research_insight=insight,
    )


# ---------------------------------------------------------------------------
# 6. DECISION-REVERSAL THRESHOLD CALCULATION
# ---------------------------------------------------------------------------

def calculate_elasticity_reversal_threshold(
    baseline_revenue: float,
    price_increase_pct: float,
    competing_revenue: float,
) -> ReversalThresholdResult:
    """Calculate the exact price elasticity at which a price-increase strategy breaks even with baseline.

    Revenue = Baseline * (1 + delta_P) * (1 + Elasticity * delta_P)
    Break-even condition: Revenue == competing_revenue
    Elasticity_threshold = [(competing_revenue / (Baseline * (1 + delta_P))) - 1] / delta_P
    """
    delta_p = price_increase_pct / 100.0
    if delta_p == 0.0 or baseline_revenue <= 0:
        return ReversalThresholdResult(
            parameter_name="Price Elasticity (ε)",
            current_value=0.0,
            threshold_value=None,
            strategy_preferred_below="Status Quo",
            strategy_preferred_above="Price Adjustment",
            search_method="Analytical Formula",
            threshold_found=False,
            explanation="Price adjustment is 0%; no elasticity sensitivity exists.",
        )

    denom = baseline_revenue * (1.0 + delta_p)
    if denom <= 0:
        return ReversalThresholdResult(
            parameter_name="Price Elasticity (ε)",
            current_value=0.0,
            threshold_value=None,
            strategy_preferred_below="Status Quo",
            strategy_preferred_above="Price Adjustment",
            search_method="Analytical Formula",
            threshold_found=False,
            explanation="Invalid revenue denominator.",
        )

    threshold = ((competing_revenue / denom) - 1.0) / delta_p
    thresh_rounded = round(float(threshold), 3)

    return ReversalThresholdResult(
        parameter_name="Price Elasticity of Demand (ε)",
        current_value=-1.0,
        threshold_value=thresh_rounded,
        strategy_preferred_below="Status Quo",
        strategy_preferred_above="Price Adjustment",
        search_method="Analytical Formula",
        threshold_found=True,
        explanation=(
            f"If consumer price elasticity is more negative than {thresh_rounded} (i.e. more elastic), "
            f"the {price_increase_pct:+.1f}% price change causes customer volume loss that exceeds price gains, "
            f"reversing the preference in favor of Status Quo."
        ),
    )


def calculate_cost_reversal_threshold(
    expected_gross_gain_gbp: float,
    baseline_revenue: float,
    strategy_name: str = "Growth Push",
) -> ReversalThresholdResult:
    """Determine the maximum marketing or fixed expenditure before a growth strategy yields negative net delta."""
    max_viable_spend = round(max(0.0, float(expected_gross_gain_gbp - baseline_revenue)), 2)
    return ReversalThresholdResult(
        parameter_name=f"Maximum Viable Spend for {strategy_name}",
        current_value=0.0,
        threshold_value=max_viable_spend,
        strategy_preferred_below=strategy_name,
        strategy_preferred_above="Status Quo",
        search_method="Analytical Formula",
        threshold_found=True,
        explanation=(
            f"If fixed expenditure for '{strategy_name}' exceeds £{max_viable_spend:,.2f}, "
            f"the strategy yields a lower net return than Status Quo."
        ),
    )


def find_numerical_reversal_threshold(
    eval_fn: Callable[[float], float],
    target_value: float,
    param_min: float,
    param_max: float,
    param_name: str,
    steps: int = 100,
    tolerance: float = 50.0,
) -> ReversalThresholdResult:
    """Locate a decision-reversal threshold numerically using 1D bisection search."""
    low = param_min
    high = param_max
    f_low = eval_fn(low) - target_value
    f_high = eval_fn(high) - target_value

    if f_low * f_high > 0:
        # No zero crossing in tested range
        return ReversalThresholdResult(
            parameter_name=param_name,
            current_value=param_min,
            threshold_value=None,
            strategy_preferred_below="Dominant Strategy",
            strategy_preferred_above="Dominant Strategy",
            search_method="Numerical Bisection",
            threshold_found=False,
            explanation=f"No decision reversal detected in the tested range [{param_min}, {param_max}].",
        )

    # Bisection search
    for _ in range(steps):
        mid = (low + high) / 2.0
        f_mid = eval_fn(mid) - target_value
        if abs(f_mid) <= tolerance:
            return ReversalThresholdResult(
                parameter_name=param_name,
                current_value=param_min,
                threshold_value=round(mid, 2),
                strategy_preferred_below="Alternative Strategy",
                strategy_preferred_above="Status Quo",
                search_method="Numerical Bisection",
                threshold_found=True,
                explanation=f"Numerical bisection identified reversal threshold at {param_name} = {mid:,.2f}.",
            )
        if f_low * f_mid < 0:
            high = mid
            f_high = f_mid
        else:
            low = mid
            f_low = f_mid

    return ReversalThresholdResult(
        parameter_name=param_name,
        current_value=param_min,
        threshold_value=round((low + high) / 2.0, 2),
        strategy_preferred_below="Alternative Strategy",
        strategy_preferred_above="Status Quo",
        search_method="Numerical Bisection",
        threshold_found=True,
        explanation=f"Numerical search converged near {param_name} = {(low + high)/2.0:,.2f}.",
    )


# ---------------------------------------------------------------------------
# 7. LOCAL DECISION JOURNAL PERSISTENCE
# ---------------------------------------------------------------------------

def load_decision_journal(filepath: Path = DEFAULT_JOURNAL_PATH) -> List[Dict[str, Any]]:
    """Safely load user decisions from local storage (gitignored). Handles empty/malformed files."""
    if not filepath.exists():
        return []
    try:
        content = filepath.read_text(encoding="utf-8").strip()
        if not content:
            return []
        data = json.loads(content)
        return data if isinstance(data, list) else []
    except Exception:
        return []


def save_decision_entry(
    entry: Dict[str, Any],
    filepath: Path = DEFAULT_JOURNAL_PATH,
) -> List[Dict[str, Any]]:
    """Append a decision entry to the local journal safely."""
    filepath.parent.mkdir(parents=True, exist_ok=True)
    journal = load_decision_journal(filepath)
    journal.insert(0, entry)  # latest first
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(journal, f, indent=2)
    return journal


def update_decision_actual(
    decision_id: str,
    actual_outcome: float,
    filepath: Path = DEFAULT_JOURNAL_PATH,
) -> bool:
    """Update a decision with its realized actual outcome and evaluate prediction regret."""
    journal = load_decision_journal(filepath)
    updated = False
    for item in journal:
        if item.get("id") == decision_id:
            item["actual_outcome"] = round(actual_outcome, 2)
            item["status"] = "Completed / Reviewed"
            pred_exp = item.get("predicted_revenue", actual_outcome)
            item["prediction_delta"] = round(actual_outcome - pred_exp, 2)
            updated = True
            break
    if updated:
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(journal, f, indent=2)
    return updated


def export_decision_journal_csv(journal: List[Dict[str, Any]]) -> str:
    """Convert decision journal entries into a clean CSV string for export."""
    if not journal:
        return ""
    df = pd.DataFrame(journal)
    return df.to_csv(index=False)
