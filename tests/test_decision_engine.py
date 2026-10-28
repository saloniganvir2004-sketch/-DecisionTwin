"""Tests for decision_engine module."""

import numpy as np
import pandas as pd
import pytest

from src.decision_engine import (
    build_time_features,
    calculate_cost_reversal_threshold,
    calculate_elasticity_reversal_threshold,
    compute_conformal_intervals,
    detect_change_points,
    evaluate_decision_robustness,
    export_decision_journal_csv,
    find_numerical_reversal_threshold,
    load_decision_journal,
    prepare_daily_sales_series,
    save_decision_entry,
    simulate_monte_carlo_scenarios,
    train_sales_forecaster,
    update_decision_actual,
)


def test_prepare_daily_sales_series(synthetic_retail_df):
    """Verify daily aggregation properly handles cancellations, net revenue, and date indexing."""
    daily = prepare_daily_sales_series(synthetic_retail_df)
    assert not daily.empty
    assert "NetRevenue" in daily.columns
    assert "GrossRevenue" in daily.columns
    assert "RefundAmount" in daily.columns
    for _, row in daily.iterrows():
        assert round(row["NetRevenue"], 2) == round(row["GrossRevenue"] - row["RefundAmount"], 2)


def test_forecasting_chronological_leakage_safety(synthetic_daily_series):
    """Verify time-series train/test split is strictly chronological with zero future data leakage."""
    test_days = 20
    model, test_df, metrics = train_sales_forecaster(
        synthetic_daily_series,
        test_days=test_days,
        random_state=42,
    )

    df_feat = build_time_features(synthetic_daily_series)
    train_dates = df_feat.iloc[: len(df_feat) - test_days]["Date"]
    test_dates = test_df["Date"]

    assert train_dates.max() < test_dates.min(), "Data leakage: train dates must strictly precede test dates!"
    assert metrics.mae >= 0.0
    assert metrics.baseline_mae >= 0.0
    assert len(test_df) == test_days


def test_conformal_prediction_intervals(synthetic_daily_series):
    """Verify split conformal prediction bounds validity and coverage evaluation."""
    df_feat = build_time_features(synthetic_daily_series)
    feature_cols = [
        "DayOfWeek", "DayOfMonth", "Month", "IsWeekend",
        "Lag_1", "Lag_7", "Lag_14", "Rolling_Mean_7", "Rolling_Std_7", "Rolling_Mean_14"
    ]

    n = len(df_feat)
    train_end = int(n * 0.50)
    cal_end = int(n * 0.75)

    train_df = df_feat.iloc[:train_end]
    cal_df = df_feat.iloc[train_end:cal_end]
    test_df = df_feat.iloc[cal_end:].copy()

    from sklearn.ensemble import HistGradientBoostingRegressor
    model = HistGradientBoostingRegressor(random_state=42)
    model.fit(train_df[feature_cols], train_df["NetRevenue"])

    test_df["Predicted_NetRevenue"] = model.predict(test_df[feature_cols])

    test_out, conf_res = compute_conformal_intervals(
        model=model,
        val_df=cal_df,
        test_df=test_df,
        feature_cols=feature_cols,
        confidence_level=0.90,
    )

    assert conf_res.interval_half_width > 0
    assert conf_res.empirical_coverage_pct >= 0.0
    assert all(test_out["Lower_Bound"] <= test_out["Upper_Bound"])


def test_monte_carlo_reproducibility():
    """Verify Monte Carlo simulation produces deterministic outcomes given a fixed random seed."""
    baseline = 50000.0
    target = 52000.0
    scenarios = {
        "StatusQuo": {"strategy_type": "status_quo", "market_drift_pct": 0.0},
        "PriceHike": {"strategy_type": "price_adjust", "price_change_pct": 10.0, "price_elasticity": -1.2},
    }

    run_1 = simulate_monte_carlo_scenarios(baseline, scenarios, target, n_simulations=500, random_seed=99)
    run_2 = simulate_monte_carlo_scenarios(baseline, scenarios, target, n_simulations=500, random_seed=99)

    assert run_1["PriceHike"].expected_revenue == run_2["PriceHike"].expected_revenue
    assert run_1["PriceHike"].var_95 == run_2["PriceHike"].var_95
    assert run_1["PriceHike"].cvar_95 == run_2["PriceHike"].cvar_95
    assert run_1["PriceHike"].prob_target_met == run_2["PriceHike"].prob_target_met
    assert run_1["PriceHike"].cvar_95 <= run_1["PriceHike"].var_95


def test_strategies_produce_distinct_outcomes():
    """Verify that genuinely different strategy types produce distinct, non-identical simulation results."""
    baseline = 100000.0
    target = 105000.0
    scenarios = {
        "StatusQuo": {"strategy_type": "status_quo", "market_drift_pct": 0.0, "uncertainty_volatility": 0.05},
        "PriceIncrease": {"strategy_type": "price_adjust", "price_change_pct": 10.0, "price_elasticity": -0.8, "uncertainty_volatility": 0.08},
        "MarketingPush": {"strategy_type": "growth_marketing", "volume_shock_pct": 15.0, "fixed_cost_impact": 4000.0, "uncertainty_volatility": 0.10},
        "ReturnMitigation": {"strategy_type": "return_mitigation", "return_reduction_pct": 30.0, "fixed_cost_impact": 1500.0, "uncertainty_volatility": 0.04},
    }

    results = simulate_monte_carlo_scenarios(
        baseline_revenue=baseline,
        scenarios_config=scenarios,
        target_revenue=target,
        gross_revenue=110000.0,
        refund_amount=10000.0,
        n_simulations=1000,
        random_seed=42,
    )

    exp_revs = [res.expected_revenue for res in results.values()]
    # All 4 expected revenues must be distinct
    assert len(set(exp_revs)) == 4


def test_evaluate_decision_robustness_research_comparison():
    """Verify research evaluation comparing point-estimate decision vs uncertainty-aware decision."""
    baseline = 100000.0
    target = 105000.0
    # Scenario 1 has slightly higher expected return but massive downside risk
    # Scenario 2 is stable and safe
    scenarios = {
        "HighRiskGamble": {"strategy_type": "growth_marketing", "volume_shock_pct": 20.0, "fixed_cost_impact": 8000.0, "uncertainty_volatility": 0.35},
        "StableReturn": {"strategy_type": "status_quo", "market_drift_pct": 2.0, "uncertainty_volatility": 0.03},
    }

    results = simulate_monte_carlo_scenarios(baseline, scenarios, target, n_simulations=1500, random_seed=42)
    comparison = evaluate_decision_robustness(results, risk_aversion_lambda=0.8)

    assert comparison.point_estimate_choice in scenarios
    assert comparison.uncertainty_aware_choice in scenarios
    assert len(comparison.research_insight) > 20


def test_decision_reversal_threshold():
    """Verify analytical calculation of price elasticity reversal threshold."""
    baseline = 100000.0
    price_increase = 10.0  # +10%

    res = calculate_elasticity_reversal_threshold(baseline, price_increase, baseline)
    assert res.threshold_found
    assert res.threshold_value is not None
    assert round(res.threshold_value, 2) == -0.91
    assert "Price Elasticity" in res.parameter_name

    cost_res = calculate_cost_reversal_threshold(120000.0, 100000.0, "Campaign")
    assert cost_res.threshold_found
    assert cost_res.threshold_value == 20000.0


def test_numerical_reversal_threshold():
    """Verify numerical bisection search for non-linear decision reversals."""
    # Profit = 1000 - 2 * spend. At spend = 200, profit = 600.
    # We want to find spend where profit == 500 => 1000 - 2 * spend = 500 => spend = 250.
    eval_fn = lambda x: 1000.0 - 2.0 * x
    target = 500.0

    result = find_numerical_reversal_threshold(
        eval_fn=eval_fn,
        target_value=target,
        param_min=0.0,
        param_max=500.0,
        param_name="Campaign Spend (£)",
        steps=50,
        tolerance=1.0,
    )

    assert result.threshold_found
    assert result.threshold_value is not None
    assert abs(result.threshold_value - 250.0) <= 2.0


def test_change_point_detection(synthetic_daily_series):
    """Verify change-point detection runs without error and returns expected schema."""
    cp_df = detect_change_points(synthetic_daily_series, window_size=7, z_threshold=1.5)
    assert isinstance(cp_df, pd.DataFrame)
    if not cp_df.empty:
        assert "Direction" in cp_df.columns
        assert "Magnitude_GBP" in cp_df.columns


def test_decision_journal_crud(tmp_path):
    """Verify decision saving, reading, and actual outcome updating."""
    journal_path = tmp_path / "test_journal.json"
    entry = {
        "id": "dec_001",
        "title": "Q1 Price Optimization",
        "objective": "Improve Margin",
        "strategy": "Price Hike +5%",
        "predicted_revenue": 55000.0,
        "status": "Active",
    }

    journal = save_decision_entry(entry, filepath=journal_path)
    assert len(journal) == 1
    assert journal[0]["id"] == "dec_001"

    loaded = load_decision_journal(journal_path)
    assert len(loaded) == 1

    success = update_decision_actual("dec_001", 57200.0, filepath=journal_path)
    assert success
    updated = load_decision_journal(journal_path)
    assert updated[0]["actual_outcome"] == 57200.0
    assert updated[0]["prediction_delta"] == 2200.0
    assert updated[0]["status"] == "Completed / Reviewed"

    csv_data = export_decision_journal_csv(updated)
    assert "dec_001" in csv_data
    assert "Q1 Price Optimization" in csv_data


def test_decision_journal_malformed_and_missing(tmp_path):
    """Verify safe fallback when journal file is missing, empty, or corrupted."""
    # Missing
    assert load_decision_journal(tmp_path / "missing.json") == []

    # Empty
    empty_file = tmp_path / "empty.json"
    empty_file.write_text("", encoding="utf-8")
    assert load_decision_journal(empty_file) == []

    # Corrupted
    corrupt_file = tmp_path / "corrupt.json"
    corrupt_file.write_text("{invalid json...", encoding="utf-8")
    assert load_decision_journal(corrupt_file) == []
