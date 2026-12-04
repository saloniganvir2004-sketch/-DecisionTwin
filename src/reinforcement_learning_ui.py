"""Streamlit dashboard for the synthetic Q-learning allocation simulator."""

import pandas as pd
import plotly.express as px
import streamlit as st

from src.reinforcement_learning import train_q_learning, results_to_frame


def render_reinforcement_learning_page():
    st.title("🤖 Reinforcement Learning — Allocation Simulation")
    st.caption(
        "A tabular Q-learning agent learns allocation choices in a synthetic "
        "market environment. This is an educational simulation, not investment advice."
    )

    st.warning(
        "All market regimes, returns, rewards, and evaluation results are synthetic. "
        "They do not represent real market data or actual investment performance."
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        episodes = st.selectbox("Training episodes", [500, 1000, 1500, 2500], index=2)
    with col2:
        horizon = st.selectbox("Steps per episode", [30, 60, 100], index=1)
    with col3:
        seed = st.number_input("Random seed", min_value=1, max_value=999999, value=42)

    if st.button("Train and evaluate agent", type="primary"):
        with st.spinner("Training Q-learning agent and running independent evaluation..."):
            results = train_q_learning(
                episodes=int(episodes),
                horizon=int(horizon),
                seed=int(seed),
            )
        st.session_state["rl_simulation_results"] = results

    results = st.session_state.get("rl_simulation_results")
    if results is None:
        st.info("Choose the simulation settings, then select **Train and evaluate agent**.")
        return

    learned_mean = sum(results.learned_rewards) / len(results.learned_rewards)
    baseline_mean = sum(results.baseline_rewards) / len(results.baseline_rewards)
    difference = learned_mean - baseline_mean
    relative_difference = (
        100 * difference / abs(baseline_mean) if baseline_mean != 0 else 0
    )

    st.subheader("1. Learning progress")
    reward_df = pd.DataFrame({
        "Episode": range(1, len(results.reward_history) + 1),
        "Total episode reward": results.reward_history,
    })
    reward_df["Rolling mean (50 episodes)"] = (
        reward_df["Total episode reward"].rolling(50, min_periods=1).mean()
    )
    fig = px.line(
        reward_df,
        x="Episode",
        y=["Total episode reward", "Rolling mean (50 episodes)"],
        title="Training reward across episodes",
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("2. Independent policy evaluation")
    m1, m2, m3 = st.columns(3)
    m1.metric("Learned policy mean reward", f"{learned_mean:.5f}")
    m2.metric("Balanced baseline mean reward", f"{baseline_mean:.5f}")
    m3.metric(
        "Relative difference",
        f"{relative_difference:+.2f}%",
        help="Positive means the learned policy has a higher mean simulated reward.",
    )

    if difference > 0:
        st.success("The learned policy achieved a higher mean reward in this simulation.")
    elif difference < 0:
        st.warning("The learned policy did not beat the Balanced baseline in this simulation.")
    else:
        st.info("The learned policy and baseline had equal mean rewards in this simulation.")

    evaluation_df = pd.DataFrame({
        "Evaluation episode": range(1, len(results.learned_rewards) + 1),
        "Learned policy": results.learned_rewards,
        "Balanced baseline": results.baseline_rewards,
    })
    evaluation_fig = px.box(
        evaluation_df,
        y=["Learned policy", "Balanced baseline"],
        points=False,
        title="Reward distributions on independent synthetic episodes",
        labels={"value": "Total simulated reward", "variable": "Policy"},
    )
    st.plotly_chart(evaluation_fig, use_container_width=True)

    st.subheader("3. Learned allocation by market regime")
    st.dataframe(results_to_frame(results), use_container_width=True, hide_index=True)

    st.subheader("4. Evaluation details")
    st.markdown(
        """
        - **Algorithm:** Tabular Q-learning.
        - **States:** Downturn, Normal, Expansion.
        - **Actions:** Conservative, Balanced, Growth.
        - **Reward:** Simulated portfolio return minus risk and allocation-deviation penalties.
        - **Baseline:** Fixed Balanced allocation policy.
        - **Evaluation:** The learned policy is frozen and tested on separate synthetic episodes.
        """
    )

    st.caption(
        "Interpret results cautiously: a single synthetic environment and random seed "
        "cannot establish real-world investment performance or generalization."
    )

    export_df = evaluation_df
    st.download_button(
        "Download evaluation results (CSV)",
        data=export_df.to_csv(index=False).encode("utf-8"),
        file_name="rl_synthetic_evaluation.csv",
        mime="text/csv",
    )
