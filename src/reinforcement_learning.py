"""Tabular Q-learning for a simulated portfolio allocation environment.

Educational simulation only. Rewards are synthetic and are not investment returns.
"""

from dataclasses import dataclass
import numpy as np
import pandas as pd


ACTIONS = {
    "Conservative": np.array([0.70, 0.20, 0.10]),
    "Balanced": np.array([0.40, 0.40, 0.20]),
    "Growth": np.array([0.20, 0.30, 0.50]),
}

ASSETS = ["Bonds", "Broad Market", "Growth Assets"]


@dataclass
class RLResults:
    reward_history: list
    learned_rewards: list
    baseline_rewards: list
    learned_actions: list
    q_table: np.ndarray
    state_labels: list


def _simulate_episode(policy, rng, horizon=60):
    """Evaluate a policy on a synthetic market path."""
    state = 1
    total_reward = 0.0
    action_history = []

    for _ in range(horizon):
        # Synthetic market regimes: 0=downturn, 1=normal, 2=expansion.
        transition = {
            0: [0.60, 0.35, 0.05],
            1: [0.15, 0.70, 0.15],
            2: [0.05, 0.35, 0.60],
        }
        next_state = int(rng.choice(3, p=transition[state]))
        action = int(policy(state))
        weights = list(ACTIONS.values())[action]

        # Synthetic annualised-like return and risk assumptions per step.
        means = np.array([
            [0.0010, -0.0020, -0.0060],
            [0.0010,  0.0020,  0.0030],
            [0.0010,  0.0040,  0.0100],
        ])
        volatilities = np.array([0.003, 0.012, 0.025])

        asset_returns = rng.normal(means[next_state], volatilities)
        portfolio_return = float(weights @ asset_returns)
        risk_penalty = 0.20 * float(np.sum(weights * volatilities**2))
        turnover_penalty = 0.00005 * float(
            np.sum(np.abs(weights - np.array([1/3, 1/3, 1/3])))
        )
        reward = portfolio_return - risk_penalty - turnover_penalty

        total_reward += reward
        action_history.append(action)
        state = next_state

    return total_reward, action_history


def train_q_learning(
    episodes=1500,
    horizon=60,
    seed=42,
    alpha=0.12,
    gamma=0.90,
    epsilon=0.25,
):
    """Train a tabular Q-learning policy and evaluate it against a fixed baseline."""
    rng = np.random.default_rng(seed)
    q_table = np.zeros((3, len(ACTIONS)))
    reward_history = []

    transitions = {
        0: [0.60, 0.35, 0.05],
        1: [0.15, 0.70, 0.15],
        2: [0.05, 0.35, 0.60],
    }
    means = np.array([
        [0.0010, -0.0020, -0.0060],
        [0.0010,  0.0020,  0.0030],
        [0.0010,  0.0040,  0.0100],
    ])
    volatilities = np.array([0.003, 0.012, 0.025])
    actions = list(ACTIONS.values())

    for episode in range(episodes):
        state = 1
        total_reward = 0.0
        eps = max(0.02, epsilon * (1 - episode / episodes))

        for _ in range(horizon):
            if rng.random() < eps:
                action = int(rng.integers(len(actions)))
            else:
                best = np.flatnonzero(q_table[state] == q_table[state].max())
                action = int(rng.choice(best))

            next_state = int(rng.choice(3, p=transitions[state]))
            weights = actions[action]
            asset_returns = rng.normal(means[next_state], volatilities)
            portfolio_return = float(weights @ asset_returns)
            risk_penalty = 0.20 * float(np.sum(weights * volatilities**2))
            turnover_penalty = 0.00005 * float(
                np.sum(np.abs(weights - np.array([1/3, 1/3, 1/3])))
            )
            reward = portfolio_return - risk_penalty - turnover_penalty

            q_table[state, action] += alpha * (
                reward + gamma * np.max(q_table[next_state])
                - q_table[state, action]
            )
            total_reward += reward
            state = next_state

        reward_history.append(total_reward)

    learned_policy = lambda state: int(np.argmax(q_table[state]))
    balanced_policy = lambda state: 1

    # Independent evaluation paths; the policy is frozen during evaluation.
    learned_rewards, baseline_rewards, learned_actions = [], [], []
    for episode in range(200):
        episode_seed = seed + 100000 + episode
        learned_reward, action_history = _simulate_episode(
            learned_policy, np.random.default_rng(episode_seed), horizon
        )
        baseline_reward, _ = _simulate_episode(
            balanced_policy, np.random.default_rng(episode_seed), horizon
        )
        learned_rewards.append(learned_reward)
        baseline_rewards.append(baseline_reward)
        learned_actions.extend(action_history)

    return RLResults(
        reward_history=reward_history,
        learned_rewards=learned_rewards,
        baseline_rewards=baseline_rewards,
        learned_actions=learned_actions,
        q_table=q_table,
        state_labels=["Downturn", "Normal", "Expansion"],
    )


def results_to_frame(results):
    """Return a table of learned action preferences by market regime."""
    rows = []
    action_names = list(ACTIONS.keys())

    for state_index, state_name in enumerate(results.state_labels):
        action = int(np.argmax(results.q_table[state_index]))
        rows.append({
            "Market Regime": state_name,
            "Selected Allocation": action_names[action],
            **{
                f"{asset} Weight (%)": round(float(weight) * 100, 1)
                for asset, weight in zip(ASSETS, list(ACTIONS.values())[action])
            },
        })

    return pd.DataFrame(rows)
