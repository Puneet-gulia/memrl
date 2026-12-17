"""Evaluation script — compare MemRL agent against all baselines."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from memrl.agents.q_learning import QLearningAgent
from memrl.baselines.strategies import ALL_STRATEGIES, get_strategy
from memrl.environment.info_stream_env import InfoStreamEnv
from memrl.evaluation.metrics import aggregate_metrics, run_episode
from memrl.utils.config import AgentConfig, EnvironmentConfig, RewardConfig

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(name)s | %(levelname)s | %(message)s")
logger = logging.getLogger("memrl.evaluate")


def evaluate_all(
    env_config: EnvironmentConfig,
    reward_config: RewardConfig,
    agent_path: str | None = None,
    seeds: list[int] | None = None,
    num_episodes: int = 20,
) -> pd.DataFrame:
    """Evaluate MemRL and all baselines under comparable conditions.

    Returns a DataFrame with aggregated metrics per strategy.
    """
    # Use dedicated holdout evaluation seeds (10000+) to guarantee no training data leakage
    seeds = seeds or [10000 + i for i in range(num_episodes)]
    env = InfoStreamEnv(env_config=env_config, reward_config=reward_config)

    results = []

    # ── Baselines ──
    for name, strategy_cls in ALL_STRATEGIES.items():
        strategy = strategy_cls() if name not in ("random",) else strategy_cls(seed=42)
        logger.info("Evaluating baseline: %s", name)

        metrics_list = []
        for seed in seeds:
            def policy_fn(obs, info, _s=strategy):
                return _s.select_action(obs, info)

            m, _ = run_episode(env, policy_fn, seed=seed, strategy=strategy)
            metrics_list.append(m)

        agg = aggregate_metrics(metrics_list)
        agg["strategy"] = name
        results.append(agg)

    # ── MemRL Q-learning ──
    agent = QLearningAgent()
    if agent_path and Path(agent_path).exists():
        agent.load(agent_path)
        logger.info("Loaded trained agent from %s", agent_path)
    else:
        logger.warning("No trained agent found at %s; using untrained agent", agent_path)

    agent.eval_mode()
    logger.info("Evaluating MemRL Q-learning agent")

    metrics_list = []
    for seed in seeds:
        def policy_fn(obs, info, _a=agent):
            return _a.select_action(obs, greedy=True)

        m, _ = run_episode(env, policy_fn, seed=seed, strategy=None)
        metrics_list.append(m)

    agg = aggregate_metrics(metrics_list)
    agg["strategy"] = "memrl_qlearning"
    results.append(agg)

    df = pd.DataFrame(results)

    # Compute performance relative to oracle using normalized score
    # Normalized Reward: (R - R_no_mem) / (R_oracle - R_no_mem) where No Memory = 0.0, Oracle = 1.0
    oracle_rows = df[df["strategy"] == "oracle"]
    no_mem_rows = df[df["strategy"] == "no_memory"]

    if not oracle_rows.empty and not no_mem_rows.empty:
        oracle_reward = float(oracle_rows["total_reward_mean"].iloc[0])
        no_mem_reward = float(no_mem_rows["total_reward_mean"].iloc[0])
        oracle_success = float(oracle_rows["task_success_rate_mean"].iloc[0])

        denom = oracle_reward - no_mem_reward
        if abs(denom) > 1e-6:
            df["normalized_reward"] = (df["total_reward_mean"] - no_mem_reward) / denom
        else:
            df["normalized_reward"] = 1.0

        if oracle_success > 1e-6:
            df["relative_to_oracle_success"] = df["task_success_rate_mean"] / oracle_success
        else:
            df["relative_to_oracle_success"] = 1.0

        df["oracle_reward_gap"] = df["total_reward_mean"] - oracle_reward
    else:
        df["normalized_reward"] = 1.0
        df["relative_to_oracle_success"] = 1.0
        df["oracle_reward_gap"] = 0.0

    return df


def save_results(df: pd.DataFrame, path: str) -> None:
    """Save results to CSV."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(p, index=False)
    logger.info("Results saved to %s", path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate MemRL and baselines")
    parser.add_argument("--capacity", type=int, default=10)
    parser.add_argument("--noise", type=float, default=0.2)
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--agent-path", type=str, default="trained_policies/q_table.npz")
    parser.add_argument("--output", type=str, default="experiments/results/baseline_comparison.csv")
    args = parser.parse_args()

    env_cfg = EnvironmentConfig(
        memory_capacity=args.capacity,
        max_steps=args.max_steps,
        noise_level=args.noise,
    )

    df = evaluate_all(
        env_cfg,
        RewardConfig(),
        agent_path=args.agent_path,
        num_episodes=args.episodes,
    )
    save_results(df, args.output)
    print("\n" + df.to_string(index=False))
