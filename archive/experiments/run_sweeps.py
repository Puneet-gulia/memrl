"""Experiment sweeps across memory capacities, noise levels, and reward configs."""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.train import train, save_history
from experiments.evaluate import evaluate_all, save_results
from memrl.utils.config import (
    AgentConfig,
    EnvironmentConfig,
    ExperimentConfig,
    RewardConfig,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(name)s | %(levelname)s | %(message)s")
logger = logging.getLogger("memrl.sweeps")


def run_capacity_sweep(
    exp_config: ExperimentConfig,
    agent_config: AgentConfig,
) -> pd.DataFrame:
    """Sweep over memory capacities."""
    all_results = []

    for capacity in exp_config.capacities:
        logger.info("═══ Capacity sweep: %d ═══", capacity)
        env_cfg = EnvironmentConfig(memory_capacity=capacity)
        reward_cfg = RewardConfig()

        # Train
        agent_cfg = AgentConfig(
            num_episodes=agent_config.num_episodes,
            policy_path=f"{exp_config.results_dir}/policies/cap_{capacity}.npz",
        )
        agent, history = train(env_cfg, reward_cfg, agent_cfg,
                               save_path=agent_cfg.policy_path)
        save_history(history,
                     f"{exp_config.results_dir}/history_cap_{capacity}.json")

        # Evaluate
        df = evaluate_all(
            env_cfg, reward_cfg,
            agent_path=agent_cfg.policy_path,
            seeds=exp_config.seeds,
            num_episodes=len(exp_config.seeds),
        )
        df["capacity"] = capacity
        all_results.append(df)

    return pd.concat(all_results, ignore_index=True)


def run_noise_sweep(
    exp_config: ExperimentConfig,
    agent_config: AgentConfig,
) -> pd.DataFrame:
    """Sweep over noise levels."""
    all_results = []

    for noise in exp_config.noise_levels:
        logger.info("═══ Noise sweep: %.2f ═══", noise)
        env_cfg = EnvironmentConfig(noise_level=noise)
        reward_cfg = RewardConfig()

        agent_cfg = AgentConfig(
            num_episodes=agent_config.num_episodes,
            policy_path=f"{exp_config.results_dir}/policies/noise_{noise:.1f}.npz",
        )
        agent, history = train(env_cfg, reward_cfg, agent_cfg,
                               save_path=agent_cfg.policy_path)
        save_history(history,
                     f"{exp_config.results_dir}/history_noise_{noise:.1f}.json")

        df = evaluate_all(
            env_cfg, reward_cfg,
            agent_path=agent_cfg.policy_path,
            seeds=exp_config.seeds,
            num_episodes=len(exp_config.seeds),
        )
        df["noise_level"] = noise
        all_results.append(df)

    return pd.concat(all_results, ignore_index=True)


def run_reward_sweep(
    exp_config: ExperimentConfig,
    agent_config: AgentConfig,
) -> pd.DataFrame:
    """Sweep over reward configurations."""
    reward_configs = {
        "default": RewardConfig(),
        "high_storage_cost": RewardConfig(storage_cost=-0.1),
        "low_retrieval_cost": RewardConfig(retrieval_cost=-0.01),
    }

    all_results = []

    for name, reward_cfg in reward_configs.items():
        logger.info("═══ Reward config: %s ═══", name)
        env_cfg = EnvironmentConfig()

        agent_cfg = AgentConfig(
            num_episodes=agent_config.num_episodes,
            policy_path=f"{exp_config.results_dir}/policies/reward_{name}.npz",
        )
        agent, history = train(env_cfg, reward_cfg, agent_cfg,
                               save_path=agent_cfg.policy_path)
        save_history(history,
                     f"{exp_config.results_dir}/history_reward_{name}.json")

        df = evaluate_all(
            env_cfg, reward_cfg,
            agent_path=agent_cfg.policy_path,
            seeds=exp_config.seeds,
            num_episodes=len(exp_config.seeds),
        )
        df["reward_config"] = name
        all_results.append(df)

    return pd.concat(all_results, ignore_index=True)


def run_all_sweeps(
    exp_config: ExperimentConfig | None = None,
    agent_config: AgentConfig | None = None,
) -> dict[str, pd.DataFrame]:
    """Run all experiment sweeps and save results."""
    exp_config = exp_config or ExperimentConfig()
    agent_config = agent_config or AgentConfig(num_episodes=1000)

    results_dir = Path(exp_config.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "policies").mkdir(exist_ok=True)

    start = time.time()

    logger.info("╔══════════════════════════════════════╗")
    logger.info("║     MemRL Experiment Sweeps          ║")
    logger.info("╚══════════════════════════════════════╝")

    # Capacity sweep
    logger.info("\n▶ CAPACITY SWEEP")
    cap_df = run_capacity_sweep(exp_config, agent_config)
    save_results(cap_df, str(results_dir / "capacity_sweep.csv"))

    # Noise sweep
    logger.info("\n▶ NOISE SWEEP")
    noise_df = run_noise_sweep(exp_config, agent_config)
    save_results(noise_df, str(results_dir / "noise_sweep.csv"))

    # Reward sweep
    logger.info("\n▶ REWARD CONFIG SWEEP")
    reward_df = run_reward_sweep(exp_config, agent_config)
    save_results(reward_df, str(results_dir / "reward_sweep.csv"))

    elapsed = time.time() - start
    logger.info("All sweeps complete in %.1fs", elapsed)

    return {
        "capacity": cap_df,
        "noise": noise_df,
        "reward": reward_df,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run MemRL experiment sweeps")
    parser.add_argument("--episodes", type=int, default=1000,
                        help="Training episodes per config")
    parser.add_argument("--results-dir", type=str, default="experiments/results")
    args = parser.parse_args()

    exp_cfg = ExperimentConfig(results_dir=args.results_dir)
    agent_cfg = AgentConfig(num_episodes=args.episodes)
    run_all_sweeps(exp_cfg, agent_cfg)
