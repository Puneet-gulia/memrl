"""Evaluation metrics and runners for MemRL experiments."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Union

import numpy as np

from memrl.environment.info_stream_env import InfoStreamEnv, Action, StepType
from memrl.utils.config import EnvironmentConfig, RewardConfig

logger = logging.getLogger("memrl.evaluation")


@dataclass
class EpisodeMetrics:
    """Metrics collected from a single episode."""

    total_reward: float = 0.0
    num_queries: int = 0
    successful_queries: int = 0
    failed_queries: int = 0
    total_retrieved: int = 0
    total_relevant_retrieved: int = 0  # Retrieved items that were needed
    total_stored: int = 0
    total_ignored: int = 0
    total_replaced: int = 0
    avg_memory_utilisation: float = 0.0
    max_memory_utilisation: float = 0.0
    episode_length: int = 0
    context_cost: float = 0.0  # Total retrieval cost

    @property
    def task_success_rate(self) -> float:
        """Fraction of queries answered correctly."""
        if self.num_queries == 0:
            return 0.0
        return self.successful_queries / self.num_queries

    @property
    def retrieval_precision(self) -> float:
        """Fraction of retrieved items that were relevant."""
        if self.total_retrieved == 0:
            return 0.0
        return self.total_relevant_retrieved / self.total_retrieved

    @property
    def retrieval_recall(self) -> float:
        """Fraction of required facts that were retrieved."""
        if self.num_queries == 0:
            return 0.0
        return self.successful_queries / self.num_queries

    @property
    def avg_retrieved_per_query(self) -> float:
        if self.num_queries == 0:
            return 0.0
        return self.total_retrieved / self.num_queries


def compute_metrics(decision_log: list[dict[str, Any]],
                    memory_counts: list[int],
                    capacity: int,
                    total_reward: float,
                    episode_length: int) -> EpisodeMetrics:
    """Compute metrics from a decision log."""
    m = EpisodeMetrics()
    m.total_reward = total_reward
    m.episode_length = episode_length

    for entry in decision_log:
        if entry["type"] == "fact":
            action = entry.get("action", "IGNORE")
            if action == "STORE":
                m.total_stored += 1
            elif action == "REPLACE":
                m.total_replaced += 1
            else:
                m.total_ignored += 1

        elif entry["type"] == "query":
            m.num_queries += 1
            if entry.get("hit", False):
                m.successful_queries += 1
            else:
                m.failed_queries += 1

            num_retrieved = entry.get("num_retrieved", 0)
            m.total_retrieved += num_retrieved
            m.context_cost += abs(num_retrieved * 0.1)  # Approximate

            # Check if retrieved set intersects required
            retrieved = set(entry.get("retrieved_ids", []))
            required = set(entry.get("required_fact_ids", []))
            m.total_relevant_retrieved += len(retrieved & required)

    if memory_counts:
        utilisations = [c / max(1, capacity) for c in memory_counts]
        m.avg_memory_utilisation = float(np.mean(utilisations))
        m.max_memory_utilisation = float(np.max(utilisations))

    return m


def run_episode(
    env: InfoStreamEnv,
    policy_fn: Callable[[dict[str, np.ndarray], dict[str, Any]], int],
    seed: Optional[int] = None,
    strategy: Optional[Any] = None,
) -> tuple[EpisodeMetrics, list[dict[str, Any]]]:
    """Run a single episode and collect metrics.

    Args:
        env: The environment.
        policy_fn: A callable (obs, info) -> action.
        seed: Optional seed for reset.
        strategy: Optional strategy object (for eviction policy / lookahead).

    Returns:
        (metrics, decision_log)
    """
    if strategy is not None:
        if hasattr(strategy, "eviction_policy"):
            env.eviction_policy = strategy.eviction_policy
        if getattr(strategy, "is_unlimited", False):
            env._capacity = env.env_config.max_steps
        else:
            env._capacity = env.env_config.memory_capacity
        if hasattr(strategy, "reset_episode"):
            strategy.reset_episode(seed=seed, env=env)
    else:
        env.eviction_policy = "weakest"
        env._capacity = env.env_config.memory_capacity

    obs, info = env.reset(seed=seed)
    done = False
    total_reward = 0.0
    memory_counts = []

    while not done:
        action = policy_fn(obs, info)
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        done = terminated or truncated
        memory_counts.append(info.get("memory_count", 0))

    metrics = compute_metrics(
        env.decision_log,
        memory_counts,
        env._capacity,
        total_reward,
        len(memory_counts),
    )
    return metrics, env.decision_log


def run_evaluation(
    env_config: EnvironmentConfig,
    reward_config: RewardConfig,
    policy_fn: Callable[[dict[str, np.ndarray], dict[str, Any]], int],
    num_episodes: int = 20,
    seeds: Optional[list[int]] = None,
) -> list[EpisodeMetrics]:
    """Run multiple evaluation episodes and return metrics.

    Args:
        env_config: Environment configuration.
        reward_config: Reward configuration.
        policy_fn: Policy function.
        num_episodes: Number of episodes.
        seeds: Optional list of seeds.

    Returns:
        List of EpisodeMetrics.
    """
    env = InfoStreamEnv(env_config=env_config, reward_config=reward_config)

    if seeds is None:
        seeds = list(range(num_episodes))

    all_metrics = []
    for i, seed in enumerate(seeds[:num_episodes]):
        metrics, _ = run_episode(env, policy_fn, seed=seed)
        all_metrics.append(metrics)

    return all_metrics


def aggregate_metrics(metrics_list: list[EpisodeMetrics]) -> dict[str, float]:
    """Aggregate metrics across episodes into mean ± std."""
    if not metrics_list:
        return {}

    keys = [
        "total_reward", "task_success_rate", "avg_memory_utilisation",
        "retrieval_precision", "retrieval_recall", "avg_retrieved_per_query",
        "context_cost",
    ]

    result = {}
    for key in keys:
        values = [getattr(m, key) for m in metrics_list]
        result[f"{key}_mean"] = float(np.mean(values))
        result[f"{key}_std"] = float(np.std(values))

    return result
