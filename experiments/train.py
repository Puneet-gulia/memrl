"""Training script for the MemRL Q-learning agent."""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Optional

import numpy as np

from memrl.agents.q_learning import QLearningAgent
from memrl.environment.info_stream_env import InfoStreamEnv
from memrl.utils.config import AgentConfig, EnvironmentConfig, RewardConfig
from memrl.evaluation.metrics import run_episode, compute_metrics

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(name)s | %(levelname)s | %(message)s")
logger = logging.getLogger("memrl.train")


def train(
    env_config: Optional[EnvironmentConfig] = None,
    reward_config: Optional[RewardConfig] = None,
    agent_config: Optional[AgentConfig] = None,
    save_path: Optional[str] = None,
) -> tuple[QLearningAgent, dict]:
    """Train a Q-learning agent.

    Args:
        env_config: Environment configuration.
        reward_config: Reward configuration.
        agent_config: Agent configuration.
        save_path: Where to save the trained policy.

    Returns:
        (trained_agent, training_history)
    """
    env_config = env_config or EnvironmentConfig()
    reward_config = reward_config or RewardConfig()
    agent_config = agent_config or AgentConfig()

    env = InfoStreamEnv(env_config=env_config, reward_config=reward_config)
    agent = QLearningAgent(config=agent_config)

    history = {
        "episode_rewards": [],
        "episode_lengths": [],
        "epsilons": [],
        "eval_rewards": [],
        "eval_success_rates": [],
        "td_errors": [],
        "timestamps": [],
    }

    start_time = time.time()
    logger.info("Starting training for %d episodes", agent_config.num_episodes)
    logger.info("Environment: capacity=%d, steps=%d, noise=%.2f",
                env_config.memory_capacity, env_config.max_steps,
                env_config.noise_level)

    for episode in range(agent_config.num_episodes):
        obs, info = env.reset(seed=episode)
        episode_reward = 0.0
        episode_steps = 0
        episode_td_errors = []

        done = False
        while not done:
            action = agent.select_action(obs)
            next_obs, reward, terminated, truncated, next_info = env.step(action)
            done = terminated or truncated

            td_error = agent.update(obs, action, reward, next_obs, done)
            episode_td_errors.append(td_error)

            obs = next_obs
            info = next_info
            episode_reward += reward
            episode_steps += 1

        agent.log_episode(episode_reward, episode_steps)
        agent.decay_epsilon()

        history["episode_rewards"].append(episode_reward)
        history["episode_lengths"].append(episode_steps)
        history["epsilons"].append(agent.epsilon)
        if episode_td_errors:
            history["td_errors"].append(float(np.mean(episode_td_errors)))

        # Logging
        if (episode + 1) % agent_config.log_interval == 0:
            recent_rewards = history["episode_rewards"][-agent_config.log_interval:]
            mean_r = np.mean(recent_rewards)
            std_r = np.std(recent_rewards)
            elapsed = time.time() - start_time
            logger.info(
                "Episode %d/%d | Reward: %.2f ± %.2f | ε: %.4f | "
                "TD: %.4f | Time: %.1fs",
                episode + 1,
                agent_config.num_episodes,
                mean_r,
                std_r,
                agent.epsilon,
                history["td_errors"][-1] if history["td_errors"] else 0,
                elapsed,
            )

        # Periodic evaluation
        if (episode + 1) % agent_config.eval_interval == 0:
            eval_rewards, eval_success = _evaluate(
                env_config, reward_config, agent, agent_config.eval_episodes
            )
            history["eval_rewards"].append(eval_rewards)
            history["eval_success_rates"].append(eval_success)
            history["timestamps"].append(time.time() - start_time)
            logger.info(
                "  EVAL | Reward: %.2f | Success: %.2f%%",
                eval_rewards,
                eval_success * 100,
            )

    # Save
    save_path = save_path or agent_config.policy_path
    agent.save(save_path)

    total_time = time.time() - start_time
    logger.info("Training complete in %.1fs", total_time)
    logger.info("Final stats: %s", json.dumps(agent.training_stats, indent=2))

    return agent, history


def _evaluate(
    env_config: EnvironmentConfig,
    reward_config: RewardConfig,
    agent: QLearningAgent,
    num_episodes: int,
) -> tuple[float, float]:
    """Run evaluation episodes and return mean reward and success rate."""
    agent.eval_mode()
    env = InfoStreamEnv(env_config=env_config, reward_config=reward_config)

    rewards = []
    success_rates = []

    for seed in range(10000, 10000 + num_episodes):
        def policy_fn(obs, info):
            return agent.select_action(obs, greedy=True)

        metrics, _ = run_episode(env, policy_fn, seed=seed)
        rewards.append(metrics.total_reward)
        success_rates.append(metrics.task_success_rate)

    agent.train_mode()
    return float(np.mean(rewards)), float(np.mean(success_rates))


def save_history(history: dict, path: str) -> None:
    """Save training history to JSON."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    # Convert numpy types
    serialisable = {}
    for k, v in history.items():
        if isinstance(v, list):
            serialisable[k] = [float(x) if isinstance(x, (np.floating, float)) else x for x in v]
        else:
            serialisable[k] = v
    with open(p, "w") as f:
        json.dump(serialisable, f, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train MemRL Q-learning agent")
    parser.add_argument("--episodes", type=int, default=2000)
    parser.add_argument("--capacity", type=int, default=10)
    parser.add_argument("--noise", type=float, default=0.2)
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--save-path", type=str, default="trained_policies/q_table.npz")
    parser.add_argument("--history-path", type=str, default="experiments/results/training_history.json")
    args = parser.parse_args()

    env_cfg = EnvironmentConfig(
        memory_capacity=args.capacity,
        max_steps=args.max_steps,
        noise_level=args.noise,
    )
    agent_cfg = AgentConfig(
        num_episodes=args.episodes,
        policy_path=args.save_path,
    )

    agent, history = train(env_cfg, agent_config=agent_cfg)
    save_history(history, args.history_path)
