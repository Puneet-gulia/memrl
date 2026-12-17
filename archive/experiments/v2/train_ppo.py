"""Train the two PPO memory managers on the approved seed range.

A smoke run uses development seeds 0, 1, and 2 and does not write the
checkpoints used for evaluation. The full run trains each variant for 1,000
episodes on seeds 1000–1999. The utility estimator stays frozen.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from memrl_v2.config import PPO_TRAIN_SEEDS, SMOKE_SEEDS, SUITES, TEST_SEEDS, RunConfig, require_seeds
from memrl_v2.env import MemoryEnv, run_episode
from memrl_v2.ppo import PPOAgent, collect_episode, delay_bins, rollout_report, stack_episodes
from memrl_v2.ranker import RetrievalRanker
from memrl_v2.utility import UtilityEstimator


def schedule(seeds: list[int], suites: tuple[str, ...] = SUITES) -> list[tuple[int, str]]:
    """One episode per seed, cycling the four suites in a fixed order."""
    return [(int(seed), suites[index % len(suites)]) for index, seed in enumerate(seeds)]


def _policy(agent: PPOAgent):
    def policy(observation):
        action, _logp, _value, _entropy = agent.act(observation, deterministic=True)
        return action

    return policy


def dev_success(cfg: RunConfig, env: MemoryEnv, agent: PPOAgent) -> float:
    """Mean success on seeds 0, 1, and 2 across the four suites."""
    rates = []
    for seed in SMOKE_SEEDS:
        for suite in SUITES:
            stats = run_episode(env, _policy(agent), seed, suite, policy_name="ppo")
            rates.append(stats.success_rate)
    return float(np.mean(rates)) if rates else 0.0


def _finite(payload: dict) -> bool:
    for value in payload.values():
        if isinstance(value, float) and not math.isfinite(value):
            return False
    return True


def train_variant(
    cfg: RunConfig,
    with_utility: bool,
    ranker: RetrievalRanker,
    estimator: UtilityEstimator,
    episodes: int | None = None,
    log_dev_every: int = 10,
) -> Path:
    seeds = list(PPO_TRAIN_SEEDS)[: episodes or cfg.ppo_episode_budget]
    require_seeds(seeds, PPO_TRAIN_SEEDS, "ppo train")
    if any(seed in TEST_SEEDS for seed in seeds):
        raise RuntimeError("PPO training must not read held-out test seeds")
    torch.manual_seed(cfg.global_seed)
    np.random.seed(cfg.global_seed)
    agent = PPOAgent(cfg, with_utility=with_utility, estimator=estimator if with_utility else None)
    checksum = agent.utility_checksum()
    env = MemoryEnv(cfg, ranker)
    pairs = schedule(seeds)
    name = "utility" if with_utility else "plain"
    out_dir = Path(cfg.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / f"ppo_{name}_log.jsonl"
    curve_path = out_dir / f"ppo_{name}_curve.csv"
    if log_path.exists():
        log_path.unlink()
    curve_path.write_text(
        "update,episodes,train_success,dev_success,actor_loss,value_loss,"
        "entropy,explained_variance,mean_abs_value_fact,mean_abs_value_query,max_action_share\n"
    )
    chunk = cfg.episodes_per_update
    updates = range(0, len(pairs), chunk)
    for update_index, start in enumerate(updates):
        batch = pairs[start : start + chunk]
        episodes_done = []
        stats = []
        for seed, suite in batch:
            episode, episode_stats = collect_episode(env, agent, seed, suite)
            episodes_done.append(episode)
            stats.append(episode_stats)
        rollout = stack_episodes(episodes_done)
        metrics = agent.update(rollout, seed=cfg.global_seed + update_index + 1)
        report = rollout_report(rollout, stats)
        bins = delay_bins(episodes_done)
        dev = None
        if update_index % log_dev_every == 0 or start + chunk >= len(pairs):
            dev = dev_success(cfg, env, agent)
        row = {
            "update": update_index,
            "episodes": start + len(batch),
            "variant": name,
            "item_dim": agent.item_dim,
            "train_success": report["train_success"],
            "dev_success": dev,
            "actor_loss": metrics["actor_loss"],
            "value_loss": metrics["value_loss"],
            "entropy": report["mean_entropy"],
            "update_entropy": metrics["entropy"],
            "explained_variance": report["explained_variance"],
            "mean_abs_value_fact": report["mean_abs_value_fact"],
            "mean_abs_value_query": report["mean_abs_value_query"],
            "max_action_share": report["max_action_share"],
            "fact_reward_sum": report["fact_reward_sum"],
            "query_reward_sum": report["query_reward_sum"],
            "n_fact": report["n_fact"],
            "n_query": report["n_query"],
            "delay_bins": bins,
            "seeds": [seed for seed, _suite in batch],
        }
        for key, value in report.items():
            if key.startswith("action_"):
                row[key] = value
        if not _finite({key: value for key, value in row.items() if isinstance(value, float)}):
            raise FloatingPointError(f"non-finite PPO diagnostic at update {update_index}")
        if agent.utility_checksum() != checksum:
            raise RuntimeError("utility estimator changed during PPO training")
        with log_path.open("a") as handle:
            handle.write(json.dumps(row) + "\n")
        with curve_path.open("a") as handle:
            handle.write(
                f"{update_index},{row['episodes']},{row['train_success']:.6f},"
                f"{'' if dev is None else f'{dev:.6f}'},{row['actor_loss']:.6f},"
                f"{row['value_loss']:.6f},{row['entropy']:.6f},{row['explained_variance']:.6f},"
                f"{row['mean_abs_value_fact']:.6f},{row['mean_abs_value_query']:.6f},"
                f"{row['max_action_share']:.6f}\n"
            )
        dev_text = "n/a" if dev is None else f"{dev:.3f}"
        print(
            f"ppo_{name} update={update_index} episodes={row['episodes']} "
            f"train={row['train_success']:.3f} dev={dev_text} "
            f"actor={row['actor_loss']:.4f} value={row['value_loss']:.4f} "
            f"H={row['entropy']:.3f} ev={row['explained_variance']:.3f} "
            f"max_a={row['max_action_share']:.3f}"
        )
    destination = Path(cfg.ppo_utility_path if with_utility else cfg.ppo_plain_path)
    agent.save(destination, seeds)
    cfg.save(out_dir / f"ppo_{name}_config.json")
    print(f"saved {destination} item_dim={agent.item_dim} episodes={len(seeds)}")
    return destination


def smoke(cfg: RunConfig, ranker: RetrievalRanker, estimator: UtilityEstimator) -> dict:
    """Three development episodes and one update. Raises if the wiring is wrong."""
    torch.manual_seed(cfg.global_seed)
    env = MemoryEnv(cfg, ranker)
    report = {}
    for with_utility in (True, False):
        name = "utility" if with_utility else "plain"
        agent = PPOAgent(cfg, with_utility=with_utility, estimator=estimator if with_utility else None)
        checksum = agent.utility_checksum()
        episodes = []
        stats = []
        for index, seed in enumerate(SMOKE_SEEDS):
            episode, episode_stats = collect_episode(env, agent, seed, SUITES[index])
            episodes.append(episode)
            stats.append(episode_stats)
        rollout = stack_episodes(episodes)
        fact = rollout.is_fact.astype(bool)
        if not fact.any() or not (~fact).any():
            raise RuntimeError(f"{name} smoke trajectory is missing fact or query steps")
        if float(np.max(np.abs(rollout.rewards[fact]))) != 0.0:
            raise RuntimeError("fact steps must have reward 0")
        actions = rollout.actions[fact]
        if int(actions.min()) < 0 or int(actions.max()) > cfg.memory_capacity:
            raise RuntimeError("smoke sampled an illegal slot index")
        if not np.isfinite(rollout.values).all() or not np.isfinite(rollout.returns).all():
            raise RuntimeError("smoke values or returns are not finite")
        propagated = False
        for episode in episodes:
            rewards = np.asarray([row["reward"] for row in episode["rows"]], dtype=np.float32)
            if float(rewards.sum()) <= 0.0:
                continue
            first = int(np.argmax(rewards > 0))
            if episode["rows"][first]["is_fact"]:
                raise RuntimeError("a positive reward landed on a fact step")
            earlier = [index for index in range(first) if episode["rows"][index]["is_fact"]]
            if earlier and any(abs(float(episode["returns"][index])) > 1e-8 for index in earlier):
                propagated = True
        if float(rollout.rewards.sum()) > 0.0 and not propagated:
            raise RuntimeError("query rewards did not enter earlier fact-step returns")
        if float(rollout_report(rollout, stats)["mean_entropy"]) < 0.5:
            raise RuntimeError("smoke entropy collapsed before any learning")
        if float(rollout_report(rollout, stats)["max_action_share"]) > 0.95:
            raise RuntimeError("one action already exceeds 95% of fact steps")
        metrics = agent.update(rollout, seed=cfg.global_seed)
        if agent.utility_checksum() != checksum:
            raise RuntimeError("smoke update trained the utility estimator")
        if agent.item_dim != (19 if not with_utility else 21):
            raise RuntimeError(f"unexpected observation width {agent.item_dim}")
        summary = rollout_report(rollout, stats)
        summary.update(metrics)
        summary["query_reward_propagated"] = propagated or float(rollout.rewards.sum()) == 0.0
        summary["item_dim"] = agent.item_dim
        report[name] = summary
        print(
            f"smoke {name} dim={agent.item_dim} facts={summary['n_fact']} "
            f"queries={summary['n_query']} reward={summary['query_reward_sum']:.0f} "
            f"H={summary['mean_entropy']:.3f} max_a={summary['max_action_share']:.3f} "
            f"actor={metrics['actor_loss']:.4f} value={metrics['value_loss']:.4f} "
            f"ev={summary['explained_variance']:.3f}"
        )
    if report["utility"]["item_dim"] != report["plain"]["item_dim"] + 2:
        raise RuntimeError("utility features did not widen the observation")
    out = Path(cfg.results_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "ppo_smoke.json").write_text(json.dumps(report, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train MemRL 2.0 PPO memory managers")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--variant", choices=("utility", "plain", "both"), default="both")
    parser.add_argument("--episodes", type=int, default=None)
    parser.add_argument("--dev-every", type=int, default=10)
    args = parser.parse_args()
    cfg = RunConfig()
    if not Path(cfg.ranker_path).exists() or not Path(cfg.utility_path).exists():
        raise SystemExit("fit the ranker and utility estimator before training PPO")
    ranker = RetrievalRanker.load(cfg.ranker_path, cfg)
    estimator = UtilityEstimator.load(cfg.utility_path, cfg)
    if args.smoke:
        smoke(cfg, ranker, estimator)
        return
    variants = (True, False) if args.variant == "both" else (args.variant == "utility",)
    for with_utility in variants:
        train_variant(
            cfg,
            with_utility=with_utility,
            ranker=ranker,
            estimator=estimator,
            episodes=args.episodes,
            log_dev_every=args.dev_every,
        )


if __name__ == "__main__":
    main()
