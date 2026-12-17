"""Fit the utility estimator on behavior rollouts from its reserved seeds."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch

from memrl_v2.baselines import get_policy
from memrl_v2.config import (
    SUITES,
    UTILITY_TRAIN_SEEDS,
    UTILITY_VAL_SEEDS,
    RunConfig,
    seed_list,
)
from memrl_v2.env import MemoryEnv
from memrl_v2.ranker import RetrievalRanker
from memrl_v2.schema import FactEvent
from memrl_v2.utility import UtilityEstimator, episode_queries, pack_example, utility_targets


def collect(
    cfg: RunConfig,
    seeds: list[int],
    ranker: RetrievalRanker,
    suites: tuple[str, ...] = SUITES,
) -> list[tuple[np.ndarray, float, float]]:
    """Features under FIFO, LFU, and random, with stream-level labels."""
    examples: list[tuple[np.ndarray, float, float]] = []
    for suite in suites:
        for seed in seeds:
            # One episode defines the labels. Three policies change the features.
            probe = MemoryEnv(cfg, ranker)
            probe.reset(seed, suite)
            assert probe.episode is not None
            queries = episode_queries(probe.episode)
            catalog = probe.episode.records
            labels = {
                record.record_id: utility_targets(record, queries, catalog, cfg.max_steps)
                for record in catalog
            }
            for policy_name in ("fifo", "lfu", "random"):
                env = MemoryEnv(cfg, ranker)
                observation = env.reset(seed, suite)
                policy = get_policy(policy_name, cfg, seed)
                done = False
                while not done:
                    if observation.step_type != "fact":
                        observation, _, done, _ = env.step(None)
                        continue
                    event = env.episode.events[env.pos]
                    assert isinstance(event, FactEvent)
                    packed = pack_example(
                        observation.candidate_features,
                        observation.pool,
                        observation.summary,
                    )
                    target_u, target_d = labels[event.record_id]
                    examples.append((packed, target_u, target_d))
                    action = policy(observation)
                    observation, _, done, _ = env.step(action)
    return examples


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit the MemRL 2.0 utility estimator")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--ranker", type=str, default=None)
    args = parser.parse_args()
    cfg = RunConfig()
    if args.max_steps is not None:
        cfg.max_steps = args.max_steps
    epochs = args.epochs if args.epochs is not None else cfg.utility_epochs
    ranker_path = args.ranker or cfg.ranker_path
    if not Path(ranker_path).exists():
        raise SystemExit(f"missing ranker checkpoint {ranker_path}; fit the ranker first")
    random.seed(cfg.global_seed)
    np.random.seed(cfg.global_seed)
    torch.manual_seed(cfg.global_seed)
    ranker = RetrievalRanker.load(ranker_path, cfg)
    train_seeds = seed_list(UTILITY_TRAIN_SEEDS, args.limit)
    val_seeds = seed_list(UTILITY_VAL_SEEDS, args.limit)
    from memrl_v2.config import require_seeds
    require_seeds(train_seeds, UTILITY_TRAIN_SEEDS, "utility train")
    require_seeds(val_seeds, UTILITY_VAL_SEEDS, "utility val")
    train_examples = collect(cfg, train_seeds, ranker)
    val_examples = collect(cfg, val_seeds, ranker)
    estimator = UtilityEstimator(cfg)
    history = estimator.fit(train_examples, val_examples, epochs)
    estimator.train_seeds = train_seeds
    estimator.val_seeds = val_seeds
    estimator.save(cfg.utility_path)
    meta = {
        "train_seeds": train_seeds,
        "val_seeds": val_seeds,
        "epochs": epochs,
        "n_train": len(train_examples),
        "n_val": len(val_examples),
        "loss_history": history,
        "ranker_path": ranker_path,
    }
    Path(cfg.results_dir).mkdir(parents=True, exist_ok=True)
    Path(cfg.results_dir, "utility_meta.json").write_text(json.dumps(meta, indent=2))
    print(
        f"saved {cfg.utility_path} examples={len(train_examples)} "
        f"final_loss={history[-1]:.4f}"
    )


if __name__ == "__main__":
    main()
