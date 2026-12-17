"""Smoke or held-out evaluation. Every policy shares one ranker object."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from memrl_v2.baselines import METHODS, get_policy
from memrl_v2.config import SMOKE_SEEDS, SUITES, TEST_SEEDS, RunConfig
from memrl_v2.env import MemoryEnv, run_episode
from memrl_v2.ppo import PPOAgent
from memrl_v2.ranker import RetrievalRanker, checkpoint_sha
from memrl_v2.utility import UtilityEstimator

COMPARISON = (
    "ppo_utility",
    "ppo_plain",
    "random",
    "fifo",
    "lru",
    "lfu",
    "greedy",
    "none",
)


def _greedy_call(agent: PPOAgent):
    def policy(observation):
        action, _logp, _value, _entropy = agent.act(observation, deterministic=True)
        return action

    return policy


def _comparison_policies(cfg: RunConfig, utility: UtilityEstimator) -> dict:
    """Frozen PPO actors plus the six baselines, in the comparison order."""
    utility_path = Path(cfg.ppo_utility_path)
    plain_path = Path(cfg.ppo_plain_path)
    if not utility_path.exists() or not plain_path.exists():
        raise SystemExit("train both PPO variants before evaluation")
    with_utility = PPOAgent.load(utility_path, cfg, utility)
    without = PPOAgent.load(plain_path, cfg, None)
    if not with_utility.with_utility or without.with_utility:
        raise RuntimeError("PPO checkpoints do not match the with/without utility split")
    if with_utility.item_dim != without.item_dim + 2:
        raise RuntimeError("utility features did not change the PPO observation width")
    if set(with_utility.train_seeds) & set(TEST_SEEDS) or set(without.train_seeds) & set(TEST_SEEDS):
        raise RuntimeError("a PPO checkpoint lists a held-out test seed")
    ordered: dict = {
        "ppo_utility": _greedy_call(with_utility),
        "ppo_plain": _greedy_call(without),
    }
    for name in COMPARISON:
        if name not in ordered:
            if name not in METHODS:
                raise RuntimeError(f"unknown baseline {name}")
            ordered[name] = None
    return ordered


def evaluate(cfg: RunConfig, seeds: list[int], suites: tuple[str, ...], tier: str) -> Path:
    if not Path(cfg.ranker_path).exists():
        raise SystemExit(f"missing ranker checkpoint {cfg.ranker_path}")
    if not Path(cfg.utility_path).exists():
        raise SystemExit(f"missing utility checkpoint {cfg.utility_path}")
    ranker = RetrievalRanker.load(cfg.ranker_path, cfg)
    utility = UtilityEstimator.load(cfg.utility_path, cfg)
    policies = _comparison_policies(cfg, utility)
    sha = checkpoint_sha(cfg.ranker_path)
    env = MemoryEnv(cfg, ranker)
    rows = []
    names = list(policies)
    for suite in suites:
        for seed in seeds:
            for name in names:
                policy = policies[name] if name.startswith("ppo_") else get_policy(
                    name, cfg, seed, utility=utility
                )
                if env.ranker is not ranker:
                    raise RuntimeError("baseline constructed a different ranker")
                stats = run_episode(
                    env, policy, seed, suite, policy_name=name, ranker_sha=sha
                )
                rows.append(
                    {
                        "tier": tier,
                        "suite": suite,
                        "seed": seed,
                        "policy": name,
                        "success_rate": round(stats.success_rate, 4),
                        "n_queries": stats.n_queries,
                        "n_hits": stats.n_hits,
                        "n_change": stats.n_change,
                        "n_change_hits": stats.n_change_hits,
                        "absent_misses": stats.absent_misses,
                        "in_bank_misses": stats.in_bank_misses,
                        "stale_answers": stats.stale_answers,
                        "mean_occupancy": round(stats.mean_occupancy, 4),
                        "mean_retrieved": round(stats.mean_retrieved, 4),
                        "ranker_sha": sha,
                    }
                )
    out_dir = Path(cfg.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"eval_{tier}.csv"
    with out_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    cfg.save(out_dir / f"eval_{tier}_config.json")
    _print_summary(rows, sha, tier)
    manifest = {
        "tier": tier,
        "seeds": seeds,
        "suites": list(suites),
        "ranker_sha": sha,
        "policies": names,
        "csv": str(out_path),
    }
    (out_dir / f"eval_{tier}_manifest.json").write_text(json.dumps(manifest, indent=2))
    return out_path


def _print_summary(rows: list[dict], sha: str, tier: str) -> None:
    names = []
    for row in rows:
        if row["policy"] not in names:
            names.append(row["policy"])
    print(f"tier={tier} n={len({row['seed'] for row in rows})} ranker_sha={sha}")
    if len({row["seed"] for row in rows}) >= 30:
        print("ideal tier; describe differences without treating one cell as a proof")
    elif len({row["seed"] for row in rows}) >= 10:
        print("minimum tier; paired intervals would be limited, and this printout is the mean only")
    if tier == "dev":
        print("development slice only; these numbers are not a result")
    suites = []
    for row in rows:
        if row["suite"] not in suites:
            suites.append(row["suite"])
    header = f"{'policy':<14}" + "".join(f"{suite[:12]:>14}" for suite in suites)
    print(header)
    for policy in names:
        cells = []
        for suite in suites:
            values = [
                row["success_rate"]
                for row in rows
                if row["policy"] == policy and row["suite"] == suite
            ]
            cells.append(sum(values) / len(values))
        print(f"{policy:<14}" + "".join(f"{value:14.3f}" for value in cells))
    shas = {row["ranker_sha"] for row in rows}
    if shas != {sha}:
        raise RuntimeError("ranker hash diverged across rows")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate MemRL 2.0 baselines")
    parser.add_argument("--tier", choices=("dev", "min", "ideal"), default="dev")
    parser.add_argument("--max-steps", type=int, default=None)
    args = parser.parse_args()
    cfg = RunConfig()
    if args.max_steps is not None:
        cfg.max_steps = args.max_steps
    if args.tier == "dev":
        seeds = list(SMOKE_SEEDS)
    elif args.tier == "min":
        seeds = list(TEST_SEEDS)[:10]
    else:
        seeds = list(TEST_SEEDS)
    evaluate(cfg, seeds, SUITES, args.tier)


if __name__ == "__main__":
    main()
