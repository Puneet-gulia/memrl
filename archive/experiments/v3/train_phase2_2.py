"""Phase 2.2 screening runs. One changed setting each, same agent seed.

Results go to experiments/v3/results/phase2_2/. Phase 2 checkpoints are not written.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from memrl_v2.config import SUITES, RunConfig
from memrl_v2.stream import generate_episode
from memrl_v3.dqn import DoubleDQN, Greedy
from memrl_v3.rollout import DecisionPolicy, Transition, rollout

RESULTS = ROOT / "experiments" / "v3" / "results" / "phase2_2"
PHASE2 = ROOT / "experiments" / "v3" / "results" / "phase2"
FORBIDDEN = range(50000, 50030)
TRAIN_SEEDS = range(1000, 2000)
VAL_SEEDS = list(range(5000, 5008))
DEV = list(range(100))
CAPACITY = 4
LIMIT = 2
HORIZON = 200
AGENT_SEED = 1
EPISODES = 1000

EXPERIMENTS = (
    {"name": "A_reward_scale", "reward_scale": 0.1, "grad_clip": 1.0, "target_interval": 250},
    {"name": "B_grad_clip", "reward_scale": 1.0, "grad_clip": 10.0, "target_interval": 250},
    {"name": "C_target_interval", "reward_scale": 1.0, "grad_clip": 1.0, "target_interval": 2000},
)


class ScaledTrainer(DecisionPolicy):
    """Phase 2 agent with an optional multiplier on the bundled return only."""

    def __init__(self, agent: DoubleDQN, reward_scale: float) -> None:
        self.agent = agent
        self.reward_scale = reward_scale
        self.margins: list[float] = []

    def act(self, actions, explore: bool) -> int:
        index = self.agent.act(actions, explore=explore)
        values = self.agent.last_values() or []
        if len(values) >= 2:
            ordered = sorted(values, reverse=True)
            self.margins.append(ordered[0] - ordered[1])
        return index

    def observe(self, transition: Transition) -> float | None:
        if self.reward_scale != 1.0:
            transition = replace(transition, reward=transition.reward * self.reward_scale)
        return self.agent.observe(transition)

    def last_values(self):
        return self.agent.last_values()


def _refuse(seed: int) -> None:
    if seed in FORBIDDEN:
        raise RuntimeError(f"refusing test seed {seed}")


def _validate(agent: DoubleDQN) -> float:
    frozen = Greedy(agent)
    scores = []
    for suite in SUITES:
        for seed in VAL_SEEDS:
            _refuse(seed)
            episode = generate_episode(RunConfig(), seed, suite)
            stats, _, _ = rollout(
                episode, frozen, capacity=CAPACITY, limit=LIMIT, horizon=HORIZON, explore=False
            )
            scores.append(stats.success_rate)
    return sum(scores) / len(scores)


def _load(path: Path, grad_clip: float, target_interval: int) -> DoubleDQN:
    agent = DoubleDQN(seed=0, grad_clip=grad_clip, target_interval=target_interval)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    agent.online.load_state_dict(payload["online"])
    agent.target.load_state_dict(payload["target"])
    agent.online.eval()
    return agent


def evaluate(model: Path, grad_clip: float, target_interval: int) -> dict:
    agent = _load(model, grad_clip, target_interval)
    frozen = Greedy(agent)
    grouped: dict[str, list[dict]] = defaultdict(list)
    margins: list[float] = []
    legal_q: list[float] = []
    for suite in SUITES:
        for seed in DEV:
            _refuse(seed)
            episode = generate_episode(RunConfig(), seed, suite)
            stats, _, views = rollout(
                episode,
                frozen,
                capacity=CAPACITY,
                limit=LIMIT,
                horizon=HORIZON,
                explore=False,
                trace=True,
            )
            for view in views:
                if view.q_values and len(view.q_values) >= 2:
                    ordered = sorted(view.q_values, reverse=True)
                    margins.append(ordered[0] - ordered[1])
                    legal_q.extend(view.q_values)
            grouped[suite].append(
                {
                    "success_rate": stats.success_rate,
                    "absent_rate": stats.absent_rate,
                    "retrieval_rate": stats.retrieval_rate,
                    "admits": stats.admits,
                    "rejects": stats.rejects,
                    "replacements": stats.replacements,
                    "readmissions": stats.readmissions,
                    "readmission_accepts": stats.readmission_accepts,
                    "decisions": stats.decisions,
                }
            )
    by_suite = []
    for suite in SUITES:
        rows = grouped[suite]
        decisions = sum(row["decisions"] for row in rows) or 1
        offers = sum(row["readmissions"] for row in rows)
        by_suite.append(
            {
                "suite": suite,
                "success_rate": sum(row["success_rate"] for row in rows) / len(rows),
                "absent_rate": sum(row["absent_rate"] for row in rows) / len(rows),
                "retrieval_rate": sum(row["retrieval_rate"] for row in rows) / len(rows),
                "reject_share": sum(row["rejects"] for row in rows) / decisions,
                "admit_share": sum(row["admits"] for row in rows) / decisions,
                "replace_share": sum(row["replacements"] for row in rows) / decisions,
                "readmission_accept_rate": (
                    sum(row["readmission_accepts"] for row in rows) / offers if offers else 0.0
                ),
            }
        )
    macro = {
        "success_rate": sum(row["success_rate"] for row in by_suite) / len(by_suite),
        "absent_rate": sum(row["absent_rate"] for row in by_suite) / len(by_suite),
        "retrieval_rate": sum(row["retrieval_rate"] for row in by_suite) / len(by_suite),
    }
    margin_array = np.array(margins) if margins else np.zeros(1)
    q_array = np.array(legal_q) if legal_q else np.zeros(1)
    return {
        "macro": macro,
        "by_suite": by_suite,
        "margin_mean": float(margin_array.mean()),
        "margin_median": float(np.median(margin_array)),
        "q_mean": float(q_array.mean()),
        "q_std": float(q_array.std()),
    }


def train_one(spec: dict, agent_seed: int = AGENT_SEED) -> Path:
    destination = RESULTS / spec["name"] / f"seed_{agent_seed}"
    destination.mkdir(parents=True, exist_ok=True)
    agent = DoubleDQN(
        seed=agent_seed,
        grad_clip=spec["grad_clip"],
        target_interval=spec["target_interval"],
    )
    policy = ScaledTrainer(agent, spec["reward_scale"])
    config = {
        "experiment": spec["name"],
        "agent_seed": agent_seed,
        "episodes": EPISODES,
        "reward_scale": spec["reward_scale"],
        "grad_clip": spec["grad_clip"],
        "target_interval": spec["target_interval"],
        "lr": 1e-3,
        "batch_size": 64,
        "replay_capacity": 50_000,
        "hidden": 64,
        "gamma": 0.99,
        "capacity": CAPACITY,
        "K": LIMIT,
        "val_seeds": VAL_SEEDS,
        "test_seeds_used": False,
        "control": f"experiments/v3/results/phase2/seed_{agent_seed}",
    }
    (destination / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    rows: list[dict] = []
    grad_steps = grad_clips = 0
    grad_pre = grad_post = 0.0
    with (destination / "episodes.jsonl").open("w") as handle:
        for episode_index in range(EPISODES):
            suite = SUITES[episode_index % len(SUITES)]
            seed = TRAIN_SEEDS.start + (episode_index % len(TRAIN_SEEDS))
            _refuse(seed)
            agent.set_epsilon(episode_index, EPISODES)
            before = len(policy.margins)
            before_steps = agent.grad_steps
            episode = generate_episode(RunConfig(), seed, suite)
            stats, _, _ = rollout(
                episode, policy, capacity=CAPACITY, limit=LIMIT, horizon=HORIZON, explore=True
            )
            new_margins = policy.margins[before:]
            new_steps = agent.grad_steps - before_steps
            new_clips = agent.grad_clips - grad_clips
            new_pre = agent.grad_pre_sum - grad_pre
            new_post = agent.grad_post_sum - grad_post
            grad_clips = agent.grad_clips
            grad_pre = agent.grad_pre_sum
            grad_post = agent.grad_post_sum
            grad_steps = agent.grad_steps
            row = {
                "episode": episode_index,
                "suite": suite,
                "seed": seed,
                "epsilon": agent.epsilon,
                "success_rate": stats.success_rate,
                "absent_rate": stats.absent_rate,
                "retrieval_rate": stats.retrieval_rate,
                "reward": stats.hits,
                "queries": stats.queries,
                "admits": stats.admits,
                "rejects": stats.rejects,
                "replacements": stats.replacements,
                "readmissions": stats.readmissions,
                "readmission_accepts": stats.readmission_accepts,
                "decisions": stats.decisions,
                "loss": stats.mean_loss,
                "mean_q": stats.mean_q,
                "margin_mean": sum(new_margins) / len(new_margins) if new_margins else 0.0,
                "grad_pre_mean": new_pre / new_steps if new_steps else 0.0,
                "grad_post_mean": new_post / new_steps if new_steps else 0.0,
                "grad_clip_fraction": new_clips / new_steps if new_steps else 0.0,
                "updates": agent.updates,
            }
            if episode_index % 50 == 0 or episode_index == EPISODES - 1:
                row["val_success"] = _validate(agent)
            else:
                row["val_success"] = None
            rows.append(row)
            handle.write(json.dumps(row) + "\n")
            handle.flush()
            if episode_index % 200 == 0 or episode_index == EPISODES - 1:
                torch.save(
                    {
                        "online": agent.online.state_dict(),
                        "target": agent.target.state_dict(),
                        "updates": agent.updates,
                        "episode": episode_index,
                    },
                    destination / "model.pt",
                )
            print(
                f"{spec['name']} seed {agent_seed} episode {episode_index} "
                f"success {stats.success_rate:.3f} loss {stats.mean_loss:.4f} "
                f"clip {row['grad_clip_fraction']:.2f}",
                flush=True,
            )
    _plot(rows, destination / "curves.png")
    heldout = evaluate(destination / "model.pt", spec["grad_clip"], spec["target_interval"])
    heldout["grad_clip_fraction"] = agent.grad_clips / agent.grad_steps if agent.grad_steps else 0.0
    heldout["grad_pre_mean"] = agent.grad_pre_sum / agent.grad_steps if agent.grad_steps else 0.0
    heldout["grad_post_mean"] = agent.grad_post_sum / agent.grad_steps if agent.grad_steps else 0.0
    heldout["train_success_last_100"] = sum(row["success_rate"] for row in rows[-100:]) / 100
    heldout["val_final"] = next(row["val_success"] for row in reversed(rows) if row["val_success"] is not None)
    (destination / "heldout.json").write_text(json.dumps(heldout, indent=2) + "\n")
    print(
        f"{spec['name']} held-out macro {heldout['macro']['success_rate']:.3f} "
        f"margin {heldout['margin_median']:.4f}",
        flush=True,
    )
    return destination


def _plot(rows: list[dict], path: Path) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(10, 7))
    axes[0, 0].plot([row["success_rate"] for row in rows])
    axes[0, 0].set_title("Training query success")
    val_x = [row["episode"] for row in rows if row["val_success"] is not None]
    val_y = [row["val_success"] for row in rows if row["val_success"] is not None]
    axes[0, 1].plot(val_x, val_y)
    axes[0, 1].set_title("Greedy validation success")
    axes[1, 0].plot([row["loss"] for row in rows])
    axes[1, 0].set_title("Mean Huber loss")
    axes[1, 1].plot([row["grad_clip_fraction"] for row in rows])
    axes[1, 1].set_title("Fraction of updates clipped")
    for axis in axes.ravel():
        axis.set_xlabel("episode")
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    args = sys.argv[1:]
    agent_seed = AGENT_SEED
    if args and args[0].startswith("seed="):
        agent_seed = int(args[0].split("=", 1)[1])
        args = args[1:]
    chosen = EXPERIMENTS
    if args:
        names = set(args)
        chosen = tuple(spec for spec in EXPERIMENTS if spec["name"] in names)
        if not chosen:
            raise SystemExit(f"unknown experiment {args}")
    for spec in chosen:
        train_one(spec, agent_seed)


if __name__ == "__main__":
    main()
