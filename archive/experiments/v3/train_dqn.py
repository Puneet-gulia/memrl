"""Train candidate-relative Double DQN at C=4, K=2.

Training seeds are 1000–1999. Validation seeds are 5000–5007.
Test seeds 50000–50029 are refused. Phase 1 result files are not written.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from memrl_v2.config import SUITES, RunConfig
from memrl_v2.stream import generate_episode
from memrl_v3.dqn import DoubleDQN, Greedy
from memrl_v3.rollout import rollout

RESULTS = ROOT / "experiments" / "v3" / "results" / "phase2"
FORBIDDEN = range(50000, 50030)
TRAIN_SEEDS = range(1000, 2000)
VAL_SEEDS = list(range(5000, 5008))
CAPACITY = 4
LIMIT = 2
HORIZON = 200


def _refuse(seed: int) -> None:
    if seed in FORBIDDEN or seed not in TRAIN_SEEDS and seed not in VAL_SEEDS:
        raise RuntimeError(f"refusing seed {seed}")


def _validate(agent: DoubleDQN) -> float:
    frozen = Greedy(agent)
    scores = []
    for suite in SUITES:
        for seed in VAL_SEEDS:
            _refuse(seed)
            episode = generate_episode(RunConfig(), seed, suite)
            stats, _, _ = rollout(
                episode,
                frozen,
                capacity=CAPACITY,
                limit=LIMIT,
                horizon=HORIZON,
                explore=False,
            )
            scores.append(stats.success_rate)
    return sum(scores) / len(scores)


def _row(episode: int, suite: str, seed: int, agent: DoubleDQN, stats) -> dict:
    return {
        "episode": episode,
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
        "peak_occupancy": stats.peak_occupancy,
        "mean_occupancy": stats.mean_occupancy,
        "critical_retention": stats.critical_retention,
        "updates": agent.updates,
    }


def train(agent_seed: int, episodes: int, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    agent = DoubleDQN(seed=agent_seed)
    config = {
        "agent_seed": agent_seed,
        "episodes": episodes,
        "capacity": CAPACITY,
        "K": LIMIT,
        "gamma": agent.gamma,
        "hidden": 64,
        "lr": 1e-3,
        "batch_size": agent.batch_size,
        "replay_capacity": agent.replay.capacity,
        "target_interval": agent.target_interval,
        "grad_clip": agent.grad_clip,
        "epsilon": [agent.epsilon_start, agent.epsilon_end],
        "warmup": agent.warmup,
        "train_seeds": [TRAIN_SEEDS.start, TRAIN_SEEDS.stop - 1],
        "val_seeds": VAL_SEEDS,
        "test_seeds_used": False,
    }
    (destination / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    log_path = destination / "episodes.jsonl"
    rows: list[dict] = []
    with log_path.open("w") as handle:
        for episode_index in range(episodes):
            suite = SUITES[episode_index % len(SUITES)]
            seed = TRAIN_SEEDS.start + (episode_index % len(TRAIN_SEEDS))
            _refuse(seed)
            agent.set_epsilon(episode_index, episodes)
            episode = generate_episode(RunConfig(), seed, suite)
            stats, _, _ = rollout(
                episode,
                agent,
                capacity=CAPACITY,
                limit=LIMIT,
                horizon=HORIZON,
                explore=True,
            )
            row = _row(episode_index, suite, seed, agent, stats)
            if episode_index % 50 == 0 or episode_index == episodes - 1:
                row["val_success"] = _validate(agent)
            else:
                row["val_success"] = None
            rows.append(row)
            handle.write(json.dumps(row) + "\n")
            handle.flush()
            if episode_index % 200 == 0 or episode_index == episodes - 1:
                torch.save(
                    {
                        "online": agent.online.state_dict(),
                        "target": agent.target.state_dict(),
                        "optimizer": agent.optimizer.state_dict(),
                        "updates": agent.updates,
                        "episode": episode_index,
                    },
                    destination / "model.pt",
                )
            print(
                f"seed {agent_seed} episode {episode_index} "
                f"success {stats.success_rate:.3f} eps {agent.epsilon:.3f} "
                f"loss {stats.mean_loss:.4f}",
                flush=True,
            )
    _plot(rows, destination / "curves.png")


def _plot(rows: list[dict], path: Path) -> None:
    def series(name: str) -> list[float]:
        return [float(row[name]) for row in rows]

    figure, axes = plt.subplots(3, 2, figsize=(10, 9))
    axes[0, 0].plot(series("success_rate"))
    axes[0, 0].set_title("Training query success")
    val_x = [row["episode"] for row in rows if row["val_success"] is not None]
    val_y = [row["val_success"] for row in rows if row["val_success"] is not None]
    axes[0, 1].plot(val_x, val_y)
    axes[0, 1].set_title("Validation success")
    axes[1, 0].plot(series("epsilon"))
    axes[1, 0].set_title("Epsilon")
    decisions = [max(row["decisions"], 1) for row in rows]
    axes[1, 1].plot([row["rejects"] / count for row, count in zip(rows, decisions)], label="reject")
    axes[1, 1].plot([row["admits"] / count for row, count in zip(rows, decisions)], label="admit")
    axes[1, 1].plot(
        [row["replacements"] / count for row, count in zip(rows, decisions)],
        label="replace",
    )
    axes[1, 1].legend(fontsize=8)
    axes[1, 1].set_title("Action share")
    retention = [
        row["critical_retention"] if row["critical_retention"] is not None else float("nan")
        for row in rows
    ]
    axes[2, 0].plot(retention)
    axes[2, 0].set_title("Rare-critical query retention")
    axes[2, 1].plot(series("loss"))
    axes[2, 1].set_title("Mean Huber loss")
    for axis in axes.ravel():
        axis.set_xlabel("episode")
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)


def main() -> None:
    episodes = 1000
    if len(sys.argv) > 1:
        episodes = int(sys.argv[1])
    seeds = (0, 1, 2) if episodes >= 1000 else (0,)
    for agent_seed in seeds:
        folder = RESULTS / ("debug" if episodes < 1000 else f"seed_{agent_seed}")
        train(agent_seed, episodes, folder)


if __name__ == "__main__":
    main()
