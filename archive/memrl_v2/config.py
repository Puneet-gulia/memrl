"""Central configuration and disjoint seed ranges for MemRL 2.0."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path


SUITES = ("stationary", "rare_critical", "supersession", "shift")

# These blocks do not overlap. Training code refuses a seed from the wrong block.
DEV_SEEDS = range(0, 100)
PPO_TRAIN_SEEDS = range(1000, 2000)
UTILITY_TRAIN_SEEDS = range(2000, 5000)
UTILITY_VAL_SEEDS = range(5000, 5200)
RANKER_TRAIN_SEEDS = range(6000, 9000)
RANKER_VAL_SEEDS = range(9000, 9200)
TEST_SEEDS = range(50000, 50030)
SMOKE_SEEDS = (0, 1, 2)


def require_seeds(seeds: list[int], allowed: range, name: str) -> None:
    """Raise if any seed is outside the range reserved for this job."""
    bad = [int(seed) for seed in seeds if int(seed) not in allowed]
    if bad:
        raise ValueError(
            f"{name} seeds must lie in {allowed.start}..{allowed.stop - 1}, "
            f"got {bad[:8]}"
        )


def seed_list(allowed: range, limit: int | None) -> list[int]:
    """First ``limit`` seeds of a reserved range, or the whole range."""
    seeds = list(allowed)
    if limit is not None:
        if limit < 1:
            raise ValueError("limit must be positive")
        return seeds[:limit]
    return seeds


@dataclass
class RunConfig:
    """Every experiment reads sizes, seeds, and paths from this object."""

    memory_capacity: int = 8
    max_steps: int = 200
    context_budget: int = 2
    noise_level: float = 0.2
    fact_probability: float = 0.6
    topic_skew: float = 1.5
    # Probability of rewriting a critical kind as stable before it is stored.
    # Zero keeps the bit visible. Raise it to hide the rare-critical cue.
    kind_flip_prob: float = 0.0
    hidden_size: int = 64
    learning_rate: float = 1e-3
    utility_epochs: int = 5
    ranker_epochs: int = 5
    positive_sample_rate: float = 0.5
    global_seed: int = 0
    results_dir: str = "experiments/v2/results"
    utility_path: str = "experiments/v2/results/utility.pt"
    ranker_path: str = "experiments/v2/results/ranker.pt"
    # PPO. These match the approved training formulation and are not a sweep.
    ppo_lr: float = 3e-4
    ppo_epochs: int = 4
    ppo_minibatch: int = 256
    episodes_per_update: int = 8
    ppo_episode_budget: int = 1000
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    grad_clip: float = 0.5
    ppo_utility_path: str = "experiments/v2/results/ppo_utility.pt"
    ppo_plain_path: str = "experiments/v2/results/ppo_plain.pt"

    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "RunConfig":
        payload = json.loads(Path(path).read_text())
        known = {field for field in cls.__dataclass_fields__}
        return cls(**{key: value for key, value in payload.items() if key in known})
