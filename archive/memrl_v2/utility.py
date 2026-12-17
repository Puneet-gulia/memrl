"""Offline utility labels and a frozen estimator.

Labels are computed from the structured catalog. ``predict`` accepts only
feature arrays. Future query ids and gold labels are not arguments.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from memrl_v2.bank import feature_dim, summary_dim
from memrl_v2.config import RunConfig
from memrl_v2.schema import Query, QueryEvent, Record


class _MLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.net(inputs)


def utility_targets(
    record: Record,
    queries: list[Query],
    catalog: list[Record],
    horizon: int,
) -> tuple[float, float]:
    """Remaining answering queries, and delay until the next one.

    A record receives credit for a query only when ``answers`` includes it
    at that query's timestamp. Both endpoints of a change query receive
    credit. A superseded record does not receive credit for a later
    current-value query.
    """
    from memrl_v2.schema import answers

    times = [
        query.t_query
        for query in queries
        if query.t_query > record.t_from and record.record_id in answers(query, catalog)
    ]
    if not times:
        return 0.0, float(horizon)
    return float(len(times)), float(min(times) - record.t_from)


def episode_queries(episode) -> list[Query]:
    return [event.query for event in episode.events if isinstance(event, QueryEvent)]


class UtilityEstimator:
    """Two-output MLP. Outputs are remaining uses and delay over the horizon."""

    def __init__(self, cfg: RunConfig, model: _MLP | None = None):
        self.cfg = cfg
        self.in_dim = feature_dim() * 2 + summary_dim()
        self.model = model or _MLP(self.in_dim, cfg.hidden_size, 2)
        self.model.to(torch.device("cpu"))
        self.train_seeds: list[int] = []
        self.val_seeds: list[int] = []

    @classmethod
    def create_untrained(cls, cfg: RunConfig) -> "UtilityEstimator":
        estimator = cls(cfg)
        estimator.model.eval()
        return estimator

    def predict(
        self,
        item_features: np.ndarray,
        pool: np.ndarray,
        summary: np.ndarray,
    ) -> tuple[float, float]:
        """Map online features to ``(u_hat, d_hat)``. No episode argument."""
        self.model.eval()
        vector = np.concatenate(
            [np.asarray(item_features, dtype=np.float32),
             np.asarray(pool, dtype=np.float32),
             np.asarray(summary, dtype=np.float32)]
        )
        if vector.shape != (self.in_dim,):
            raise ValueError(f"expected {(self.in_dim,)}, got {vector.shape}")
        with torch.no_grad():
            raw = self.model(torch.from_numpy(vector).unsqueeze(0)).squeeze(0)
        u_hat = float(raw[0].item())
        d_hat = float(np.clip(raw[1].item(), 0.0, 1.0) * self.cfg.max_steps)
        return u_hat, d_hat

    def fit(
        self,
        train_examples: list[tuple[np.ndarray, float, float]],
        val_examples: list[tuple[np.ndarray, float, float]],
        epochs: int,
    ) -> list[float]:
        if not train_examples:
            raise ValueError("utility fit received no training examples")
        self.train_seeds = []
        device = torch.device("cpu")
        self.model.to(device)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.cfg.learning_rate)
        loss_fn = nn.MSELoss()
        history: list[float] = []
        best_state = None
        best_val = float("inf")
        positives = [row for row in train_examples if row[1] > 0]
        rng = np.random.default_rng(self.cfg.global_seed)
        batch_size = 256
        for _ in range(epochs):
            self.model.train()
            order = _balanced_order(train_examples, positives, self.cfg.positive_sample_rate)
            rng.shuffle(order)
            total = 0.0
            seen = 0
            for start in range(0, len(order), batch_size):
                batch = [train_examples[index] for index in order[start : start + batch_size]]
                features = torch.from_numpy(np.stack([row[0] for row in batch])).to(device)
                target = torch.tensor(
                    [[row[1], row[2] / max(1, self.cfg.max_steps)] for row in batch],
                    dtype=torch.float32,
                    device=device,
                )
                optimizer.zero_grad()
                loss = loss_fn(self.model(features), target)
                loss.backward()
                optimizer.step()
                total += float(loss.item()) * len(batch)
                seen += len(batch)
            history.append(total / max(1, seen))
            if val_examples:
                val_loss = self._mse(val_examples)
                if val_loss < best_val:
                    best_val = val_loss
                    best_state = {key: value.detach().cpu().clone() for key, value in self.model.state_dict().items()}
        if best_state is not None:
            self.model.load_state_dict(best_state)
        self.model.eval()
        return history

    def _mse(self, examples: list[tuple[np.ndarray, float, float]]) -> float:
        self.model.eval()
        features = torch.from_numpy(np.stack([row[0] for row in examples]))
        target = torch.tensor(
            [[row[1], row[2] / max(1, self.cfg.max_steps)] for row in examples],
            dtype=torch.float32,
        )
        with torch.no_grad():
            loss = nn.functional.mse_loss(self.model(features), target)
        return float(loss.item())

    def save(self, path: str | Path) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": self.model.state_dict(),
                "in_dim": self.in_dim,
                "hidden_size": self.cfg.hidden_size,
                "max_steps": self.cfg.max_steps,
                "train_seeds": self.train_seeds,
                "val_seeds": self.val_seeds,
                "config": self.cfg.to_dict(),
            },
            destination,
        )

    @classmethod
    def load(cls, path: str | Path, cfg: RunConfig | None = None) -> "UtilityEstimator":
        payload = torch.load(path, map_location="cpu", weights_only=False)
        config = cfg or RunConfig(**{
            key: value
            for key, value in payload.get("config", {}).items()
            if key in RunConfig.__dataclass_fields__
        })
        estimator = cls(config)
        if payload["in_dim"] != estimator.in_dim:
            raise ValueError("utility checkpoint feature width does not match this code")
        estimator.model.load_state_dict(payload["state_dict"])
        estimator.train_seeds = list(payload.get("train_seeds", []))
        estimator.val_seeds = list(payload.get("val_seeds", []))
        estimator.model.eval()
        return estimator


def _balanced_order(
    examples: list[tuple[np.ndarray, float, float]],
    positives: list[tuple[np.ndarray, float, float]],
    rate: float,
) -> list[int]:
    """Index list that keeps about ``rate`` of the drawn rows positive."""
    if not positives or rate <= 0:
        return list(range(len(examples)))
    count = len(examples)
    n_pos = int(round(rate * count))
    rng = np.random.default_rng(0)
    pos_index = [index for index, row in enumerate(examples) if row[1] > 0]
    neg_index = [index for index, row in enumerate(examples) if row[1] <= 0]
    if not neg_index:
        return list(range(count))
    chosen_pos = rng.choice(pos_index, size=n_pos, replace=True)
    chosen_neg = rng.choice(neg_index, size=count - n_pos, replace=True)
    order = np.concatenate([chosen_pos, chosen_neg])
    rng.shuffle(order)
    return [int(index) for index in order]


def pack_example(
    item_features: np.ndarray, pool: np.ndarray, summary: np.ndarray
) -> np.ndarray:
    return np.concatenate(
        [
            np.asarray(item_features, dtype=np.float32),
            np.asarray(pool, dtype=np.float32),
            np.asarray(summary, dtype=np.float32),
        ]
    )


def greedy_action(estimator: UtilityEstimator, observation) -> int:
    """Fill an empty slot when the arrival looks useful, else replace the worst."""
    u_candidate, d_candidate = estimator.predict(
        observation.candidate_features, observation.pool, observation.summary
    )
    empty = [index for index, slot in enumerate(observation.slots) if not slot.occupied]
    if empty and u_candidate > 0.0:
        return empty[0] + 1
    occupied = [index for index, slot in enumerate(observation.slots) if slot.occupied]
    if not occupied:
        return 0
    scored = []
    for index in occupied:
        u_slot, d_slot = estimator.predict(
            observation.item_features[index], observation.pool, observation.summary
        )
        scored.append((u_slot, d_slot, index))
    victim_u, victim_d, victim = min(scored, key=lambda row: (row[0], row[1], row[2]))
    better = u_candidate > victim_u or (
        u_candidate == victim_u and d_candidate < victim_d
    )
    if better:
        return victim + 1
    return 0
