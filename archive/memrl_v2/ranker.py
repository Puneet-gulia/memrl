"""Shared retrieval ranker.

Training pairs come from the stream catalog. At decision time the ranker
scores only rows that are currently in the bank. One loaded instance is
passed into every baseline environment.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from memrl_v2.bank import KIND_INDEX, unit_hash
from memrl_v2.config import (
    RANKER_TRAIN_SEEDS,
    RANKER_VAL_SEEDS,
    RunConfig,
    require_seeds,
)
from memrl_v2.schema import KINDS, Query, Record, answers
from memrl_v2.stream import QueryEvent

PAIR_FIELDS = (
    "attribute_match",
    "query_current",
    "query_historical",
    "query_change",
    "kind_stable",
    "kind_transient",
    "kind_noise",
    "kind_redundant",
    "kind_update",
    "kind_critical",
    "value_unit",
    "t_from_norm",
    "t_query_norm",
    "t_ref_norm",
    "time_gap",
    "has_supersedes",
    "noisy_importance",
)


class _ScoreNet(nn.Module):
    def __init__(self, in_dim: int, hidden: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.net(inputs).squeeze(-1)


def pair_features(query: Query, record: Record, horizon: int) -> np.ndarray:
    """Features of the current query and one record. No other query ids."""
    vector = np.zeros(len(PAIR_FIELDS), dtype=np.float32)
    vector[0] = np.float32(query.attribute == record.attribute and query.entity == record.entity)
    kind_at = {"current": 1, "historical": 2, "change": 3}[query.kind]
    vector[kind_at] = 1.0
    record_kind = KIND_INDEX.get(record.kind)
    if record_kind is not None:
        vector[4 + record_kind] = 1.0
    vector[10] = np.float32(unit_hash(f"{record.attribute}:{record.value}"))
    vector[11] = np.float32(record.t_from / max(1, horizon))
    vector[12] = np.float32(query.t_query / max(1, horizon))
    ref = query.t_query if query.t_ref is None else query.t_ref
    vector[13] = np.float32(ref / max(1, horizon))
    vector[14] = np.float32(abs(record.t_from - ref) / max(1, horizon))
    vector[15] = np.float32(record.supersedes is not None)
    vector[16] = np.float32(record.noisy_importance)
    return vector


class RetrievalRanker:
    def __init__(self, cfg: RunConfig, model: _ScoreNet | None = None, threshold: float = 0.0):
        self.cfg = cfg
        self.in_dim = len(PAIR_FIELDS)
        self.model = model or _ScoreNet(self.in_dim, cfg.hidden_size)
        self.model.to(torch.device("cpu"))
        self.threshold = float(threshold)
        self.train_seeds: list[int] = []
        self.val_seeds: list[int] = []

    @classmethod
    def create_untrained(cls, cfg: RunConfig) -> "RetrievalRanker":
        ranker = cls(cfg, threshold=0.0)
        ranker.model.eval()
        return ranker

    def score(self, query: Query, record: Record) -> float:
        self.model.eval()
        vector = torch.from_numpy(pair_features(query, record, self.cfg.max_steps)).unsqueeze(0)
        with torch.no_grad():
            logit = self.model(vector)
        return float(torch.sigmoid(logit).item())

    def retrieve(self, query: Query, bank, catalog: list[Record]) -> list[int]:
        """Top-K occupied records, or nothing if the best score is below the threshold."""
        by_id = {record.record_id: record for record in catalog}
        scored: list[tuple[float, int]] = []
        for slot in bank.slots:
            if not slot.occupied or slot.record_id not in by_id:
                continue
            scored.append((self.score(query, by_id[slot.record_id]), slot.record_id))
        if not scored:
            return []
        scored.sort(key=lambda row: row[0], reverse=True)
        if scored[0][0] < self.threshold:
            return []
        return [record_id for _, record_id in scored[: self.cfg.context_budget]]

    def fit(
        self,
        train_seeds: list[int],
        val_seeds: list[int],
        suites: tuple[str, ...],
        epochs: int,
    ) -> list[float]:
        require_seeds(train_seeds, RANKER_TRAIN_SEEDS, "ranker train")
        require_seeds(val_seeds, RANKER_VAL_SEEDS, "ranker val")
        self.train_seeds = list(train_seeds)
        self.val_seeds = list(val_seeds)
        train_x, train_y = _pairs(self.cfg, train_seeds, suites)
        if len(train_y) == 0:
            raise ValueError("ranker fit received no pairs")
        device = torch.device("cpu")
        self.model.to(device)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.cfg.learning_rate)
        n_pos = float(train_y.sum())
        n_neg = float(len(train_y) - n_pos)
        # Almost every visible record is a negative. Weight the gold rows so
        # the approved BCE loss does not collapse to "score everything ~0.5".
        pos_weight = torch.tensor([n_neg / max(n_pos, 1.0)], device=device)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        features = torch.from_numpy(train_x).to(device)
        labels = torch.from_numpy(train_y).to(device)
        history: list[float] = []
        rng = np.random.default_rng(self.cfg.global_seed)
        batch_size = 256
        for _ in range(epochs):
            self.model.train()
            order = rng.permutation(len(train_y))
            total = 0.0
            seen = 0
            for start in range(0, len(order), batch_size):
                index = order[start : start + batch_size]
                optimizer.zero_grad()
                loss = loss_fn(self.model(features[index]), labels[index])
                loss.backward()
                optimizer.step()
                total += float(loss.item()) * len(index)
                seen += len(index)
            history.append(total / max(1, seen))
        self.threshold = _tune_threshold(self, val_seeds, suites)
        self.model.eval()
        return history

    def save(self, path: str | Path) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": self.model.state_dict(),
                "threshold": self.threshold,
                "in_dim": self.in_dim,
                "train_seeds": self.train_seeds,
                "val_seeds": self.val_seeds,
                "config": self.cfg.to_dict(),
            },
            destination,
        )

    @classmethod
    def load(cls, path: str | Path, cfg: RunConfig | None = None) -> "RetrievalRanker":
        payload = torch.load(path, map_location="cpu", weights_only=False)
        config = cfg or RunConfig(**{
            key: value
            for key, value in payload.get("config", {}).items()
            if key in RunConfig.__dataclass_fields__
        })
        ranker = cls(config, threshold=float(payload["threshold"]))
        if payload["in_dim"] != ranker.in_dim:
            raise ValueError("ranker checkpoint width does not match this code")
        ranker.model.load_state_dict(payload["state_dict"])
        ranker.train_seeds = list(payload.get("train_seeds", []))
        ranker.val_seeds = list(payload.get("val_seeds", []))
        ranker.model.eval()
        return ranker


def checkpoint_sha(path: str | Path) -> str:
    data = Path(path).read_bytes()
    return hashlib.sha256(data).hexdigest()[:16]


def _pairs(
    cfg: RunConfig, seeds: list[int], suites: tuple[str, ...]
) -> tuple[np.ndarray, np.ndarray]:
    from memrl_v2.stream import generate_episode

    rows: list[np.ndarray] = []
    labels: list[float] = []
    for suite in suites:
        for seed in seeds:
            episode = generate_episode(cfg, seed, suite)
            catalog = episode.records
            for event in episode.events:
                if not isinstance(event, QueryEvent):
                    continue
                needed = answers(event.query, catalog)
                visible = [record for record in catalog if record.t_from <= event.t]
                for record in visible:
                    rows.append(pair_features(event.query, record, cfg.max_steps))
                    labels.append(1.0 if record.record_id in needed else 0.0)
    if not rows:
        return np.zeros((0, len(PAIR_FIELDS)), dtype=np.float32), np.zeros(0, dtype=np.float32)
    return np.stack(rows).astype(np.float32), np.asarray(labels, dtype=np.float32)


def _tune_threshold(
    ranker: RetrievalRanker, val_seeds: list[int], suites: tuple[str, ...]
) -> float:
    """Pick the abstention threshold on validation episodes with an uncapped bank.

    Each visible record is scored once. The grid then only changes which of
    those scores are kept.
    """
    from memrl_v2.schema import is_correct
    from memrl_v2.stream import generate_episode

    queries: list[tuple[Query, list[Record], list[Record]]] = []
    for suite in suites:
        for seed in val_seeds:
            episode = generate_episode(ranker.cfg, seed, suite)
            for event in episode.events:
                if not isinstance(event, QueryEvent):
                    continue
                visible = [
                    record for record in episode.records if record.t_from <= event.t
                ]
                queries.append((event.query, visible, episode.records))
    if not queries:
        return 0.0
    scored: list[list[tuple[float, int]]] = []
    ranker.model.eval()
    for query, visible, _catalog in queries:
        if not visible:
            scored.append([])
            continue
        matrix = np.stack(
            [pair_features(query, record, ranker.cfg.max_steps) for record in visible]
        )
        with torch.no_grad():
            logits = ranker.model(torch.from_numpy(matrix))
            probs = torch.sigmoid(logits).detach().cpu().numpy()
        pairs = sorted(
            (
                (float(prob), record.record_id)
                for prob, record in zip(probs, visible)
            ),
            key=lambda row: row[0],
            reverse=True,
        )
        scored.append(pairs)
    best_threshold = 0.0
    best_success = -1.0
    budget = ranker.cfg.context_budget
    for step in range(0, 20):
        threshold = step / 20
        hits = 0
        for index, (query, _visible, catalog) in enumerate(queries):
            pairs = scored[index]
            if not pairs or pairs[0][0] < threshold:
                chosen: list[int] = []
            else:
                chosen = [record_id for _, record_id in pairs[:budget]]
            hits += int(is_correct(query, chosen, catalog))
        success = hits / len(queries)
        if success > best_success:
            best_success = success
            best_threshold = threshold
    return best_threshold
