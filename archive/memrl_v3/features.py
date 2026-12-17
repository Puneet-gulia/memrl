"""Online features for one admission decision.

Every value is known when the candidate is offered. Slot index is not a
feature. Interval end times that have not yet been observed are not features.
Query histograms contain only queries already answered.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from memrl_v2.schema import ATTRIBUTES
from memrl_v3.store import TemporalStore
from memrl_v3.world import Version, WorldLog

HASH_BITS = 8
RECENT_QUERIES = 16
ATTR_DIM = len(ATTRIBUTES)

# Victim block: role, version description, relation to the candidate.
ROLE_DIM = 3
VERSION_TAIL = 9
VERSION_DIM = ATTR_DIM + 1 + HASH_BITS + VERSION_TAIL
RELATION_DIM = 2
VICTIM_DIM = ROLE_DIM + VERSION_DIM + RELATION_DIM
# Candidate block: version description plus whether this offer is a readmission.
CANDIDATE_DIM = VERSION_DIM + 1
# Occupancy, progress, K, recent mix, lifetime mix, and their difference.
GLOBAL_DIM = 3 + ATTR_DIM * 3
FEATURE_DIM = VICTIM_DIM + CANDIDATE_DIM + GLOBAL_DIM


def stable_hash_bits(text: str, n_bits: int = HASH_BITS) -> np.ndarray:
    """Deterministic bits from FNV-1a. Process hash() is not stable."""
    digest = 2166136261
    for byte in text.encode("utf-8"):
        digest ^= byte
        digest = (digest * 16777619) & 0xFFFFFFFF
    bits = np.zeros(n_bits, dtype=np.float32)
    for index in range(n_bits):
        bits[index] = float((digest >> index) & 1)
    return bits


class QueryMix:
    """Attribute mix of queries observed so far. Future queries are not added."""

    def __init__(self) -> None:
        self.lifetime = np.zeros(ATTR_DIM, dtype=np.float64)
        self.recent: list[int] = []

    def observe(self, attribute: str) -> None:
        index = _attribute_index(attribute)
        if index is None:
            return
        self.lifetime[index] += 1.0
        self.recent.append(index)
        if len(self.recent) > RECENT_QUERIES:
            self.recent.pop(0)

    def vectors(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        recent = np.zeros(ATTR_DIM, dtype=np.float32)
        for index in self.recent:
            recent[index] += 1.0
        if recent.sum() > 0:
            recent /= recent.sum()
        lifetime = self.lifetime.astype(np.float32)
        if lifetime.sum() > 0:
            lifetime /= lifetime.sum()
        return recent, lifetime, recent - lifetime


@dataclass(frozen=True)
class ActionSet:
    """Legal actions at one decision, in a fixed feature order."""

    labels: tuple[str, ...]
    version_ids: tuple[int | None, ...]
    features: np.ndarray
    mask: np.ndarray

    def __post_init__(self) -> None:
        if self.features.shape != (len(self.labels), FEATURE_DIM):
            raise RuntimeError("action features do not match the legal action list")
        if self.mask.shape != (len(self.labels),) or not np.all(self.mask):
            raise RuntimeError("constructed action sets contain only legal rows")


def build_actions(
    world: WorldLog,
    store: TemporalStore,
    candidate: Version,
    queries: QueryMix,
    t: int,
    horizon: int,
    capacity: int,
    limit: int,
    residents: list[Version] | None = None,
) -> ActionSet:
    """Reject, plus either the free seat or one row per resident.

    ``residents`` overrides store order so tests can check permutation.
    The candidate is never one of those residents.
    """
    if capacity < 1:
        raise ValueError("capacity must be positive")
    held = store.versions() if residents is None else list(residents)
    if any(version.version_id == candidate.version_id for version in held):
        raise RuntimeError("candidate cannot be offered as its own victim")
    if residents is None and len(held) != len(store):
        raise RuntimeError("resident list does not match the store")
    candidate_block = _candidate_block(candidate, world, store, t, horizon)
    global_block = _global_block(store, queries, t, horizon, capacity, limit)
    rows: list[np.ndarray] = []
    labels: list[str] = []
    ids: list[int | None] = []
    rows.append(np.concatenate([_role(0), np.zeros(VERSION_DIM + RELATION_DIM, dtype=np.float32), candidate_block, global_block]))
    labels.append("reject")
    ids.append(None)
    room = len(held) < capacity
    if room:
        rows.append(
            np.concatenate(
                [_role(1), np.zeros(VERSION_DIM + RELATION_DIM, dtype=np.float32), candidate_block, global_block]
            )
        )
        labels.append("admit")
        ids.append(None)
    else:
        for resident in held:
            rows.append(
                np.concatenate(
                    [
                        _role(2),
                        _version_block(resident, world, store, t, horizon),
                        _relation(resident, candidate),
                        candidate_block,
                        global_block,
                    ]
                )
            )
            labels.append(f"replace:{resident.version_id}")
            ids.append(resident.version_id)
    features = np.stack(rows).astype(np.float32)
    return ActionSet(
        labels=tuple(labels),
        version_ids=tuple(ids),
        features=features,
        mask=np.ones(len(labels), dtype=bool),
    )


def masked_argmax(values: np.ndarray, mask: np.ndarray) -> int:
    """Index of the best legal value. Illegal rows cannot win."""
    if values.shape != mask.shape:
        raise ValueError("mask and values must have the same shape")
    if not np.any(mask):
        raise RuntimeError("no legal action")
    hidden = np.where(mask, values, -np.inf)
    return int(np.argmax(hidden))


def _role(index: int) -> np.ndarray:
    role = np.zeros(ROLE_DIM, dtype=np.float32)
    role[index] = 1.0
    return role


def _candidate_block(
    candidate: Version,
    world: WorldLog,
    store: TemporalStore,
    t: int,
    horizon: int,
) -> np.ndarray:
    readmission = np.array([1.0 if candidate.confirmations > 1 else 0.0], dtype=np.float32)
    return np.concatenate([_version_block(candidate, world, store, t, horizon), readmission])


def _version_block(
    version: Version,
    world: WorldLog,
    store: TemporalStore,
    t: int,
    horizon: int,
) -> np.ndarray:
    attributes = np.zeros(ATTR_DIM, dtype=np.float32)
    index = _attribute_index(version.attribute)
    noise = 1.0 if index is None else 0.0
    if index is not None:
        attributes[index] = 1.0
    scale = float(max(horizon, 1))
    age = _unit(t - version.t_from, scale)
    recency = _unit(t - version.last_access, scale)
    usage = float(version.usage) / float(max(t + 1, 1))
    log_usage = float(np.log1p(version.usage) / np.log1p(scale))
    confirmations = float(np.log1p(version.confirmations) / np.log1p(scale))
    confirm_age = _unit(t - version.last_confirmed, scale)
    return np.concatenate(
        [
            attributes,
            np.array([noise], dtype=np.float32),
            stable_hash_bits(f"{version.attribute}:{version.value}"),
            np.array(
                [
                    1.0 if version.open else 0.0,
                    age,
                    recency,
                    usage,
                    log_usage,
                    confirmations,
                    confirm_age,
                    1.0 if version.supersedes is not None else 0.0,
                    _partner_resident(version, world, store),
                ],
                dtype=np.float32,
            ),
        ]
    )


def _relation(resident: Version, candidate: Version) -> np.ndarray:
    return np.array(
        [
            1.0 if resident.key == candidate.key else 0.0,
            1.0 if resident.value == candidate.value and resident.key == candidate.key else 0.0,
        ],
        dtype=np.float32,
    )


def _global_block(
    store: TemporalStore,
    queries: QueryMix,
    t: int,
    horizon: int,
    capacity: int,
    limit: int,
) -> np.ndarray:
    recent, lifetime, difference = queries.vectors()
    head = np.array(
        [
            len(store) / float(capacity),
            t / float(max(horizon, 1)),
            limit / 4.0,
        ],
        dtype=np.float32,
    )
    return np.concatenate([head, recent, lifetime, difference])


def _partner_resident(version: Version, world: WorldLog, store: TemporalStore) -> float:
    """1 when the other endpoint of an already observed supersession is stored."""
    if version.supersedes is not None and store.contains(version.supersedes):
        return 1.0
    for resident in store.versions():
        if resident.supersedes == version.version_id:
            return 1.0
    for item in world.chains.get(version.key, []):
        if item.supersedes == version.version_id and store.contains(item.version_id):
            return 1.0
    return 0.0


def _attribute_index(attribute: str) -> int | None:
    try:
        return ATTRIBUTES.index(attribute)
    except ValueError:
        return None


def _unit(delta: int, scale: float) -> float:
    return float(np.clip(delta / scale, 0.0, 1.0))
