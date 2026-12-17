"""Fixed-capacity slots and the online feature whitelist.

Slot indices stay put. A write replaces that slot or fills it. Other slots
are not reordered. ``t_to``, future query ids, and utility labels are not
features.
"""

from __future__ import annotations

import hashlib
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from memrl_v2.config import RunConfig
from memrl_v2.schema import ATTRIBUTES, KINDS, Record

ONLINE_FIELDS = (
    "empty",
    "entity_unit",
    "attribute_unit",
    "value_unit",
    "kind_stable",
    "kind_transient",
    "kind_noise",
    "kind_redundant",
    "kind_update",
    "kind_critical",
    "noisy_importance",
    "age",
    "recency",
    "usage",
    "log_usage",
    "shares_key",
    "shares_triple",
    "is_older",
    "has_supersedes",
)

ATTRIBUTE_INDEX = {name: index for index, name in enumerate(ATTRIBUTES)}
KIND_INDEX = {name: index for index, name in enumerate(KINDS)}


def feature_dim() -> int:
    return len(ONLINE_FIELDS)


def summary_dim() -> int:
    return 3 + 3 * len(ATTRIBUTES)


def unit_hash(text: str) -> float:
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") / 4294967295


@dataclass
class Slot:
    occupied: bool = False
    record_id: int = -1
    entity: str = ""
    attribute: str = ""
    value: str = ""
    kind: str = ""
    t_from: int = 0
    noisy_importance: float = 0.0
    has_supersedes: bool = False
    usage: int = 0
    last_accessed: int = 0

    @property
    def key(self) -> tuple[str, str]:
        return (self.entity, self.attribute)

    @property
    def triple(self) -> tuple[str, str, str]:
        return (self.entity, self.attribute, self.value)


@dataclass
class Observation:
    """What a policy may see. The episode catalog is not on this object."""

    step_type: str
    t: int
    slots: tuple[Slot, ...]
    candidate_features: np.ndarray
    item_features: np.ndarray
    pool: np.ndarray
    summary: np.ndarray
    occupancy: int


@dataclass
class QueryHistory:
    recent: deque = field(default_factory=lambda: deque(maxlen=20))
    lifetime: np.ndarray = field(
        default_factory=lambda: np.zeros(len(ATTRIBUTES), dtype=np.float64)
    )

    def observe(self, attribute: str) -> None:
        index = ATTRIBUTE_INDEX.get(attribute)
        if index is None:
            return
        self.recent.append(index)
        self.lifetime[index] += 1.0


class MemoryBank:
    """Array of ``C`` slots. Index ``i`` is action ``i + 1``."""

    def __init__(self, capacity: int):
        if capacity < 1:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self.slots: list[Slot] = [Slot() for _ in range(capacity)]

    def reset(self) -> None:
        self.slots = [Slot() for _ in range(self.capacity)]

    def occupancy(self) -> int:
        return sum(1 for slot in self.slots if slot.occupied)

    def held_ids(self) -> set[int]:
        return {slot.record_id for slot in self.slots if slot.occupied}

    def write(self, slot_index: int, record: Record, t: int) -> None:
        if not 0 <= slot_index < self.capacity:
            raise IndexError(slot_index)
        self.slots[slot_index] = Slot(
            occupied=True,
            record_id=record.record_id,
            entity=record.entity,
            attribute=record.attribute,
            value=record.value,
            kind=record.kind,
            t_from=record.t_from,
            noisy_importance=record.noisy_importance,
            has_supersedes=record.supersedes is not None,
            usage=0,
            last_accessed=t,
        )

    def apply(self, action: int, record: Record, t: int) -> None:
        """Action 0 ignores. Action ``i + 1`` writes slot ``i``."""
        if action == 0:
            return
        self.write(action - 1, record, t)

    def mark_used(self, record_ids: list[int], t: int) -> None:
        wanted = set(record_ids)
        for slot in self.slots:
            if slot.occupied and slot.record_id in wanted:
                slot.usage += 1
                slot.last_accessed = t

    def first_empty(self) -> int | None:
        for index, slot in enumerate(self.slots):
            if not slot.occupied:
                return index
        return None

    def occupied_indices(self) -> list[int]:
        return [index for index, slot in enumerate(self.slots) if slot.occupied]


def featurize(
    bank: MemoryBank,
    candidate: Record | None,
    t: int,
    horizon: int,
    history: QueryHistory,
    capacity: int,
    context_budget: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return item matrix, candidate vector, pool, and summary.

    Relative flags compare each resident with the arriving candidate.
    Empty rows stay zero and are left out of the pool.
    """
    width = feature_dim()
    items = np.zeros((bank.capacity, width), dtype=np.float32)
    occupied_rows = []
    for index, slot in enumerate(bank.slots):
        if not slot.occupied:
            items[index, 0] = 1.0
            continue
        items[index] = _item_vector(slot, candidate, t, horizon, empty=False)
        newer_resident = any(
            other.occupied and other.key == slot.key and other.t_from > slot.t_from
            for other in bank.slots
        )
        if newer_resident:
            items[index, 17] = 1.0
        occupied_rows.append(items[index])
    if occupied_rows:
        pool = np.mean(occupied_rows, axis=0).astype(np.float32)
    else:
        pool = np.zeros(width, dtype=np.float32)
    if candidate is None:
        candidate_vector = np.zeros(width, dtype=np.float32)
        candidate_vector[0] = 1.0
    else:
        candidate_vector = _candidate_vector(candidate, bank, t, horizon)
    summary = _summary(bank, t, horizon, history, capacity, context_budget)
    return items, candidate_vector, pool, summary


def _item_vector(
    slot: Slot,
    candidate: Record | None,
    t: int,
    horizon: int,
    empty: bool,
) -> np.ndarray:
    vector = np.zeros(feature_dim(), dtype=np.float32)
    if empty or not slot.occupied:
        vector[0] = 1.0
        return vector
    vector[0] = 0.0
    vector[1] = unit_hash(slot.entity)
    vector[2] = _attribute_unit(slot.attribute)
    vector[3] = unit_hash(f"{slot.attribute}:{slot.value}")
    kind_at = KIND_INDEX.get(slot.kind)
    if kind_at is not None:
        vector[4 + kind_at] = 1.0
    vector[10] = np.float32(slot.noisy_importance)
    vector[11] = _unit_age(t, slot.t_from, horizon)
    vector[12] = 1.0 - _unit_age(t, slot.last_accessed, horizon)
    vector[13] = np.float32(slot.usage / max(1, t + 1))
    vector[14] = np.float32(np.log1p(slot.usage) / np.log1p(max(horizon, 1)))
    if candidate is not None:
        vector[15] = np.float32(slot.key == candidate.key)
        vector[16] = np.float32(
            (slot.entity, slot.attribute, slot.value)
            == (candidate.entity, candidate.attribute, candidate.value)
        )
        newer_candidate = candidate.key == slot.key and candidate.t_from > slot.t_from
        vector[17] = np.float32(newer_candidate)
    vector[18] = np.float32(slot.has_supersedes)
    return vector


def _candidate_vector(
    candidate: Record, bank: MemoryBank, t: int, horizon: int
) -> np.ndarray:
    vector = np.zeros(feature_dim(), dtype=np.float32)
    vector[1] = unit_hash(candidate.entity)
    vector[2] = _attribute_unit(candidate.attribute)
    vector[3] = unit_hash(f"{candidate.attribute}:{candidate.value}")
    kind_at = KIND_INDEX.get(candidate.kind)
    if kind_at is not None:
        vector[4 + kind_at] = 1.0
    vector[10] = np.float32(candidate.noisy_importance)
    vector[11] = _unit_age(t, candidate.t_from, horizon)
    vector[12] = 1.0
    vector[15] = np.float32(
        any(slot.occupied and slot.key == candidate.key for slot in bank.slots)
    )
    vector[16] = np.float32(
        any(
            slot.occupied
            and (slot.entity, slot.attribute, slot.value)
            == (candidate.entity, candidate.attribute, candidate.value)
            for slot in bank.slots
        )
    )
    vector[18] = np.float32(candidate.supersedes is not None)
    return vector


def _summary(
    bank: MemoryBank,
    t: int,
    horizon: int,
    history: QueryHistory,
    capacity: int,
    context_budget: int,
) -> np.ndarray:
    recent = np.zeros(len(ATTRIBUTES), dtype=np.float32)
    for index in history.recent:
        recent[index] += 1.0
    if recent.sum() > 0:
        recent /= recent.sum()
    lifetime = history.lifetime.astype(np.float32)
    if lifetime.sum() > 0:
        lifetime = lifetime / lifetime.sum()
    head = np.array(
        [
            bank.occupancy() / max(1, capacity),
            t / max(1, horizon),
            context_budget / max(1, capacity),
        ],
        dtype=np.float32,
    )
    return np.concatenate([head, recent, lifetime, recent - lifetime]).astype(np.float32)


def _attribute_unit(attribute: str) -> float:
    index = ATTRIBUTE_INDEX.get(attribute)
    if index is None or len(ATTRIBUTES) <= 1:
        return 0.0
    return float(index) / float(len(ATTRIBUTES) - 1)


def _unit_age(t: int, started: int, horizon: int) -> float:
    return float(np.clip((t - started) / max(1, horizon), 0.0, 1.0))
