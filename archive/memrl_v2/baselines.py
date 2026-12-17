"""Retention baselines. Retrieval is not decided here."""

from __future__ import annotations

import random
from collections.abc import Callable

from memrl_v2.bank import Observation
from memrl_v2.config import RunConfig

METHODS = ("none", "random", "fifo", "lru", "lfu", "greedy")

Policy = Callable[[Observation], int]


def get_policy(
    name: str,
    cfg: RunConfig,
    seed: int,
    utility=None,
) -> Policy:
    if name not in METHODS:
        raise ValueError(f"unknown policy {name!r}")
    if name == "none":
        return lambda observation: 0
    if name == "random":
        rng = random.Random(f"random:{seed}")
        limit = cfg.memory_capacity + 1
        return lambda observation: rng.randrange(limit)
    if name == "fifo":
        return _always_store(_oldest)
    if name == "lru":
        return _always_store(_least_recent)
    if name == "lfu":
        return _always_store(_least_frequent)
    if utility is None:
        raise ValueError("greedy utility requires a utility estimator")
    from memrl_v2.utility import greedy_action

    return lambda observation: greedy_action(utility, observation)


def _always_store(victim_fn: Callable[[Observation], int]) -> Policy:
    def policy(observation: Observation) -> int:
        empty = [index for index, slot in enumerate(observation.slots) if not slot.occupied]
        if empty:
            return empty[0] + 1
        return victim_fn(observation) + 1

    return policy


def _oldest(observation: Observation) -> int:
    occupied = _occupied(observation)
    return min(occupied, key=lambda index: (observation.slots[index].t_from, index))


def _least_recent(observation: Observation) -> int:
    occupied = _occupied(observation)
    return min(
        occupied,
        key=lambda index: (
            observation.slots[index].last_accessed,
            observation.slots[index].t_from,
            index,
        ),
    )


def _least_frequent(observation: Observation) -> int:
    occupied = _occupied(observation)
    return min(
        occupied,
        key=lambda index: (
            observation.slots[index].usage,
            observation.slots[index].t_from,
            index,
        ),
    )


def _occupied(observation: Observation) -> list[int]:
    indices = [index for index, slot in enumerate(observation.slots) if slot.occupied]
    if not indices:
        raise RuntimeError("victim selection requires an occupied bank")
    return indices
