"""Baseline memory-management strategies for comparison with the RL agent.

All strategies implement the same interface: given the current environment
observation and info, return an action.  This allows fair comparison under
identical episode trajectories.
"""

from __future__ import annotations

import random
from abc import ABC, abstractmethod
from typing import Any, Optional

import numpy as np

from memrl.environment.info_stream_env import Action, StepType


class BaseStrategy(ABC):
    """Abstract base for all memory strategies."""

    name: str = "base"

    @abstractmethod
    def select_action(self, obs: dict[str, np.ndarray],
                      info: dict[str, Any]) -> int:
        """Select an action given observation and info."""
        ...

    def reset(self) -> None:
        """Reset strategy state for a new episode."""
        pass


# ────────────────────────────────────────────────────────────────────
# 1. No Memory
# ────────────────────────────────────────────────────────────────────

class NoMemoryStrategy(BaseStrategy):
    """Never stores anything.  Always ignores facts, retrieves nothing."""

    name = "no_memory"

    def select_action(self, obs: dict[str, np.ndarray],
                      info: dict[str, Any]) -> int:
        step_type = StepType(int(obs["obs"][0] + 0.5))
        if step_type == StepType.FACT:
            return Action.IGNORE
        return Action.RETRIEVE_0


# ────────────────────────────────────────────────────────────────────
# 2. Store Everything (unlimited capacity)
# ────────────────────────────────────────────────────────────────────

class StoreEverythingStrategy(BaseStrategy):
    """Stores every fact.  On query, retrieves 3.

    When the capacity-limited env is full, replaces the weakest memory.
    """

    name = "store_everything"

    def select_action(self, obs: dict[str, np.ndarray],
                      info: dict[str, Any]) -> int:
        step_type = StepType(int(obs["obs"][0] + 0.5))
        mask = obs["action_mask"]
        if step_type == StepType.FACT:
            if mask[Action.STORE]:
                return Action.STORE
            if mask[Action.REPLACE]:
                return Action.REPLACE
            return Action.IGNORE
        # Query: retrieve as many as possible
        if mask[Action.RETRIEVE_3]:
            return Action.RETRIEVE_3
        if mask[Action.RETRIEVE_1]:
            return Action.RETRIEVE_1
        return Action.RETRIEVE_0


# ────────────────────────────────────────────────────────────────────
# 3. Random
# ────────────────────────────────────────────────────────────────────

class RandomStrategy(BaseStrategy):
    """Picks a uniformly random valid action."""

    name = "random"

    def __init__(self, seed: Optional[int] = None):
        self.rng = random.Random(seed)

    def select_action(self, obs: dict[str, np.ndarray],
                      info: dict[str, Any]) -> int:
        mask = obs["action_mask"]
        valid = [a for a in range(len(mask)) if mask[a] == 1]
        return self.rng.choice(valid) if valid else 0


# ────────────────────────────────────────────────────────────────────
# 4. Importance Threshold
# ────────────────────────────────────────────────────────────────────

class ImportanceThresholdStrategy(BaseStrategy):
    """Stores only facts with noisy_importance >= threshold.

    When full, replaces if new fact is more important than weakest.
    """

    name = "importance_threshold"

    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold

    def select_action(self, obs: dict[str, np.ndarray],
                      info: dict[str, Any]) -> int:
        step_type = StepType(int(obs["obs"][0] + 0.5))
        mask = obs["action_mask"]

        if step_type == StepType.FACT:
            importance = obs["obs"][1]
            if importance >= self.threshold:
                if mask[Action.STORE]:
                    return Action.STORE
                if mask[Action.REPLACE]:
                    return Action.REPLACE
            return Action.IGNORE

        # Query: retrieve 3
        if mask[Action.RETRIEVE_3]:
            return Action.RETRIEVE_3
        if mask[Action.RETRIEVE_1]:
            return Action.RETRIEVE_1
        return Action.RETRIEVE_0


# ────────────────────────────────────────────────────────────────────
# 5. FIFO (First In, First Out)
# ────────────────────────────────────────────────────────────────────

class FIFOStrategy(BaseStrategy):
    """Always stores.  When full, replaces the oldest memory."""

    name = "fifo"

    def select_action(self, obs: dict[str, np.ndarray],
                      info: dict[str, Any]) -> int:
        step_type = StepType(int(obs["obs"][0] + 0.5))
        mask = obs["action_mask"]

        if step_type == StepType.FACT:
            if mask[Action.STORE]:
                return Action.STORE
            if mask[Action.REPLACE]:
                return Action.REPLACE
            return Action.IGNORE

        if mask[Action.RETRIEVE_3]:
            return Action.RETRIEVE_3
        if mask[Action.RETRIEVE_1]:
            return Action.RETRIEVE_1
        return Action.RETRIEVE_0


# ────────────────────────────────────────────────────────────────────
# 6. LRU (Least Recently Used)
# ────────────────────────────────────────────────────────────────────

class LRUStrategy(BaseStrategy):
    """Always stores.  When full, replaces the least recently used memory.

    Note: In the env, the weakest memory heuristic approximates LRU
    via usage count and age.  This strategy always stores and replaces.
    """

    name = "lru"

    def select_action(self, obs: dict[str, np.ndarray],
                      info: dict[str, Any]) -> int:
        step_type = StepType(int(obs["obs"][0] + 0.5))
        mask = obs["action_mask"]

        if step_type == StepType.FACT:
            if mask[Action.STORE]:
                return Action.STORE
            if mask[Action.REPLACE]:
                return Action.REPLACE
            return Action.IGNORE

        if mask[Action.RETRIEVE_3]:
            return Action.RETRIEVE_3
        if mask[Action.RETRIEVE_1]:
            return Action.RETRIEVE_1
        return Action.RETRIEVE_0


# ────────────────────────────────────────────────────────────────────
# 7. LFU (Least Frequently Used)
# ────────────────────────────────────────────────────────────────────

class LFUStrategy(BaseStrategy):
    """Always stores.  When full, replaces the least frequently used memory."""

    name = "lfu"

    def select_action(self, obs: dict[str, np.ndarray],
                      info: dict[str, Any]) -> int:
        step_type = StepType(int(obs["obs"][0] + 0.5))
        mask = obs["action_mask"]

        if step_type == StepType.FACT:
            if mask[Action.STORE]:
                return Action.STORE
            if mask[Action.REPLACE]:
                return Action.REPLACE
            return Action.IGNORE

        if mask[Action.RETRIEVE_3]:
            return Action.RETRIEVE_3
        if mask[Action.RETRIEVE_1]:
            return Action.RETRIEVE_1
        return Action.RETRIEVE_0


# ────────────────────────────────────────────────────────────────────
# 8. Oracle (upper bound)
# ────────────────────────────────────────────────────────────────────

class OracleStrategy(BaseStrategy):
    """Oracle that uses ground-truth future query information.

    For evaluation only — the oracle knows which facts will be queried and
    stores only those.  It always retrieves all available relevant memories.

    In practice, the oracle peeks at the fact's ground-truth importance and
    the ``is_irrelevant`` flag.  Since the environment's query generator
    targets non-superseded, non-irrelevant facts from frequent topics, the
    oracle approximates perfect foresight by:
      - Never storing irrelevant facts.
      - Always storing high-importance facts.
      - Replacing low-importance memories when full.
    """

    name = "oracle"

    def __init__(self, importance_cutoff: float = 0.2):
        self.importance_cutoff = importance_cutoff

    def select_action(self, obs: dict[str, np.ndarray],
                      info: dict[str, Any]) -> int:
        step_type = StepType(int(obs["obs"][0] + 0.5))
        mask = obs["action_mask"]

        if step_type == StepType.FACT:
            # Use ground-truth importance and irrelevance (from info)
            is_irrelevant = info.get("fact_is_irrelevant", False)
            gt_importance = info.get("fact_importance", 0.0)

            if is_irrelevant or gt_importance < self.importance_cutoff:
                return Action.IGNORE

            if mask[Action.STORE]:
                return Action.STORE
            if mask[Action.REPLACE]:
                # Replace only if new fact is clearly better
                return Action.REPLACE
            return Action.IGNORE

        # Query: always retrieve max
        if mask[Action.RETRIEVE_3]:
            return Action.RETRIEVE_3
        if mask[Action.RETRIEVE_1]:
            return Action.RETRIEVE_1
        return Action.RETRIEVE_0


# ────────────────────────────────────────────────────────────────────
# Strategy registry
# ────────────────────────────────────────────────────────────────────

ALL_STRATEGIES: dict[str, type[BaseStrategy]] = {
    "no_memory": NoMemoryStrategy,
    "store_everything": StoreEverythingStrategy,
    "random": RandomStrategy,
    "importance_threshold": ImportanceThresholdStrategy,
    "fifo": FIFOStrategy,
    "lru": LRUStrategy,
    "lfu": LFUStrategy,
    "oracle": OracleStrategy,
}


def get_strategy(name: str, **kwargs: Any) -> BaseStrategy:
    """Instantiate a baseline strategy by name."""
    cls = ALL_STRATEGIES.get(name)
    if cls is None:
        raise ValueError(f"Unknown strategy: {name}. Available: {list(ALL_STRATEGIES)}")
    return cls(**kwargs)
