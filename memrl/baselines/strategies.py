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

from memrl.environment.info_stream_env import Action, InfoStreamEnv, StepType
from memrl.utils.config import EnvironmentConfig, RewardConfig


class BaseStrategy(ABC):
    """Abstract base for all memory strategies."""

    name: str = "base"
    eviction_policy: str = "weakest"
    is_unlimited: bool = False

    @abstractmethod
    def select_action(self, obs: dict[str, np.ndarray], info: dict[str, Any]) -> int:
        """Select an action given observation and info."""
        ...

    def reset_episode(self, seed: Optional[int] = None, env: Optional[InfoStreamEnv] = None) -> None:
        """Called before an episode begins with seed and environment."""
        pass


# ────────────────────────────────────────────────────────────────────
# 1. No Memory
# ────────────────────────────────────────────────────────────────────

class NoMemoryStrategy(BaseStrategy):
    """Never stores anything. Always ignores facts, retrieves nothing."""

    name = "no_memory"

    def select_action(self, obs: dict[str, np.ndarray], info: dict[str, Any]) -> int:
        step_type = StepType(int(obs["obs"][0] + 0.5))
        if step_type == StepType.FACT:
            return Action.IGNORE
        return Action.RETRIEVE_0


# ────────────────────────────────────────────────────────────────────
# 2. Store Everything (unlimited capacity)
# ────────────────────────────────────────────────────────────────────

class StoreEverythingStrategy(BaseStrategy):
    """Stores every fact with no capacity constraint. On query, retrieves 3.

    Serves as the unconstrained upper bound on recall, paying maximum
    storage cost for all occupied slots.
    """

    name = "store_everything"
    is_unlimited = True

    def select_action(self, obs: dict[str, np.ndarray], info: dict[str, Any]) -> int:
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

    def select_action(self, obs: dict[str, np.ndarray], info: dict[str, Any]) -> int:
        mask = obs["action_mask"]
        valid = [a for a in range(len(mask)) if mask[a] == 1]
        return self.rng.choice(valid) if valid else 0


# ────────────────────────────────────────────────────────────────────
# 4. Importance Threshold
# ────────────────────────────────────────────────────────────────────

class ImportanceThresholdStrategy(BaseStrategy):
    """Stores facts only when noisy_importance >= threshold.

    When full, replaces the weakest memory.
    """

    name = "importance_threshold"
    eviction_policy = "weakest"

    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold

    def select_action(self, obs: dict[str, np.ndarray], info: dict[str, Any]) -> int:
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

        if mask[Action.RETRIEVE_3]:
            return Action.RETRIEVE_3
        if mask[Action.RETRIEVE_1]:
            return Action.RETRIEVE_1
        return Action.RETRIEVE_0


# ────────────────────────────────────────────────────────────────────
# 5. FIFO (First In, First Out)
# ────────────────────────────────────────────────────────────────────

class FIFOStrategy(BaseStrategy):
    """Always stores. When full, evicts the oldest memory by insertion time."""

    name = "fifo"
    eviction_policy = "fifo"

    def select_action(self, obs: dict[str, np.ndarray], info: dict[str, Any]) -> int:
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
    """Always stores. When full, evicts the least recently accessed memory."""

    name = "lru"
    eviction_policy = "lru"

    def select_action(self, obs: dict[str, np.ndarray], info: dict[str, Any]) -> int:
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
    """Always stores. When full, evicts the least frequently queried memory."""

    name = "lfu"
    eviction_policy = "lfu"

    def select_action(self, obs: dict[str, np.ndarray], info: dict[str, Any]) -> int:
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
# 8. Oracle Upper Bound (Bélády's Optimal Algorithm)
# ────────────────────────────────────────────────────────────────────

class OracleStrategy(BaseStrategy):
    """Provable empirical upper bound with perfect foresight of future queries.

    Operates under the exact same memory capacity budget C as other policies.
    - Stores only facts that will be queried in the future before supersession.
    - Uses Bélády's MIN optimal replacement: evicts the memory whose next query
      is furthest in the future.
    - Selects minimal sufficient retrieval: k=0 if fact missing, k=1 if rank=0,
      k=3 if rank in {1, 2}.
    """

    name = "oracle"
    eviction_policy = "oracle"

    def __init__(self):
        self._future_queries: dict[int, list[int]] = {}  # fact_id -> list of future query step indices
        self._step = 0
        self._planned_replace_idx = 0
        self._env_ref: Optional[InfoStreamEnv] = None

    def reset_episode(self, seed: Optional[int] = None, env: Optional[InfoStreamEnv] = None) -> None:
        """Pre-simulate stream for this seed to extract future query timings."""
        self._step = 0
        self._future_queries = {}
        self._env_ref = env

        if seed is None or env is None:
            return

        # Pre-generate entire deterministic stream for this seed
        sim_env = InfoStreamEnv(env_config=env.env_config, reward_config=env.reward_config)
        sim_env.reset(seed=seed)

        for t in range(env.env_config.max_steps):
            st = sim_env._current_step_type
            item = sim_env._current_item
            if st == StepType.QUERY:
                for fid in item.required_fact_ids:
                    if fid not in self._future_queries:
                        self._future_queries[fid] = []
                    self._future_queries[fid].append(t)
            sim_env.step(Action.IGNORE if st == StepType.FACT else Action.RETRIEVE_0)

        # Wire up oracle eviction function to environment
        if env is not None:
            env._oracle_eviction_fn = lambda _env: self._planned_replace_idx

    def select_action(self, obs: dict[str, np.ndarray], info: dict[str, Any]) -> int:
        step_type = StepType(int(obs["obs"][0] + 0.5))
        mask = obs["action_mask"]
        current_step = info.get("step", self._step)
        self._step = current_step + 1

        if step_type == StepType.FACT:
            fact_id = info.get("fact_id", 0)
            # Find future queries for this fact at or after current step
            fq = [q for q in self._future_queries.get(fact_id, []) if q >= current_step]

            if not fq:
                # Never queried in the future! Storing only incurs storage penalty
                return Action.IGNORE

            if mask[Action.STORE]:
                return Action.STORE

            if mask[Action.REPLACE] and self._env_ref is not None:
                # Bélády MIN replacement: find memory with furthest next query
                stored = self._env_ref._memory
                furthest_step = -1
                best_idx = 0
                next_new = fq[0]

                for idx, mem in enumerate(stored):
                    mem_fid = mem["fact_id"]
                    mem_fq = [q for q in self._future_queries.get(mem_fid, []) if q >= current_step]
                    if not mem_fq:
                        # Never queried again! Immediate best eviction candidate
                        best_idx = idx
                        furthest_step = 999999
                        break
                    elif mem_fq[0] > furthest_step:
                        furthest_step = mem_fq[0]
                        best_idx = idx

                # Only replace if new fact is needed SOONER than the furthest held memory
                if next_new < furthest_step:
                    self._planned_replace_idx = best_idx
                    return Action.REPLACE
                else:
                    return Action.IGNORE

            return Action.IGNORE

        else:
            # Query step
            req_ids = set(info.get("required_fact_ids", []))
            stored_ids = {m["fact_id"] for m in self._env_ref._memory} if self._env_ref else set()

            if not (stored_ids & req_ids):
                # Target not in memory; any retrieval incurs token penalty without hit
                return Action.RETRIEVE_0

            # Target is in memory! Check ranked position
            ranked = self._env_ref._ranked_memories if self._env_ref else []
            if ranked:
                if ranked[0]["fact_id"] in req_ids:
                    return Action.RETRIEVE_1
                else:
                    return Action.RETRIEVE_3 if mask[Action.RETRIEVE_3] else Action.RETRIEVE_1

            return Action.RETRIEVE_1 if mask[Action.RETRIEVE_1] else Action.RETRIEVE_0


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
