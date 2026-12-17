"""FIFO, LRU, and LFU choose different victims. Actions stay in range."""

from memrl_v2.bank import Observation, Slot
from memrl_v2.baselines import get_policy
from memrl_v2.config import RunConfig
from memrl_v2.utility import UtilityEstimator

import numpy as np


def _slot(record_id, t_from, last_accessed, usage, value="java"):
    return Slot(
        occupied=True,
        record_id=record_id,
        entity="user",
        attribute="language",
        value=value,
        kind="stable",
        t_from=t_from,
        noisy_importance=0.4,
        usage=usage,
        last_accessed=last_accessed,
    )


def _obs(slots):
    width = 19
    return Observation(
        step_type="fact",
        t=10,
        slots=tuple(slots),
        candidate_features=np.zeros(width, dtype=np.float32),
        item_features=np.zeros((len(slots), width), dtype=np.float32),
        pool=np.zeros(width, dtype=np.float32),
        summary=np.zeros(27, dtype=np.float32),
        occupancy=sum(slot.occupied for slot in slots),
    )


def test_cache_policies_fill_empty_slots_and_evict_differently():
    cfg = RunConfig(memory_capacity=3)
    partial = _obs([_slot(1, 1, 1, 0), Slot(), Slot()])
    assert get_policy("fifo", cfg, 0)(partial) == 2
    assert get_policy("none", cfg, 0)(partial) == 0

    full = _obs(
        [
            _slot(1, 5, 3, 2, "java"),
            _slot(2, 1, 9, 0, "python"),
            _slot(3, 8, 1, 5, "rust"),
        ]
    )
    assert get_policy("fifo", cfg, 0)(full) == 2
    assert get_policy("lru", cfg, 0)(full) == 3
    assert get_policy("lfu", cfg, 0)(full) == 2


def test_random_and_greedy_actions_are_legal():
    cfg = RunConfig(memory_capacity=3, max_steps=20)
    observation = _obs([_slot(1, 1, 1, 1), Slot(), Slot()])
    first = get_policy("random", cfg, seed=4)
    second = get_policy("random", cfg, seed=4)
    actions = [first(observation) for _ in range(20)]
    assert actions == [second(observation) for _ in range(20)]
    assert all(0 <= action <= 3 for action in actions)
    utility = UtilityEstimator.create_untrained(cfg)
    action = get_policy("greedy", cfg, 0, utility=utility)(observation)
    assert 0 <= action <= 3
