"""Capacity, stable slot indices, and the online feature whitelist."""

from memrl_v2.bank import ONLINE_FIELDS, MemoryBank, Observation, QueryHistory, featurize, feature_dim
from memrl_v2.config import RunConfig
from memrl_v2.schema import Record


def _record(record_id: int, value: str, t_from: int) -> Record:
    return Record(
        record_id, "user", "language", value, "stable", t_from, 50, 0.4, None, value
    )


def test_ignore_fill_and_replace_do_not_reorder_other_slots():
    bank = MemoryBank(4)
    bank.apply(0, _record(1, "java", 0), 0)
    assert bank.occupancy() == 0
    bank.apply(3, _record(1, "java", 0), 0)
    assert bank.slots[2].record_id == 1
    assert bank.slots[0].occupied is False
    bank.apply(1, _record(2, "python", 3), 3)
    assert bank.slots[2].record_id == 1
    assert bank.slots[0].record_id == 2
    assert bank.occupancy() == 2
    bank.apply(3, _record(3, "rust", 4), 4)
    assert bank.slots[0].record_id == 2
    assert bank.slots[2].record_id == 3
    assert bank.occupancy() == 2


def test_online_names_exclude_future_labels_and_shapes_match():
    forbidden = ("query_id", "t_to", "future", "gold", "answers")
    for name in ONLINE_FIELDS:
        assert name not in {"u", "d"}
        for token in forbidden:
            assert token not in name
    cfg = RunConfig(memory_capacity=4, max_steps=20, context_budget=2)
    bank = MemoryBank(cfg.memory_capacity)
    bank.apply(1, _record(1, "java", 0), 0)
    items, candidate, pool, summary = featurize(
        bank, _record(2, "python", 5), 5, cfg.max_steps, QueryHistory(), cfg.memory_capacity, cfg.context_budget
    )
    assert items.shape == (4, feature_dim())
    assert candidate.shape == (feature_dim(),)
    assert pool.shape == (feature_dim(),)
    assert "catalog" not in Observation.__dataclass_fields__
    assert items[1, 0] == 1.0
    assert items[0, 0] == 0.0
