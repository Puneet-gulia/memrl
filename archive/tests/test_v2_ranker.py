"""The ranker abstains or returns the same ids for the same bank."""

from memrl_v2.bank import MemoryBank
from memrl_v2.config import RunConfig
from memrl_v2.ranker import RetrievalRanker
from memrl_v2.schema import Query, Record


def test_retrieve_is_deterministic_and_respects_k():
    cfg = RunConfig(memory_capacity=4, context_budget=2, max_steps=20)
    ranker = RetrievalRanker.create_untrained(cfg)
    ranker.threshold = 0.0
    records = [
        Record(1, "user", "city", "paris", "stable", 0, 20, 0.4, None, "paris"),
        Record(2, "user", "diet", "vegan", "stable", 1, 20, 0.4, None, "vegan"),
        Record(3, "user", "editor", "vim", "stable", 2, 20, 0.4, None, "vim"),
    ]
    bank = MemoryBank(4)
    for index, record in enumerate(records):
        bank.write(index, record, record.t_from)
    query = Query(1, "current", "user", "city", 5)
    first = ranker.retrieve(query, bank, records)
    second = ranker.retrieve(query, bank, records)
    assert first == second
    assert len(first) <= cfg.context_budget


def test_high_threshold_abstains():
    cfg = RunConfig(memory_capacity=2, context_budget=2, max_steps=10)
    ranker = RetrievalRanker.create_untrained(cfg)
    ranker.threshold = 1.1
    record = Record(1, "user", "city", "paris", "stable", 0, 10, 0.4, None, "paris")
    bank = MemoryBank(2)
    bank.write(0, record, 0)
    assert ranker.retrieve(Query(1, "current", "user", "city", 3), bank, [record]) == []


def test_short_fit_stays_inside_ranker_seeds(tmp_path):
    cfg = RunConfig(max_steps=20, ranker_epochs=1, results_dir=str(tmp_path))
    ranker = RetrievalRanker(cfg)
    history = ranker.fit([6000], [9000], ("stationary",), epochs=1)
    assert history
    assert ranker.train_seeds == [6000]
    assert 0.0 <= ranker.threshold < 1.0
    path = tmp_path / "ranker.pt"
    ranker.save(path)
    loaded = RetrievalRanker.load(path, cfg)
    assert loaded.threshold == ranker.threshold
    assert loaded.train_seeds == [6000]
