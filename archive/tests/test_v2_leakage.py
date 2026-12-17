"""Seed walls and the online feature boundary."""

import inspect

from memrl_v2.bank import ONLINE_FIELDS, MemoryBank, QueryHistory, featurize
from memrl_v2.config import (
    DEV_SEEDS,
    RANKER_TRAIN_SEEDS,
    RANKER_VAL_SEEDS,
    TEST_SEEDS,
    UTILITY_TRAIN_SEEDS,
    UTILITY_VAL_SEEDS,
    RunConfig,
)
from memrl_v2.ranker import PAIR_FIELDS, RetrievalRanker
from memrl_v2.schema import Record
from memrl_v2.utility import UtilityEstimator


def test_seed_ranges_are_disjoint():
    blocks = [
        set(DEV_SEEDS),
        set(UTILITY_TRAIN_SEEDS),
        set(UTILITY_VAL_SEEDS),
        set(RANKER_TRAIN_SEEDS),
        set(RANKER_VAL_SEEDS),
        set(TEST_SEEDS),
    ]
    for index, left in enumerate(blocks):
        for right in blocks[index + 1 :]:
            assert left.isdisjoint(right)


def test_ranker_fit_rejects_dev_and_test_seeds():
    cfg = RunConfig(max_steps=10)
    ranker = RetrievalRanker(cfg)
    for seeds in ([0], [50000], [1000]):
        try:
            ranker.fit(seeds, [9000], ("stationary",), epochs=1)
        except ValueError:
            continue
        raise AssertionError(f"seed {seeds} should be rejected for ranker training")
    try:
        ranker.fit([6000], [0], ("stationary",), epochs=1)
    except ValueError:
        pass
    else:
        raise AssertionError("validation seed 0 should be rejected")


def test_predict_signature_has_no_episode_or_label_argument():
    params = set(inspect.signature(UtilityEstimator.predict).parameters)
    assert params.isdisjoint({"episode", "catalog", "queries", "labels", "u", "d"})
    for name in list(ONLINE_FIELDS) + list(PAIR_FIELDS):
        assert "query_id" not in name
        assert "t_to" not in name


def test_mutating_catalog_validity_does_not_change_features():
    cfg = RunConfig(memory_capacity=2, max_steps=20)
    bank = MemoryBank(2)
    record = Record(1, "user", "city", "paris", "stable", 0, 20, 0.5, None, "paris")
    bank.apply(1, record, 0)
    history = QueryHistory()
    before, _, _, _ = featurize(bank, None, 4, cfg.max_steps, history, 2, 2)
    record.t_to = 1
    after, _, _, _ = featurize(bank, None, 4, cfg.max_steps, history, 2, 2)
    assert (before == after).all()
