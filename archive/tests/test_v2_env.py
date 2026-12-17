"""Shared environment: one ranker, fact reward 0, change queries need both ends."""

from memrl_v2.baselines import METHODS, get_policy
from memrl_v2.config import RunConfig
from memrl_v2.env import MemoryEnv, run_episode
from memrl_v2.ranker import RetrievalRanker
from memrl_v2.schema import FactEvent, Query, QueryEvent, Record, is_correct
from memrl_v2.stream import Episode
from memrl_v2.utility import UtilityEstimator


class _ScriptedRanker:
    def __init__(self, ids):
        self.ids = list(ids)
        self.calls = 0

    def retrieve(self, query, bank, catalog):
        self.calls += 1
        held = bank.held_ids()
        return [record_id for record_id in self.ids if record_id in held]


def _chain_episode():
    records = [
        Record(1, "user", "language", "java", "stable", 0, 10, 0.2, None, "java"),
        Record(2, "user", "language", "python", "update", 10, 30, 0.3, 1, "python"),
    ]
    change = Query(1, "change", "user", "language", 15)
    current = Query(2, "current", "user", "language", 15)
    events = [
        FactEvent(0, 1),
        FactEvent(10, 2),
        QueryEvent(15, change),
        QueryEvent(16, current),
    ]
    return Episode(0, "supersession", None, events, records), change, current


def test_fact_reward_is_zero_and_policy_is_not_called_on_queries():
    cfg = RunConfig(memory_capacity=4, max_steps=30)
    episode, _change, _current = _chain_episode()
    env = MemoryEnv(cfg, _ScriptedRanker([1, 2]))
    seen = []

    def policy(observation):
        seen.append(observation.step_type)
        if observation.t == 0:
            return 1
        return 2

    stats = run_episode(env, policy, 0, "supersession", episode=episode)
    assert seen == ["fact", "fact"]
    assert stats.n_queries == 2
    assert stats.n_change_hits == 1
    assert stats.n_hits == 2


def test_one_change_endpoint_is_not_a_hit_and_stale_current_value_fails():
    cfg = RunConfig(memory_capacity=4, max_steps=30)
    episode, change, current = _chain_episode()

    def _store_both(env: MemoryEnv) -> None:
        env.reset_episode(episode)
        _, reward, _, _ = env.step(1)
        assert reward == 0.0
        _, reward, _, info = env.step(2)
        assert reward == 0.0
        assert info["step_type"] == "fact"

    env = MemoryEnv(cfg, _ScriptedRanker([2]))
    _store_both(env)
    _, reward, _, info = env.step(None)
    assert info["query_kind"] == "change"
    assert info["retrieved_ids"] == [2]
    assert reward == 0.0
    assert not is_correct(change, info["retrieved_ids"], episode.records)
    _, reward, _, info = env.step(None)
    assert info["query_kind"] == "current"
    assert reward == 1.0

    both = MemoryEnv(cfg, _ScriptedRanker([1, 2]))
    _store_both(both)
    _, reward, _, info = both.step(None)
    assert reward == 1.0
    assert set(info["retrieved_ids"]) == {1, 2}

    stale_env = MemoryEnv(cfg, _ScriptedRanker([1]))
    stale_env.reset_episode(episode)
    stale_env.step(1)
    stale_env.step(0)
    _, reward, _, info = stale_env.step(None)
    assert reward == 0.0
    _, reward, _, info = stale_env.step(None)
    assert reward == 0.0
    assert info["stale"] is True
    assert current.kind == "current"


def test_six_policies_share_one_ranker():
    cfg = RunConfig(memory_capacity=4, max_steps=25)
    ranker = RetrievalRanker.create_untrained(cfg)
    utility = UtilityEstimator.create_untrained(cfg)
    env = MemoryEnv(cfg, ranker)
    for name in METHODS:
        policy = get_policy(name, cfg, seed=0, utility=utility)
        stats = run_episode(env, policy, 0, "stationary", policy_name=name)
        assert env.ranker is ranker
        assert stats.n_queries > 0
        assert 0.0 <= stats.success_rate <= 1.0


def test_lfu_beats_random_when_retrieval_is_perfect():
    cfg = RunConfig(memory_capacity=4, max_steps=80, context_budget=2)

    class _Perfect:
        def retrieve(self, query, bank, catalog):
            from memrl_v2.schema import answers

            needed = answers(query, catalog)
            held = bank.held_ids()
            if query.kind == "change":
                if needed.issubset(held) and len(needed) == 2:
                    return list(needed)
                return []
            return [record_id for record_id in needed if record_id in held][: cfg.context_budget]

    lfu_rates = []
    random_rates = []
    for seed in (0, 1, 2):
        env = MemoryEnv(cfg, _Perfect())
        lfu_rates.append(
            run_episode(env, get_policy("lfu", cfg, seed), seed, "stationary", "lfu").success_rate
        )
        random_rates.append(
            run_episode(
                env, get_policy("random", cfg, seed), seed, "stationary", "random"
            ).success_rate
        )
    assert sum(lfu_rates) / 3 > sum(random_rates) / 3
