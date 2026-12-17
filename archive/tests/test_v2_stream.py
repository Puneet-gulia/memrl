"""Stream determinism and the four approved suites."""

import inspect

from memrl_v2.config import SUITES, RunConfig
from memrl_v2.schema import FactEvent, QueryEvent
from memrl_v2.stream import generate_episode


def test_generate_episode_does_not_take_a_bank():
    assert "bank" not in inspect.signature(generate_episode).parameters


def test_same_seed_same_episode_and_unknown_suite_fails():
    cfg = RunConfig(max_steps=40)
    first = generate_episode(cfg, 0, "stationary").signature()
    second = generate_episode(cfg, 0, "stationary").signature()
    assert first == second
    assert generate_episode(cfg, 1, "stationary").signature() != first
    try:
        generate_episode(cfg, 0, "toy")
    except ValueError:
        pass
    else:
        raise AssertionError("unknown suite should fail")


def test_each_suite_emits_facts_and_queries():
    cfg = RunConfig(max_steps=60)
    for suite in SUITES:
        episode = generate_episode(cfg, 1, suite)
        kinds = {type(event) for event in episode.events}
        assert FactEvent in kinds
        assert QueryEvent in kinds
        assert len(episode.events) == cfg.max_steps


def test_supersession_suite_contains_an_update():
    cfg = RunConfig(max_steps=50)
    episode = generate_episode(cfg, 0, "supersession")
    assert any(record.supersedes is not None for record in episode.records)


def test_shift_suite_records_a_switch_and_rare_suite_has_allergy():
    cfg = RunConfig(max_steps=45)
    shift = generate_episode(cfg, 2, "shift")
    assert shift.switch_at is not None
    assert cfg.max_steps // 3 <= shift.switch_at < (2 * cfg.max_steps) // 3
    rare = generate_episode(cfg, 2, "rare_critical")
    assert any(record.attribute == "allergy" for record in rare.records)
