"""Phase 2 checks for semi-Markov Double DQN. These do not train the agent."""

import numpy as np
import pytest
import torch

from memrl_v2.schema import FactEvent, Query, QueryEvent, Record
from memrl_v2.stream import Episode
from memrl_v3.dqn import DoubleDQN, Scorer
from memrl_v3.features import FEATURE_DIM, QueryMix, build_actions, masked_argmax
from memrl_v3.rollout import DecisionPolicy, double_dqn_target, rollout, semi_markov_return
from memrl_v3.store import TemporalStore
from memrl_v3.world import WorldLog


def _record(record_id: int, attribute: str, value: str, t: int, kind: str = "stable") -> Record:
    return Record(
        record_id,
        "user",
        attribute,
        value,
        kind,
        t,
        999,
        0.2,
        None,
        f"{attribute}={value}",
    )


def _episode(records: list[Record], queries: list[Query]) -> Episode:
    events: list[FactEvent | QueryEvent] = [
        FactEvent(t=record.t_from, record_id=record.record_id) for record in records
    ]
    events.extend(QueryEvent(t=query.t_query, query=query) for query in queries)
    events.sort(key=lambda event: (event.t, 0 if isinstance(event, FactEvent) else 1))
    return Episode(0, "stationary", None, events, records)


class Scripted(DecisionPolicy):
    def __init__(self, choices: list[str]) -> None:
        self.choices = choices
        self.seen: list[tuple[str, ...]] = []

    def act(self, actions, explore: bool) -> int:
        want = self.choices[len(self.seen)]
        self.seen.append(actions.labels)
        for index, label in enumerate(actions.labels):
            if label == want or (want == "replace" and label.startswith("replace:")):
                return index
        raise AssertionError((want, actions.labels))


def _scale(net: Scorer, scale: float) -> None:
    with torch.no_grad():
        net.fc1.weight.zero_()
        net.fc1.bias.zero_()
        net.fc1.weight[0, 0] = 1.0
        net.fc2.weight.zero_()
        net.fc2.bias.zero_()
        net.fc2.weight[0, 0] = scale


def test_semi_markov_return_matches_hand_calculation():
    bundled, discount = semi_markov_return([1.0, 0.0, 1.0], 0.99)
    assert bundled == pytest.approx(1.0 + 0.99**2)
    assert discount == pytest.approx(0.99**3)
    empty, empty_discount = semi_markov_return([], 0.99)
    assert empty == 0.0
    assert empty_discount == 1.0


def test_terminal_and_nonterminal_double_dqn_targets():
    online = np.array([0.2, 0.9], dtype=np.float64)
    target = np.array([-0.2, -0.9], dtype=np.float64)
    assert int(np.argmax(online)) == 1
    assert int(np.argmax(target)) == 0
    assert double_dqn_target(online, target, 0.3, 0.5, done=False) == pytest.approx(0.3 + 0.5 * (-0.9))
    assert double_dqn_target(online, target, 0.4, 0.99, done=True) == pytest.approx(0.4)


def test_learner_bootstraps_online_argmax_on_the_next_candidate():
    agent = DoubleDQN(seed=0, warmup=0, batch_size=1)
    _scale(agent.online, 1.0)
    _scale(agent.target, -1.0)
    nxt = np.zeros((2, FEATURE_DIM), dtype=np.float32)
    nxt[0, 0] = 0.2
    nxt[1, 0] = 0.9
    live = _transition(nxt, reward=0.3, discount=0.5, done=False)
    terminal = _transition(nxt, reward=0.4, discount=0.99, done=True)
    values = agent.td_targets([terminal, live]).numpy()
    assert values[0] == pytest.approx(0.4)
    assert values[1] == pytest.approx(0.3 + 0.5 * (-0.9))


def test_invalid_actions_cannot_win_and_reject_is_always_legal():
    values = np.array([5.0, 0.1, 4.0])
    mask = np.array([False, True, False])
    assert masked_argmax(values, mask) == 1
    world, store, candidate = _bank(full=False)
    actions = build_actions(world, store, candidate, QueryMix(), 1, 200, 2, 2)
    assert actions.labels[0] == "reject"
    assert "admit" in actions.labels
    assert all(not label.startswith("replace:") for label in actions.labels)
    world, store, candidate = _bank(full=True)
    full = build_actions(world, store, candidate, QueryMix(), 2, 200, 1, 2)
    assert full.labels[0] == "reject"
    assert "admit" not in full.labels
    assert full.labels == ("reject", f"replace:{store.versions()[0].version_id}")
    assert candidate.version_id not in full.version_ids


def test_no_padded_resident_and_candidate_is_not_its_own_victim():
    world = WorldLog()
    store = TemporalStore(2)
    first = world.ingest(_record(1, "language", "python", 0)).version
    second = world.ingest(_record(2, "diet", "vegan", 1)).version
    store.admit(first, 0)
    store.admit(second, 1)
    candidate = world.ingest(_record(3, "city", "london", 2)).version
    actions = build_actions(world, store, candidate, QueryMix(), 2, 200, 2, 2)
    assert actions.labels == ("reject", "replace:1", "replace:2")
    assert set(actions.version_ids) == {None, 1, 2}
    with pytest.raises(RuntimeError, match="own victim"):
        build_actions(
            world,
            store,
            candidate,
            QueryMix(),
            2,
            200,
            2,
            2,
            residents=[first, candidate],
        )


def test_free_seat_vector_differs_from_replacement():
    world, store, candidate = _bank(full=False)
    actions = build_actions(world, store, candidate, QueryMix(), 1, 200, 2, 2)
    reject = actions.features[0, :3]
    admit = actions.features[1, :3]
    assert list(reject) == [1.0, 0.0, 0.0]
    assert list(admit) == [0.0, 1.0, 0.0]
    assert not np.allclose(actions.features[0], actions.features[1])


def test_resident_order_does_not_change_q_values():
    world = WorldLog()
    store = TemporalStore(2)
    first = world.ingest(_record(1, "language", "python", 0)).version
    second = world.ingest(_record(2, "diet", "vegan", 1)).version
    store.admit(first, 0)
    store.admit(second, 1)
    candidate = world.ingest(_record(3, "city", "london", 2)).version
    forward = build_actions(
        world, store, candidate, QueryMix(), 2, 200, 2, 2, residents=[first, second]
    )
    backward = build_actions(
        world, store, candidate, QueryMix(), 2, 200, 2, 2, residents=[second, first]
    )
    torch.manual_seed(7)
    net = Scorer()
    with torch.no_grad():
        left = net(torch.from_numpy(forward.features)).numpy()
        right = net(torch.from_numpy(backward.features)).numpy()
    assert left[0] == pytest.approx(right[0])
    left_by_id = {vid: left[index] for index, vid in enumerate(forward.version_ids) if vid}
    right_by_id = {vid: right[index] for index, vid in enumerate(backward.version_ids) if vid}
    assert left_by_id.keys() == right_by_id.keys() == {1, 2}
    for version_id in left_by_id:
        assert left_by_id[version_id] == pytest.approx(right_by_id[version_id])


def test_stored_duplicate_is_not_a_decision_and_readmission_is():
    stored = _episode(
        [_record(1, "language", "python", 0), _record(2, "language", "python", 2)],
        [Query(1, "current", "user", "language", 3)],
    )
    stats, transitions, _ = rollout(stored, Scripted(["admit"]), capacity=1, explore=False)
    assert stats.decisions == 1
    assert stats.readmissions == 0
    assert stats.hits == 1
    assert transitions[0].raw_rewards == [0.0, 1.0]
    assert transitions[0].reward == pytest.approx(0.99)
    assert transitions[0].discount == pytest.approx(0.99**2)
    assert transitions[0].done

    readmit = _episode(
        [
            _record(1, "language", "python", 0),
            _record(2, "diet", "vegan", 1),
            _record(3, "language", "python", 2),
        ],
        [],
    )
    stats, _, views = rollout(
        readmit,
        Scripted(["admit", "replace", "replace"]),
        capacity=1,
        explore=False,
        trace=True,
    )
    assert stats.decisions == 3
    assert stats.readmissions == 1
    assert views[2].readmission
    assert views[2].candidate_id == views[0].candidate_id
    assert views[2].t_from == 0
    assert views[2].labels[0] == "reject"


def test_query_rewards_are_bundled_once_and_finish_in_the_terminal_transition():
    episode = _episode(
        [_record(1, "language", "python", 0), _record(2, "diet", "vegan", 2)],
        [
            Query(1, "current", "user", "language", 1),
            Query(2, "current", "user", "language", 3),
            Query(3, "current", "user", "diet", 4),
        ],
    )
    stats, transitions, _ = rollout(
        episode, Scripted(["admit", "admit"]), capacity=2, explore=False
    )
    assert stats.hits == 3
    assert len(transitions) == 2
    assert transitions[0].done is False
    assert transitions[0].raw_rewards == [1.0]
    assert transitions[0].n_steps == 1
    assert transitions[1].done is True
    assert transitions[1].raw_rewards == [1.0, 1.0]
    assert sum(sum(item.raw_rewards) for item in transitions) == stats.hits
    bundled, discount = semi_markov_return([1.0, 1.0], 0.99)
    assert transitions[1].reward == pytest.approx(bundled)
    assert transitions[1].discount == pytest.approx(discount)


def test_next_state_rows_are_the_next_candidate_and_are_copied():
    episode = _episode(
        [_record(1, "language", "python", 0), _record(2, "diet", "vegan", 1)],
        [Query(1, "current", "user", "language", 2)],
    )
    _, transitions, _ = rollout(episode, Scripted(["reject", "admit"]), capacity=1, explore=False)
    first, second = transitions
    assert first.done is False and second.done is True
    assert first.next_features is not None
    assert any(np.allclose(row, second.chosen) for row in first.next_features)
    diet_block = first.next_features[0, 31:39]
    python_only = np.zeros(8, dtype=np.float32)
    python_only[0] = 1.0
    diet_only = np.zeros(8, dtype=np.float32)
    diet_only[1] = 1.0
    assert np.allclose(diet_block, diet_only)
    assert not np.allclose(diet_block, python_only)
    original = first.next_features.copy()
    first.next_features[0, 0] = -5.0
    assert np.allclose(second.chosen[31:39], diet_only)
    assert not np.may_share_memory(first.next_features, second.chosen)
    assert original[0, 0] != first.next_features[0, 0]


def test_padded_target_slots_cannot_win_the_argmax():
    agent = DoubleDQN(seed=0, warmup=0, batch_size=1)
    _scale(agent.online, -1.0)
    _scale(agent.target, 1.0)
    short = np.zeros((1, FEATURE_DIM), dtype=np.float32)
    short[0, 0] = 1.0
    wide = np.zeros((2, FEATURE_DIM), dtype=np.float32)
    wide[:, 0] = 1.0
    # The short row is padded to width 2. Q = -x[0] scores the zero pad above
    # the legal row, so a missing mask would bootstrap the pad's target of 0.
    boot = agent._bootstrap(
        [
            _transition(short, reward=0.0, discount=1.0, done=False),
            _transition(wide, reward=0.0, discount=1.0, done=False),
        ]
    ).numpy()
    assert boot[0] == pytest.approx(1.0)
    assert boot[1] == pytest.approx(1.0)


def test_epsilon_greedy_is_uniform_over_legal_actions_only():
    world = WorldLog()
    store = TemporalStore(2)
    first = world.ingest(_record(1, "language", "python", 0)).version
    second = world.ingest(_record(2, "diet", "vegan", 1)).version
    store.admit(first, 0)
    store.admit(second, 1)
    candidate = world.ingest(_record(3, "city", "london", 2)).version
    actions = build_actions(world, store, candidate, QueryMix(), 2, 200, 2, 2)
    agent = DoubleDQN(seed=1)
    agent.epsilon = 1.0
    picks = [agent.act(actions, explore=True) for _ in range(3000)]
    counts = np.bincount(picks, minlength=len(actions.labels))
    assert counts.min() > 850
    assert counts.max() < 1150
    blocked = np.array(actions.mask)
    blocked[-1] = False
    object.__setattr__(actions, "mask", blocked)
    blocked_picks = [agent.act(actions, explore=True) for _ in range(200)]
    assert len(actions.labels) - 1 not in blocked_picks


def test_target_network_copies_on_the_configured_interval():
    agent = DoubleDQN(seed=0, warmup=0, batch_size=1, target_interval=2)
    _scale(agent.online, 0.1)
    _scale(agent.target, 0.1)
    done = _transition(np.zeros((1, FEATURE_DIM), dtype=np.float32), 1.0, 1.0, True)
    done.chosen = np.zeros(FEATURE_DIM, dtype=np.float32)
    done.chosen[0] = 1.0
    agent.observe(done)
    assert agent.updates == 1
    assert not torch.allclose(agent.online.fc2.weight, agent.target.fc2.weight)
    agent.observe(done)
    assert agent.updates == 2
    assert torch.allclose(agent.online.fc2.weight, agent.target.fc2.weight)


def test_adjacent_decisions_have_an_empty_return():
    episode = _episode(
        [_record(1, "language", "python", 0), _record(2, "diet", "vegan", 1)],
        [],
    )
    _, transitions, _ = rollout(episode, Scripted(["reject", "admit"]), capacity=1, explore=False)
    assert transitions[0].raw_rewards == []
    assert transitions[0].reward == 0.0
    assert transitions[0].discount == 1.0
    assert transitions[0].done is False
    assert transitions[1].done is True


def _transition(nxt: np.ndarray, reward: float, discount: float, done: bool):
    from memrl_v3.rollout import Transition

    return Transition(
        chosen=np.zeros(FEATURE_DIM, dtype=np.float32),
        next_features=None if done else nxt,
        reward=reward,
        discount=discount,
        done=done,
        n_steps=1,
        raw_rewards=[reward],
    )


def _bank(full: bool):
    world = WorldLog()
    store = TemporalStore(1 if full else 2)
    resident = world.ingest(_record(1, "language", "python", 0)).version
    if full:
        store.admit(resident, 0)
    candidate = world.ingest(_record(2, "diet", "vegan", 1)).version
    return world, store, candidate
