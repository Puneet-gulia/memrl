"""Phase 1 invariants for the keyed store, lookup, and cache baselines."""

from memrl_v2.schema import FactEvent, Query, QueryEvent, Record
from memrl_v2.stream import Episode, generate_episode
from memrl_v2.config import RunConfig
from memrl_v3.baselines import admit_new
from memrl_v3.env import run_episode
from memrl_v3.retrieve import classify, required_versions, retrieve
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
    events.sort(key=lambda event: event.t)
    return Episode(0, "stationary", None, events, records)


def test_duplicate_confirms_without_using_a_seat():
    world = WorldLog()
    first = world.ingest(_record(1, "language", "python", 0))
    second = world.ingest(_record(2, "language", "python", 4))
    assert first.kind == "created"
    assert second.kind == "duplicate"
    assert second.version.version_id == first.version.version_id
    assert second.version.confirmations == 2
    assert second.version.last_confirmed == 4
    assert second.version.provenance == [1, 2]
    assert second.version.open
    store = TemporalStore(2)
    store.admit(first.version, first.version.t_from)
    assert len(store) == 1


def test_new_value_closes_the_previous_interval():
    world = WorldLog()
    world.ingest(_record(1, "language", "python", 0))
    world.ingest(_record(2, "language", "java", 6))
    chain = world.chains[("user", "language")]
    assert chain[0].value == "python"
    assert chain[0].t_to == 6
    assert chain[1].value == "java"
    assert chain[1].open
    assert chain[1].supersedes == chain[0].version_id


def test_rejected_update_stays_closed():
    world = WorldLog()
    first = world.ingest(_record(1, "language", "python", 0))
    second = world.ingest(_record(2, "language", "java", 6))
    store = TemporalStore(1)
    store.admit(first.version, first.version.t_from)
    assert not store.has_room()
    assert first.version.t_to == 6
    assert not store.contains(second.version.version_id)
    assert not first.version.open


def test_return_to_an_old_value_opens_a_new_version():
    world = WorldLog()
    world.ingest(_record(1, "language", "python", 0))
    world.ingest(_record(2, "language", "java", 5))
    world.ingest(_record(3, "language", "python", 9))
    chain = world.chains[("user", "language")]
    assert [version.value for version in chain] == ["python", "java", "python"]
    assert [version.version_id for version in chain] == [1, 2, 3]
    assert chain[0].t_to == 5
    assert chain[1].t_to == 9
    assert chain[2].open
    assert chain[0].t_to != None


def test_different_keys_do_not_overwrite():
    world = WorldLog()
    world.ingest(_record(1, "language", "python", 0))
    world.ingest(_record(2, "diet", "vegan", 3))
    world.ingest(_record(3, "language", "java", 7))
    diet = world.chains[("user", "diet")]
    language = world.chains[("user", "language")]
    assert len(diet) == 1 and diet[0].open and diet[0].value == "vegan"
    assert [version.value for version in language] == ["python", "java"]


def test_three_updates_are_three_versions():
    world = WorldLog()
    for record_id, value, t in ((1, "python", 0), (2, "java", 4), (3, "rust", 8)):
        world.ingest(_record(record_id, "language", value, t))
    chain = world.chains[("user", "language")]
    assert [version.value for version in chain] == ["python", "java", "rust"]
    assert chain[0].t_to == 4 and chain[1].t_to == 8 and chain[2].open


def test_current_historical_and_change_lookup():
    records = [
        _record(1, "language", "python", 0),
        _record(2, "language", "java", 10),
        _record(3, "language", "rust", 20),
    ]
    episode = _episode(
        records,
        [
            Query(1, "current", "user", "language", 25),
            Query(2, "historical", "user", "language", 25, 0),
            Query(3, "change", "user", "language", 25),
        ],
    )
    held = run_episode(episode, "fifo", capacity=3, limit=2)
    assert held.hits == 3
    assert held.absent == 0
    assert held.retrieval == 0

    world = WorldLog()
    for record in records:
        world.ingest(record)
    store = TemporalStore(3)
    for version in world.by_id.values():
        store.admit(version, version.t_from)
    current = Query(1, "current", "user", "language", 25)
    historical = Query(2, "historical", "user", "language", 25, 0)
    change = Query(3, "change", "user", "language", 25)
    assert [version.value for version in required_versions(world, current)] == ["rust"]
    assert [version.value for version in required_versions(world, historical)] == ["python"]
    assert [version.value for version in required_versions(world, change)] == ["java", "rust"]
    assert retrieve(world, store, current, 2) == [required_versions(world, current)[0].version_id]


def test_change_misses_when_an_endpoint_is_absent():
    records = [
        _record(1, "language", "python", 0),
        _record(2, "language", "java", 10),
        _record(3, "language", "rust", 20),
    ]
    episode = _episode(records, [Query(1, "change", "user", "language", 25)])
    held = run_episode(episode, "fifo", capacity=1, limit=2)
    assert held.hits == 0
    assert held.absent == 1
    assert held.retrieval == 0


def test_change_with_k_one_is_a_retrieval_miss():
    records = [
        _record(1, "language", "python", 0),
        _record(2, "language", "java", 10),
    ]
    episode = _episode(records, [Query(1, "change", "user", "language", 15)])
    held = run_episode(episode, "fifo", capacity=2, limit=1)
    assert held.hits == 0
    assert held.absent == 0
    assert held.retrieval == 1


def test_capacity_and_closed_eviction():
    world = WorldLog()
    created = [
        world.ingest(_record(index, "language", value, t)).version
        for index, value, t in ((1, "python", 0), (2, "java", 3), (3, "rust", 6))
    ]
    store = TemporalStore(2)
    store.admit(created[0], created[0].t_from)
    store.admit(created[1], created[1].t_from)
    assert not store.has_room()
    evicted = store.evict(created[0].version_id)
    assert evicted.t_to == 3
    assert not evicted.open
    assert not store.contains(created[0].version_id)
    store.admit(created[2], created[2].t_from)
    assert len(store) == 2
    assert created[0].t_to == 3


def test_cache_policies_share_the_capacity_and_do_not_pad_retrieval():
    records = [_record(index, f"noise:{index}", f"n{index}", index, kind="noise") for index in range(1, 8)]
    # fact_key for kind noise uses noise:{record_id}, and attribute is ignored.
    # These records already have kind noise. Attribute text is unused.
    queries = [Query(1, "current", "user", "language", 8)]
    episode = _episode(records, queries)
    for policy in ("fifo", "lru", "lfu"):
        result = run_episode(episode, policy, capacity=3, limit=2)
        assert result.peak_occupancy <= 3
        assert result.absent == 1
        assert result.hits == 0


def test_retrieval_does_not_increment_usage_on_arrival():
    records = [
        _record(1, "language", "python", 0),
        _record(2, "diet", "vegan", 2),
    ]
    episode = _episode(records, [Query(1, "current", "user", "language", 4)])
    world = WorldLog()
    store = TemporalStore(2)
    for event in episode.events:
        if isinstance(event, FactEvent):
            ingest = world.ingest(episode.record(event.record_id))
            admit_new(store, ingest.version, "lfu", event.t)
        else:
            returned = retrieve(world, store, event.query, 2)
            assert returned
            before = {version.version_id: version.usage for version in store.versions()}
            assert all(count == 0 for count in before.values())
            store.mark_retrieved(returned, event.query.t_query)
            used = store.by_id[returned[0]]
            assert used.usage == 1
            other = [version for version in store.versions() if version.version_id != used.version_id]
            assert other[0].usage == 0


def test_no_unrelated_filler_and_generator_capacity():
    episode = generate_episode(RunConfig(), seed=0, suite="supersession")
    result = run_episode(episode, "lru", capacity=4, limit=2)
    assert result.peak_occupancy <= 4
    assert result.hits + result.absent + result.retrieval == result.queries
    world = WorldLog()
    store = TemporalStore(4)
    for event in episode.events:
        if isinstance(event, FactEvent):
            record = episode.record(event.record_id)
            ingest = world.ingest(record)
            if ingest.kind == "duplicate" and store.contains(ingest.version.version_id):
                continue
            admit_new(store, ingest.version, "fifo", record.t_from)
            continue
        needed = required_versions(world, event.query)
        returned = retrieve(world, store, event.query, 2)
        needed_ids = {version.version_id for version in needed}
        assert set(returned) <= needed_ids
        assert len(returned) <= 2
        outcome = classify(needed, store, returned)
        assert outcome in ("hit", "absent", "retrieval")


def test_stored_duplicate_does_not_ask_for_admission():
    records = [
        _record(1, "language", "python", 0),
        _record(2, "language", "python", 3),
    ]
    episode = _episode(records, [])
    result = run_episode(episode, "fifo", capacity=1, limit=2)
    assert result.peak_occupancy == 1
    world = WorldLog()
    store = TemporalStore(1)
    first = world.ingest(records[0])
    store.admit(first.version, 0)
    usage = first.version.usage
    admitted = first.version.admitted_at
    second = world.ingest(records[1])
    assert second.kind == "duplicate"
    assert second.version.version_id == first.version.version_id
    assert second.version.confirmations == 2
    assert second.version.last_confirmed == 3
    assert second.version.provenance == [1, 2]
    assert second.version.usage == usage
    assert second.version.admitted_at == admitted
    assert len(world.chains[("user", "language")]) == 1
    assert len(store) == 1


def test_evicted_duplicate_is_readmitted_as_the_same_version():
    records = [
        _record(1, "language", "python", 0),
        _record(2, "diet", "vegan", 2),
        _record(3, "language", "python", 4),
    ]
    for policy in ("fifo", "lru", "lfu"):
        result_episode = _episode(records, [Query(1, "current", "user", "language", 5)])
        result = run_episode(result_episode, policy, capacity=1, limit=1)
        assert result.hits == 1
        assert result.peak_occupancy == 1
    world = WorldLog()
    store = TemporalStore(1)
    created = world.ingest(records[0])
    store.admit(created.version, 0)
    store.mark_retrieved([created.version.version_id], 1)
    assert created.version.usage == 1
    store.evict(created.version.version_id)
    duplicate = world.ingest(records[2])
    assert duplicate.kind == "duplicate"
    assert duplicate.version.version_id == 1
    assert duplicate.version.t_from == 0
    assert duplicate.version.confirmations == 2
    assert len(world.by_id) == 1
    decision = admit_new(store, duplicate.version, "fifo", 4)
    assert decision == "admit"
    assert store.contains(1)
    assert duplicate.version.t_from == 0
    assert duplicate.version.admitted_at == 4
    assert duplicate.version.usage == 1
    assert duplicate.version.open


def test_rejected_readmission_leaves_memory_unchanged():
    world = WorldLog()
    created = world.ingest(_record(1, "language", "python", 0))
    store = TemporalStore(1)
    store.admit(created.version, 0)
    store.evict(created.version.version_id)
    other = world.ingest(_record(2, "diet", "vegan", 2))
    store.admit(other.version, 2)
    restated = world.ingest(_record(3, "language", "python", 4))
    assert restated.kind == "duplicate"
    assert len(world.chains[("user", "language")]) == 1
    assert len(store) == 1
    assert not store.contains(created.version.version_id)
    assert store.contains(other.version.version_id)


def test_readmission_into_a_full_bank_evicts_one_resident():
    world = WorldLog()
    language = world.ingest(_record(1, "language", "python", 0)).version
    diet = world.ingest(_record(2, "diet", "vegan", 1)).version
    store = TemporalStore(1)
    store.admit(language, 0)
    admit_new(store, diet, "fifo", 1)
    assert not store.contains(language.version_id)
    restated = world.ingest(_record(3, "language", "python", 3))
    before = len(store)
    decision = admit_new(store, restated.version, "fifo", 3)
    assert decision == "replace"
    assert before == 1 and len(store) == 1
    assert store.contains(language.version_id)
    assert not store.contains(diet.version_id)
    assert language.version_id == restated.version.version_id
    assert language.t_from == 0
    assert language.admitted_at == 3


def test_readmission_does_not_count_as_retrieval_and_keeps_history():
    world = WorldLog()
    python = world.ingest(_record(1, "language", "python", 0)).version
    java = world.ingest(_record(2, "language", "java", 5)).version
    assert python.t_to == 5
    store = TemporalStore(1)
    store.admit(java, 5)
    store.mark_retrieved([java.version_id], 6)
    store.evict(java.version_id)
    restated = world.ingest(_record(3, "language", "java", 8))
    assert restated.kind == "duplicate"
    admit_new(store, restated.version, "lru", 8)
    assert java.usage == 1
    assert java.last_access == 8
    assert java.t_from == 5
    assert java.open
    assert python.t_from == 0 and python.t_to == 5
    assert len(world.chains[("user", "language")]) == 2
    admit_new(store, world.ingest(_record(4, "language", "rust", 12)).version, "lfu", 12)
    assert java.t_to == 12
    assert java.usage == 1
