"""One episode on the keyed store.

The v2 generator supplies the fact and query schedule. Intervals, duplicates,
and gold versions are decided here. A repeated open value that is already
stored only updates confirmation metadata. The same restatement of a version
that was evicted is one readmission candidate, not a second version. A later
Double DQN agent can replace ``admit_new`` without changing those rules.
"""

from __future__ import annotations

from dataclasses import dataclass

from memrl_v2.schema import FactEvent, QueryEvent
from memrl_v2.stream import Episode
from memrl_v3.baselines import admit_new
from memrl_v3.retrieve import classify, required_versions, retrieve
from memrl_v3.store import TemporalStore
from memrl_v3.world import WorldLog


@dataclass
class EpisodeResult:
    """Counts for one episode. Rates are zero when the episode has no queries."""

    policy: str
    capacity: int | None
    limit: int
    queries: int
    hits: int
    absent: int
    retrieval: int
    peak_occupancy: int
    ungrounded: int

    @property
    def success_rate(self) -> float:
        return self.hits / self.queries if self.queries else 0.0

    @property
    def absent_rate(self) -> float:
        return self.absent / self.queries if self.queries else 0.0

    @property
    def retrieval_rate(self) -> float:
        return self.retrieval / self.queries if self.queries else 0.0


def run_episode(episode: Episode, policy: str, capacity: int | None, limit: int) -> EpisodeResult:
    """Run ``policy`` on ``episode``. ``capacity`` is ignored for unlimited."""
    if policy not in ("fifo", "lru", "lfu", "unlimited"):
        raise ValueError(f"unknown policy {policy}")
    if policy != "unlimited" and (capacity is None or capacity < 1):
        raise ValueError("fifo, lru, and lfu require a positive capacity")
    world = WorldLog()
    store = TemporalStore(None if policy == "unlimited" else capacity)
    hits = absent = retrieval = ungrounded = 0
    queries = 0
    peak = 0
    for event in episode.events:
        if isinstance(event, FactEvent):
            record = episode.record(event.record_id)
            ingest = world.ingest(record)
            if ingest.kind == "duplicate" and store.contains(ingest.version.version_id):
                continue
            if ingest.kind not in ("duplicate", "created"):
                raise RuntimeError(f"unknown ingest kind {ingest.kind}")
            admit_new(store, ingest.version, policy, record.t_from)
            peak = max(peak, len(store))
            if store.capacity is not None and len(store) > store.capacity:
                raise RuntimeError("store exceeded its capacity")
            continue
        if not isinstance(event, QueryEvent):
            raise TypeError(f"unknown event {type(event)}")
        needed = required_versions(world, event.query)
        if not needed:
            ungrounded += 1
        returned = retrieve(world, store, event.query, limit)
        if len(returned) > limit:
            raise RuntimeError("retrieval returned more than K versions")
        needed_ids = {version.version_id for version in needed}
        if any(version_id not in needed_ids for version_id in returned):
            raise RuntimeError("retrieval returned an unrelated version")
        outcome = classify(needed, store, returned)
        if outcome == "hit":
            hits += 1
        elif outcome == "absent":
            absent += 1
        elif outcome == "retrieval":
            retrieval += 1
        else:
            raise RuntimeError(f"unknown outcome {outcome}")
        queries += 1
        if returned:
            store.mark_retrieved(returned, event.query.t_query)
        peak = max(peak, len(store))
    if hits + absent + retrieval != queries:
        raise RuntimeError("outcome counts do not add up to the query count")
    return EpisodeResult(
        policy=policy,
        capacity=None if policy == "unlimited" else capacity,
        limit=limit,
        queries=queries,
        hits=hits,
        absent=absent,
        retrieval=retrieval,
        peak_occupancy=peak,
        ungrounded=ungrounded,
    )
