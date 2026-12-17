"""Deterministic lookup and hit / absent / retrieval-miss labels.

Retrieval returns only versions the query requires. Unused ``K`` positions
stay empty. A change query returns both endpoints or nothing.
"""

from __future__ import annotations

from memrl_v2.schema import Query
from memrl_v3.store import TemporalStore
from memrl_v3.world import Version, WorldLog

OUTCOMES = ("hit", "absent", "retrieval")


def required_versions(world: WorldLog, query: Query) -> list[Version]:
    """Versions that cover ``query`` in the world log, stored or not."""
    key = (query.entity, query.attribute)
    if query.kind == "current":
        current = world.open_version(key, query.t_query)
        return [current] if current is not None else []
    if query.kind == "historical":
        if query.t_ref is None:
            return []
        historical = world.version_at(key, query.t_ref)
        return [historical] if historical is not None else []
    if query.kind == "change":
        change = world.latest_change(key, query.t_query)
        return list(change) if change is not None else []
    raise ValueError(f"unknown query kind {query.kind}")


def retrieve(world: WorldLog, store: TemporalStore, query: Query, limit: int) -> list[int]:
    """Ids to return. Empty when the pair is incomplete or ``K`` is too small."""
    if limit < 0:
        raise ValueError("retrieval limit must be non-negative")
    required = required_versions(world, query)
    if query.kind == "change":
        if limit < 2 or len(required) < 2:
            return []
        if any(not store.contains(version.version_id) for version in required):
            return []
        return [version.version_id for version in required]
    if limit < 1 or not required:
        return []
    version = required[0]
    if not store.contains(version.version_id):
        return []
    return [version.version_id]


def classify(required: list[Version], store: TemporalStore, returned: list[int]) -> str:
    """Hit, absent miss, or retrieval miss for one query."""
    if not required or any(not store.contains(version.version_id) for version in required):
        return "absent"
    returned_ids = set(returned)
    if all(version.version_id in returned_ids for version in required):
        return "hit"
    return "retrieval"
