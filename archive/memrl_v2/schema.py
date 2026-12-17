"""Structured records, queries, and the temporal answer rules."""

from __future__ import annotations

from dataclasses import dataclass

ENTITY = "user"

ATTRIBUTES = (
    "language",
    "diet",
    "city",
    "exercise",
    "budget",
    "allergy",
    "editor",
    "preference",
)

VALUES = {
    "language": ("python", "java", "rust", "go"),
    "diet": ("vegan", "keto", "omnivore", "vegetarian"),
    "city": ("london", "paris", "delhi", "tokyo"),
    "exercise": ("daily", "weekly", "rarely"),
    "budget": ("low", "medium", "high"),
    "allergy": ("peanuts", "gluten", "shellfish"),
    "editor": ("vim", "vscode", "emacs"),
    "preference": ("concise", "detailed"),
}

KINDS = ("stable", "transient", "noise", "redundant", "update", "critical")

QUERY_KINDS = ("current", "historical", "change")


@dataclass
class Record:
    """One fact. ``t_to`` is exclusive and is checker state, not an online feature."""

    record_id: int
    entity: str
    attribute: str
    value: str
    kind: str
    t_from: int
    t_to: int
    noisy_importance: float
    supersedes: int | None
    text: str

    @property
    def key(self) -> tuple[str, str]:
        return (self.entity, self.attribute)


@dataclass
class Query:
    query_id: int
    kind: str
    entity: str
    attribute: str
    t_query: int
    t_ref: int | None = None

    @property
    def key(self) -> tuple[str, str]:
        return (self.entity, self.attribute)


@dataclass
class FactEvent:
    t: int
    record_id: int


@dataclass
class QueryEvent:
    t: int
    query: Query


def answers(query: Query, records: list[Record]) -> set[int]:
    """Gold record ids for a query under the temporal rules.

    A change-detection query names both endpoints of the latest supersession
    of its key at or before the query time. An earlier value of that key is
    not an answer.
    """
    if query.kind not in QUERY_KINDS:
        raise ValueError(f"unknown query kind {query.kind}")
    keyed = [
        record
        for record in records
        if record.key == query.key and record.kind != "noise"
    ]
    if query.kind == "current":
        hits = [
            record
            for record in keyed
            if record.t_from <= query.t_query < record.t_to
        ]
        if not hits:
            return set()
        chosen = max(hits, key=lambda record: record.t_from)
        return {chosen.record_id}
    if query.kind == "historical":
        if query.t_ref is None:
            return set()
        hits = [
            record
            for record in keyed
            if record.t_from <= query.t_ref < record.t_to
        ]
        if not hits:
            return set()
        chosen = max(hits, key=lambda record: record.t_from)
        return {chosen.record_id}
    changes = [
        record
        for record in keyed
        if record.supersedes is not None and record.t_from <= query.t_query
    ]
    if not changes:
        return set()
    new = max(changes, key=lambda record: record.t_from)
    old = next(record for record in records if record.record_id == new.supersedes)
    return {old.record_id, new.record_id}


def is_correct(query: Query, retrieved_ids: list[int], records: list[Record]) -> bool:
    """Whether a retrieval answers the query.

    Current and historical queries succeed when the retrieved set contains
    their answer. A change-detection query succeeds only when both endpoints
    are retrieved. One endpoint is not enough.
    """
    needed = answers(query, records)
    if query.kind == "change":
        return len(needed) == 2 and needed.issubset(retrieved_ids)
    return bool(needed.intersection(retrieved_ids))


def answers_available(query: Query, held_ids: set[int], records: list[Record]) -> bool:
    """True when the bank holds every record the query requires."""
    needed = answers(query, records)
    if query.kind == "change":
        return len(needed) == 2 and needed.issubset(held_ids)
    return bool(needed) and needed.issubset(held_ids)


def is_stale(query: Query, retrieved_ids: list[int], records: list[Record]) -> bool:
    """A current-value retrieval that includes a record already superseded."""
    if query.kind != "current":
        return False
    by_id = {record.record_id: record for record in records}
    return any(
        record_id in by_id and by_id[record_id].t_to <= query.t_query
        for record_id in retrieved_ids
    )
