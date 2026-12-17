"""World log of temporal versions, separate from what the store keeps.

Intervals are rebuilt from the v2 fact stream. Generator ``t_to`` values and
record ids are not gold labels. A repeated open value confirms the current
version. A different value closes that interval and starts a new one. Noise
facts do not share a key, so they cannot supersede one another.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from memrl_v2.schema import Record


@dataclass
class Version:
    """One value of one key over a half-open interval ``[t_from, t_to)``."""

    version_id: int
    entity: str
    attribute: str
    value: str
    t_from: int
    t_to: int | None
    confirmations: int
    last_confirmed: int
    provenance: list[int] = field(default_factory=list)
    usage: int = 0
    last_access: int = 0
    admitted_at: int | None = None
    supersedes: int | None = None

    @property
    def key(self) -> tuple[str, str]:
        return (self.entity, self.attribute)

    @property
    def open(self) -> bool:
        return self.t_to is None

    def covers(self, t: int) -> bool:
        if t < self.t_from:
            return False
        return self.t_to is None or t < self.t_to


@dataclass(frozen=True)
class Ingest:
    """What one generator fact did to the world log."""

    kind: str
    version: Version


def fact_key(record: Record) -> tuple[str, str]:
    """Key under which a generator fact is logged.

    Noise sentences are distinct junk facts. Giving them one shared attribute
    would turn each new sentence into an update of the previous sentence.
    """
    if record.kind == "noise":
        return (record.entity, f"noise:{record.record_id}")
    return (record.entity, record.attribute)


class WorldLog:
    """Every version the stream produced, whether or not it was stored."""

    def __init__(self) -> None:
        self.chains: dict[tuple[str, str], list[Version]] = {}
        self.by_id: dict[int, Version] = {}
        self._next_id = 1

    def ingest(self, record: Record) -> Ingest:
        key = fact_key(record)
        chain = self.chains.get(key)
        if chain is None:
            created = self._open(record, key, supersedes=None)
            return Ingest("created", created)
        current = chain[-1]
        if current.t_to is not None:
            raise RuntimeError(f"key {key} has no open version to extend")
        if current.value == record.value:
            current.confirmations += 1
            current.last_confirmed = record.t_from
            current.provenance.append(record.record_id)
            return Ingest("duplicate", current)
        current.t_to = record.t_from
        created = self._open(record, key, supersedes=current.version_id)
        self._check_chain(key)
        return Ingest("created", created)

    def open_version(self, key: tuple[str, str], t: int) -> Version | None:
        chain = self.chains.get(key, [])
        if not chain:
            return None
        current = chain[-1]
        if current.t_to is None and current.t_from <= t:
            return current
        return None

    def version_at(self, key: tuple[str, str], t: int) -> Version | None:
        hits = [version for version in self.chains.get(key, []) if version.covers(t)]
        if len(hits) > 1:
            raise RuntimeError(f"overlapping intervals for {key} at t={t}")
        return hits[0] if hits else None

    def latest_change(self, key: tuple[str, str], t: int) -> tuple[Version, Version] | None:
        """Endpoints of the latest supersession of ``key`` at or before ``t``."""
        changes = [
            version
            for version in self.chains.get(key, [])
            if version.supersedes is not None and version.t_from <= t
        ]
        if not changes:
            return None
        new = max(changes, key=lambda version: version.t_from)
        old = self.by_id[new.supersedes]
        return old, new

    def _open(self, record: Record, key: tuple[str, str], supersedes: int | None) -> Version:
        version = Version(
            version_id=self._next_id,
            entity=key[0],
            attribute=key[1],
            value=record.value,
            t_from=record.t_from,
            t_to=None,
            confirmations=1,
            last_confirmed=record.t_from,
            provenance=[record.record_id],
            last_access=record.t_from,
            supersedes=supersedes,
        )
        self._next_id += 1
        self.by_id[version.version_id] = version
        self.chains.setdefault(key, []).append(version)
        return version

    def _check_chain(self, key: tuple[str, str]) -> None:
        chain = self.chains[key]
        opens = [version for version in chain if version.open]
        if len(opens) > 1:
            raise RuntimeError(f"{key} has {len(opens)} open versions")
        for earlier, later in zip(chain, chain[1:]):
            if earlier.t_to is None or earlier.t_to > later.t_from:
                raise RuntimeError(f"overlapping intervals for {key}")
            if earlier.t_to != later.t_from:
                raise RuntimeError(f"gap in intervals for {key}")
