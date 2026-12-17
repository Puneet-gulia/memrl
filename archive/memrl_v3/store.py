"""Capacity-limited set of versions.

The store holds references to world versions. Closing an interval updates the
shared object, including when the version is resident. Eviction removes a
version from the store and leaves the world log unchanged.
"""

from __future__ import annotations

from memrl_v3.world import Version


class TemporalStore:
    """At most ``capacity`` versions. ``None`` means unlimited."""

    def __init__(self, capacity: int | None) -> None:
        if capacity is not None and capacity < 1:
            raise ValueError("capacity must be positive or unlimited")
        self.capacity = capacity
        self.by_id: dict[int, Version] = {}
        self.chains: dict[tuple[str, str], list[Version]] = {}

    def __len__(self) -> int:
        return len(self.by_id)

    def contains(self, version_id: int) -> bool:
        return version_id in self.by_id

    def versions(self) -> list[Version]:
        return list(self.by_id.values())

    def has_room(self) -> bool:
        return self.capacity is None or len(self.by_id) < self.capacity

    def admit(self, version: Version, t: int) -> None:
        """Place ``version`` in the store at time ``t``.

        This refreshes admission time and entry recency. It does not increment
        usage and does not change confirmations or ``t_from``.
        """
        if version.version_id in self.by_id:
            raise RuntimeError(f"version {version.version_id} is already stored")
        if not self.has_room():
            raise RuntimeError(
                f"capacity {self.capacity} exceeded; evict before admitting"
            )
        version.admitted_at = t
        version.last_access = t
        self.by_id[version.version_id] = version
        self.chains.setdefault(version.key, []).append(version)
        if self.capacity is not None and len(self.by_id) > self.capacity:
            raise RuntimeError("capacity invariant failed after admit")

    def evict(self, version_id: int) -> Version:
        version = self.by_id.pop(version_id, None)
        if version is None:
            raise KeyError(f"version {version_id} is not stored")
        chain = self.chains[version.key]
        self.chains[version.key] = [
            item for item in chain if item.version_id != version_id
        ]
        if not self.chains[version.key]:
            del self.chains[version.key]
        return version

    def mark_retrieved(self, version_ids: list[int], t: int) -> None:
        """Count a lookup return. Fact admission does not call this."""
        for version_id in version_ids:
            version = self.by_id.get(version_id)
            if version is None:
                raise KeyError(f"retrieved version {version_id} is not stored")
            version.usage += 1
            version.last_access = t
