"""FIFO, LRU, LFU, and an unlimited-capacity diagnostic.

Cache policies always admit a new version, and they also decide readmission
when an open value returns after eviction. They are not called when that
value is already stored. FIFO orders residents by the latest admission time.
LRU orders them by last retrieval time, falling back to admission time until
the first retrieval. LFU orders them by retrieval count. Admission and
readmission do not increment usage.
"""

from __future__ import annotations

from memrl_v3.store import TemporalStore
from memrl_v3.world import Version


def victim(store: TemporalStore, policy: str) -> int:
    residents = store.versions()
    if not residents:
        raise RuntimeError(f"{policy} victim selection requires a resident")
    if policy == "fifo":
        chosen = min(residents, key=lambda item: (_admission(item), item.version_id))
    elif policy == "lru":
        chosen = min(
            residents,
            key=lambda item: (item.last_access, _admission(item), item.version_id),
        )
    elif policy == "lfu":
        chosen = min(
            residents,
            key=lambda item: (item.usage, _admission(item), item.version_id),
        )
    else:
        raise ValueError(f"unknown eviction policy {policy}")
    return chosen.version_id


def _admission(version: Version) -> int:
    if version.admitted_at is None:
        raise RuntimeError(f"version {version.version_id} has no admission time")
    return version.admitted_at


def admit_new(store: TemporalStore, version: Version, policy: str, t: int) -> str:
    """Admit ``version`` at time ``t``, evicting one resident when full.

    Returns ``admit`` or ``replace``. Unlimited capacity never replaces.
    ``t`` becomes the resident's admission time. Usage is left unchanged.
    """
    if policy == "unlimited" or store.has_room():
        store.admit(version, t)
        return "admit"
    if policy not in ("fifo", "lru", "lfu"):
        raise ValueError(f"unknown policy {policy}")
    store.evict(victim(store, policy))
    store.admit(version, t)
    return "replace"
