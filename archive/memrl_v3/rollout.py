"""Semi-Markov admission rollout on the frozen temporal environment.

A decision exists only for a new version or for a restatement of a version
that is not currently stored. Query rewards between two decisions are bundled.
The world, store, and checker are the Phase 1 objects.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from memrl_v2.schema import FactEvent, QueryEvent
from memrl_v2.stream import Episode
from memrl_v3.features import FEATURE_DIM, ActionSet, QueryMix, build_actions
from memrl_v3.retrieve import classify, required_versions, retrieve
from memrl_v3.store import TemporalStore
from memrl_v3.world import Version, WorldLog

GAMMA = 0.99


def semi_markov_return(rewards: list[float], gamma: float = GAMMA) -> tuple[float, float]:
    """``R_L`` and ``gamma^L`` for rewards observed on the L steps after an action."""
    if gamma <= 0.0 or gamma > 1.0:
        raise ValueError("gamma must lie in (0, 1]")
    bundled = 0.0
    for index, reward in enumerate(rewards):
        bundled += (gamma ** index) * reward
    return bundled, gamma ** len(rewards)


def double_dqn_target(
    q_online: np.ndarray,
    q_target: np.ndarray,
    reward: float,
    discount: float,
    done: bool,
) -> float:
    """Semi-Markov Double DQN target. Terminal transitions do not bootstrap."""
    if done:
        return float(reward)
    if q_online.shape != q_target.shape or q_online.size == 0:
        raise ValueError("online and target values must be a non-empty legal set")
    action = int(np.argmax(q_online))
    return float(reward + discount * q_target[action])


@dataclass
class Transition:
    """One decision, the bundled return until the next decision, and that next state."""

    chosen: np.ndarray
    next_features: np.ndarray | None
    reward: float
    discount: float
    done: bool
    n_steps: int
    raw_rewards: list[float]


@dataclass
class DecisionView:
    t: int
    candidate_id: int
    attribute: str
    value: str
    t_from: int
    open: bool
    readmission: bool
    confirmations: int
    labels: tuple[str, ...]
    chosen: str
    victim_id: int | None
    q_values: list[float] | None
    bank: list[dict]
    following: list[dict] = field(default_factory=list)


@dataclass
class RolloutStats:
    queries: int = 0
    hits: int = 0
    absent: int = 0
    retrieval: int = 0
    admits: int = 0
    rejects: int = 0
    replacements: int = 0
    readmissions: int = 0
    readmission_accepts: int = 0
    decisions: int = 0
    peak_occupancy: int = 0
    occupancy_total: int = 0
    critical_queries: int = 0
    critical_hits: int = 0
    critical_ids: set[int] = field(default_factory=set)
    loss_total: float = 0.0
    loss_updates: int = 0
    q_total: float = 0.0
    q_count: int = 0

    @property
    def success_rate(self) -> float:
        return self.hits / self.queries if self.queries else 0.0

    @property
    def absent_rate(self) -> float:
        return self.absent / self.queries if self.queries else 0.0

    @property
    def retrieval_rate(self) -> float:
        return self.retrieval / self.queries if self.queries else 0.0

    @property
    def mean_loss(self) -> float:
        return self.loss_total / self.loss_updates if self.loss_updates else 0.0

    @property
    def mean_q(self) -> float:
        return self.q_total / self.q_count if self.q_count else 0.0

    @property
    def mean_occupancy(self) -> float:
        return self.occupancy_total / self.decisions if self.decisions else 0.0

    @property
    def critical_retention(self) -> float | None:
        if not self.critical_queries:
            return None
        return self.critical_hits / self.critical_queries


class DecisionPolicy:
    """Selects a legal index and may learn from the resulting transition."""

    def act(self, actions: ActionSet, explore: bool) -> int:
        raise NotImplementedError

    def observe(self, transition: Transition) -> float | None:
        return None

    def last_values(self) -> list[float] | None:
        return None


def apply_action(
    store: TemporalStore,
    candidate: Version,
    actions: ActionSet,
    index: int,
    t: int,
) -> tuple[str, int | None]:
    """Reject, fill the free seat, or replace exactly one other resident."""
    if index < 0 or index >= len(actions.labels) or not actions.mask[index]:
        raise RuntimeError("selected action is not legal")
    label = actions.labels[index]
    if label == "reject":
        return "reject", None
    if label == "admit":
        if not store.has_room():
            raise RuntimeError("free-seat admission was offered on a full bank")
        store.admit(candidate, t)
        return "admit", None
    victim = actions.version_ids[index]
    if victim is None or victim == candidate.version_id:
        raise RuntimeError("replacement victim must be a different resident")
    if store.has_room():
        raise RuntimeError("replacement was offered while a seat was free")
    store.evict(victim)
    store.admit(candidate, t)
    return "replace", victim


def rollout(
    episode: Episode,
    policy: DecisionPolicy,
    capacity: int = 4,
    limit: int = 2,
    horizon: int = 200,
    gamma: float = GAMMA,
    trace: bool = False,
    explore: bool = True,
) -> tuple[RolloutStats, list[Transition], list[DecisionView]]:
    """Play one episode. Features are copied at the decision, before later edits."""
    world = WorldLog()
    store = TemporalStore(capacity)
    queries = QueryMix()
    stats = RolloutStats()
    transitions: list[Transition] = []
    views: list[DecisionView] = []
    pending: np.ndarray | None = None
    pending_rewards: list[float] | None = None
    critical_ids: set[int] = set()

    def finish(done: bool, nxt: ActionSet | None) -> None:
        nonlocal pending, pending_rewards
        if pending is None:
            if pending_rewards:
                raise RuntimeError("rewards occurred before the first decision")
            return
        rewards = pending_rewards or []
        bundled, discount = semi_markov_return(rewards, gamma)
        if pending.shape != (FEATURE_DIM,):
            raise RuntimeError("stored action features have the wrong width")
        next_features = None if done else None if nxt is None else np.array(nxt.features, copy=True)
        if not done and (next_features is None or next_features.ndim != 2):
            raise RuntimeError("a nonterminal transition needs the next candidate's legal actions")
        transition = Transition(
            chosen=np.array(pending, copy=True),
            next_features=next_features,
            reward=bundled,
            discount=discount,
            done=done,
            n_steps=len(rewards),
            raw_rewards=list(rewards),
        )
        loss = policy.observe(transition)
        if loss is not None:
            stats.loss_total += loss
            stats.loss_updates += 1
        transitions.append(transition)
        pending = None
        pending_rewards = None

    for event in episode.events:
        if isinstance(event, FactEvent):
            record = episode.record(event.record_id)
            ingest = world.ingest(record)
            if record.kind == "critical":
                critical_ids.add(ingest.version.version_id)
                stats.critical_ids.add(ingest.version.version_id)
            stored_duplicate = ingest.kind == "duplicate" and store.contains(ingest.version.version_id)
            if stored_duplicate:
                if pending_rewards is not None:
                    pending_rewards.append(0.0)
                continue
            if ingest.kind not in ("duplicate", "created"):
                raise RuntimeError(f"unknown ingest kind {ingest.kind}")
            actions = build_actions(
                world,
                store,
                ingest.version,
                queries,
                event.t,
                horizon,
                capacity,
                limit,
            )
            if pending is not None:
                finish(False, actions)
            index = policy.act(actions, explore=explore)
            values = policy.last_values()
            if values is not None:
                stats.q_total += float(values[index])
                stats.q_count += 1
            bank_before = _bank_snapshot(store) if trace else None
            kind, victim = apply_action(store, ingest.version, actions, index, event.t)
            stats.decisions += 1
            stats.peak_occupancy = max(stats.peak_occupancy, len(store))
            stats.occupancy_total += len(store)
            readmission = ingest.kind == "duplicate"
            if readmission:
                stats.readmissions += 1
                if kind != "reject":
                    stats.readmission_accepts += 1
            if kind == "reject":
                stats.rejects += 1
            elif kind == "admit":
                stats.admits += 1
            else:
                stats.replacements += 1
            if trace:
                views.append(
                    DecisionView(
                        t=event.t,
                        candidate_id=ingest.version.version_id,
                        attribute=ingest.version.attribute,
                        value=ingest.version.value,
                        t_from=ingest.version.t_from,
                        open=ingest.version.open,
                        readmission=readmission,
                        confirmations=ingest.version.confirmations,
                        labels=actions.labels,
                        chosen=actions.labels[index],
                        victim_id=victim,
                        q_values=None if values is None else [float(value) for value in values],
                        bank=bank_before or [],
                    )
                )
            pending = actions.features[index]
            pending_rewards = []
            if store.capacity is not None and len(store) > store.capacity:
                raise RuntimeError("store exceeded its capacity")
            continue
        if not isinstance(event, QueryEvent):
            raise TypeError(f"unknown event {type(event)}")
        needed = required_versions(world, event.query)
        returned = retrieve(world, store, event.query, limit)
        outcome = classify(needed, store, returned)
        reward = 1.0 if outcome == "hit" else 0.0
        if pending_rewards is None:
            raise RuntimeError("query reward occurred before any admission decision")
        pending_rewards.append(reward)
        queries.observe(event.query.attribute)
        if outcome == "hit":
            stats.hits += 1
        elif outcome == "absent":
            stats.absent += 1
        elif outcome == "retrieval":
            stats.retrieval += 1
        else:
            raise RuntimeError(f"unknown outcome {outcome}")
        stats.queries += 1
        if critical_ids and any(version.version_id in critical_ids for version in needed):
            stats.critical_queries += 1
            if outcome == "hit":
                stats.critical_hits += 1
        if trace and views:
            views[-1].following.append(
                {
                    "t": event.query.t_query,
                    "kind": event.query.kind,
                    "attribute": event.query.attribute,
                    "outcome": outcome,
                }
            )
        if returned:
            store.mark_retrieved(returned, event.query.t_query)
    finish(True, None)
    if stats.hits + stats.absent + stats.retrieval != stats.queries:
        raise RuntimeError("outcome counts do not add up to the query count")
    return stats, transitions, views


def _bank_snapshot(store: TemporalStore) -> list[dict]:
    rows = []
    for version in store.versions():
        rows.append(
            {
                "version_id": version.version_id,
                "attribute": version.attribute,
                "value": version.value,
                "t_from": version.t_from,
                "open": version.open,
                "usage": version.usage,
                "confirmations": version.confirmations,
                "admitted_at": version.admitted_at,
            }
        )
    return rows
