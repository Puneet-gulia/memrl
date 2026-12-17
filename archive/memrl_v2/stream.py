"""Deterministic episodes for the four approved suites.

The stream is a function of the seed and the suite. It does not read a
memory bank, so queries are fixed before any retention decision.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from memrl_v2.config import SUITES, RunConfig
from memrl_v2.schema import (
    ATTRIBUTES,
    ENTITY,
    VALUES,
    FactEvent,
    Query,
    QueryEvent,
    Record,
)


@dataclass
class Episode:
    seed: int
    suite: str
    switch_at: int | None
    events: list[FactEvent | QueryEvent]
    records: list[Record]

    def record(self, record_id: int) -> Record:
        for item in self.records:
            if item.record_id == record_id:
                return item
        raise KeyError(record_id)

    def signature(self) -> list[tuple]:
        """Comparable snapshot used by determinism tests."""
        rows: list[tuple] = []
        for event in self.events:
            if isinstance(event, FactEvent):
                record = self.record(event.record_id)
                rows.append(
                    (
                        "fact",
                        event.t,
                        record.record_id,
                        record.attribute,
                        record.value,
                        record.kind,
                        record.t_from,
                        record.t_to,
                        record.supersedes,
                        round(record.noisy_importance, 6),
                    )
                )
            else:
                query = event.query
                rows.append(
                    (
                        "query",
                        event.t,
                        query.kind,
                        query.attribute,
                        query.t_query,
                        query.t_ref,
                    )
                )
        return rows


def generate_episode(cfg: RunConfig, seed: int, suite: str) -> Episode:
    """Build one episode. ``bank`` is intentionally not a parameter."""
    if suite not in SUITES:
        raise ValueError(f"unknown suite {suite!r}; expected one of {SUITES}")
    rng = random.Random(
        f"{suite}:{seed}:{cfg.max_steps}:{cfg.fact_probability}:{cfg.noise_level}:{cfg.kind_flip_prob}"
    )
    order = list(ATTRIBUTES)
    rng.shuffle(order)
    weights = _zipf_weights(len(order), cfg.topic_skew)
    varying = [name for name in order if name != "preference"]
    group_a = varying[:3]
    group_b = varying[3:6]
    switch_at = None
    if suite == "shift":
        low = max(1, cfg.max_steps // 3)
        high = max(low + 1, (2 * cfg.max_steps) // 3)
        switch_at = rng.randint(low, high - 1)

    records: list[Record] = []
    events: list[FactEvent | QueryEvent] = []
    next_id = 1
    query_id = 1
    critical_placed = False
    horizon = cfg.max_steps

    for t in range(horizon):
        queryable = _queryable(records, t)
        draw_fact = rng.random() < cfg.fact_probability or not queryable
        if draw_fact or not queryable:
            record, next_id = _make_record(
                rng,
                cfg,
                suite,
                t,
                horizon,
                next_id,
                records,
                order,
                weights,
                group_a,
                group_b,
                switch_at,
                critical_placed,
            )
            if record.kind == "critical":
                critical_placed = True
            records.append(record)
            events.append(FactEvent(t=t, record_id=record.record_id))
            continue
        query = _make_query(
            rng, suite, t, records, order, weights, group_a, group_b, switch_at, query_id
        )
        if query is None:
            record, next_id = _make_record(
                rng,
                cfg,
                suite,
                t,
                horizon,
                next_id,
                records,
                order,
                weights,
                group_a,
                group_b,
                switch_at,
                critical_placed,
            )
            if record.kind == "critical":
                critical_placed = True
            records.append(record)
            events.append(FactEvent(t=t, record_id=record.record_id))
            continue
        query_id += 1
        events.append(QueryEvent(t=t, query=query))

    return Episode(
        seed=seed,
        suite=suite,
        switch_at=switch_at,
        events=events,
        records=records,
    )


def _zipf_weights(count: int, skew: float) -> list[float]:
    raw = [1.0 / (index + 1) ** skew for index in range(count)]
    total = sum(raw)
    return [value / total for value in raw]


def _queryable(records: list[Record], t: int) -> bool:
    return any(record.kind != "noise" and record.t_from < t for record in records)


def _current(records: list[Record], t: int) -> list[Record]:
    return [
        record
        for record in records
        if record.kind != "noise" and record.t_from <= t < record.t_to
    ]


def _make_record(
    rng: random.Random,
    cfg: RunConfig,
    suite: str,
    t: int,
    horizon: int,
    next_id: int,
    records: list[Record],
    order: list[str],
    weights: list[float],
    group_a: list[str],
    group_b: list[str],
    switch_at: int | None,
    critical_placed: bool,
) -> tuple[Record, int]:
    if suite == "rare_critical" and not critical_placed:
        return _new_record(
            rng, cfg, next_id, t, horizon, "allergy", "peanuts", "critical", None
        ), next_id + 1

    force_update = (
        suite == "supersession"
        and t >= horizon // 2
        and not any(record.supersedes is not None for record in records)
        and bool(_current(records, t))
    )
    update_p = 0.5 if suite == "supersession" else 0.08
    currents = _current(records, t)
    if currents and (force_update or rng.random() < update_p):
        old = rng.choice(currents)
        choices = [value for value in VALUES[old.attribute] if value != old.value]
        value = rng.choice(choices) if choices else old.value + "-next"
        old.t_to = t
        record = _new_record(
            rng, cfg, next_id, t, horizon, old.attribute, value, "update", old.record_id
        )
        return record, next_id + 1

    if rng.random() < 0.12 and suite != "rare_critical":
        record = _new_record(
            rng,
            cfg,
            next_id,
            t,
            horizon,
            "noise",
            f"n{next_id}",
            "noise",
            None,
        )
        return record, next_id + 1

    attribute = _sample_attribute(
        rng, suite, t, order, weights, group_a, group_b, switch_at
    )
    value = rng.choice(VALUES[attribute])
    kind = "stable"
    if suite == "rare_critical" and attribute == "allergy":
        kind = "critical"
    record = _new_record(rng, cfg, next_id, t, horizon, attribute, value, kind, None)
    return record, next_id + 1


def _sample_attribute(
    rng: random.Random,
    suite: str,
    t: int,
    order: list[str],
    weights: list[float],
    group_a: list[str],
    group_b: list[str],
    switch_at: int | None,
) -> str:
    if suite == "shift":
        if rng.random() < 0.25:
            return "preference"
        pool = group_a if switch_at is not None and t < switch_at else group_b
        return rng.choice(pool)
    return rng.choices(order, weights=weights, k=1)[0]


def _new_record(
    rng: random.Random,
    cfg: RunConfig,
    record_id: int,
    t: int,
    horizon: int,
    attribute: str,
    value: str,
    kind: str,
    supersedes: int | None,
) -> Record:
    if kind == "critical" and rng.random() < cfg.kind_flip_prob:
        kind = "stable"
    base = 0.2 if attribute in ATTRIBUTES else 0.05
    noisy = min(1.0, max(0.0, base + rng.gauss(0.0, cfg.noise_level)))
    text = f"The user's {attribute} is {value}."
    return Record(
        record_id=record_id,
        entity=ENTITY,
        attribute=attribute,
        value=value,
        kind=kind,
        t_from=t,
        t_to=horizon,
        noisy_importance=noisy,
        supersedes=supersedes,
        text=text,
    )


def _make_query(
    rng: random.Random,
    suite: str,
    t: int,
    records: list[Record],
    order: list[str],
    weights: list[float],
    group_a: list[str],
    group_b: list[str],
    switch_at: int | None,
    query_id: int,
) -> Query | None:
    currents = _current(records, t)
    superseded = [
        record
        for record in records
        if record.kind != "noise" and record.t_to <= t and record.t_from < record.t_to
    ]
    changes = [
        record
        for record in records
        if record.supersedes is not None and record.t_from <= t
    ]
    if suite == "supersession":
        roll = rng.random()
        preference = "current" if roll < 0.4 else "historical" if roll < 0.7 else "change"
    elif suite == "rare_critical":
        preference = "current"
    else:
        roll = rng.random()
        preference = "current" if roll < 0.75 else "historical" if roll < 0.9 else "change"

    if preference == "change" and changes:
        chosen = rng.choice(changes)
        return Query(query_id, "change", chosen.entity, chosen.attribute, t, None)
    if preference == "historical" and superseded:
        chosen = rng.choice(superseded)
        return Query(
            query_id, "historical", chosen.entity, chosen.attribute, t, chosen.t_from
        )
    if not currents:
        return None
    if suite == "rare_critical" and rng.random() < 0.25:
        critical = [
            record
            for record in currents
            if record.attribute == "allergy" or record.kind == "critical"
        ]
        if critical:
            chosen = rng.choice(critical)
            return Query(query_id, "current", chosen.entity, chosen.attribute, t, None)
    if suite == "shift":
        pool = group_a if switch_at is not None and t < switch_at else group_b
        if rng.random() < 0.25:
            pool = ["preference"]
        focused = [record for record in currents if record.attribute in pool]
        if focused:
            chosen = rng.choice(focused)
            return Query(query_id, "current", chosen.entity, chosen.attribute, t, None)
    if suite == "stationary":
        attr = rng.choices(order, weights=weights, k=1)[0]
        focused = [record for record in currents if record.attribute == attr]
        if focused:
            chosen = rng.choice(focused)
            return Query(query_id, "current", chosen.entity, chosen.attribute, t, None)
    chosen = rng.choice(currents)
    return Query(query_id, "current", chosen.entity, chosen.attribute, t, None)
