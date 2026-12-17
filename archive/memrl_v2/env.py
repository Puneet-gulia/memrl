"""One episode loop shared by every retention policy."""

from __future__ import annotations

from dataclasses import dataclass, field

from memrl_v2.bank import MemoryBank, Observation, QueryHistory, featurize
from memrl_v2.config import RunConfig
from memrl_v2.schema import (
    FactEvent,
    QueryEvent,
    answers_available,
    is_correct,
    is_stale,
)
from memrl_v2.stream import Episode, generate_episode


@dataclass
class EpisodeStats:
    seed: int
    suite: str
    policy: str
    success_rate: float
    n_queries: int
    n_hits: int
    n_change: int
    n_change_hits: int
    absent_misses: int
    in_bank_misses: int
    stale_answers: int
    mean_occupancy: float
    mean_retrieved: float
    ranker_sha: str = ""
    extra: dict = field(default_factory=dict)


class MemoryEnv:
    """Fact steps take a slot action. Query steps call the shared ranker."""

    def __init__(self, cfg: RunConfig, ranker):
        self.cfg = cfg
        self.ranker = ranker
        self.bank = MemoryBank(cfg.memory_capacity)
        self.history = QueryHistory()
        self.episode: Episode | None = None
        self.pos = 0

    def reset(self, seed: int, suite: str) -> Observation:
        self.episode = generate_episode(self.cfg, seed, suite)
        return self._start()

    def reset_episode(self, episode: Episode) -> Observation:
        self.episode = episode
        return self._start()

    def _start(self) -> Observation:
        self.bank.reset()
        self.history = QueryHistory()
        self.pos = 0
        return self._observe()

    def step(self, action: int | None) -> tuple[Observation, float, bool, dict]:
        if self.episode is None:
            raise RuntimeError("reset the environment before stepping")
        event = self.episode.events[self.pos]
        reward = 0.0
        info: dict = {
            "t": event.t,
            "step_type": "fact" if isinstance(event, FactEvent) else "query",
            "occupancy": self.bank.occupancy(),
            "correct": None,
            "retrieved_ids": [],
            "n_retrieved": 0,
            "stale": False,
            "answers_in_bank": False,
            "query_kind": None,
        }
        if isinstance(event, FactEvent):
            if action is None:
                raise ValueError("fact steps require an action")
            if not 0 <= int(action) <= self.cfg.memory_capacity:
                raise ValueError(f"action {action} is outside 0..{self.cfg.memory_capacity}")
            record = self.episode.record(event.record_id)
            self.bank.apply(int(action), record, event.t)
            info["occupancy"] = self.bank.occupancy()
        else:
            if action is not None:
                raise ValueError("query steps do not take a retention action")
            retrieved = list(self.ranker.retrieve(event.query, self.bank, self.episode.records))
            self.bank.mark_used(retrieved, event.t)
            correct = is_correct(event.query, retrieved, self.episode.records)
            reward = 1.0 if correct else 0.0
            held = self.bank.held_ids()
            info.update(
                {
                    "correct": correct,
                    "retrieved_ids": retrieved,
                    "n_retrieved": len(retrieved),
                    "stale": is_stale(event.query, retrieved, self.episode.records),
                    "answers_in_bank": answers_available(
                        event.query, held, self.episode.records
                    ),
                    "query_kind": event.query.kind,
                    "occupancy": self.bank.occupancy(),
                }
            )
            self.history.observe(event.query.attribute)
        self.pos += 1
        done = self.pos >= len(self.episode.events)
        observation = self._terminal(event.t) if done else self._observe()
        return observation, reward, done, info

    def _observe(self) -> Observation:
        assert self.episode is not None
        event = self.episode.events[self.pos]
        candidate = None
        step_type = "query"
        if isinstance(event, FactEvent):
            candidate = self.episode.record(event.record_id)
            step_type = "fact"
        items, candidate_vector, pool, summary = featurize(
            self.bank,
            candidate,
            event.t,
            self.cfg.max_steps,
            self.history,
            self.cfg.memory_capacity,
            self.cfg.context_budget,
        )
        return Observation(
            step_type=step_type,
            t=event.t,
            slots=tuple(self.bank.slots),
            candidate_features=candidate_vector,
            item_features=items,
            pool=pool,
            summary=summary,
            occupancy=self.bank.occupancy(),
        )

    def _terminal(self, t: int) -> Observation:
        items, candidate_vector, pool, summary = featurize(
            self.bank,
            None,
            t,
            self.cfg.max_steps,
            self.history,
            self.cfg.memory_capacity,
            self.cfg.context_budget,
        )
        return Observation(
            step_type="done",
            t=t,
            slots=tuple(self.bank.slots),
            candidate_features=candidate_vector,
            item_features=items,
            pool=pool,
            summary=summary,
            occupancy=self.bank.occupancy(),
        )


def run_episode(
    env: MemoryEnv,
    policy,
    seed: int,
    suite: str,
    policy_name: str = "",
    ranker_sha: str = "",
    episode: Episode | None = None,
) -> EpisodeStats:
    """Run one episode. The policy is called only on fact steps."""
    if episode is None:
        observation = env.reset(seed, suite)
        used_suite = suite
        used_seed = seed
    else:
        observation = env.reset_episode(episode)
        used_suite = episode.suite
        used_seed = episode.seed
    hits = 0
    queries = 0
    change = 0
    change_hits = 0
    absent = 0
    in_bank = 0
    stale = 0
    occupancies: list[int] = []
    retrieved_counts: list[int] = []
    done = False
    while not done:
        if observation.step_type == "fact":
            action = int(policy(observation))
        elif observation.step_type == "query":
            action = None
        else:
            break
        observation, reward, done, info = env.step(action)
        occupancies.append(int(info["occupancy"]))
        if info["step_type"] == "query":
            queries += 1
            hits += int(reward)
            retrieved_counts.append(int(info["n_retrieved"]))
            stale += int(bool(info["stale"]))
            if info["query_kind"] == "change":
                change += 1
                change_hits += int(reward)
            if not info["answers_in_bank"]:
                absent += 1
            elif reward == 0.0:
                in_bank += 1
    return EpisodeStats(
        seed=used_seed,
        suite=used_suite,
        policy=policy_name,
        success_rate=(hits / queries) if queries else 0.0,
        n_queries=queries,
        n_hits=hits,
        n_change=change,
        n_change_hits=change_hits,
        absent_misses=absent,
        in_bank_misses=in_bank,
        stale_answers=stale,
        mean_occupancy=(sum(occupancies) / len(occupancies)) if occupancies else 0.0,
        mean_retrieved=(sum(retrieved_counts) / len(retrieved_counts)) if retrieved_counts else 0.0,
        ranker_sha=ranker_sha,
    )
