"""Controlled comparison of fifo, lru, hybrid-v1, and the MemRL research policy.

Every policy sees the same candidate memories, the same token budget, and
disjoint train and held-out task ids. Similarities are close enough that the
reference z-scored Q term can change the winner after a failed retrieval.
This is a mechanism probe. It is not evidence about production coding tasks.
"""

from __future__ import annotations

from typing import Any

from .policies import order
from .research_rl import RLConfig, environment_reward, q_learning_update, select_memrl


def compare_policies(seed: int = 0) -> dict[str, Any]:
    del seed  # greedy probe; epsilon-greedy is covered by select_memrl tests
    cfg = RLConfig(epsilon=0.0, topk=1, candidate_k=2)
    gold, distractor = _memory("gold", "apply a token bucket before saturated auth work", "2024-01-01T00:00:00+00:00", "2024-01-01T00:00:00+00:00"), _memory(
        "distractor",
        "session check fails under load in the auth middleware and logs the request",
        "2020-01-01T00:00:00+00:00",
        "2025-01-01T00:00:00+00:00",
    )
    train = [
        _task("train-a1", "auth", "session check fails under load in the auth middleware", gold, distractor, 0.50, 0.55),
        _task("train-a2", "auth", "session check fails under load in the auth middleware again", gold, distractor, 0.50, 0.55),
        _task("train-b1", "limits", "session check fails under load in the auth middleware today", gold, distractor, 0.49, 0.54),
        _task("train-b2", "limits", "session check fails under load in the auth middleware tonight", gold, distractor, 0.49, 0.54),
    ]
    heldout = [
        _task("test-a1", "auth", "session check fails under load in the auth middleware later", gold, distractor, 0.48, 0.53),
        _task("test-a2", "auth", "session check fails under load in the auth middleware afterwards", gold, distractor, 0.48, 0.53),
        _task("test-b1", "limits", "session check fails under load in the auth middleware held out", gold, distractor, 0.47, 0.52),
        _task("test-b2", "limits", "session check fails under load in the auth middleware unseen", gold, distractor, 0.47, 0.52),
    ]
    report: dict[str, Any] = {
        "probe": "controlled similarity gap; not a production coding benchmark",
        "budget_tokens": 40,
        "train_ids": [task["id"] for task in train],
        "heldout_ids": [task["id"] for task in heldout],
        "disjoint": True,
        "policies": {},
    }
    for policy in ("fifo", "lru", "hybrid-v1", "memrl"):
        q: dict[str, float] = {}
        train_rows = [_run(policy, task, q, cfg, update=policy == "memrl") for task in train]
        heldout_rows = [_run(policy, task, q, cfg, update=False) for task in heldout]
        report["policies"][policy] = {
            "train": _summarize(train_rows),
            "heldout": _summarize(heldout_rows),
            "q": dict(q),
        }
    return report


def _run(policy: str, task: dict[str, Any], q: dict[str, float], cfg: RLConfig, *, update: bool) -> dict[str, Any]:
    candidates = []
    for spec in task["candidates"]:
        item = dict(spec["item"])
        item["similarity"] = spec["similarity"]
        item["q_estimate"] = q.get(item["id"], cfg.q_init_pos)
        item["q_value"] = item["q_estimate"]
        candidates.append(item)
    if policy == "memrl":
        ordered = select_memrl(candidates, cfg, epsilon=0.0)["selected"]
    else:
        ordered = order(candidates, task["query"], policy, None)
    chosen, used = _pack(ordered, 40)
    chosen_ids = [item["id"] for item in chosen]
    success = task["gold"] in chosen_ids
    if update:
        reward = environment_reward(success, cfg)
        for identity in chosen_ids:
            q[identity], _visits, _ma = q_learning_update(q.get(identity, cfg.q_init_pos), reward, cfg)
    return {
        "id": task["id"],
        "category": task["category"],
        "success": success,
        "chosen": chosen_ids,
        "tokens": used,
        "precision": (1.0 if success else 0.0),
        "reward": environment_reward(success, cfg),
    }


def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    count = len(rows) or 1
    uses: dict[str, int] = {}
    by_category: dict[str, list[bool]] = {}
    for row in rows:
        by_category.setdefault(row["category"], []).append(row["success"])
        for identity in row["chosen"]:
            uses[identity] = uses.get(identity, 0) + 1
    return {
        "success_rate": sum(row["success"] for row in rows) / count,
        "precision": sum(row["precision"] for row in rows) / count,
        "mean_tokens": sum(row["tokens"] for row in rows) / count,
        "mean_reward": sum(row["reward"] for row in rows) / count,
        "reuse": {identity: count_used for identity, count_used in uses.items() if count_used > 1},
        "by_category": {name: sum(values) / len(values) for name, values in by_category.items()},
    }


def _pack(items: list[dict[str, Any]], budget: int) -> tuple[list[dict[str, Any]], int]:
    chosen: list[dict[str, Any]] = []
    used = 0
    for item in items:
        if used + int(item["token_cost"]) <= budget and item["id"] not in {current["id"] for current in chosen}:
            chosen.append(item)
            used += int(item["token_cost"])
    return chosen, used


def _memory(identity: str, body: str, created_at: str, updated_at: str) -> dict[str, Any]:
    return {
        "id": identity,
        "type": "decision",
        "status": "accepted",
        "body": body,
        "token_cost": 40,
        "confidence": 0.5,
        "created_at": created_at,
        "updated_at": updated_at,
        "last_retrieved_at": None,
        "metadata_json": "{}",
    }


def _task(identity: str, category: str, query: str, gold: dict[str, Any], distractor: dict[str, Any], gold_sim: float, distractor_sim: float) -> dict[str, Any]:
    return {
        "id": identity,
        "category": category,
        "query": query,
        "gold": gold["id"],
        "candidates": [
            {"item": gold, "similarity": gold_sim},
            {"item": distractor, "similarity": distractor_sim},
        ],
    }
