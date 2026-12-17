"""Retrieval policies. memrl is the learned default; hybrid-v1 is the deterministic fallback."""

from __future__ import annotations

import json
import os
import re
from datetime import UTC, datetime
from typing import Any

WEIGHTS = {"verified": 8, "implemented": 6, "accepted": 5, "under_review": 2, "proposed": 1, "rejected": -5, "superseded": -6}
SAFE = {"hybrid-v1", "fifo", "lru"}
LEARNED = {"memrl"}
RETIRED = {"dqn", "ppo"}


def resolve(requested: str | None) -> tuple[str, str | None, dict[str, Any] | None]:
    name = (requested or os.environ.get("MEMRL_POLICY") or "memrl").strip().lower()
    if name in SAFE or name in LEARNED:
        return name, None, None
    if name in RETIRED:
        return "hybrid-v1", f"{name} is a retired custom policy and is not loaded; fallback hybrid-v1", None
    return "hybrid-v1", f"unknown policy {name}; fallback hybrid-v1", None


def order(items: list[dict[str, Any]], query: str, policy: str, spec: dict[str, Any] | None) -> list[dict[str, Any]]:
    ranked = [dict(item) for item in items]
    if policy == "fifo":
        return sorted(ranked, key=lambda item: (item.get("created_at") or "", item.get("id") or ""))
    if policy == "lru":
        return sorted(ranked, key=lambda item: (item.get("last_retrieved_at") or item.get("updated_at") or "", item.get("id") or ""), reverse=True)
    for item in ranked:
        item["score"] = _hybrid(item, query)
    return sorted(ranked, key=lambda item: (item["score"], item.get("updated_at") or ""), reverse=True)


def _hybrid(item: dict[str, Any], query: str) -> float:
    words = re.findall(r"[A-Za-z0-9_/-]+", query.lower())
    body = str(item.get("body") or "").lower()
    lexical = sum(word in body for word in words)
    score = WEIGHTS.get(str(item.get("status")), 0) + 3 * lexical
    if item.get("type") in {"decision", "experiment_result"}:
        score += 2
    score += float(item.get("confidence") or 0.5) * 2
    if _fresh(str(item.get("updated_at") or "")):
        score += 1
    if any(word in body for word in words if "/" in word or word.endswith(".py")):
        score += 3
    if re.search(r"\b(decision|decide)\b", query, re.I) and item.get("type") == "decision":
        score += 1
    if re.search(r"\b(task|todo)\b", query, re.I) and item.get("type") == "task":
        score += 1
    if re.search(r"\b(evidence|test)\b", query, re.I) and item.get("type") == "evidence":
        score += 1
    try:
        meta = json.loads(item.get("metadata_json") or "{}")
    except json.JSONDecodeError:
        meta = {}
    if isinstance(meta, dict) and meta.get("canonical_id"):
        score -= 4
    return score


def _fresh(stamp: str) -> bool:
    try:
        moment = datetime.fromisoformat(stamp)
    except ValueError:
        return False
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    return (datetime.now(UTC) - moment).days <= 14
