"""Project-scoped consolidation that keeps every original memory."""

from __future__ import annotations

import json
import re
from typing import Any

STOP = {
    "the", "and", "for", "with", "via", "agent", "project", "this", "that", "from", "into",
    "memory", "observed", "during", "only", "than", "then", "have", "has", "was", "were",
    "are", "not", "but", "its", "our", "use", "used", "using",
}


def tokens(text: str) -> set[str]:
    return {word for word in re.findall(r"[a-z0-9_/-]{3,}", text.lower()) if word not in STOP}


def jaccard(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def consolidate_new(connection: Any, project_id: str, memory_id: str, stamp: str) -> None:
    current = _row(connection, project_id, memory_id)
    if current is None:
        return
    current_tokens = tokens(current["body"])
    others = [
        dict(row)
        for row in connection.execute(
            "SELECT * FROM shared_memories WHERE project_id=? AND id!=?",
            (project_id, memory_id),
        )
    ]
    for other in others:
        if other["type"] != current["type"]:
            _maybe_support(connection, project_id, current, other, stamp)
            continue
        score = jaccard(current_tokens, tokens(other["body"]))
        if score >= 0.45 and current["type"] == "decision" and _explicit_supersession(current["body"]):
            _link(connection, project_id, current["id"], other["id"], "supersedes", stamp)
            if other["status"] not in {"rejected", "superseded"}:
                connection.execute(
                    "UPDATE shared_memories SET status='superseded', updated_at=? WHERE id=? AND project_id=?",
                    (stamp, other["id"], project_id),
                )
            continue
        if score >= 0.45 and current["type"] in {"claim", "decision", "proposal"} and _negated(current["body"]) != _negated(other["body"]):
            _link(connection, project_id, current["id"], other["id"], "contradicts", stamp)
            _meta(connection, current, {"conflict": True}, stamp)
            _meta(connection, other, {"conflict": True}, stamp)
            current = _row(connection, project_id, memory_id) or current
            continue
        if score >= 0.82:
            _link(connection, project_id, current["id"], other["id"], "near_duplicate", stamp)
            if len(current["body"]) <= len(other["body"]):
                _meta(connection, current, {"canonical_id": other["id"]}, stamp)
                current = _row(connection, project_id, memory_id) or current
    _promote(connection, project_id, memory_id, stamp)


def _maybe_support(connection: Any, project_id: str, current: dict[str, Any], other: dict[str, Any], stamp: str) -> None:
    factual = {"claim", "decision", "proposal", "task"}
    evidence_types = {"evidence", "experiment_result"}
    if current["type"] in evidence_types and other["type"] in factual:
        evidence, target = current, other
    elif other["type"] in evidence_types and current["type"] in factual:
        evidence, target = other, current
    else:
        return
    if len(tokens(evidence["body"]) & tokens(target["body"])) < 2:
        return
    _link(connection, project_id, evidence["id"], target["id"], "supports", stamp)
    _promote(connection, project_id, target["id"], stamp)


def _promote(connection: Any, project_id: str, memory_id: str, stamp: str) -> None:
    row = _row(connection, project_id, memory_id)
    if row is None or row["status"] not in {"proposed", "under_review"}:
        return
    support = connection.execute(
        """SELECT COUNT(*) AS n FROM memory_links
           WHERE project_id=? AND target_id=? AND relation='supports'""",
        (project_id, memory_id),
    ).fetchone()["n"]
    if row["status"] == "proposed" and support >= 1:
        connection.execute(
            "UPDATE shared_memories SET status='under_review', updated_at=? WHERE id=? AND project_id=? AND status='proposed'",
            (stamp, memory_id, project_id),
        )
        row = _row(connection, project_id, memory_id) or row
    if row["status"] == "under_review" and support >= 2 and float(row["confidence"] or 0) >= 0.7:
        connection.execute(
            "UPDATE shared_memories SET status='accepted', updated_at=? WHERE id=? AND project_id=? AND status='under_review'",
            (stamp, memory_id, project_id),
        )


def _explicit_supersession(body: str) -> bool:
    text = body.lower()
    return "supersedes" in text or "replaces the previous" in text


def _negated(body: str) -> bool:
    return bool(re.search(r"\b(no longer|not|never|isn't|is not|does not|doesn't|cannot|can't)\b", body.lower()))


def _link(connection: Any, project_id: str, source: str, target: str, relation: str, stamp: str) -> None:
    connection.execute(
        """INSERT OR IGNORE INTO memory_links
           (id, project_id, source_id, target_id, relation, note, created_at)
           VALUES (lower(hex(randomblob(16))), ?, ?, ?, ?, '', ?)""",
        (project_id, source, target, relation, stamp),
    )


def _meta(connection: Any, row: dict[str, Any], patch: dict[str, Any], stamp: str) -> None:
    try:
        current = json.loads(row.get("metadata_json") or "{}")
    except json.JSONDecodeError:
        current = {}
    if not isinstance(current, dict):
        current = {}
    current.update(patch)
    connection.execute(
        "UPDATE shared_memories SET metadata_json=?, updated_at=? WHERE id=? AND project_id=?",
        (json.dumps(current, sort_keys=True, separators=(",", ":")), stamp, row["id"], row["project_id"]),
    )


def _row(connection: Any, project_id: str, memory_id: str) -> dict[str, Any] | None:
    row = connection.execute(
        "SELECT * FROM shared_memories WHERE id=? AND project_id=?",
        (memory_id, project_id),
    ).fetchone()
    return dict(row) if row else None
