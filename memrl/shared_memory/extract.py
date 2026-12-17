"""Deterministic memory extraction with an optional local LLM hook."""

from __future__ import annotations

import json
import os
import re
import urllib.request
from typing import Any

TYPES = {"observation", "claim", "proposal", "decision", "experiment_result", "task", "evidence"}


def extract_memories(event: dict[str, Any], event_id: str) -> list[dict[str, Any]]:
    """Return proposed memories. Session lifecycle and empty signals yield nothing."""
    if event.get("kind") in {"session_start", "session_stop"}:
        return []
    agent = str(event.get("agent") or "hook")
    session_id = str(event.get("session_id") or "")
    source = f"event:{event_id}"
    base = {"agent": agent, "session_id": session_id, "source_ref": source, "metadata": {"extractor": "deterministic"}}
    memories: list[dict[str, Any]] = []
    kind = str(event.get("kind") or "")
    tool = str(event.get("tool") or kind)
    paths = ", ".join(event.get("paths") or []) or "project files"
    if kind == "file_edit":
        memories.append({**base, "type": "observation", "confidence": 0.55, "body": f"Agent modified {paths} via {tool}."})
    elif kind == "file_delete":
        memories.append({**base, "type": "observation", "confidence": 0.6, "body": f"Agent deleted {paths} via {tool}."})
    elif kind == "file_rename":
        memories.append({**base, "type": "observation", "confidence": 0.55, "body": f"Agent renamed or moved {paths} via {tool}."})
    elif kind == "test_result":
        outcome = "passed" if event.get("success") is True else "failed" if event.get("failed") else "ran"
        summary = str(event.get("result_summary") or "").strip()
        detail = f" Result: {summary}" if summary else ""
        memories.append({**base, "type": "evidence", "confidence": 0.72 if outcome == "passed" else 0.64, "body": f"Test activity {outcome} via {tool or 'tests'}.{detail}".strip()})
    elif kind == "error":
        memories.append({**base, "type": "observation", "confidence": 0.6, "body": f"Agent or tool failure observed during {tool or kind}."})
    elif kind == "git":
        subject = str(event.get("commit_subject") or "").strip()
        if subject:
            memory_type = "decision" if re.search(r"\b(decid|default policy|supersed)", subject, re.I) else "observation"
            memories.append({**base, "type": memory_type, "confidence": 0.66 if memory_type == "decision" else 0.5, "body": f"Git commit recorded: {subject}"})
        else:
            memories.append({**base, "type": "observation", "confidence": 0.45, "body": f"Git activity observed via {tool or 'git'}."})
    memories.extend(_from_hint(str(event.get("hint") or ""), base))
    memories.extend(_llm(event, base))
    return _dedupe(memories)


def _from_hint(hint: str, base: dict[str, Any]) -> list[dict[str, Any]]:
    text = " ".join(hint.split())
    if len(text) < 12 or len(text) > 400:
        return []
    if text.count("\n") > 2 or text.lower().startswith(("import ", "def ", "class ", "{", "SELECT ")):
        return []
    rules = (
        (r"\b(decid(ed|e)|decision is|we will|default (retrieval )?policy)\b", "decision", 0.62),
        (r"\b(uses|is built on|depends on|stack is)\b", "claim", 0.52),
        (r"\b(incomplete|still open|todo|not yet|remains)\b", "task", 0.5),
        (r"\b(passes|passed|test evidence|verified by)\b", "evidence", 0.66),
        (r"\b(experiment|held-out|reward|baseline)\b", "experiment_result", 0.56),
    )
    found: list[dict[str, Any]] = []
    for pattern, memory_type, confidence in rules:
        if re.search(pattern, text, re.I):
            found.append({**base, "type": memory_type, "confidence": confidence, "body": text, "metadata": {**base["metadata"], "extractor": "hint"}})
            break
    return found


def _llm(event: dict[str, Any], base: dict[str, Any]) -> list[dict[str, Any]]:
    url = os.environ.get("MEMRL_EXTRACT_URL", "").strip()
    if not url:
        return []
    payload = {key: event.get(key) for key in ("agent", "session_id", "kind", "tool", "paths", "command", "commit_subject", "success", "failed", "hint", "result_summary")}
    try:
        request = urllib.request.Request(url, data=json.dumps({"event": payload}).encode(), headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(request, timeout=2) as response:
            data = json.loads(response.read().decode())
    except Exception:
        return []
    rows = data.get("memories") if isinstance(data, dict) else None
    if not isinstance(rows, list):
        return []
    memories: list[dict[str, Any]] = []
    for row in rows[:5]:
        if not isinstance(row, dict):
            continue
        memory_type = str(row.get("type") or "")
        body = " ".join(str(row.get("body") or "").split())
        if memory_type not in TYPES or not 12 <= len(body) <= 500:
            continue
        try:
            confidence = float(row.get("confidence", 0.4))
        except (TypeError, ValueError):
            confidence = 0.4
        memories.append({**base, "type": memory_type, "confidence": max(0.0, min(confidence, 0.9)), "body": body, "metadata": {**base["metadata"], "extractor": "llm", "untrusted": True}})
    return memories


def _dedupe(memories: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[tuple[str, str]] = set()
    unique: list[dict[str, Any]] = []
    for item in memories:
        key = (str(item.get("type")), str(item.get("body")).strip())
        if key in seen or not key[1]:
            continue
        seen.add(key)
        unique.append(item)
    return unique
