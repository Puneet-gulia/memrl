"""Development history derived from existing events and memories.

Sessions are groups of rows that already share a session id. Events with no
session id stay in one visible bucket and are not assigned an invented id.
No new tables are introduced.
"""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any

from .normalize import normalize_event
from .store import SharedMemoryStore

VISIBLE = {
    "session_start",
    "session_stop",
    "file_edit",
    "file_delete",
    "file_rename",
    "git",
    "test_result",
    "error",
    "tool_use",
}
MEMORY_TYPES = {"decision", "task", "experiment_result"}
PAGE_FOR = {
    "git": "implementation",
    "test_result": "issues",
    "error": "issues",
    "file_edit": "implementation",
    "file_delete": "implementation",
    "file_rename": "implementation",
    "decision": "decisions",
    "task": "tasks",
    "experiment_result": "experiments",
    "session_start": "sessions",
    "session_stop": "sessions",
}
UNASSIGNED = "unassigned"


def activity(
    store: SharedMemoryStore,
    root: str,
    limit: int = 40,
    category: str | None = None,
    agent: str | None = None,
    query: str | None = None,
    before: str | None = None,
    since: str | None = None,
    until: str | None = None,
) -> dict[str, Any]:
    """Chronological activity. `before` is the cursor returned by the previous page."""
    project = store.project(root)
    limit = max(1, min(int(limit or 40), 100))
    cursor = _parse_cursor(before)
    entries: list[dict[str, Any]] = []
    scanned_at = cursor[0] if cursor else None
    scanned_id = cursor[1] if cursor else None
    exhausted = False
    for _ in range(40):
        events = _event_rows(store, project, scanned_at, scanned_id, 80)
        memories = _memory_rows(store, project, scanned_at, scanned_id, 80)
        merged = _merge(events, memories)
        if not merged:
            exhausted = True
            break
        for item in merged:
            scanned_at, scanned_id = item["at"], item["id"]
            if _in_range(item["at"], since, until) and _matches(item, category, agent, query):
                entries.append(item)
            if len(entries) >= limit:
                _attach_sources(store, project, entries)
                return {"entries": [_public_entry(item) for item in entries], "next_before": _cursor(scanned_at, scanned_id), "has_more": True}
        if len(events) < 80 and len(memories) < 80:
            exhausted = True
            break
    _attach_sources(store, project, entries)
    return {
        "entries": [_public_entry(item) for item in entries],
        "next_before": None if exhausted else _cursor(scanned_at, scanned_id),
        "has_more": not exhausted,
    }


def sessions(
    store: SharedMemoryStore,
    root: str,
    limit: int = 20,
    agent: str | None = None,
    query: str | None = None,
    before: str | None = None,
    since: str | None = None,
    until: str | None = None,
    category: str | None = None,
) -> dict[str, Any]:
    project = store.project(root)
    limit = max(1, min(int(limit or 20), 50))
    cursor_at, _cursor_id = _parse_cursor(before) or (None, None)
    found: list[dict[str, Any]] = []
    scan_before = cursor_at
    exhausted = False
    for _ in range(20):
        rows = _session_keys(store, project, scan_before, max(limit * 3, 30), since, until)
        if not rows:
            exhausted = True
            break
        for row in rows:
            scan_before = row["latest"] or ""
            card = _card(store, project, row["session_id"] or "")
            if card is None:
                continue
            if agent and agent not in card["agents"]:
                continue
            if category and not _card_has_category(card, category):
                continue
            if query and query.lower() not in card["search_text"]:
                continue
            found.append(card)
            if len(found) >= limit:
                return {"sessions": [_public_card(item) for item in found], "next_before": _cursor(scan_before, row["session_id"] or "0"), "has_more": True}
        if len(rows) < max(limit * 3, 30):
            exhausted = True
            break
    return {
        "sessions": [_public_card(item) for item in found],
        "next_before": None if exhausted else _cursor(scan_before, "0"),
        "has_more": not exhausted,
    }


def session_detail(store: SharedMemoryStore, root: str, session_id: str) -> dict[str, Any]:
    project = store.project(root)
    key = "" if session_id == UNASSIGNED else session_id
    card = _card(store, project, key)
    if card is None:
        raise KeyError("session not found")
    events = card.pop("_events")
    memories = card.pop("_memories")
    files = _files(events)
    commits = [item for item in events if item["category"] == "git"]
    tests = [item for item in events if item["category"] == "test_result"]
    problems = [item for item in events if item["category"] in {"error", "test_result"} and item.get("failed")]
    decisions = [item for item in memories if item["type"] == "decision"]
    tasks = [item for item in memories if item["type"] == "task" and item["status"] not in {"rejected", "superseded"}]
    pages = _pages_for(store, project, [item["id"] for item in memories])
    try:
        from .graph import session_connections

        repository_links = session_connections(store, root, key)
    except Exception:
        repository_links = {"commits": [], "related_sessions": [], "modules": []}
    return {
        "session": _public_card(card),
        "events": [_public_entry(item) for item in sorted(events, key=lambda item: (item["at"], item["id"]))],
        "files": files,
        "commits": [_public_entry(item) for item in commits],
        "tests": [_public_entry(item) for item in tests],
        "problems": [_public_entry(item) for item in problems],
        "decisions": [_public_memory(item) for item in decisions],
        "memories": [_public_memory(item) for item in memories],
        "pages": pages,
        "outstanding": [_public_memory(item) for item in tasks],
        "neighbors": _neighbors(store, project, key, card.get("last_event_at") or ""),
        "repository": repository_links,
    }


def memory_detail(store: SharedMemoryStore, root: str, memory_id: str) -> dict[str, Any]:
    project = store.project(root)
    row = store.connection.execute(
        "SELECT * FROM shared_memories WHERE id=? AND project_id=?",
        (memory_id, project),
    ).fetchone()
    if row is None:
        raise KeyError("memory not found")
    memory = dict(row)
    utility = store.connection.execute(
        "SELECT q_value, q_visits, reward_ma, last_reward, q_updated_at FROM memory_utility WHERE project_id=? AND memory_id=?",
        (project, memory_id),
    ).fetchone()
    feedback = [
        dict(item)
        for item in store.connection.execute(
            "SELECT id, signal, agent, note, created_at FROM memory_feedback WHERE project_id=? AND memory_id=? ORDER BY created_at DESC LIMIT 20",
            (project, memory_id),
        )
    ]
    links = [
        dict(item)
        for item in store.connection.execute(
            """SELECT id, source_id, target_id, relation, note, created_at FROM memory_links
               WHERE project_id=? AND (source_id=? OR target_id=?) ORDER BY created_at DESC LIMIT 40""",
            (project, memory_id, memory_id),
        )
    ]
    pages = _pages_for(store, project, [memory_id])
    event = _source_event(store, project, memory.get("source_ref"))
    retrievals = _retrievals_for(store, project, memory_id)
    return {
        "memory": {
            "id": memory["id"],
            "type": memory["type"],
            "status": memory["status"],
            "body": memory["body"],
            "agent": memory["agent"],
            "confidence": memory["confidence"],
            "session_id": memory.get("session_id") or "",
            "source_ref": memory.get("source_ref"),
            "created_at": memory.get("created_at") or "",
            "updated_at": memory.get("updated_at") or "",
            "project_id": project,
        },
        "event": event,
        "pages": pages,
        "links": links,
        "feedback": feedback,
        "retrievals": retrievals,
        "utility": dict(utility) if utility else None,
    }


def latest_sync_error(store: SharedMemoryStore, project: str) -> dict[str, Any] | None:
    row = store.connection.execute(
        """SELECT action, detail_json, created_at FROM policy_audit
           WHERE project_id=? AND policy='knowledge' AND action IN ('sync_error', 'sync_ok')
           ORDER BY created_at DESC LIMIT 1""",
        (project,),
    ).fetchone()
    if row is None or row["action"] != "sync_error":
        return None
    detail = json.loads(row["detail_json"] or "{}")
    return {"at": row["created_at"], "error": str(detail.get("error") or "knowledge sync failed")}


def _card(store: SharedMemoryStore, project: str, session_id: str) -> dict[str, Any] | None:
    events = _events_for_session(store, project, session_id)
    memories = _memories_for_session(store, project, session_id)
    _link_memories(events, memories)
    if not events and not memories:
        return None
    times = [item["at"] for item in events if item.get("at")] + [item.get("created_at") or "" for item in memories if item.get("created_at")]
    times = [item for item in times if item]
    starts = [item["at"] for item in events if item["category"] == "session_start" and item.get("at")]
    stops = [item["at"] for item in events if item["category"] == "session_stop" and item.get("at")]
    started = min(starts) if starts else None
    ended = max(stops) if stops else None
    duration, duration_label = _duration(started, ended)
    agents = _unique([item["agent"] for item in events] + [item["agent"] for item in memories])
    objective, objective_basis = _objective(events, memories)
    files = _files(events)
    for item in files:
        item["path"] = _display_path(item.get("path") or "")
    decisions = [item for item in memories if item["type"] == "decision"]
    tasks = [item for item in memories if item["type"] == "task" and item["status"] not in {"rejected", "superseded"}]
    tests = [item for item in events if item["category"] == "test_result"]
    commits = [item for item in events if item["category"] == "git"]
    actions = _actions(events, files)
    summary = _summary(agents, events, files, commits, tests, decisions, tasks)
    search_text = " ".join(
        [summary or "", objective or ""]
        + [item["title"] + " " + item.get("detail", "") + " " + " ".join(item.get("paths") or []) for item in events]
        + [item["body"] for item in memories]
    )
    recorded = bool(session_id)
    is_baseline = not recorded and any(item.get("agent") == "project-documents" for item in memories)
    return {
        "id": session_id or UNASSIGNED,
        "recorded_session": recorded,
        "is_baseline": is_baseline,
        "agents": agents,
        "agent": agents[0] if len(agents) == 1 else "",
        "started_at": started,
        "ended_at": ended,
        "first_event_at": min(times) if times else None,
        "last_event_at": max(times) if times else None,
        "duration_seconds": duration,
        "duration_label": duration_label,
        "objective": objective,
        "objective_basis": objective_basis,
        "summary": summary,
        "actions": actions,
        "file_count": len(files),
        "files": [item["path"] for item in files[:8]],
        "commit_count": len(commits),
        "test_count": len(tests),
        "decision_count": len(decisions),
        "memory_count": len(memories),
        "outstanding_count": len(tasks),
        "event_count": len(events),
        "search_text": search_text,
        "_events": events,
        "_memories": memories,
    }


def _card_has_category(card: dict[str, Any], category: str) -> bool:
    events = card.get("_events") or []
    memories = card.get("_memories") or []
    if category == "file_change":
        return any(str(item.get("category") or "").startswith("file_") for item in events)
    return any(item.get("category") == category for item in events) or any(item.get("type") == category for item in memories)


def _public_card(card: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in card.items() if not key.startswith("_") and key != "search_text"}


def _objective(events: list[dict[str, Any]], memories: list[dict[str, Any]]) -> tuple[str | None, str | None]:
    for item in events:
        if item["category"] == "session_start" and item.get("detail"):
            return item["detail"], "recorded on the session start event"
    # If memories originated from doc ingestion or baseline
    doc_memories = [m for m in memories if m.get("agent") == "project-documents"]
    if doc_memories and not events:
        return "Project Baseline & Architecture Overview", "extracted from project documentation"
    decisions = [item for item in memories if item["type"] == "decision" and item.get("body")]
    if decisions:
        first_body = decisions[0]["body"]
        clean_title = first_body.split(":")[0].strip() if ":" in first_body else first_body[:70].strip()
        return clean_title, "first decision stored for this session"
    return None, None


def _summary(agents: list[str], events: list[dict[str, Any]], files: list[dict[str, Any]], commits: list[dict[str, Any]], tests: list[dict[str, Any]], decisions: list[dict[str, Any]], tasks: list[dict[str, Any]]) -> str | None:
    if not events and not decisions and not tasks:
        return None
    # Human-friendly documentation baseline summary
    if not events and any(item.get("agent") == "project-documents" for item in decisions + tasks):
        dec_cnt = len(decisions)
        task_cnt = len(tasks)
        return f"Imported project documentation baseline: {dec_cnt} architectural decisions and {task_cnt} roadmap milestones extracted."
    shown = [_display_path(item["path"]) for item in files[:3] if item.get("path")]
    commit_msg = commits[0].get("title") if commits else None
    if commit_msg and commit_msg != "Git activity recorded":
        if shown:
            text = f"{commit_msg}. Touched {', '.join(shown)}."
        else:
            text = f"{commit_msg}."
    elif shown and decisions:
        d_title = decisions[0]['body'].split(':')[0].strip() if ':' in decisions[0]['body'] else decisions[0]['body'][:60]
        text = f"Work touched {', '.join(shown)}. Recorded decision: {d_title}."
    elif shown:
        text = f"Work touched {', '.join(shown)}."
    elif decisions:
        d_title = decisions[0]['body'].split(':')[0].strip() if ':' in decisions[0]['body'] else decisions[0]['body'][:80]
        text = f"Recorded architectural decision: {d_title}."
    elif commits:
        text = f"Git commit recorded: {commits[0].get('title', 'Git activity')}."
    else:
        who = agents[0] if len(agents) == 1 else "The session"
        text = f"{who} captured {len(events)} development events."
    if tests:
        failed = sum(1 for item in tests if item.get("failed"))
        text += f" {len(tests)} test run{'s' if len(tests) != 1 else ''} recorded" + (f", {failed} failed." if failed else ".")
    elif tasks:
        text += f" {len(tasks)} open task{'s' if len(tasks) != 1 else ''} remain{'s' if len(tasks) == 1 else ''}."
    return text


def _actions(events: list[dict[str, Any]], files: list[dict[str, Any]]) -> list[str]:
    lines = []
    tools = [item for item in events if item["category"] == "tool_use"]
    for item in events:
        if item["category"] in {"tool_use", "file_edit", "file_delete", "file_rename"}:
            continue
        lines.append(item["label"] + (f": {item['title']}" if item["title"] and item["title"] != item["label"] else ""))
    for item in files[:6]:
        lines.append(f"{item['label']} {item['path']} ({item['count']})")
    if tools:
        names = _unique([item.get("tool") or "tool" for item in tools])
        lines.append(f"Tool activity recorded ({len(tools)}): {', '.join(names[:4])}")
    return lines[:10]


def _files(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, dict[str, Any]] = {}
    for item in events:
        if item["category"] not in {"file_edit", "file_delete", "file_rename"}:
            continue
        paths = item.get("paths") or []
        if not paths:
            paths = []
            title = item.get("title") or ""
            grouped.setdefault("", _file_bucket("Path not recorded"))
            bucket = grouped[""]
            bucket["count"] += 1
            bucket["operations"].append(item["category"])
            bucket["events"].append(item["event_id"])
            bucket["agents"].append(item["agent"])
            bucket["at"] = item["at"]
            if title and title not in bucket["observations"]:
                bucket["observations"].append(title)
            continue
        for path in paths:
            bucket = grouped.setdefault(path, _file_bucket(path))
            bucket["count"] += 1
            if item["category"] not in bucket["operations"]:
                bucket["operations"].append(item["category"])
            bucket["events"].append(item["event_id"])
            if item["agent"] not in bucket["agents"]:
                bucket["agents"].append(item["agent"])
            bucket["at"] = item["at"] or bucket["at"]
            if item["title"] not in bucket["observations"]:
                bucket["observations"].append(item["title"])
    for item in events:
        if item["category"] != "git":
            continue
        blob = f"{item.get('command') or ''} {' '.join(item.get('paths') or [])}"
        for path, bucket in grouped.items():
            if path and path in blob and bucket.get("commit") is None:
                bucket["commit"] = {"event_id": item["event_id"], "subject": item.get("commit_subject") or None, "at": item["at"]}
    result = []
    for bucket in grouped.values():
        bucket["operations"] = _unique(bucket["operations"])
        bucket["label"] = _file_label(bucket["operations"])
        bucket["path"] = _display_path(bucket.get("path") or "")
        result.append(bucket)
    return result


def _display_path(path: str) -> str:
    text = (path or "").replace("\\", "/")
    if text.startswith("/") and text.count("/") > 2:
        parts = [part for part in text.split("/") if part]
        return "/".join(parts[-3:])
    return text


def _file_bucket(path: str) -> dict[str, Any]:
    return {"path": path, "count": 0, "operations": [], "events": [], "agents": [], "observations": [], "commit": None, "at": None, "label": "File modified"}


def _file_label(operations: list[str]) -> str:
    if operations == ["file_delete"]:
        return "File deleted"
    if operations == ["file_rename"]:
        return "File renamed"
    if "file_delete" in operations:
        return "File changed"
    return "File modified"


def _events_for_session(store: SharedMemoryStore, project: str, session_id: str) -> list[dict[str, Any]]:
    rows = store.connection.execute(
        "SELECT id, session_id, kind, created_at, payload_json FROM shared_events WHERE project_id=? AND session_id=? ORDER BY created_at, id",
        (project, session_id),
    ).fetchall()
    return [item for item in (_present_event(row) for row in rows) if item]


def _memories_for_session(store: SharedMemoryStore, project: str, session_id: str) -> list[dict[str, Any]]:
    if session_id:
        rows = store.connection.execute(
            "SELECT * FROM shared_memories WHERE project_id=? AND session_id=? ORDER BY created_at, id",
            (project, session_id),
        ).fetchall()
    else:
        rows = store.connection.execute(
            "SELECT * FROM shared_memories WHERE project_id=? AND (session_id IS NULL OR session_id='') ORDER BY created_at, id",
            (project,),
        ).fetchall()
    return [dict(row) for row in rows]


def _session_keys(store: SharedMemoryStore, project: str, before: str | None, limit: int, since: str | None, until: str | None) -> list[Any]:
    since_bound = _bound(since, False) if since else None
    until_bound = _bound(until, True) if until else None
    sql = """
        SELECT session_id, MAX(ts) AS latest, MIN(ts) AS earliest FROM (
            SELECT session_id, CASE WHEN created_at IS NULL OR created_at='' THEN '0000' ELSE created_at END AS ts
            FROM shared_events WHERE project_id=?
            UNION ALL
            SELECT IFNULL(session_id, ''), CASE WHEN created_at IS NULL OR created_at='' THEN '0000' ELSE created_at END
            FROM shared_memories WHERE project_id=?
        )
        GROUP BY session_id
        HAVING 1=1
    """
    params: list[Any] = [project, project]
    if before:
        sql += " AND latest < ?"
        params.append(before)
    if since_bound:
        sql += " AND latest >= ?"
        params.append(since_bound)
    if until_bound:
        sql += " AND earliest <= ?"
        params.append(until_bound)
    sql += " ORDER BY latest DESC LIMIT ?"
    params.append(limit)
    return list(store.connection.execute(sql, params))


def _event_rows(store: SharedMemoryStore, project: str, before_at: str | None, before_id: str | None, limit: int) -> list[dict[str, Any]]:
    sql = "SELECT id, session_id, kind, created_at, payload_json FROM shared_events WHERE project_id=?"
    params: list[Any] = [project]
    if before_at:
        sql += " AND (created_at < ? OR (created_at = ? AND id < ?))"
        params.extend([before_at, before_at, before_id or ""])
    sql += " ORDER BY created_at DESC, id DESC LIMIT ?"
    params.append(limit)
    items = []
    for row in store.connection.execute(sql, params):
        item = _present_event(row)
        if item:
            items.append(item)
    return items


def _memory_rows(store: SharedMemoryStore, project: str, before_at: str | None, before_id: str | None, limit: int) -> list[dict[str, Any]]:
    sql = "SELECT * FROM shared_memories WHERE project_id=? AND type IN ('decision', 'task', 'experiment_result')"
    params: list[Any] = [project]
    if before_at:
        sql += " AND (created_at < ? OR (created_at = ? AND id < ?))"
        params.extend([before_at, before_at, before_id or ""])
    sql += " ORDER BY created_at DESC, id DESC LIMIT ?"
    params.append(limit)
    return [item for item in (_present_memory(dict(row)) for row in store.connection.execute(sql, params)) if item]


def _present_event(row: Any) -> dict[str, Any] | None:
    payload = json.loads(row["payload_json"]) if isinstance(row["payload_json"], str) else {}
    if not isinstance(payload, dict):
        payload = {}
    try:
        normalized = normalize_event({**payload, "kind": payload.get("kind") or row["kind"], "session_id": payload.get("session_id") or row["session_id"] or ""})
    except Exception:
        return None
    kind = normalized.get("kind") or "event"
    if kind not in VISIBLE:
        return None
    label, title = _event_copy(normalized)
    failed = bool(normalized.get("failed")) or normalized.get("success") is False
    return {
        "id": row["id"],
        "kind": "event",
        "at": row["created_at"] or "",
        "category": kind,
        "label": label,
        "title": title,
        "detail": normalized.get("hint") or normalized.get("result_summary") or "",
        "agent": normalized.get("agent") or "unknown",
        "session_id": row["session_id"] or "",
        "paths": normalized.get("paths") or [],
        "operation": kind if str(kind).startswith("file_") else None,
        "event_id": row["id"],
        "memory_id": None,
        "memory_ids": [],
        "page": PAGE_FOR.get(kind),
        "commit_subject": normalized.get("commit_subject") or None,
        "command": normalized.get("command") or "",
        "tool": normalized.get("tool") or "",
        "failed": failed,
    }


def _present_memory(memory: dict[str, Any]) -> dict[str, Any] | None:
    if memory.get("type") not in MEMORY_TYPES:
        return None
    label = {"decision": "Technical decision recorded", "task": "Outstanding work recorded", "experiment_result": "Experiment performed"}[memory["type"]]
    body = str(memory.get("body") or "")
    if memory["type"] == "decision" and "implement" in body.lower():
        label = "Feature implementation recorded"
    return {
        "id": memory["id"],
        "kind": "memory",
        "at": memory.get("created_at") or memory.get("updated_at") or "",
        "category": memory["type"],
        "label": label,
        "title": body[:180],
        "detail": memory.get("status") or "",
        "agent": memory.get("agent") or "unknown",
        "session_id": memory.get("session_id") or "",
        "paths": [],
        "operation": None,
        "event_id": memory.get("source_ref", "")[6:] if str(memory.get("source_ref") or "").startswith("event:") else None,
        "memory_id": memory["id"],
        "memory_ids": [memory["id"]],
        "page": PAGE_FOR.get(memory["type"]),
        "commit_subject": None,
        "command": "",
        "tool": "",
        "failed": False,
    }


def _event_copy(normalized: dict[str, Any]) -> tuple[str, str]:
    kind = normalized.get("kind")
    paths = normalized.get("paths") or []
    path_text = _display_path(paths[0]) if paths else "a project file"
    if kind == "session_start":
        return "Development session started", "Development session started"
    if kind == "session_stop":
        return "Session ended", "Session ended"
    if kind == "file_edit":
        title = f"Agent modified {path_text}"
        return "File modified", title
    if kind == "file_delete":
        return "File deleted", f"Agent deleted {path_text}"
    if kind == "file_rename":
        return "File renamed", f"Agent renamed or moved {path_text}"
    if kind == "git":
        subject = normalized.get("commit_subject") or ""
        command = (normalized.get("command") or "").lower()
        if subject or "git commit" in command:
            return "Git commit created", subject or "Git commit created"
        return "Git activity recorded", subject or "Git activity recorded"
    if kind == "test_result":
        if normalized.get("success") is True:
            return "Test execution passed", "Test execution passed"
        if normalized.get("success") is False or normalized.get("failed"):
            return "Test execution failed", "Test execution failed"
        return "Test execution recorded", "Test execution recorded"
    if kind == "error":
        return "Problem recorded", "Problem recorded"
    tool = normalized.get("tool") or "a tool"
    if tool.lower() in {"read", "grep", "search", "glob", "semanticsearch", "semantic_search"}:
        return "Agent inspected the project", f"Agent used {tool}"
    return "Tool activity recorded", f"Agent used {tool}"


def _attach_sources(store: SharedMemoryStore, project: str, entries: list[dict[str, Any]]) -> None:
    ids = [item["id"] for item in entries if item.get("kind") == "event" and item.get("id")]
    if not ids:
        return
    marks = ",".join("?" for _ in ids)
    rows = store.connection.execute(
        f"SELECT id, source_ref FROM shared_memories WHERE project_id=? AND source_ref IN ({marks})",
        [project, *[f"event:{item}" for item in ids]],
    ).fetchall()
    by_event: dict[str, list[str]] = {}
    for row in rows:
        by_event.setdefault(str(row["source_ref"])[6:], []).append(row["id"])
    for item in entries:
        linked = by_event.get(item["id"], [])
        if linked and item.get("kind") == "event":
            item["memory_id"] = linked[0]
            item["memory_ids"] = linked


def _link_memories(events: list[dict[str, Any]], memories: list[dict[str, Any]]) -> None:
    by_event: dict[str, list[str]] = {}
    for memory in memories:
        ref = str(memory.get("source_ref") or "")
        if ref.startswith("event:"):
            by_event.setdefault(ref[6:], []).append(memory["id"])
    for item in events:
        linked = by_event.get(item["event_id"], [])
        if linked:
            item["memory_id"] = linked[0]
            item["memory_ids"] = linked


def _pages_for(store: SharedMemoryStore, project: str, memory_ids: list[str]) -> list[dict[str, str]]:
    if not memory_ids:
        return []
    marks = ",".join("?" for _ in memory_ids)
    rows = store.connection.execute(
        f"""SELECT DISTINCT p.slug, p.title, p.status FROM knowledge_pages p
            JOIN knowledge_sources s ON s.page_id=p.id AND s.project_id=p.project_id
            WHERE p.project_id=? AND s.memory_id IN ({marks}) ORDER BY p.title""",
        [project, *memory_ids],
    ).fetchall()
    return [{"slug": row["slug"], "title": row["title"], "status": row["status"]} for row in rows]


def _source_event(store: SharedMemoryStore, project: str, source_ref: str | None) -> dict[str, Any] | None:
    if not source_ref or not str(source_ref).startswith("event:"):
        return None
    event_id = str(source_ref)[6:]
    row = store.connection.execute(
        "SELECT id, session_id, kind, created_at, payload_json FROM shared_events WHERE id=? AND project_id=?",
        (event_id, project),
    ).fetchone()
    if row is None:
        return {"id": event_id, "missing": True}
    presented = _present_event(row)
    if presented is None:
        return {"id": row["id"], "at": row["created_at"], "session_id": row["session_id"], "category": row["kind"], "missing": False}
    return _public_entry(presented)


def _retrievals_for(store: SharedMemoryStore, project: str, memory_id: str) -> list[dict[str, Any]]:
    rows = store.connection.execute(
        "SELECT id, query, policy, created_at, chosen_json FROM shared_retrievals WHERE project_id=? ORDER BY created_at DESC LIMIT 100",
        (project,),
    ).fetchall()
    found = []
    for row in rows:
        try:
            chosen = json.loads(row["chosen_json"] or "[]")
        except json.JSONDecodeError:
            chosen = []
        if memory_id in chosen:
            found.append({"id": row["id"], "query": row["query"], "policy": row["policy"], "created_at": row["created_at"]})
        if len(found) >= 8:
            break
    return found


def _neighbors(store: SharedMemoryStore, project: str, session_id: str, latest: str) -> dict[str, str | None]:
    if not latest:
        return {"newer": None, "older": None}
    newer = store.connection.execute(
        """SELECT session_id, MAX(ts) AS latest FROM (
               SELECT session_id, created_at AS ts FROM shared_events WHERE project_id=? AND created_at!=''
               UNION ALL
               SELECT IFNULL(session_id, ''), created_at FROM shared_memories WHERE project_id=? AND created_at!=''
           ) GROUP BY session_id HAVING latest > ? ORDER BY latest ASC LIMIT 1""",
        (project, project, latest),
    ).fetchone()
    older = store.connection.execute(
        """SELECT session_id, MAX(ts) AS latest FROM (
               SELECT session_id, created_at AS ts FROM shared_events WHERE project_id=? AND created_at!=''
               UNION ALL
               SELECT IFNULL(session_id, ''), created_at FROM shared_memories WHERE project_id=? AND created_at!=''
           ) GROUP BY session_id HAVING latest < ? ORDER BY latest DESC LIMIT 1""",
        (project, project, latest),
    ).fetchone()
    return {
        "newer": _session_key(newer["session_id"]) if newer and (newer["session_id"] or "") != session_id else None,
        "older": _session_key(older["session_id"]) if older and (older["session_id"] or "") != session_id else None,
    }


def _session_key(session_id: str | None) -> str:
    return session_id or UNASSIGNED


def _merge(events: list[dict[str, Any]], memories: list[dict[str, Any]]) -> list[dict[str, Any]]:
    combined = events + memories
    combined.sort(key=lambda item: (item.get("at") or "", item.get("id") or ""), reverse=True)
    seen = set()
    unique = []
    for item in combined:
        if item["id"] in seen:
            continue
        seen.add(item["id"])
        unique.append(item)
    return unique


def _public_entry(item: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": item["id"],
        "kind": item["kind"],
        "at": item.get("at") or "",
        "category": item.get("category"),
        "label": item.get("label"),
        "title": item.get("title"),
        "detail": item.get("detail") or "",
        "agent": item.get("agent") or "",
        "session_id": item.get("session_id") or "",
        "paths": item.get("paths") or [],
        "operation": item.get("operation"),
        "event_id": item.get("event_id"),
        "memory_id": item.get("memory_id"),
        "page": item.get("page"),
        "commit_subject": item.get("commit_subject"),
        "failed": bool(item.get("failed")),
    }


def _public_memory(memory: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": memory["id"],
        "type": memory["type"],
        "status": memory["status"],
        "body": memory["body"],
        "agent": memory["agent"],
        "session_id": memory.get("session_id") or "",
        "source_ref": memory.get("source_ref"),
        "created_at": memory.get("created_at") or "",
    }


def _matches(item: dict[str, Any], category: str | None, agent: str | None, query: str | None) -> bool:
    if category and item.get("category") != category and item.get("label") != category:
        continue_match = False
        if category == "file_change" and str(item.get("category") or "").startswith("file_"):
            continue_match = True
        if not continue_match:
            return False
    if agent and item.get("agent") != agent:
        return False
    if query:
        blob = f"{item.get('title') or ''} {item.get('detail') or ''} {' '.join(item.get('paths') or [])}".lower()
        if query.lower() not in blob:
            return False
    return True


def _in_range(stamp: str, since: str | None, until: str | None) -> bool:
    if not stamp:
        return not since and not until
    if since and stamp < _bound(since, False):
        return False
    if until and stamp > _bound(until, True):
        return False
    return True


def _bound(value: str, end: bool) -> str:
    text = value.strip()
    if len(text) == 10 and text[4:5] == "-" and text[7:8] == "-":
        return text + ("T23:59:59" if end else "T00:00:00")
    return text


def _parse_cursor(value: str | None) -> tuple[str, str] | None:
    if not value:
        return None
    if "|" not in value:
        return value, ""
    stamp, identity = value.split("|", 1)
    return stamp, identity


def _cursor(stamp: str | None, identity: str | None) -> str | None:
    if not stamp:
        return None
    return f"{stamp}|{identity or ''}"


def _duration(start: str | None, end: str | None) -> tuple[int | None, str | None]:
    if not start or not end:
        return None, None
    opened, closed = _parse_time(start), _parse_time(end)
    if opened is None or closed is None or closed < opened:
        return None, None
    seconds = int((closed - opened).total_seconds())
    hours, remainder = divmod(seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        label = f"{hours} hour" + ("s" if hours != 1 else "")
        if minutes:
            label += f" {minutes} minutes"
    elif minutes:
        label = f"{minutes} minute" + ("s" if minutes != 1 else "")
    elif secs:
        label = f"{secs} seconds"
    else:
        label = "under a second"
    return seconds, label


def _parse_time(value: str) -> datetime | None:
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def _unique(items: list[str]) -> list[str]:
    seen = []
    for item in items:
        if item and item not in seen:
            seen.append(item)
    return seen
