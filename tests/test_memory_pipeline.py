import json

from memrl.shared_memory.hook import output_for, render_session_context
from memrl.shared_memory.store import SharedMemoryStore


def test_hook_contracts_stay_agent_specific():
    assert output_for({"hookEventName": "SessionStart"}) == {}
    assert output_for({"hookEventName": "PostToolUse"}) == {}
    assert output_for({"hookEventName": "Stop"}) == {"decision": "allow"}
    text = "MEMRL SHARED PROJECT CONTEXT\n- [ACCEPTED] decision: Keep hybrid-v1."
    assert render_session_context({"hook_event_name": "sessionStart"}, text) == {"additional_context": text}
    assert render_session_context({"hookEventName": "SessionStart"}, text)["injectSteps"][0]["ephemeralMessage"] == text
    claude = render_session_context({"hook_event_name": "SessionStart", "transcript_path": "/tmp/t.jsonl"}, text)
    assert claude["hookSpecificOutput"]["additionalContext"] == text
    assert "systemMessage" in render_session_context({"agent": "codex", "hook_event_name": "SessionStart"}, text)


def test_extraction_provenance_and_stop_silence(tmp_path):
    store = SharedMemoryStore(tmp_path / "memory.sqlite3")
    root = tmp_path / "repo"
    edited = store.event(str(root), {"session_id": "s1", "kind": "postToolUse", "agent": "cursor", "payload": {"tool_name": "Edit", "tool_input": {"path": "memrl/shared_memory/store.py"}}})
    tested = store.event(str(root), {"session_id": "s1", "kind": "postToolUse", "agent": "cursor", "payload": {"tool_name": "Bash", "tool_input": {"command": "pytest -q"}, "tool_response": "12 passed"}})
    store.event(str(root), {"session_id": "s1", "kind": "stop", "agent": "cursor", "payload": {}})
    rows = store.connection.execute("SELECT type, body, source_ref FROM shared_memories ORDER BY created_at").fetchall()
    assert len(rows) == 2
    assert rows[0]["type"] == "observation" and "store.py" in rows[0]["body"] and rows[0]["source_ref"] == f"event:{edited['id']}"
    assert rows[1]["type"] == "evidence" and "passed" in rows[1]["body"] and rows[1]["source_ref"] == f"event:{tested['id']}"
    again = store.event(str(root), {"session_id": "s1", "kind": "postToolUse", "agent": "cursor", "payload": {"tool_name": "Edit", "tool_input": {"path": "memrl/shared_memory/store.py"}}})
    assert again["duplicate"] is True
    assert store.connection.execute("SELECT COUNT(*) AS n FROM shared_memories").fetchone()["n"] == 2


def test_consolidation_keeps_history(tmp_path):
    store = SharedMemoryStore(tmp_path / "memory.sqlite3")
    root = str(tmp_path / "repo")
    original = store.record(root, {"type": "decision", "body": "Use SQLite WAL as the default storage engine.", "agent": "cursor"})
    near = store.record(root, {"type": "decision", "body": "Use SQLite WAL as the default storage engine now.", "agent": "antigravity"})
    conflict = store.record(root, {"type": "claim", "body": "The service binds SQLite WAL on localhost.", "agent": "cursor"})
    store.record(root, {"type": "claim", "body": "The service no longer binds SQLite WAL on localhost.", "agent": "codex"})
    replacement = store.record(root, {"type": "decision", "body": "This supersedes the previous decision: use SQLite WAL as the default storage engine.", "agent": "cursor"})
    evidence = store.record(root, {"type": "evidence", "body": "SQLite WAL storage engine passes integration tests.", "agent": "cursor", "confidence": 0.8})
    relations = {row["relation"] for row in store.links(root)}
    assert {"near_duplicate", "contradicts", "supersedes", "supports"} <= relations
    assert store.connection.execute("SELECT status FROM shared_memories WHERE id=?", (original["id"],)).fetchone()["status"] == "superseded"
    assert store.connection.execute("SELECT COUNT(*) AS n FROM shared_memories").fetchone()["n"] == 6
    assert near["id"] != original["id"]
    assert conflict["status"] == "proposed"
    statuses = {row["id"]: row["status"] for row in store.connection.execute("SELECT id,status FROM shared_memories")}
    assert statuses[replacement["id"]] in {"proposed", "under_review", "accepted"}
    assert evidence["status"] == "proposed"
    context = store.context(root, "storage engine", 480)
    assert original["id"] not in {item["id"] for item in context["items"]}
    assert context["policy"] == "memrl"
    assert context["used_tokens"] <= 480


def test_policy_fallback_fifo_and_feedback(tmp_path, monkeypatch):
    monkeypatch.delenv("MEMRL_POLICY", raising=False)
    monkeypatch.delenv("MEMRL_POLICY_SPEC", raising=False)
    monkeypatch.delenv("MEMRL_V3_CHECKPOINT", raising=False)
    store = SharedMemoryStore(tmp_path / "memory.sqlite3")
    root = str(tmp_path / "repo")
    older = store.record(root, {"type": "observation", "body": "Alpha authentication note for the service.", "agent": "cursor"})
    newer = store.record(root, {"type": "task", "body": "Beta database migration remains incomplete.", "agent": "claude"})
    store.connection.execute("UPDATE shared_memories SET created_at=? WHERE id=?", ("2020-01-01T00:00:00+00:00", older["id"]))
    store.connection.commit()
    fifo = store.context(root, "authentication database", policy="fifo")
    assert [item["id"] for item in fifo["items"]][:2] == [older["id"], newer["id"]]
    fallback = store.context(root, "authentication", policy="dqn")
    assert fallback["policy"] == "hybrid-v1"
    assert "fallback" in fallback
    signal = store.feedback(root, newer["id"], "useful", "cursor", "used while finishing the migration")
    assert signal["signal"] == "useful"
    assert store.connection.execute("SELECT status FROM shared_memories WHERE id=?", (newer["id"],)).fetchone()["status"] == "under_review"
    destination = tmp_path / "backup.sqlite3"
    store.backup(destination)
    restored = SharedMemoryStore(destination)
    assert restored.memories(root)[0]["id"] in {older["id"], newer["id"]}


def test_hint_extraction_types(tmp_path):
    store = SharedMemoryStore(tmp_path / "memory.sqlite3")
    root = str(tmp_path / "repo")
    store.event(root, {"session_id": "s", "kind": "postToolUse", "agent": "codex", "payload": {"tool_name": "Bash", "tool_input": {"command": "git commit -m 'Decide to keep hybrid-v1 as the default retrieval policy'"}}})
    store.event(root, {"session_id": "s", "kind": "postToolUse", "agent": "claude", "payload": {"summary": "The authentication migration remains incomplete."}})
    bodies = [row["body"] for row in store.connection.execute("SELECT type, body FROM shared_memories")]
    types = {row["type"] for row in store.connection.execute("SELECT type, body FROM shared_memories")}
    assert "decision" in types and "task" in types
    assert any("hybrid-v1" in body for body in bodies)
    assert json.dumps(bodies).lower().count("traceback") == 0
