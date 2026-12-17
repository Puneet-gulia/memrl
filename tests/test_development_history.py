import json

from memrl.shared_memory.history import activity, memory_detail, session_detail, sessions
from memrl.shared_memory.hook import database_path, output_for
from memrl.shared_memory.knowledge import get_page, home
from memrl.shared_memory.store import SharedMemoryStore


def _edit(store, root, session, path, stamp=None):
    saved = store.event(
        root,
        {
            "session_id": session,
            "kind": "afterFileEdit",
            "agent": "cursor",
            "payload": {"tool_name": "Edit", "tool_input": {"path": path}, "edit_token": stamp or path},
        },
    )
    if stamp and not saved.get("duplicate"):
        store.connection.execute("UPDATE shared_events SET created_at=? WHERE id=?", (stamp, saved["id"]))
        store.connection.commit()
    return saved


def test_sessions_group_events_and_keep_file_edits(tmp_path):
    store = SharedMemoryStore(tmp_path / "memory.sqlite3")
    root = str(tmp_path / "repo")
    _edit(store, root, "s1", "src/example.ts", "2024-06-02T10:00:00+00:00")
    _edit(store, root, "s1", "src/example.ts", "2024-06-02T10:05:00+00:00")
    store.event(root, {"session_id": "s1", "kind": "sessionStart", "agent": "cursor", "payload": {"summary": "Fix the timeline"}})
    store.event(root, {"session_id": "s2", "kind": "postToolUse", "agent": "antigravity", "payload": {"tool_name": "Edit", "tool_input": {"path": "other.ts"}}})
    store.record(root, {"type": "decision", "body": "Show file edits on the timeline.", "agent": "cursor", "session_id": "s1"})
    grouped = sessions(store, root)
    ids = {item["id"] for item in grouped["sessions"]}
    assert ids == {"s1", "s2"}
    detail = session_detail(store, root, "s1")
    assert detail["session"]["objective"] == "Fix the timeline"
    assert detail["session"]["objective_basis"] == "recorded on the session start event"
    assert detail["session"]["duration_label"] is None
    paths = [item["path"] for item in detail["files"]]
    assert paths == ["src/example.ts"]
    assert detail["files"][0]["count"] == 2
    assert "diff" not in json.dumps(detail["files"]).lower()
    assert any(item["category"] == "file_edit" for item in detail["events"])
    assert len([item for item in detail["events"] if item["category"] == "file_edit"]) == 2
    flat = activity(store, root, limit=20)
    assert any(item["category"] == "file_edit" and "src/example.ts" in item["title"] for item in flat["entries"])


def test_session_detail_links_memories_pages_and_a_named_commit(tmp_path):
    store = SharedMemoryStore(tmp_path / "memory.sqlite3")
    root = str(tmp_path / "repo")
    _edit(store, root, "s1", "src/example.ts")
    store.event(
        root,
        {
            "session_id": "s1",
            "kind": "postToolUse",
            "agent": "cursor",
            "payload": {"tool_name": "Bash", "tool_input": {"command": "git commit -m 'Record example' -- src/example.ts"}},
        },
    )
    store.event(root, {"session_id": "s1", "kind": "postToolUse", "agent": "cursor", "payload": {"tool_name": "Bash", "tool_input": {"command": "pytest -q"}, "tool_response": "1 failed"}})
    memory = store.record(root, {"type": "task", "body": "The timeline pagination is still unfinished.", "agent": "cursor", "session_id": "s1"})
    detail = session_detail(store, root, "s1")
    assert detail["files"][0]["commit"]["subject"] == "Record example"
    assert detail["tests"][0]["label"] == "Test execution failed"
    assert detail["outstanding"][0]["id"] == memory["id"]
    assert any(page["slug"] == "tasks" for page in detail["pages"])
    opened = memory_detail(store, root, memory["id"])
    assert opened["memory"]["session_id"] == "s1"
    assert any(page["slug"] == "tasks" for page in opened["pages"])
    page = get_page(store, root, "tasks")
    assert page["sources"][0]["session_id"] == "s1"


def test_timeline_pages_past_the_old_200_event_cap(tmp_path):
    store = SharedMemoryStore(tmp_path / "memory.sqlite3")
    root = str(tmp_path / "repo")
    oldest = None
    for index in range(220):
        stamp = f"2024-06-{(index // 50) + 1:02d}T12:{index % 50:02d}:00+00:00"
        saved = _edit(store, root, f"s{index // 30}", f"src/file-{index}.ts", stamp)
        if index == 0:
            oldest = saved["id"]
    seen = set()
    cursor = None
    for _ in range(8):
        page = activity(store, root, limit=40, before=cursor)
        assert page["entries"]
        seen.update(item["id"] for item in page["entries"])
        cursor = page["next_before"]
        if not page["has_more"]:
            break
    assert oldest in seen
    assert len(seen) >= 220


def test_history_stays_inside_the_project_and_survives_missing_metadata(tmp_path):
    store = SharedMemoryStore(tmp_path / "memory.sqlite3")
    left = str(tmp_path / "left")
    right = str(tmp_path / "right")
    _edit(store, left, "left-session", "left.ts")
    _edit(store, right, "right-session", "right.ts")
    assert {item["id"] for item in sessions(store, left)["sessions"]} == {"left-session"}
    project = store.project(left)
    store.connection.execute(
        "INSERT INTO shared_events VALUES (?,?,?,?,?,?,?)",
        ("blank-time", project, "", "afterFileEdit", json.dumps({"kind": "afterFileEdit", "agent": "cursor", "payload": {}}), "digest-blank", ""),
    )
    store.connection.commit()
    page = activity(store, left, limit=20)
    detail = session_detail(store, left, "unassigned")
    assert any(item["id"] == "blank-time" for item in detail["events"])
    assert isinstance(page["entries"], list)
    home(store, left)


def test_history_reads_do_not_change_retrieval(tmp_path):
    store = SharedMemoryStore(tmp_path / "memory.sqlite3")
    root = str(tmp_path / "repo")
    saved = store.record(root, {"type": "decision", "body": "Keep the memrl retrieval policy unchanged.", "agent": "cursor", "session_id": "s1"})
    before = store.connection.execute("SELECT q_value, q_visits FROM memory_utility WHERE memory_id=?", (saved["id"],)).fetchone()
    activity(store, root)
    session_detail(store, root, "s1")
    memory_detail(store, root, saved["id"])
    after = store.connection.execute("SELECT q_value, q_visits FROM memory_utility WHERE memory_id=?", (saved["id"],)).fetchone()
    assert after["q_value"] == before["q_value"]
    assert after["q_visits"] == before["q_visits"]
    packet = store.context(root, "retrieval policy", 200, "memrl")
    assert packet["policy"] == "memrl"
    assert any(item["id"] == saved["id"] for item in packet["items"])


def test_session_context_uses_the_configured_data_directory(tmp_path, monkeypatch):
    monkeypatch.setenv("MEMRL_SHARED_DATA_DIR", str(tmp_path))
    store = SharedMemoryStore(database_path())
    root = str(tmp_path / "repo")
    store.record(root, {"type": "decision", "body": "Keep the configured directory.", "agent": "cursor", "status": "accepted"}, human=True)
    rendered = output_for({"hook_event_name": "sessionStart", "cwd": root})
    assert "configured directory" in rendered["additional_context"]


def test_knowledge_sync_failure_is_visible(tmp_path, monkeypatch):
    store = SharedMemoryStore(tmp_path / "memory.sqlite3")
    root = str(tmp_path / "repo")

    def boom(*_args, **_kwargs):
        raise RuntimeError("compile failed")

    monkeypatch.setattr("memrl.shared_memory.knowledge.sync_knowledge", boom)
    saved = store.record(root, {"type": "decision", "body": "A decision still has to be stored.", "agent": "cursor"})
    assert saved["id"]
    panel = home(store, root)
    assert panel["sync_error"]["error"] == "compile failed"
    row = store.connection.execute("SELECT body FROM shared_memories WHERE id=?", (saved["id"],)).fetchone()
    assert row["body"].startswith("A decision")
