from memrl.shared_memory.knowledge import ask, create_briefing, get_page, home, save_page, sync_knowledge
from memrl.shared_memory.store import SharedMemoryStore


def _store(tmp_path):
    store = SharedMemoryStore(tmp_path / "memory.sqlite3")
    root = str(tmp_path / "repo")
    store.record(root, {"type": "decision", "body": "Use SQLite WAL as the durable store for project memory.", "agent": "cursor", "confidence": 0.8})
    store.record(root, {"type": "decision", "body": "Use SQLite WAL for the shared daemon so agents see one database.", "agent": "claude", "confidence": 0.7})
    store.record(root, {"type": "task", "body": "The handover briefing remains incomplete.", "agent": "cursor"})
    store.record(root, {"type": "evidence", "body": "The authentication test failed while the middleware was loading.", "agent": "codex"})
    return store, root


def test_pages_compile_memories_and_protect_confirmed_text(tmp_path):
    store, root = _store(tmp_path)
    report = sync_knowledge(store, root)
    assert report["pages"] >= 3
    page = get_page(store, root, "decisions")
    assert page["status"] == "proposed"
    assert "SQLite WAL" in page["body"]
    assert page["source_count"] >= 2
    edited = save_page(store, root, "decisions", "Confirmed: SQLite WAL is the project store.\n")
    assert edited["status"] == "confirmed"
    store.record(root, {"type": "decision", "body": "Use SQLite WAL with a separate checkpoint schedule.", "agent": "antigravity"})
    sync_knowledge(store, root)
    protected = get_page(store, root, "decisions")
    assert protected["body"].startswith("Confirmed:")
    assert protected["proposed_body"]
    assert "checkpoint" in protected["proposed_body"]
    overview = home(store, root)
    assert "completion" not in overview
    assert overview["snapshot"]["outstanding"]


def test_ask_and_briefing_stay_grounded(tmp_path):
    store, root = _store(tmp_path)
    answer = ask(store, root, "Why did we choose SQLite?", "handover")
    assert answer["sources"]
    assert "SQLite" in answer["answer"]
    assert answer["policy"] in {"memrl", "hybrid-v1"}
    assert "handover" in answer["objective"]
    missing = ask(store, root, "What is the production payment provider account?", "development")
    assert missing["uncertain"] is True
    assert missing["sources"] == []
    briefing = create_briefing(store, root, "handover")
    assert "Not yet documented" in briefing["body"]
    assert "SQLite" in briefing["body"]
    assert briefing["agent_context"]["retrieval_query"].startswith("architecture implementation")


def test_resume_uses_open_task_and_not_a_fabricated_status(tmp_path):
    store, root = _store(tmp_path)
    panel = home(store, root)
    assert panel["resume"]["next_action"] == "The handover briefing remains incomplete."
    assert panel["project"]["status"]["basis"]
    assert panel["indicators"]["active_tasks"] >= 1


def test_two_step_verification_and_task_lifecycle(tmp_path):
    from memrl.shared_memory.knowledge import (
        confirm_review,
        features_list,
        pending_reviews,
        reject_review,
        roadmap,
        update_task_status,
    )

    store, root = _store(tmp_path)
    # Add a proposed task and feature
    task_res = store.record(root, {"type": "task", "body": "Milestone v2.0: Multi-agent telemetry", "status": "proposed"}, human=True)
    store.record(root, {"type": "observation", "body": "Feature: Telemetry: Detailed event tracing for agents.", "status": "implemented"}, human=True)

    sync_knowledge(store, root)
    reviews = pending_reviews(store, root)
    assert any(m["id"] == task_res["id"] for m in reviews["pending_memories"])

    # Confirm the proposed task -> transitions to accepted
    confirm_res = confirm_review(store, root, "memory", task_res["id"])
    assert confirm_res["status"] == "accepted"

    rm = roadmap(store, root)
    # Accepted is an active task, not done!
    assert rm["progress"]["done_tasks"] == 0
    assert any(t["id"] == task_res["id"] and t["status"] == "accepted" for t in rm["tasks"])

    # Update task status to done
    done_res = update_task_status(store, root, task_res["id"], "done")
    assert done_res["status"] == "done"

    rm_done = roadmap(store, root)
    assert rm_done["progress"]["done_tasks"] == 1

    # Rejection permanence test: reject a page and ensure sync_knowledge doesn't resurrect it
    page_to_reject = reviews["pending_pages"][0]["slug"]
    reject_review(store, root, "page", page_to_reject)
    sync_knowledge(store, root)
    page_after = get_page(store, root, page_to_reject)
    assert page_after["status"] == "rejected"

    # Feature inventory
    feats = features_list(store, root)
    assert any(f["name"] == "Telemetry" and "event tracing" in f["description"] for f in feats["features"])
    assert feats["progress"]["implemented"] >= 1
