"""Evidence-backed project meaning. This is not a model-quality score."""

from memrl.shared_memory.graph import session_connections
from memrl.shared_memory.knowledge import ask, get_page, home, sync_knowledge
from memrl.shared_memory.store import SharedMemoryStore


def _q(store, project):
    return {
        row["memory_id"]: (row["q_value"], row["q_visits"])
        for row in store.connection.execute("SELECT memory_id, q_value, q_visits FROM memory_utility WHERE project_id=?", (project,))
    }


def test_features_sessions_and_problems_require_memory_evidence(tmp_path):
    store = SharedMemoryStore(tmp_path / "memory.sqlite3")
    root = str(tmp_path / "ledger")
    (tmp_path / "ledger").mkdir()
    (tmp_path / "ledger" / "db.py").write_text("import sqlite3\n\ndef save():\n    return 1\n")
    store.event(root, {"session_id": "file-only", "kind": "afterFileEdit", "agent": "cursor", "payload": {"tool_name": "Edit", "tool_input": {"path": "db.py"}}})
    store.record(root, {"type": "claim", "body": "This project stores invoices for a local ledger.", "agent": "cursor", "session_id": "intro"})
    store.record(root, {"type": "observation", "body": "The ledger feature records invoices in db.py.", "agent": "cursor", "session_id": "intro"})
    store.record(root, {"type": "observation", "body": "Validation changed for the ledger feature in db.py.", "agent": "cursor", "session_id": "follow"})
    store.record(root, {"type": "decision", "body": "Use postgres in db.py because the ledger must run locally. This was the previous postgres decision for db.py.", "agent": "cursor", "session_id": "intro"})
    store.record(root, {"type": "decision", "body": "Use sqlite3 in db.py because the ledger must run locally. This supersedes the previous postgres decision for db.py.", "agent": "cursor", "session_id": "intro"})
    store.record(root, {"type": "observation", "body": "The token check failed while saving an invoice.", "agent": "cursor", "session_id": "intro"})
    store.record(root, {"type": "observation", "body": "Fixed the token check after the token check failed while saving an invoice.", "agent": "cursor", "session_id": "follow"})
    project = store.project(root)
    before = _q(store, project)
    names = [row["name"] for row in store.connection.execute("SELECT name FROM project_entities WHERE project_id=? AND kind='feature'", (project,))]
    assert names == ["ledger"]
    assert store.connection.execute("SELECT 1 FROM project_entities WHERE project_id=? AND kind='feature' AND name='db'", (project,)).fetchone() is None
    shared = session_connections(store, root, "intro")["shared_work"]
    assert any(item["session_id"] == "follow" and item["relation"] == "session_contributed_to_feature" and item["origin"] == "observed" for item in shared)
    assert all(item["session_id"] != "file-only" or item["relation"] != "session_contributed_to_feature" for item in shared)
    resolved = store.connection.execute(
        "SELECT origin, note FROM project_relations WHERE project_id=? AND relation='problem_resolved_by_change'",
        (project,),
    ).fetchone()
    assert resolved["origin"] == "interpreted"
    assert "not proof" in resolved["note"]
    sync_knowledge(store, root)
    feature = get_page(store, root, "feature-ledger")
    assert "db.py" in feature["body"]
    assert "intro" in feature["body"] and "follow" in feature["body"]
    assert "not recorded" in feature["body"].lower() or "not assumed" in feature["body"].lower()
    understanding = get_page(store, root, "project-understanding")
    assert "invoices" in understanding["body"]
    problem_pages = list(store.connection.execute("SELECT body FROM knowledge_pages WHERE project_id=? AND slug LIKE 'problem-%'", (project,)))
    assert problem_pages and "proposed" in problem_pages[0]["body"]
    overview = home(store, root)
    assert any(item["name"] == "ledger" for item in overview["structure"]["features"])
    questions = {
        "What does this project do?": "invoices",
        "How does the ledger feature work?": "ledger",
        "Which sessions contributed to the ledger feature?": "follow",
        "Why was sqlite chosen for db.py?": "because",
        "What did the project use before sqlite?": "supersed",
        "What problem happened while saving an invoice?": "token check",
        "How was the token check addressed?": "fixed",
        "What is unknown about the billing feature?": "unknown",
    }
    for question, needle in questions.items():
        answer = ask(store, root, question)
        assert answer["policy"] == "memrl"
        blob = " ".join(source.get("text") or "" for source in answer["sources"]).lower() + " " + answer["answer"].lower()
        assert needle in blob
        assert "completed the billing" not in blob
    assert _q(store, project) == before
    page_id = store.connection.execute("SELECT id, body FROM knowledge_pages WHERE project_id=? AND slug='feature-ledger'", (project,)).fetchone()
    store.connection.execute("UPDATE knowledge_pages SET status='confirmed' WHERE id=?", (page_id["id"],))
    store.connection.commit()
    store.record(root, {"type": "observation", "body": "The ledger feature now also exports a report from db.py.", "agent": "cursor", "session_id": "follow"})
    sync_knowledge(store, root)
    kept = store.connection.execute("SELECT body, proposed_body, status FROM knowledge_pages WHERE id=?", (page_id["id"],)).fetchone()
    assert kept["status"] == "confirmed"
    assert kept["body"] == page_id["body"]
    assert kept["proposed_body"] and "report" in kept["proposed_body"]
