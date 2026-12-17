"""Connected project memory: observed graph, git, time, and retrieval boundaries.

The question list at the bottom checks evidence traceability on a fixture.
It is not a model-quality evaluation.
"""

import subprocess

from memrl.shared_memory.graph import (
    _entity,
    _relate,
    backfill,
    graph_sources,
    search_project,
    session_connections,
    structure,
    traverse,
)
from memrl.shared_memory.history import session_detail
from memrl.shared_memory.knowledge import ask, get_page, home, sync_knowledge
from memrl.shared_memory.repo_intel import parse_source
from memrl.shared_memory.store import SharedMemoryStore


def _git(repo):
    subprocess.check_call(["git", "init"], cwd=repo, stdout=subprocess.DEVNULL)
    subprocess.check_call(["git", "config", "user.email", "test@example.com"], cwd=repo)
    subprocess.check_call(["git", "config", "user.name", "Test"], cwd=repo)


def _commit(repo, name, text, message):
    (repo / name).write_text(text)
    subprocess.check_call(["git", "add", name], cwd=repo)
    subprocess.check_call(["git", "commit", "-m", message], cwd=repo, stdout=subprocess.DEVNULL)
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()


def _q(store, project):
    return {
        row["memory_id"]: (row["q_value"], row["q_visits"])
        for row in store.connection.execute("SELECT memory_id, q_value, q_visits FROM memory_utility WHERE project_id=?", (project,))
    }


def test_parse_python_and_leave_other_languages_unparsed():
    parsed = parse_source("db.py", b"import sqlite3\n\nclass Ledger:\n    def open(self):\n        return 1\n")
    assert parsed["supported"] is True
    assert "sqlite3" in parsed["imports"]
    assert {"kind": "class", "name": "Ledger"} in parsed["symbols"]
    assert {"kind": "function", "name": "open"} in parsed["symbols"]
    typed = parse_source("ui.ts", b'import { open } from "./db";\nexport function screen() { return 1 }\n')
    assert typed["supported"] is True
    assert "./db" in typed["imports"]
    assert {"kind": "function", "name": "screen"} in typed["symbols"]
    notes = parse_source("notes.md", b"# notes\n")
    assert notes["supported"] is False
    assert notes["imports"] == []


def test_backfill_is_resumable_temporal_and_isolated(tmp_path):
    repo = tmp_path / "ledger"
    repo.mkdir()
    _git(repo)
    first = _commit(repo, "db.py", "import postgres\n\ndef connect():\n    return 1\n", "use postgres")
    second = _commit(repo, "db.py", "import sqlite3\n\ndef connect():\n    return 2\n", "migrate to sqlite")
    (repo / "ui.ts").write_text('import { open } from "./db";\nexport function screen() { return 1 }\n')
    subprocess.check_call(["git", "add", "ui.ts"], cwd=repo)
    subprocess.check_call(["git", "commit", "-m", "add screen"], cwd=repo, stdout=subprocess.DEVNULL)
    store = SharedMemoryStore(tmp_path / "memory.sqlite3")
    root = str(repo)
    one = backfill(store, root, 1)
    assert one["git"] is True and one["processed"] == 1 and one["has_more"] is True
    rest = backfill(store, root, 30)
    assert rest["processed"] == 2 and rest["has_more"] is False
    again = backfill(store, root, 30)
    assert again["processed"] == 0
    project = store.project(root)
    imports = store.connection.execute(
        """SELECT t.name, r.valid_to, r.evidence_ref, r.origin FROM project_relations r
           JOIN project_entities t ON t.id=r.target_id
           WHERE r.project_id=? AND r.relation='module_imports_module'""",
        (project,),
    ).fetchall()
    by_name = {row["name"]: row for row in imports}
    assert by_name["postgres"]["valid_to"] is not None
    assert by_name["sqlite3"]["valid_to"] is None
    assert by_name["sqlite3"]["origin"] == "observed"
    assert by_name["sqlite3"]["evidence_ref"].startswith("ast:")
    symbols = store.connection.execute(
        "SELECT name FROM project_entities WHERE project_id=? AND kind='symbol'",
        (project,),
    ).fetchall()
    assert any(row["name"] == "connect" for row in symbols)
    relations_before = store.connection.execute("SELECT COUNT(*) AS n FROM project_relations WHERE project_id=?", (project,)).fetchone()["n"]
    backfill(store, root, 30)
    relations_after = store.connection.execute("SELECT COUNT(*) AS n FROM project_relations WHERE project_id=?", (project,)).fetchone()["n"]
    assert relations_before == relations_after
    other = tmp_path / "other"
    other.mkdir()
    assert backfill(store, str(other), 5)["git"] is False
    assert store.connection.execute("SELECT COUNT(*) AS n FROM project_entities WHERE project_id=?", (store.project(str(other)),)).fetchone()["n"] == 0
    assert first != second
    parents = store.connection.execute(
        "SELECT COUNT(*) AS n FROM project_relations WHERE project_id=? AND relation='commit_has_parent'",
        (project,),
    ).fetchone()["n"]
    assert parents >= 1


def test_sessions_link_only_from_captured_evidence(tmp_path):
    repo = tmp_path / "ledger"
    repo.mkdir()
    _git(repo)
    digest = _commit(repo, "db.py", "import sqlite3\n\ndef connect():\n    return 1\n", "sqlite")
    store = SharedMemoryStore(tmp_path / "memory.sqlite3")
    root = str(repo)
    store.event(root, {"session_id": "early", "kind": "afterFileEdit", "agent": "cursor", "payload": {"tool_name": "Edit", "tool_input": {"path": "db.py"}}})
    store.event(
        root,
        {
            "session_id": "named",
            "kind": "postToolUse",
            "agent": "cursor",
            "payload": {"tool_name": "Bash", "tool_input": {"command": f"git show {digest}"}},
        },
    )
    store.event(root, {"session_id": "notes", "kind": "afterFileEdit", "agent": "cursor", "payload": {"tool_name": "Edit", "tool_input": {"path": "notes.md"}}})
    early = session_connections(store, root, "early")
    named = session_connections(store, root, "named")
    assert early["commits"] == []
    assert named["commits"] and named["commits"][0]["hash"] == digest
    assert named["commits"][0]["origin"] == "observed"
    assert "sqlite3" in named["modules"] or "sqlite3" in early["modules"]
    project = store.project(root)
    note = store.connection.execute(
        "SELECT id FROM project_entities WHERE project_id=? AND kind='file' AND locator='notes.md'",
        (project,),
    ).fetchone()
    assert note is not None
    assert store.connection.execute(
        "SELECT 1 FROM project_relations WHERE project_id=? AND relation='symbol_defined_in_file' AND evidence_ref LIKE 'ast:notes.md:%'",
        (project,),
    ).fetchone() is None
    old = store.record(
        root,
        {"type": "decision", "body": "Use postgres in db.py because the ledger must run locally. This was the previous postgres decision for db.py.", "agent": "cursor", "session_id": "early"},
    )
    decision = store.record(
        root,
        {"type": "decision", "body": "Use sqlite3 in db.py because the ledger must run locally. This supersedes the previous postgres decision for db.py.", "agent": "cursor", "session_id": "named"},
    )
    linked = store.connection.execute(
        "SELECT 1 FROM project_relations WHERE project_id=? AND relation='decision_about_entity' AND source_id=?",
        (project, decision["id"]),
    ).fetchone()
    assert linked is not None
    assert store.connection.execute(
        "SELECT 1 FROM memory_links WHERE project_id=? AND relation='supersedes' AND source_id=?",
        (project, decision["id"]),
    ).fetchone() is not None
    detail = session_detail(store, root, "named")
    assert any(item["hash"] == digest for item in detail["repository"]["commits"])
    early_detail = session_detail(store, root, "early")
    assert "db.py" in (early_detail["session"]["summary"] or "")
    rejected = _relate(store, project, decision["id"], "missing-target", "feature_uses_module", "interpreted", decision["id"], "", None, None, None)
    assert rejected is None
    before = store.connection.execute("SELECT COUNT(*) AS n FROM project_relations WHERE project_id=?", (project,)).fetchone()["n"]
    assert _relate(store, project, decision["id"], old["id"], "invented_relation", "interpreted", "x", "", None, None, None) is None
    after = store.connection.execute("SELECT COUNT(*) AS n FROM project_relations WHERE project_id=?", (project,)).fetchone()["n"]
    assert before == after
    file_id = store.connection.execute("SELECT id FROM project_entities WHERE project_id=? AND kind='file' AND locator='db.py'", (project,)).fetchone()["id"]
    walked = traverse(store, root, file_id, hops=2, limit=2)
    assert len(walked) <= 2
    current = [item["target_id"] for item in traverse(store, root, file_id, hops=1, limit=24, current=True)]
    historical = traverse(store, root, file_id, hops=1, limit=24, current=False)
    assert len(historical) >= len(current)
    store.record(root, {"type": "observation", "body": "Migration failed while postgres remained imported by db.py.", "agent": "cursor", "session_id": "named"})
    store.record(root, {"type": "claim", "body": "This project stores invoices for the ledger.", "agent": "cursor", "session_id": "named"})
    before_q = _q(store, project)
    packet = store.context(root, "ledger invoices", budget=200)
    assert packet["policy"] == "memrl"
    assert packet["used_tokens"] <= packet["budget_tokens"] <= 200
    answer = ask(store, root, "which modules import sqlite3")
    assert answer["policy"] == "memrl"
    assert any(source["kind"] == "relation" and "sqlite3" in source["text"] and "current" in source["text"] for source in answer["sources"])
    history = ask(store, root, "what previously superseded postgres")
    assert any(source["kind"] == "memory-link" for source in history["sources"])
    assert _q(store, project) == before_q
    sync_knowledge(store, root)
    page = get_page(store, root, "file-db-py")
    assert "sqlite3" in page["body"]
    assert "syntactic" in page["body"].lower()
    overview = home(store, root)
    assert any(item["locator"] == "db.py" for item in overview["structure"]["files"])
    hits = search_project(store, root, "db.py")
    assert any(hit["kind"] == "file" for hit in hits)
    assert any(hit["kind"] == "memory" for hit in hits)


def test_graph_context_does_not_invent_a_feature(tmp_path):
    store = SharedMemoryStore(tmp_path / "memory.sqlite3")
    root = str(tmp_path / "plain")
    (tmp_path / "plain").mkdir()
    store.record(root, {"type": "claim", "body": "This project stores invoices for the ledger.", "agent": "cursor", "session_id": "s"})
    questions = [
        "What does this project do?",
        "What are its major architectural components?",
        "Which modules import sqlite3?",
        "Which sessions changed db.py?",
        "Why was the sqlite decision made?",
        "What problems were encountered during implementation?",
        "Which implementation superseded an earlier one?",
        "What changed between the two versions?",
        "What is currently known about db.py?",
        "Which claims have insufficient supporting evidence?",
    ]
    results = []
    for question in questions:
        answer = ask(store, root, question)
        results.append({"question": question, "uncertain": answer["uncertain"], "sources": [source["id"] for source in answer["sources"]], "policy": answer["policy"]})
    assert all(item["policy"] == "memrl" for item in results)
    purpose = ask(store, root, "What does this project do?")
    assert any("invoices" in (source.get("text") or "") for source in purpose["sources"])
    missing = ask(store, root, "Which sessions changed the billing feature?")
    assert not any("billing" in (source.get("text") or "").lower() and "completed" in (source.get("text") or "").lower() for source in missing["sources"])
    project = store.project(root)
    assert store.connection.execute("SELECT 1 FROM project_entities WHERE project_id=? AND kind='feature'", (project,)).fetchone() is None
    assert results


def test_traversal_stops_at_two_hops(tmp_path):
    store = SharedMemoryStore(tmp_path / "memory.sqlite3")
    root = str(tmp_path / "repo")
    (tmp_path / "repo").mkdir()
    project = store.project(root)
    from memrl.shared_memory.graph import ensure_schema

    ensure_schema(store)
    nodes = [_entity(store, project, "module", name, name, "observed", None, "test") for name in ("a", "b", "c", "d")]
    for source, target in zip(nodes, nodes[1:]):
        assert _relate(store, project, source, target, "module_imports_module", "observed", f"{source}:{target}", "", None, None, None)
    store.connection.commit()
    walked = traverse(store, root, nodes[0], hops=2, limit=24)
    reached = {item["target_id"] for item in walked}
    assert nodes[1] in reached and nodes[2] in reached
    assert nodes[3] not in reached
    assert len(traverse(store, root, nodes[0], hops=2, limit=1)) == 1
    snapshot = structure(store, root)
    assert snapshot["git"] is False
    assert graph_sources(store, root, "which modules import b")
