"""Product-facing knowledge, Ask, briefings, and timeline language."""

from memrl.shared_memory.history import session_detail, sessions
from memrl.shared_memory.knowledge import ask, create_briefing, graph, home, list_pages, sync_knowledge
from memrl.shared_memory.store import SharedMemoryStore


def _q(store, project):
    return {
        row["memory_id"]: (row["q_value"], row["q_visits"])
        for row in store.connection.execute("SELECT memory_id, q_value, q_visits FROM memory_utility WHERE project_id=?", (project,))
    }


def test_primary_knowledge_hides_artifact_pages_without_deleting_them(tmp_path):
    store = SharedMemoryStore(tmp_path / "memory.sqlite3")
    root = str(tmp_path / "repo")
    store.record(root, {"type": "decision", "body": "Use SQLite WAL as the durable store.", "agent": "cursor"})
    store.record(root, {"type": "observation", "body": "The ledger feature records invoices.", "agent": "cursor", "session_id": "s"})
    sync_knowledge(store, root)
    project = store.project(root)
    store.connection.execute(
        """INSERT INTO knowledge_pages VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
        ("artifact", project, "topic-infer", "implementation", "infer", "infer appears often.", None, "proposed", 0.2, "2024-01-01T00:00:00+00:00", "2024-01-01T00:00:00+00:00"),
    )
    store.connection.commit()
    primary = list_pages(store, root, tier="primary")
    evidence = list_pages(store, root, tier="evidence")
    assert any(page["slug"] == "decisions" for page in primary)
    assert all(page["slug"] != "topic-infer" for page in primary)
    assert any(page["slug"] == "topic-infer" for page in evidence)
    assert store.connection.execute("SELECT body FROM knowledge_pages WHERE slug='topic-infer'").fetchone()["body"]


def test_ask_reports_a_decision_without_inventing_a_reason(tmp_path):
    store = SharedMemoryStore(tmp_path / "memory.sqlite3")
    root = str(tmp_path / "repo")
    store.record(root, {"type": "decision", "body": "Use SQLite WAL as the durable store.", "agent": "cursor"})
    project = store.project(root)
    before = _q(store, project)
    answer = ask(store, root, "Why did we choose SQLite?")
    assert answer["outcome"] == "missing-rationale"
    assert "does not explain why" in answer["answer"]
    assert "SQLite" in answer["answer"]
    assert answer["sources"][0]["id"]
    assert answer["policy"] == "memrl"
    missing = ask(store, root, "What is the production payment provider account?")
    assert missing["uncertain"] is True
    assert missing["sources"] == []
    assert "Nothing stored matches" in missing["answer"]
    reasoned = ask(store, root, "Why was SQLite selected for the durable store?")
    assert "SQLite" in reasoned["answer"]
    assert _q(store, project) == before


def test_overview_and_briefing_separate_unknown_purpose_from_observed_imports(tmp_path):
    store = SharedMemoryStore(tmp_path / "memory.sqlite3")
    root = str(tmp_path / "repo")
    (tmp_path / "repo").mkdir()
    (tmp_path / "repo" / "db.py").write_text("import sqlite3\n")
    store.event(root, {"session_id": "s", "kind": "afterFileEdit", "agent": "cursor", "payload": {"tool_name": "Edit", "tool_input": {"path": "db.py"}}})
    panel = home(store, root)
    assert "has not been recorded" in panel["snapshot"]["purpose"]
    assert any(item["name"] == "sqlite3" and "import" in item["basis"] for item in panel["project"]["stack"])
    briefing = create_briefing(store, root, "resume")
    assert "Not yet documented" in briefing["body"]
    assert briefing["body"].count("Not yet documented") == 1
    assert "sqlite3" in briefing["body"]
    nodes = graph(store, root)["nodes"]
    assert nodes
    assert all(node.get("tier") != "evidence" for node in nodes)


def test_onboarding_quotes_readme_architecture_and_declared_dependencies(tmp_path):
    store = SharedMemoryStore(tmp_path / "memory.sqlite3")
    root = tmp_path / "repo"
    root.mkdir()
    (root / "README.md").write_text("# Ledger\n\nThe shop ledger records invoices for a small team.\n\nMore text.\n")
    (root / "ARCHITECTURE.md").write_text("# Architecture\n\nThe API is a FastAPI service in front of SQLite.\n")
    (root / "package.json").write_text('{"dependencies": {"next": "14.0.0", "react": "18.0.0"}}')
    (root / "pyproject.toml").write_text('[project]\nname = "ledger"\ndependencies = [\n  "fastapi",\n]\n')
    panel = home(store, str(root))
    assert panel["project"]["description_source"] == "readme"
    assert "shop ledger records invoices" in panel["snapshot"]["purpose"]
    assert "document's wording" in panel["project"]["description_basis"]
    assert any(item["role"] == "architecture" and "FastAPI" in item["excerpt"] for item in panel["documents"])
    assert any(item["name"] == "fastapi" and item["basis"] == "declared in pyproject.toml" for item in panel["project"]["stack"])
    assert any(item["name"] == "next" and "package.json" in item["basis"] for item in panel["project"]["stack"])
    again = home(store, str(root))
    quotes = store.connection.execute("SELECT COUNT(*) AS n FROM shared_memories WHERE agent='project-documents'").fetchone()["n"]
    assert quotes == 4
    store.record(str(root), {"type": "claim", "body": "This project stores invoices for the shop.", "agent": "cursor"})
    claimed = home(store, str(root))
    assert claimed["project"]["description_source"] == "claim"
    assert claimed["snapshot"]["purpose"].startswith("This project stores invoices")
    assert again["project"]["description_source"] == "readme"


def test_highlights_prefer_confirmed_decisions_and_ask_collapses_repeat_quotes(tmp_path):
    store = SharedMemoryStore(tmp_path / "memory.sqlite3")
    root = str(tmp_path / "repo")
    store.record(root, {"type": "decision", "body": "Use a flat file for drafts.", "agent": "cursor", "status": "proposed"}, human=True)
    store.record(root, {"type": "decision", "body": "Use SQLite WAL as the durable store because it runs locally.", "agent": "cursor", "status": "accepted"}, human=True)
    panel = home(store, root)
    assert panel["highlights"]["decisions"][0].startswith("Use SQLite WAL")
    answer = ask(store, root, "Why did we choose SQLite?")
    quotes = []
    for source in answer["sources"]:
        text = source["text"].lower()
        if "use sqlite wal as the durable store because it runs locally" in text:
            quotes.append(source["kind"])
    assert quotes
    assert len(quotes) == 1


def test_document_ingest_follows_a_symlinked_repository(tmp_path):
    from memrl.shared_memory.documents import ingest_project_docs

    real = tmp_path / "real"
    real.mkdir()
    (real / "README.md").write_text("# Shop\n\nThis project stores invoices for a small shop.\n")
    link = tmp_path / "link"
    link.symlink_to(real, target_is_directory=True)
    store = SharedMemoryStore(tmp_path / "memory.sqlite3")
    docs = ingest_project_docs(store, str(link))
    assert docs[0]["path"] == "README.md"
    assert "invoices" in docs[0]["excerpt"]


def test_readme_badges_and_a_diagram_do_not_become_the_project_answer(tmp_path):
    store = SharedMemoryStore(tmp_path / "memory.sqlite3")
    root = tmp_path / "repo"
    root.mkdir()
    (root / "README.md").write_text(
        "# MemRL\n\n"
        "[![Python](https://img.shields.io/badge/python-3.10-blue.svg)](https://www.python.org/)\n\n"
        "Large language model agents run out of context.\n\n"
        "MemRL is an academic reinforcement learning framework for deciding what an agent should remember.\n"
        "1. What to store when a fact arrives.\n\n"
        "## System Architecture\n\n"
        "```\n"
        "┌────────────────────────────────┐\n"
        "│   RL Policy Decision           │\n"
        "│   ACID SQLite Store            │\n"
        "└────────────────────────────────┘\n"
        "LLM Provider (Ollama / Local)\n"
        "```\n"
    )
    (root / "requirements.txt").write_text("gymnasium\nnumpy\n")
    store.record(str(root), {"type": "observation", "body": "Connections observed in the repository graph or named by a memory.", "agent": "cursor"})
    answer = ask(store, str(root), "Explain what MemRL does and describe its architecture.")
    text = answer["answer"]
    assert "reinforcement learning framework" in text
    assert "img.shields" not in text
    assert "gymnasium" not in text.lower()
    assert "RL Policy Decision" in text
    assert "Connections observed" not in text
    assert "No architecture description" not in text


def test_architecture_question_uses_documents_instead_of_unrelated_imports(tmp_path):
    from memrl.shared_memory.answer import classify

    store = SharedMemoryStore(tmp_path / "memory.sqlite3")
    root = tmp_path / "repo"
    root.mkdir()
    (root / "README.md").write_text("# Ledger\n\nThis project stores invoices for a small shop.\n")
    (root / "ARCHITECTURE.md").write_text("# Architecture\n\nA FastAPI service stores invoices in SQLite and a Next.js interface reads them.\n")
    store.record(str(root), {"type": "observation", "body": "dqn.py imports torch.nn, random, and typing.", "agent": "cursor"})
    understood = classify("Explain what this project does and describe its architecture.")
    assert understood["intent"] in {"project", "architecture"}
    assert "architecture" in understood["aspects"]
    answer = ask(store, str(root), "Explain what this project does and describe its architecture.")
    assert "invoices" in answer["answer"].lower()
    assert "fastapi" in answer["answer"].lower()
    assert "torch.nn" not in answer["answer"].lower()
    assert answer["mode"] == "evidence-summary"
    assert answer["policy"] == "memrl"


def test_timeline_uses_relative_paths_and_a_grounded_summary(tmp_path):
    store = SharedMemoryStore(tmp_path / "memory.sqlite3")
    root = str(tmp_path / "repo")
    store.event(root, {"session_id": "s", "kind": "afterFileEdit", "agent": "cursor", "payload": {"tool_name": "Edit", "tool_input": {"path": f"{root}/src/example.ts"}, "edit_token": "one"}})
    store.event(root, {"session_id": "s", "kind": "afterFileEdit", "agent": "cursor", "payload": {"tool_name": "Edit", "tool_input": {"path": f"{root}/src/example.ts"}, "edit_token": "two"}})
    card = sessions(store, root)["sessions"][0]
    assert card["files"] == ["repo/src/example.ts"]
    assert "Work touched repo/src/example.ts" in card["summary"]
    assert "captured events" not in card["summary"]
    detail = session_detail(store, root, "s")
    assert detail["files"][0]["count"] == 2
    assert detail["files"][0]["path"] == "repo/src/example.ts"


def test_blueprint_features_list_and_roadmap(tmp_path):
    from memrl.shared_memory.knowledge import blueprint, features_list, roadmap

    store = SharedMemoryStore(tmp_path / "memory.sqlite3")
    root = tmp_path / "repo"
    root.mkdir()
    (root / "README.md").write_text("# TestProject\n\nTestProject is a modern tool for managing developer workflows.\n")
    store.record(str(root), {"type": "claim", "body": "Goal: Provide fast local state management.", "agent": "cursor"})
    store.record(str(root), {"type": "observation", "body": "Feature: Authentication allows users to log in.", "agent": "cursor"})
    store.record(str(root), {"type": "decision", "body": "Use SQLite WAL for persistent storage.", "agent": "cursor"})
    store.record(str(root), {"type": "task", "body": "Implement v1 release milestone.", "agent": "cursor", "status": "proposed"}, human=True)
    store.record(str(root), {"type": "task", "body": "Write unit tests for authentication.", "agent": "cursor", "status": "verified"}, human=True)

    # 1. Blueprint
    bp = blueprint(store, str(root))
    assert bp["overview"]["name"] == "repo"
    assert bp["overview"]["description"] is not None
    assert len(bp["goals"]) >= 1
    assert any("Provide fast local state management" in g["text"] for g in bp["goals"])
    assert any("Authentication" in f["name"] for f in bp["features"])
    assert len(bp["decisions"]) >= 1
    assert "documented" in bp["basis"].values() or "inferred" in bp["basis"].values()

    # 2. Features list
    fl = features_list(store, str(root))
    assert "features" in fl
    assert "progress" in fl
    assert fl["progress"]["total"] >= 1
    assert any("Authentication" in f["name"] for f in fl["features"])

    # 3. Roadmap
    rm = roadmap(store, str(root))
    assert "tasks" in rm
    assert "milestones" in rm
    assert "decisions" in rm
    assert "progress" in rm
    assert rm["progress"]["total_tasks"] >= 2
    assert rm["progress"]["done_tasks"] >= 1
    assert rm["progress"]["percentage"] > 0
    assert any("milestone" in m["body"].lower() for m in rm["milestones"])

