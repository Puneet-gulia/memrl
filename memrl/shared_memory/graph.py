"""Project entities and typed relations stored in the existing SQLite file.

NetworkX is used only to walk a graph loaded for one query. The walk is not
saved. Memory-to-memory support, contradiction, and supersession stay in
``memory_links``.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

from .normalize import normalize_event
from .repo_intel import blob_bytes, hashes_in_text, parse_file, parse_source, pending_commits, read_commit, repository
from .store import SharedMemoryStore, now, packed

RELATIONS = {
    "session_modified_file",
    "commit_changed_file",
    "commit_has_parent",
    "module_imports_module",
    "symbol_defined_in_file",
    "session_recorded_memory",
    "session_names_commit",
    "decision_about_entity",
    "feature_uses_module",
    "problem_resolved_by_change",
    "session_contributed_to_feature",
    "session_investigated_problem",
    "session_implemented_decision",
    "session_resolved_problem",
    "decision_affects_feature",
    "problem_affects_module",
}
MEMORY_LINK_RELATIONS = {"supports", "contradicts", "supersedes", "near_duplicate"}


def ensure_schema(store: SharedMemoryStore) -> None:
    store.connection.executescript(
        """
        CREATE TABLE IF NOT EXISTS project_entities(
            id TEXT PRIMARY KEY, project_id TEXT NOT NULL, kind TEXT NOT NULL, name TEXT NOT NULL,
            locator TEXT NOT NULL, origin TEXT NOT NULL, occurred_at TEXT, recorded_at TEXT NOT NULL,
            valid_to TEXT, source_ref TEXT, UNIQUE(project_id, kind, locator));
        CREATE TABLE IF NOT EXISTS project_relations(
            id TEXT PRIMARY KEY, project_id TEXT NOT NULL, source_id TEXT NOT NULL, target_id TEXT NOT NULL,
            relation TEXT NOT NULL, origin TEXT NOT NULL, evidence_ref TEXT NOT NULL, note TEXT NOT NULL DEFAULT '',
            occurred_at TEXT, recorded_at TEXT NOT NULL, valid_from TEXT, valid_to TEXT,
            UNIQUE(project_id, source_id, target_id, relation, evidence_ref));
        CREATE TABLE IF NOT EXISTS repo_cursors(
            project_id TEXT PRIMARY KEY, root TEXT NOT NULL, last_commit TEXT, updated_at TEXT NOT NULL);
        """
    )


def observe_captured_event(store: SharedMemoryStore, root: str, event_id: str, payload: dict[str, Any]) -> None:
    """Record observed file, session, and explicit-hash commit links. Fail open."""
    try:
        ensure_schema(store)
        project = store.project(root)
        normalized = normalize_event(payload if isinstance(payload, dict) else {})
        session_id = str(normalized.get("session_id") or payload.get("session_id") or "")
        paths = [item for item in (normalized.get("paths") or []) if item]
        stamp = now()
        session = _entity(store, project, "session", session_id, session_id, "observed", stamp, f"event:{event_id}") if session_id else None
        repo = repository(root)
        text = json.dumps(payload, ensure_ascii=False)[:8000]
        for digest in hashes_in_text(text, repo):
            _store_commit(store, project, root, repo, digest)
            commit = _find_entity(store, project, "commit", digest)
            if session and commit:
                _relate(store, project, session, commit, "session_names_commit", "observed", f"event:{event_id}", "", stamp, stamp, None)
        for path in paths:
            locator = _locator(path)
            file_id = _entity(store, project, "file", locator, locator, "observed", stamp, f"event:{event_id}")
            if session:
                _relate(store, project, session, file_id, "session_modified_file", "observed", f"event:{event_id}", "", stamp, stamp, None)
            _apply_parse(store, project, root, locator, stamp)
        _link_event_memories(store, project, event_id, session, stamp)
        _decision_paths(store, project, stamp)
        store.connection.commit()
    except Exception:
        return


def annotate_memory(store: SharedMemoryStore, root: str, memory_id: str) -> None:
    """Keywords from the memory text, plus validated interpreted links when a model is configured."""
    try:
        ensure_schema(store)
        project = store.project(root)
        row = store.connection.execute("SELECT * FROM shared_memories WHERE id=? AND project_id=?", (memory_id, project)).fetchone()
        if row is None:
            return
        memory = dict(row)
        meta = _meta(memory)
        words = _keywords(memory.get("body") or "")
        if words:
            meta["keywords"] = words
            meta["context"] = (memory.get("body") or "").split("\n", 1)[0][:180]
            store.connection.execute(
                "UPDATE shared_memories SET metadata_json=? WHERE id=? AND project_id=?",
                (packed(meta), memory_id, project),
            )
        session_id = str(memory.get("session_id") or "")
        if session_id:
            session = _entity(store, project, "session", session_id, session_id, "observed", now(), memory.get("source_ref") or memory_id)
            _relate(store, project, session, memory_id, "session_recorded_memory", "observed", memory_id, "", memory.get("created_at"), now(), None)
        _decision_paths(store, project, now())
        _maybe_interpret(store, project, memory)
        from .semantic import derive

        derive(store, root)
        store.connection.commit()
    except Exception:
        return


def backfill(store: SharedMemoryStore, root: str, limit: int = 30) -> dict[str, Any]:
    ensure_schema(store)
    project = store.project(root)
    try:
        from .documents import ingest_project_docs

        ingest_project_docs(store, root)
    except Exception:
        pass
    repo = repository(root)
    if repo is None:
        return {"git": False, "processed": 0, "reason": "not a git repository or GitPython is unavailable"}
    cursor = store.connection.execute("SELECT last_commit FROM repo_cursors WHERE project_id=?", (project,)).fetchone()
    last = cursor["last_commit"] if cursor else None
    chosen = pending_commits(repo, last, limit)
    processed = []
    for digest in chosen:
        if _store_commit(store, project, root, repo, digest):
            processed.append(digest)
            store.connection.execute(
                """INSERT INTO repo_cursors(project_id, root, last_commit, updated_at) VALUES(?,?,?,?)
                   ON CONFLICT(project_id) DO UPDATE SET last_commit=excluded.last_commit, updated_at=excluded.updated_at""",
                (project, str(root), digest, now()),
            )
            store.connection.commit()
    remaining = pending_commits(repo, processed[-1] if processed else last, 1)
    return {"git": True, "processed": len(processed), "commits": processed, "has_more": bool(remaining), "cursor": processed[-1] if processed else last}


def traverse(store: SharedMemoryStore, root: str, start: str, hops: int = 2, limit: int = 12, current: bool = True) -> list[dict[str, Any]]:
    ensure_schema(store)
    project = store.project(root)
    hops = max(1, min(hops, 2))
    limit = max(1, min(limit, 24))
    edges = _edges(store, project, current)
    try:
        import networkx as nx

        graph = nx.MultiDiGraph()
        for edge in edges:
            graph.add_edge(edge["source_id"], edge["target_id"], key=edge["id"], **edge)
        if start not in graph:
            return []
        seen = {start}
        frontier = [start]
        collected: list[dict[str, Any]] = []
        for _depth in range(hops):
            nxt: list[str] = []
            for node in frontier:
                for _source, target, key, data in graph.out_edges(node, keys=True, data=True):
                    if len(collected) >= limit:
                        return collected
                    collected.append(dict(data))
                    if target not in seen:
                        seen.add(target)
                        nxt.append(target)
                for source, _target, key, data in graph.in_edges(node, keys=True, data=True):
                    if len(collected) >= limit:
                        return collected
                    collected.append(dict(data))
                    if source not in seen:
                        seen.add(source)
                        nxt.append(source)
            frontier = nxt
        return collected[:limit]
    except Exception:
        return _walk_sql(edges, start, hops, limit)


def structure(store: SharedMemoryStore, root: str) -> dict[str, Any]:
    ensure_schema(store)
    project = store.project(root)
    files = _entities(store, project, "file", 12)
    modules = _entities(store, project, "module", 12)
    commits = _entities(store, project, "commit", 8)
    features = _entities(store, project, "feature", 8)
    decisions = _entities(store, project, "decision", 8)
    problems = _entities(store, project, "problem", 8)
    current_imports = store.connection.execute(
        """SELECT r.note, s.name AS source, t.name AS target, r.origin, r.valid_to
           FROM project_relations r
           JOIN project_entities s ON s.id=r.source_id
           JOIN project_entities t ON t.id=r.target_id
           WHERE r.project_id=? AND r.relation='module_imports_module' AND r.valid_to IS NULL
           LIMIT 20""",
        (project,),
    ).fetchall()
    return {
        "files": files,
        "modules": modules,
        "commits": commits,
        "features": features,
        "decisions": decisions,
        "problems": problems,
        "imports": [dict(row) for row in current_imports],
        "git": repository(root) is not None,
    }


def search_project(store: SharedMemoryStore, root: str, query: str) -> list[dict[str, Any]]:
    ensure_schema(store)
    project = store.project(root)
    text = query.strip().lower()
    if len(text) < 2:
        return []
    like = f"%{text}%"
    hits: list[dict[str, Any]] = []
    for row in store.connection.execute(
        """SELECT id, kind, name, locator, origin, valid_to FROM project_entities
           WHERE project_id=? AND (lower(name) LIKE ? OR lower(locator) LIKE ?) LIMIT 20""",
        (project, like, like),
    ):
        hits.append({"kind": row["kind"], "id": row["id"], "title": row["name"], "locator": row["locator"], "origin": row["origin"], "current": row["valid_to"] is None, "why": "entity name or path matches the query"})
    for row in store.connection.execute(
        "SELECT id, type, status, body, session_id FROM shared_memories WHERE project_id=? AND lower(body) LIKE ? LIMIT 12",
        (project, like),
    ):
        hits.append({"kind": "memory", "id": row["id"], "title": row["body"][:180], "locator": row["session_id"] or "", "origin": "observed", "current": row["status"] not in {"superseded", "rejected"}, "why": f"{row['type']} memory text matches the query"})
    return hits[:24]


def graph_sources(store: SharedMemoryStore, root: str, question: str) -> list[dict[str, Any]]:
    """Bounded observed context. These sources do not enter Q-value ranking."""
    ensure_schema(store)
    project = store.project(root)
    question_l = question.lower()
    sources: list[dict[str, Any]] = []
    if "import" in question_l:
        for row in store.connection.execute(
            """SELECT s.name AS source, t.name AS target, r.evidence_ref, r.origin, r.valid_to
               FROM project_relations r
               JOIN project_entities s ON s.id=r.source_id
               JOIN project_entities t ON t.id=r.target_id
               WHERE r.project_id=? AND r.relation='module_imports_module'""",
            (project,),
        ):
            names = [word for word in re.findall(r"[a-z0-9_./-]+", question_l) if word not in {"which", "what", "modules", "module", "import", "imports", "does", "the", "current", "file"}]
            source_name = row["source"].lower()
            target_name = row["target"].lower()
            if names and not any(name == source_name or name == target_name or name in source_name or name in target_name for name in names):
                continue
            state = "current" if row["valid_to"] is None else f"historical until {row['valid_to']}"
            sources.append({"kind": "relation", "id": row["evidence_ref"], "status": row["origin"], "text": f"{row['source']} imports {row['target']} ({state})."})
    if any(word in question_l for word in ("supersed", "previous", "used to", "before")):
        for row in store.connection.execute(
            """SELECT l.source_id, l.created_at, s.body AS source_body, t.body AS target_body
               FROM memory_links l
               JOIN shared_memories s ON s.id=l.source_id
               JOIN shared_memories t ON t.id=l.target_id
               WHERE l.project_id=? AND l.relation='supersedes' LIMIT 8""",
            (project,),
        ):
            sources.append({"kind": "memory-link", "id": row["source_id"], "status": "observed", "text": f"{row['source_body'][:180]} supersedes the earlier record: {row['target_body'][:120]} ({row['created_at']})."})
    from .semantic import semantic_sources

    sources.extend(semantic_sources(store, root, question_l))
    for hit in search_project(store, root, question)[:6]:
        if hit["kind"] in {"file", "module", "commit", "symbol", "feature"}:
            sources.append({"kind": hit["kind"], "id": hit["id"], "status": hit["origin"], "text": f"{hit['kind']} {hit['title']} ({'current' if hit['current'] else 'historical'}). {hit['why']}."})
    deduped = []
    seen = set()
    for item in sources:
        key = (item["kind"], item["text"])
        if key in seen:
            continue
        seen.add(key)
        deduped.append(item)
    return deduped[:8]


def session_connections(store: SharedMemoryStore, root: str, session_id: str) -> dict[str, Any]:
    ensure_schema(store)
    project = store.project(root)
    if not session_id:
        return {"commits": [], "related_sessions": [], "modules": [], "shared_work": []}
    session = _find_entity(store, project, "session", session_id)
    commits = []
    modules = []
    related: list[str] = []
    if session:
        for row in store.connection.execute(
            """SELECT e.locator, e.name, r.evidence_ref, r.origin FROM project_relations r
               JOIN project_entities e ON e.id=r.target_id
               WHERE r.project_id=? AND r.source_id=? AND r.relation='session_names_commit'""",
            (project, session),
        ):
            commits.append({"hash": row["locator"], "message": row["name"], "evidence_ref": row["evidence_ref"], "origin": row["origin"]})
        file_rows = store.connection.execute(
            """SELECT e.id, e.locator FROM project_relations r JOIN project_entities e ON e.id=r.target_id
               WHERE r.project_id=? AND r.source_id=? AND r.relation='session_modified_file'""",
            (project, session),
        ).fetchall()
        file_ids = [row["id"] for row in file_rows]
        file_locators = [row["locator"] for row in file_rows]
        if file_ids:
            marks = ",".join("?" for _ in file_ids)
            for row in store.connection.execute(
                f"""SELECT DISTINCT e.locator FROM project_relations r
                    JOIN project_entities e ON e.id=r.source_id
                    WHERE r.project_id=? AND r.relation='session_modified_file' AND r.target_id IN ({marks}) AND r.source_id!=?""",
                [project, *file_ids, session],
            ):
                if row["locator"] not in related:
                    related.append(row["locator"])
        if file_locators:
            marks = ",".join("?" for _ in file_locators)
            for row in store.connection.execute(
                f"""SELECT DISTINCT t.name FROM project_relations r
                    JOIN project_entities s ON s.id=r.source_id
                    JOIN project_entities t ON t.id=r.target_id
                    WHERE r.project_id=? AND s.kind='module' AND s.locator IN ({marks})
                      AND r.relation='module_imports_module' AND r.valid_to IS NULL""",
                [project, *file_locators],
            ):
                modules.append(row["name"])
    shared = _shared_work(store, project, session) if session else []
    return {"commits": commits, "related_sessions": related[:8], "modules": modules[:12], "shared_work": shared}


def _shared_work(store: SharedMemoryStore, project: str, session: str) -> list[dict[str, str]]:
    rows = store.connection.execute(
        """SELECT mine.relation, feature.name AS topic, other.locator AS session_id, mine.origin, mine.evidence_ref
           FROM project_relations mine
           JOIN project_entities feature ON feature.id=mine.target_id
           JOIN project_relations also ON also.project_id=mine.project_id AND also.target_id=mine.target_id
             AND also.relation=mine.relation AND also.source_id!=mine.source_id
           JOIN project_entities other ON other.id=also.source_id AND other.kind='session'
           WHERE mine.project_id=? AND mine.source_id=? AND mine.relation IN
             ('session_contributed_to_feature', 'session_investigated_problem', 'session_implemented_decision', 'session_resolved_problem')
           LIMIT 12""",
        (project, session),
    ).fetchall()
    found = []
    seen = set()
    for row in rows:
        key = (row["session_id"], row["topic"], row["relation"])
        if key in seen:
            continue
        seen.add(key)
        found.append({"session_id": row["session_id"], "topic": row["topic"], "relation": row["relation"], "origin": row["origin"], "evidence_ref": row["evidence_ref"]})
    return found


def _store_commit(store: SharedMemoryStore, project: str, root: str, repo: Any, digest: str) -> bool:
    record = read_commit(repo, digest)
    if record is None:
        return False
    stamp = record["committed_at"] or now()
    commit_id = _entity(store, project, "commit", record["hash"], record["message"][:120] or record["hash"][:12], "observed", stamp, f"git:{record['hash']}")
    for parent in record["parents"]:
        parent_id = _entity(store, project, "commit", parent, parent[:12], "observed", stamp, f"git:{record['hash']}")
        _relate(store, project, commit_id, parent_id, "commit_has_parent", "observed", f"git:{record['hash']}", "", stamp, now(), None)
    for item in record["files"]:
        locator = _locator(item["path"])
        file_id = _entity(store, project, "file", locator, locator, "observed", stamp, f"git:{record['hash']}")
        note = item["patch"][:300] if item.get("patch") else ""
        _relate(store, project, commit_id, file_id, "commit_changed_file", "observed", f"git:{record['hash']}:{locator}", note, stamp, now(), None)
        if item.get("deleted"):
            owner = _find_entity(store, project, "module", locator)
            if owner:
                _expire_imports(store, project, owner, [], stamp)
            continue
        content = blob_bytes(repo, record["hash"], locator)
        if content is None:
            _apply_parse(store, project, root, locator, stamp)
        else:
            _apply_observation(store, project, locator, parse_source(locator, content), stamp)
    return True


def _apply_parse(store: SharedMemoryStore, project: str, root: str, locator: str, stamp: str) -> None:
    _apply_observation(store, project, locator, parse_file(root, locator), stamp)


def _apply_observation(store: SharedMemoryStore, project: str, locator: str, parsed: dict[str, Any], stamp: str) -> None:
    file_id = _find_entity(store, project, "file", locator)
    if file_id is None:
        file_id = _entity(store, project, "file", locator, locator, "observed", stamp, f"ast:{locator}")
    if not parsed.get("supported"):
        return
    owner = _entity(store, project, "module", locator, locator, "observed", stamp, f"ast:{locator}")
    live: list[str] = []
    for module in parsed["imports"]:
        module_id = _entity(store, project, "module", module, module, "observed", stamp, f"ast:{locator}")
        _relate(store, project, owner, module_id, "module_imports_module", "observed", f"ast:{locator}:{module}", "syntactic import, not a runtime call", stamp, now(), None)
        live.append(module)
    _expire_imports(store, project, owner, live, stamp)
    for symbol in parsed["symbols"]:
        name = symbol["name"]
        symbol_id = _entity(store, project, "symbol", f"{locator}:{name}", name, "observed", stamp, f"ast:{locator}")
        _relate(store, project, symbol_id, file_id, "symbol_defined_in_file", "observed", f"ast:{locator}:{name}", symbol["kind"], stamp, now(), None)


def _expire_imports(store: SharedMemoryStore, project: str, file_id: str, live: list[str], stamp: str) -> None:
    rows = store.connection.execute(
        """SELECT r.id, t.name FROM project_relations r
           JOIN project_entities t ON t.id=r.target_id
           WHERE r.project_id=? AND r.source_id=? AND r.relation='module_imports_module' AND r.valid_to IS NULL""",
        (project, file_id),
    ).fetchall()
    for row in rows:
        if row["name"] not in live:
            store.connection.execute("UPDATE project_relations SET valid_to=? WHERE id=?", (stamp, row["id"]))


def _link_event_memories(store: SharedMemoryStore, project: str, event_id: str, session: str | None, stamp: str) -> None:
    if not session:
        return
    rows = store.connection.execute(
        "SELECT id, created_at FROM shared_memories WHERE project_id=? AND source_ref=?",
        (project, f"event:{event_id}"),
    ).fetchall()
    for row in rows:
        _relate(store, project, session, row["id"], "session_recorded_memory", "observed", row["id"], "", row["created_at"], stamp, None)


def _decision_paths(store: SharedMemoryStore, project: str, stamp: str) -> None:
    files = {row["locator"]: row["id"] for row in store.connection.execute("SELECT id, locator FROM project_entities WHERE project_id=? AND kind='file'", (project,))}
    if not files:
        return
    for memory in store.connection.execute("SELECT id, body, type FROM shared_memories WHERE project_id=? AND type='decision'", (project,)):
        for locator, entity_id in files.items():
            if locator and locator in (memory["body"] or ""):
                _relate(store, project, memory["id"], entity_id, "decision_about_entity", "observed", memory["id"], "path appears in the decision text", stamp, stamp, None)


def _maybe_interpret(store: SharedMemoryStore, project: str, memory: dict[str, Any]) -> None:
    import os
    import urllib.request

    url = os.environ.get("MEMRL_EXTRACT_URL", "").strip()
    if not url:
        return
    neighbors = _keyword_neighbors(store, project, memory, 5)
    try:
        request = urllib.request.Request(
            url,
            data=json.dumps({"memory_id": memory["id"], "body": memory["body"], "neighbors": neighbors, "relations": sorted(RELATIONS)}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=2) as response:
            data = json.loads(response.read().decode())
    except Exception:
        return
    for item in data.get("links") or []:
        if not isinstance(item, dict):
            continue
        relation = str(item.get("relation") or "")
        target = str(item.get("target_id") or "")
        if relation not in RELATIONS or not _endpoint_exists(store, project, target):
            continue
        _relate(store, project, memory["id"], target, relation, "interpreted", memory["id"], str(item.get("note") or "")[:240], memory.get("created_at"), now(), None)


def _keyword_neighbors(store: SharedMemoryStore, project: str, memory: dict[str, Any], limit: int) -> list[dict[str, str]]:
    words = set(_keywords(memory.get("body") or ""))
    if not words:
        return []
    found = []
    for row in store.connection.execute("SELECT id, body FROM shared_memories WHERE project_id=? AND id!=? LIMIT 80", (project, memory["id"])):
        other = set(_keywords(row["body"] or ""))
        if len(words & other) >= 2:
            found.append({"id": row["id"], "body": row["body"][:160]})
        if len(found) >= limit:
            break
    return found


def _entity(store: SharedMemoryStore, project: str, kind: str, locator: str, name: str, origin: str, occurred_at: str | None, source_ref: str | None) -> str:
    locator = locator or name
    identity = hashlib.sha256(f"{project}:{kind}:{locator}".encode()).hexdigest()[:24]
    stamp = now()
    store.connection.execute(
        """INSERT INTO project_entities(id, project_id, kind, name, locator, origin, occurred_at, recorded_at, valid_to, source_ref)
           VALUES(?,?,?,?,?,?,?,?,NULL,?)
           ON CONFLICT(project_id, kind, locator) DO UPDATE SET
             name=excluded.name,
             recorded_at=excluded.recorded_at,
             source_ref=COALESCE(project_entities.source_ref, excluded.source_ref)""",
        (identity, project, kind, (name or locator)[:200], locator, origin, occurred_at, stamp, source_ref),
    )
    row = store.connection.execute("SELECT id FROM project_entities WHERE project_id=? AND kind=? AND locator=?", (project, kind, locator)).fetchone()
    return row["id"]


def _relate(store, project, source, target, relation, origin, evidence, note, occurred_at, recorded_at, valid_to) -> str | None:
    if relation not in RELATIONS or not source or not target or source == target:
        return None
    if not _endpoint_exists(store, project, source) or not _endpoint_exists(store, project, target):
        return None
    identity = hashlib.sha256(f"{project}:{source}:{target}:{relation}:{evidence}".encode()).hexdigest()[:24]
    store.connection.execute(
        """INSERT INTO project_relations(id, project_id, source_id, target_id, relation, origin, evidence_ref, note, occurred_at, recorded_at, valid_from, valid_to)
           VALUES(?,?,?,?,?,?,?,?,?,?,?,?)
           ON CONFLICT(project_id, source_id, target_id, relation, evidence_ref) DO UPDATE SET
             note=excluded.note, recorded_at=excluded.recorded_at, valid_to=excluded.valid_to""",
        (identity, project, source, target, relation, origin, evidence or identity, note or "", occurred_at, recorded_at or now(), occurred_at, valid_to),
    )
    return identity


def _endpoint_exists(store: SharedMemoryStore, project: str, identity: str) -> bool:
    entity = store.connection.execute("SELECT 1 FROM project_entities WHERE id=? AND project_id=?", (identity, project)).fetchone()
    if entity:
        return True
    memory = store.connection.execute("SELECT 1 FROM shared_memories WHERE id=? AND project_id=?", (identity, project)).fetchone()
    return memory is not None


def _find_entity(store, project, kind, locator) -> str | None:
    row = store.connection.execute("SELECT id FROM project_entities WHERE project_id=? AND kind=? AND locator=?", (project, kind, locator)).fetchone()
    return row["id"] if row else None


def _entities(store, project, kind, limit) -> list[dict[str, Any]]:
    return [
        {"id": row["id"], "name": row["name"], "locator": row["locator"], "origin": row["origin"], "current": row["valid_to"] is None}
        for row in store.connection.execute(
            "SELECT id, name, locator, origin, valid_to FROM project_entities WHERE project_id=? AND kind=? ORDER BY recorded_at DESC LIMIT ?",
            (project, kind, limit),
        )
    ]


def _edges(store, project, current: bool) -> list[dict[str, Any]]:
    sql = "SELECT * FROM project_relations WHERE project_id=?"
    if current:
        sql += " AND valid_to IS NULL"
    return [dict(row) for row in store.connection.execute(sql, (project,))]


def _walk_sql(edges: list[dict[str, Any]], start: str, hops: int, limit: int) -> list[dict[str, Any]]:
    by_source: dict[str, list[dict[str, Any]]] = {}
    by_target: dict[str, list[dict[str, Any]]] = {}
    for edge in edges:
        by_source.setdefault(edge["source_id"], []).append(edge)
        by_target.setdefault(edge["target_id"], []).append(edge)
    seen = {start}
    frontier = [start]
    collected: list[dict[str, Any]] = []
    for _depth in range(hops):
        nxt = []
        for node in frontier:
            for edge in by_source.get(node, []) + by_target.get(node, []):
                if len(collected) >= limit:
                    return collected
                collected.append(edge)
                other = edge["target_id"] if edge["source_id"] == node else edge["source_id"]
                if other not in seen:
                    seen.add(other)
                    nxt.append(other)
        frontier = nxt
    return collected[:limit]


def _locator(path: str) -> str:
    return path.replace("\\", "/").lstrip("./")


def _meta(memory: dict[str, Any]) -> dict[str, Any]:
    try:
        value = json.loads(memory.get("metadata_json") or "{}")
    except json.JSONDecodeError:
        value = {}
    return value if isinstance(value, dict) else {}


def _keywords(text: str) -> list[str]:
    stop = {"the", "and", "for", "with", "this", "that", "from", "into", "project", "agent"}
    words = []
    for word in re.findall(r"[a-z][a-z0-9_./-]{3,}", text.lower()):
        if word not in stop and word not in words:
            words.append(word)
    return words[:12]


def file_pages(store: SharedMemoryStore, project: str) -> dict[str, dict[str, Any]]:
    ensure_schema(store)
    pages: dict[str, dict[str, Any]] = {}
    for row in store.connection.execute(
        "SELECT id, name, locator FROM project_entities WHERE project_id=? AND kind='file' ORDER BY recorded_at DESC LIMIT 8",
        (project,),
    ):
        imports = [
            item["name"]
            for item in store.connection.execute(
                """SELECT t.name FROM project_relations r
                   JOIN project_entities s ON s.id=r.source_id
                   JOIN project_entities t ON t.id=r.target_id
                   WHERE r.project_id=? AND s.kind='module' AND s.locator=? AND r.relation='module_imports_module' AND r.valid_to IS NULL""",
                (project, row["locator"]),
            )
        ]
        symbols = [
            item["name"]
            for item in store.connection.execute(
                """SELECT s.name FROM project_relations r JOIN project_entities s ON s.id=r.source_id
                   WHERE r.project_id=? AND r.target_id=? AND r.relation='symbol_defined_in_file'""",
                (project, row["id"]),
            )
        ]
        commits = [
            item["locator"][:12]
            for item in store.connection.execute(
                """SELECT e.locator FROM project_relations r JOIN project_entities e ON e.id=r.source_id
                   WHERE r.project_id=? AND r.target_id=? AND r.relation='commit_changed_file' LIMIT 6""",
                (project, row["id"]),
            )
        ]
        slug = "file-" + re.sub(r"[^a-z0-9]+", "-", row["locator"].lower()).strip("-")[:60]
        lines = [
            f"{row['locator']} is a file observed from git history or a captured edit.",
            "",
            "Compiled from repository evidence. Import edges are syntactic, not proof of runtime use.",
            "",
        ]
        if symbols:
            lines.append("Symbols: " + ", ".join(symbols[:12]))
        if imports:
            lines.append("Current imports: " + ", ".join(imports[:12]))
        if commits:
            lines.append("Commits that changed it: " + ", ".join(commits))
        sessions = [
            item["locator"]
            for item in store.connection.execute(
                """SELECT e.locator FROM project_relations r JOIN project_entities e ON e.id=r.source_id
                   WHERE r.project_id=? AND r.target_id=? AND r.relation='session_modified_file' LIMIT 6""",
                (project, row["id"]),
            )
        ]
        decisions = [
            item["body"][:80]
            for item in store.connection.execute(
                """SELECT m.body FROM project_relations r JOIN shared_memories m ON m.id=r.source_id
                   WHERE r.project_id=? AND r.target_id=? AND r.relation='decision_about_entity' LIMIT 4""",
                (project, row["id"]),
            )
        ]
        if sessions:
            lines.append("Sessions that edited it: " + ", ".join(sessions))
        if decisions:
            lines.append("Decisions that name this path: " + "; ".join(decisions))
        if not symbols and not imports and not commits:
            lines.append("No symbols, imports, or commits have been recorded for this path.")
        pages[slug] = {
            "slug": slug,
            "title": row["locator"][:80],
            "category": "implementation",
            "body": "\n".join(lines).strip() + "\n",
            "confidence": 0.7,
            "memory_ids": [],
        }
    return pages
