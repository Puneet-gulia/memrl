"""Meaning extracted from stored memories and the existing project graph.

A feature, problem, or decision entity is created only when a stored memory
says so. Model output is accepted only when it cites an existing memory and
an existing endpoint, and it is stored as interpreted.
"""

from __future__ import annotations

import json
import os
import re
import urllib.request
from typing import Any

from .graph import RELATIONS, _endpoint_exists, _entity, _find_entity, _relate, ensure_schema
from .store import SharedMemoryStore, now

FEATURE_PATTERNS = (
    re.compile(r"\bthe ([a-z][a-z0-9 -]{2,40}?) feature\b", re.I),
    re.compile(r"\bfeature:\s*([a-z][a-z0-9 -]{2,40}?)(?::|\.|$|\n)", re.I),
)
PROBLEM_RE = re.compile(r"\b(fail(?:ed|ure)?|error|bug|broken|exception)\b", re.I)
FIX_RE = re.compile(r"\b(fixed|resolved|the fix|resolution)\b", re.I)
WHY_RE = re.compile(r"\b(because|so that|in order to)\b", re.I)
CONCEPTS = ("sqlite", "fastapi", "python", "typescript", "react", "next.js", "pytorch")
STOP = {"the", "and", "for", "with", "this", "that", "from", "what", "which", "does", "feature", "about"}


def _is_actual_problem(body: str) -> bool:
    """Check if memory body indicates an actual runtime failure or error, rather than a planned roadmap phase."""
    if not body:
        return False
    if re.search(r"\b(phase|milestone)\s+\d+\b", body, re.I):
        return False
    if re.search(r"\b(testing,?\s*bug\s*fixes|bug\s*fixes\s*&|polish)\b", body, re.I) and not re.search(r"\b(fail\w*|error\w*|crash|broken|exception)\b", body, re.I):
        return False
    return bool(PROBLEM_RE.search(body) and not FIX_RE.search(body))


def ensure_semantic(store: SharedMemoryStore) -> None:
    ensure_schema(store)
    store.connection.execute(
        """CREATE TABLE IF NOT EXISTS semantic_cursors(
            project_id TEXT PRIMARY KEY, last_memory_at TEXT, updated_at TEXT NOT NULL)"""
    )


def derive(store: SharedMemoryStore, root: str) -> dict[str, int]:
    """Idempotent links from memories that already exist. Does not invent names."""
    ensure_semantic(store)
    project = store.project(root)
    memories = [
        dict(row)
        for row in store.connection.execute(
            "SELECT * FROM shared_memories WHERE project_id=? ORDER BY created_at",
            (project,),
        )
    ]
    counts = {"features": 0, "decisions": 0, "problems": 0}
    for memory in memories:
        counts["features"] += _feature_from_text(store, project, memory)
        if memory["type"] == "decision":
            _decision_entity(store, project, memory)
            counts["decisions"] += 1
        if memory["type"] in {"observation", "evidence", "task"} and _is_actual_problem(memory.get("body") or ""):
            _problem_entity(store, project, memory)
            counts["problems"] += 1
        _concepts(store, project, memory)
    _resolutions(store, project, memories)
    _optional_model(store, project, memories)
    return counts


def semantic_pages(store: SharedMemoryStore, project: str) -> dict[str, dict[str, Any]]:
    ensure_semantic(store)
    root = store.connection.execute("SELECT root FROM shared_projects WHERE id=?", (project,)).fetchone()
    if root is not None:
        derive(store, root["root"])
    pages: dict[str, dict[str, Any]] = {}
    features = _rows(store, project, "feature")
    claims = [
        dict(row)
        for row in store.connection.execute(
            "SELECT id, body, status, type FROM shared_memories WHERE project_id=? AND type='claim' AND status NOT IN ('rejected', 'superseded')",
            (project,),
        )
    ]
    if features or claims:
        pages["project-understanding"] = _project_page(store, project, features, claims)
    for feature in features[:8]:
        page = _feature_page(store, project, feature)
        if page:
            pages[page["slug"]] = page
    for decision in _rows(store, project, "decision")[:8]:
        page = _decision_page(store, project, decision)
        if page:
            pages[page["slug"]] = page
    for problem in _rows(store, project, "problem")[:8]:
        page = _problem_page(store, project, problem)
        if page:
            pages[page["slug"]] = page
    for concept in _rows(store, project, "concept")[:6]:
        page = _concept_page(store, project, concept)
        if page:
            pages[page["slug"]] = page
    if _has_architecture(store, project):
        pages["architecture-connections"] = _architecture_page(store, project)
    return pages


def semantic_sources(store: SharedMemoryStore, root: str, question: str) -> list[dict[str, Any]]:
    derive(store, root)
    project = store.project(root)
    tokens = [word for word in re.findall(r"[a-z0-9_./-]{3,}", question.lower()) if word not in STOP]
    sources: list[dict[str, Any]] = []
    if any(word in question for word in ("architect", "component", "interact", "overview")):
        for row in store.connection.execute(
            """SELECT s.name AS source, t.name AS target, r.evidence_ref, r.origin FROM project_relations r
               JOIN project_entities s ON s.id=r.source_id JOIN project_entities t ON t.id=r.target_id
               WHERE r.project_id=? AND r.relation IN ('module_imports_module', 'feature_uses_module') AND r.valid_to IS NULL LIMIT 4""",
            (project,),
        ):
            sources.append({"kind": "relation", "id": row["evidence_ref"], "status": row["origin"], "text": f"{row['source']} connects to {row['target']} ({row['origin']})."})
    for kind in ("feature", "decision", "problem", "concept"):
        for row in _rows(store, project, kind):
            blob = f"{row['name']} {row['locator']}".lower()
            if tokens and not any(token in blob for token in tokens):
                continue
            evidence = _memory_by_ref(store, project, row["source_ref"])
            quote = evidence["body"][:240] if evidence else row["name"]
            sessions = _session_names(store, project, row["id"])
            extra = f" Sessions: {', '.join(sessions)}." if sessions else ""
            sources.append({"kind": kind, "id": row["id"], "status": row["origin"], "text": f"{kind} {row['name']}: {quote}.{extra} Evidence {row['source_ref'] or 'not recorded'}."})
            break
    if "not know" in question or "insufficient" in question or "unknown" in question:
        named = ", ".join(row["name"] for row in _rows(store, project, "feature")) or "none"
        sources.append({"kind": "relation", "id": "coverage", "status": "observed", "text": f"Named features with stored evidence: {named}. Topics without a stored memory are unknown."})
    return sources[:6]


def _feature_from_text(store, project, memory) -> int:
    names = []
    for pattern in FEATURE_PATTERNS:
        names.extend(match.group(1).strip(" -") for match in pattern.finditer(memory["body"] or ""))
    names = [name for name in names if name.lower() not in STOP]
    if not names:
        return 0
    session = _session(store, project, memory)
    for name in names[:2]:
        feature = _entity(store, project, "feature", name.lower(), name, "observed", memory.get("created_at"), memory["id"])
        if session:
            _relate(store, project, session, feature, "session_contributed_to_feature", "observed", memory["id"], "feature phrase appears in this memory", memory.get("created_at"), now(), None)
        _link_named_modules(store, project, feature, memory, "feature_uses_module")
        if memory["type"] == "decision":
            decision = _decision_entity(store, project, memory)
            _relate(store, project, decision, feature, "decision_affects_feature", "observed", memory["id"], "decision text names the feature", memory.get("created_at"), now(), None)
    return 1


def _decision_entity(store, project, memory) -> str:
    name = (memory["body"] or "").split(". ", 1)[0][:120]
    entity = _entity(store, project, "decision", f"memory:{memory['id']}", name, "observed", memory.get("created_at"), memory["id"])
    session = _session(store, project, memory)
    if session:
        _relate(store, project, session, entity, "session_implemented_decision", "observed", memory["id"], "this session recorded the decision", memory.get("created_at"), now(), None)
    return entity


def _problem_entity(store, project, memory) -> str:
    name = (memory["body"] or "").split(". ", 1)[0][:120]
    entity = _entity(store, project, "problem", f"memory:{memory['id']}", name, "observed", memory.get("created_at"), memory["id"])
    session = _session(store, project, memory)
    if session:
        _relate(store, project, session, entity, "session_investigated_problem", "observed", memory["id"], "this session recorded the problem", memory.get("created_at"), now(), None)
    _link_named_modules(store, project, entity, memory, "problem_affects_module")
    return entity


def _concepts(store, project, memory) -> None:
    text = (memory["body"] or "").lower()
    for name in CONCEPTS:
        if name in text:
            _entity(store, project, "concept", name, name, "observed", memory.get("created_at"), memory["id"])


def _resolutions(store, project, memories: list[dict[str, Any]]) -> None:
    problems = [item for item in memories if item["type"] in {"observation", "evidence", "task"} and PROBLEM_RE.search(item["body"] or "")]
    for memory in memories:
        if not FIX_RE.search(memory["body"] or ""):
            continue
        for problem in problems:
            if problem["id"] == memory["id"]:
                continue
            if _overlap(problem["body"], memory["body"]) < 0.34:
                continue
            entity = _find_entity(store, project, "problem", f"memory:{problem['id']}")
            if not entity:
                continue
            _relate(store, project, entity, memory["id"], "problem_resolved_by_change", "interpreted", memory["id"], "shared wording plus explicit fix language; not proof the fix worked", memory.get("created_at"), now(), None)
            session = _session(store, project, memory)
            if session:
                _relate(store, project, session, entity, "session_resolved_problem", "interpreted", memory["id"], "same evidence as the interpreted resolution", memory.get("created_at"), now(), None)


def _optional_model(store, project, memories: list[dict[str, Any]]) -> None:
    url = os.environ.get("MEMRL_EXTRACT_URL", "").strip()
    if not url or not memories:
        return
    cursor = store.connection.execute("SELECT last_memory_at FROM semantic_cursors WHERE project_id=?", (project,)).fetchone()
    last = cursor["last_memory_at"] if cursor else ""
    fresh = [item for item in memories if (item.get("created_at") or "") > (last or "")][:6]
    if not fresh:
        return
    packet = [{"id": item["id"], "type": item["type"], "body": item["body"][:400], "session_id": item.get("session_id") or ""} for item in fresh]
    try:
        request = urllib.request.Request(url, data=json.dumps({"memories": packet, "relations": sorted(RELATIONS)}).encode(), headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(request, timeout=2) as response:
            data = json.loads(response.read().decode())
    except Exception:
        data = {}
    if isinstance(data, dict):
        for item in (data.get("features") or [])[:4]:
            if not isinstance(item, dict):
                continue
            memory_id = str(item.get("memory_id") or "")
            name = " ".join(str(item.get("name") or "").split())[:40]
            memory = _memory_by_ref(store, project, memory_id)
            if memory is None or not name or name.lower() in STOP:
                continue
            feature = _entity(store, project, "feature", name.lower(), name, "interpreted", memory.get("created_at"), memory_id)
            session = _session(store, project, memory)
            if session:
                _relate(store, project, session, feature, "session_contributed_to_feature", "interpreted", memory_id, str(item.get("note") or "")[:180], memory.get("created_at"), now(), None)
        for item in (data.get("links") or [])[:8]:
            if not isinstance(item, dict):
                continue
            relation = str(item.get("relation") or "")
            source = str(item.get("source_id") or "")
            target = str(item.get("target_id") or "")
            evidence = str(item.get("memory_id") or "")
            if relation not in RELATIONS or _memory_by_ref(store, project, evidence) is None:
                continue
            if not _endpoint_exists(store, project, source) or not _endpoint_exists(store, project, target):
                continue
            _relate(store, project, source, target, relation, "interpreted", evidence, str(item.get("note") or "")[:180], None, now(), None)
    newest = fresh[-1].get("created_at") or now()
    store.connection.execute(
        """INSERT INTO semantic_cursors(project_id, last_memory_at, updated_at) VALUES(?,?,?)
           ON CONFLICT(project_id) DO UPDATE SET last_memory_at=excluded.last_memory_at, updated_at=excluded.updated_at""",
        (project, newest, now()),
    )


def _project_page(store, project, features, claims) -> dict[str, Any]:
    ids = []
    if claims:
        lines = [claims[0]["body"], "", "Purpose is quoted from claim memories. This page is proposed and does not add an unstated purpose.", ""]
        lines.append("Stored claims:")
        for item in claims[:4]:
            lines.append(f"- {item['body']} [memory {item['id']}, {item['status']}]")
            ids.append(item["id"])
    else:
        lines = ["No stored claim describes what the project does.", ""]
    if features:
        lines.append("")
        lines.append("Features named in stored memories:")
        for feature in features[:6]:
            lines.append(f"- {feature['name']} [evidence {feature['source_ref']}, {feature['origin']}]")
            if feature["source_ref"]:
                ids.append(feature["source_ref"])
    lines.append("")
    lines.append("Sections above are absent where no record supports them.")
    return _page("project-understanding", "Project understanding", "overview", lines, ids, 0.55)


def _feature_page(store, project, feature) -> dict[str, Any] | None:
    memories = _linked_memories(store, project, feature["id"])
    if not memories and not feature["source_ref"]:
        return None
    lines = [
        f"{feature['name']} is a feature name that appears in stored project memory.",
        "",
        "How it works is only what those memories say. Completion is not assumed.",
        "",
    ]
    ids = []
    for item in memories[:6]:
        lines.append(f"- {item['body']} [memory {item['id']}, {item['status']}, {item['type']}]")
        ids.append(item["id"])
    sessions = _session_names(store, project, feature["id"])
    modules = _targets(store, project, feature["id"], "feature_uses_module")
    decisions = _sources(store, project, feature["id"], "decision_affects_feature")
    if sessions:
        lines.append("Sessions that name it: " + ", ".join(sessions))
    if modules:
        lines.append("Modules named in the same evidence: " + ", ".join(modules))
    if decisions:
        lines.append("Decisions that name it: " + ", ".join(decisions))
    lines.append("Current status: not recorded, unless a quoted memory itself says the work is implemented or verified.")
    slug = "feature-" + re.sub(r"[^a-z0-9]+", "-", feature["name"].lower()).strip("-")[:40]
    return _page(slug, feature["name"][:80], "features", lines, ids, 0.6)


def _decision_page(store, project, decision) -> dict[str, Any] | None:
    memory = _memory_by_ref(store, project, decision["source_ref"])
    if memory is None:
        return None
    lines = [
        memory["body"],
        "",
        f"Status on the memory: {memory['status']}. A superseded memory remains readable.",
        "",
    ]
    if WHY_RE.search(memory["body"] or ""):
        lines.append("The rationale below is the wording stored in the memory, not an added explanation.")
    else:
        lines.append("No because-clause is stored, so the reason is unknown.")
    links = store.connection.execute(
        "SELECT relation, source_id, target_id FROM memory_links WHERE project_id=? AND (source_id=? OR target_id=?)",
        (project, memory["id"], memory["id"]),
    ).fetchall()
    for link in links:
        lines.append(f"- memory link {link['relation']}: {link['source_id']} -> {link['target_id']}")
    features = _targets(store, project, decision["id"], "decision_affects_feature")
    if features:
        lines.append("Affected features named in the decision: " + ", ".join(features))
    slug = "decision-" + memory["id"][:12]
    return _page(slug, decision["name"][:80], "decisions", lines, [memory["id"]], 0.64)


def _problem_page(store, project, problem) -> dict[str, Any] | None:
    memory = _memory_by_ref(store, project, problem["source_ref"])
    if memory is None:
        return None
    fixes = store.connection.execute(
        """SELECT r.origin, r.note, m.id, m.body, m.status FROM project_relations r
           JOIN shared_memories m ON m.id=r.target_id
           WHERE r.project_id=? AND r.source_id=? AND r.relation='problem_resolved_by_change'""",
        (project, problem["id"]),
    ).fetchall()
    if fixes:
        state = "proposed" if any(row["origin"] == "interpreted" for row in fixes) else "observed"
    else:
        state = "unknown"
    lines = [
        memory["body"],
        "",
        f"Resolution status: {state}. Unknown means no later memory both shares this wording and uses explicit fix language.",
        "",
    ]
    ids = [memory["id"]]
    for row in fixes:
        lines.append(f"- {row['origin']}: {row['body']} [memory {row['id']}, {row['status']}] {row['note']}")
        ids.append(row["id"])
    sessions = _session_names(store, project, problem["id"])
    if sessions:
        lines.append("Sessions: " + ", ".join(sessions))
    slug = "problem-" + memory["id"][:12]
    return _page(slug, problem["name"][:80], "issues", lines, ids, 0.58)


def _concept_page(store, project, concept) -> dict[str, Any] | None:
    rows = store.connection.execute(
        "SELECT id, body, status, type FROM shared_memories WHERE project_id=? AND lower(body) LIKE ? LIMIT 6",
        (project, f"%{concept['name'].lower()}%"),
    ).fetchall()
    if not rows:
        return None
    lines = [f"{concept['name']} appears in stored memories. This is not a detected dependency manifest.", ""]
    ids = []
    for row in rows:
        lines.append(f"- {row['body']} [memory {row['id']}, {row['status']}, {row['type']}]")
        ids.append(row["id"])
    return _page(f"concept-{concept['name'].replace('.', '-')}", concept["name"], "concepts", lines, ids, 0.5)


def _architecture_page(store, project) -> dict[str, Any]:
    lines = ["Connections observed in the repository graph or named by a memory.", "", "An import is syntactic. A feature link exists only when one memory names both the feature and a known module.", ""]
    ids = []
    for row in store.connection.execute(
        """SELECT s.name AS source, t.name AS target, r.relation, r.origin, r.evidence_ref, r.valid_to
           FROM project_relations r JOIN project_entities s ON s.id=r.source_id JOIN project_entities t ON t.id=r.target_id
           WHERE r.project_id=? AND r.relation IN ('module_imports_module', 'feature_uses_module') LIMIT 12""",
        (project,),
    ):
        state = "current" if row["valid_to"] is None else "historical"
        lines.append(f"- {row['source']} {row['relation']} {row['target']} ({row['origin']}, {state}, evidence {row['evidence_ref']})")
        if row["evidence_ref"] and not str(row["evidence_ref"]).startswith(("ast:", "git:", "event:")):
            ids.append(row["evidence_ref"])
    return _page("architecture-connections", "How the recorded pieces connect", "architecture", lines, ids, 0.6)


def _has_architecture(store, project) -> bool:
    row = store.connection.execute(
        "SELECT 1 FROM project_relations WHERE project_id=? AND relation IN ('module_imports_module', 'feature_uses_module') LIMIT 1",
        (project,),
    ).fetchone()
    return row is not None


def _page(slug, title, category, lines, memory_ids, confidence) -> dict[str, Any]:
    unique = []
    for item in memory_ids:
        if item and item not in unique:
            unique.append(item)
    return {"slug": slug, "title": title, "category": category, "body": "\n".join(lines).strip() + "\n", "confidence": confidence, "memory_ids": unique[:12]}


def _session(store, project, memory) -> str | None:
    session_id = str(memory.get("session_id") or "")
    if not session_id:
        return None
    return _entity(store, project, "session", session_id, session_id, "observed", memory.get("created_at"), memory.get("source_ref") or memory["id"])


def _link_named_modules(store, project, source, memory, relation) -> None:
    text = memory["body"] or ""
    for row in store.connection.execute("SELECT id, locator, kind FROM project_entities WHERE project_id=? AND kind IN ('module', 'file')", (project,)):
        if row["locator"] and len(row["locator"]) >= 3 and row["locator"] in text:
            target = row["id"]
            if relation in {"feature_uses_module", "problem_affects_module"} and row["kind"] == "file":
                module = _find_entity(store, project, "module", row["locator"])
                target = module or row["id"]
            _relate(store, project, source, target, relation, "observed", memory["id"], "the path is written in the same memory", memory.get("created_at"), now(), None)


def _linked_memories(store, project, entity_id) -> list[dict[str, Any]]:
    refs = [row["evidence_ref"] for row in store.connection.execute("SELECT evidence_ref FROM project_relations WHERE project_id=? AND (source_id=? OR target_id=?)", (project, entity_id, entity_id))]
    found = []
    seen = set()
    for ref in refs:
        memory = _memory_by_ref(store, project, ref)
        if memory and memory["id"] not in seen:
            seen.add(memory["id"])
            found.append(memory)
    return found


def _memory_by_ref(store, project, ref) -> dict[str, Any] | None:
    if not ref:
        return None
    row = store.connection.execute("SELECT * FROM shared_memories WHERE project_id=? AND id=?", (project, ref)).fetchone()
    return dict(row) if row else None


def _session_names(store, project, entity_id) -> list[str]:
    return [
        row["locator"]
        for row in store.connection.execute(
            """SELECT e.locator FROM project_relations r JOIN project_entities e ON e.id=r.source_id
               WHERE r.project_id=? AND r.target_id=? AND e.kind='session' LIMIT 8""",
            (project, entity_id),
        )
    ]


def _targets(store, project, source, relation) -> list[str]:
    return [
        row["name"]
        for row in store.connection.execute(
            """SELECT t.name FROM project_relations r JOIN project_entities t ON t.id=r.target_id
               WHERE r.project_id=? AND r.source_id=? AND r.relation=? LIMIT 6""",
            (project, source, relation),
        )
    ]


def _sources(store, project, target, relation) -> list[str]:
    return [
        row["name"]
        for row in store.connection.execute(
            """SELECT s.name FROM project_relations r JOIN project_entities s ON s.id=r.source_id
               WHERE r.project_id=? AND r.target_id=? AND r.relation=? LIMIT 6""",
            (project, target, relation),
        )
    ]


def _rows(store, project, kind) -> list[dict[str, Any]]:
    return [
        dict(row)
        for row in store.connection.execute(
            "SELECT id, name, locator, origin, source_ref FROM project_entities WHERE project_id=? AND kind=? ORDER BY recorded_at DESC",
            (project, kind),
        )
    ]


def _overlap(left: str, right: str) -> float:
    a = {word for word in re.findall(r"[a-z0-9_/-]{3,}", left.lower()) if word not in STOP}
    b = {word for word in re.findall(r"[a-z0-9_/-]{3,}", right.lower()) if word not in STOP}
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)
