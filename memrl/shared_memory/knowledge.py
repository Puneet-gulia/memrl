"""Project knowledge pages, timeline, and continuity briefings.

Memories and events stay in their existing tables. This module compiles
human-readable pages from those records and keeps a revision whenever an
automatic update would change a page. Confirmed pages are not overwritten.
"""

from __future__ import annotations

import json
import os
import re
import secrets
import urllib.request
from typing import Any

from .store import SharedMemoryStore, now

CATEGORIES = (
    "overview",
    "architecture",
    "decisions",
    "implementation",
    "tasks",
    "experiments",
    "issues",
    "dependencies",
    "people",
    "sessions",
    "documentation",
    "features",
    "concepts",
)
CATEGORY_TYPES = {
    "overview": {"claim", "observation"},
    "architecture": {"claim"},
    "decisions": {"decision"},
    "implementation": {"observation", "evidence"},
    "tasks": {"task"},
    "experiments": {"experiment_result"},
    "issues": {"evidence"},
    "dependencies": set(),
    "documentation": set(),
}
OBJECTIVES = {
    "resume": "current state unfinished tasks recent decisions blockers",
    "handover": "architecture implementation technical rationale outstanding work dependencies",
    "onboarding": "setup project structure conventions architecture how to run",
    "development": "relevant decisions related implementation previous bugs technical constraints",
    "debugging": "similar failures previous fixes supporting evidence implementation details",
}
BRIEFING_SECTIONS = {
    "resume": (
        ("Project purpose", "overview"),
        ("Current state", "implementation"),
        ("Completed work", "decisions"),
        ("Incomplete work", "tasks"),
        ("Active tasks", "tasks"),
        ("Known blockers", "issues"),
        ("Recent decisions", "decisions"),
        ("Relevant architecture", "architecture"),
        ("Last development activity", "sessions"),
        ("Recommended next steps", "tasks"),
    ),
    "handover": (
        ("Project overview", "overview"),
        ("Architecture", "architecture"),
        ("Technology stack", "dependencies"),
        ("Current implementation state", "implementation"),
        ("Completed features", "decisions"),
        ("Outstanding tasks", "tasks"),
        ("Technical decisions and rationale", "decisions"),
        ("Known issues", "issues"),
        ("Setup and execution", "documentation"),
        ("Important files and locations", "implementation"),
        ("Dependencies", "dependencies"),
        ("Recommended next steps", "tasks"),
    ),
    "onboard": (
        ("What the project does", "overview"),
        ("How it is structured", "architecture"),
        ("How to run it", "documentation"),
        ("Architectural conventions", "architecture"),
        ("Existing decisions", "decisions"),
        ("Where to find knowledge", "overview"),
        ("Current priorities", "tasks"),
    ),
}
STACK_TERMS = ("Python", "SQLite", "FastAPI", "TypeScript", "Next.js", "React", "PyTorch")
STOP = {
    "the", "and", "for", "with", "via", "agent", "project", "this", "that", "from", "into",
    "memory", "observed", "during", "only", "than", "then", "have", "has", "was", "were",
    "are", "not", "but", "its", "our", "use", "used", "using", "when", "what", "which",
}
QUESTION_STOP = STOP | {
    "why", "did", "does", "how", "who", "where", "choose", "chose", "chosen", "about", "been",
    "were", "your", "you", "decision", "decisions", "feature", "module", "modules", "work",
    "works", "before", "after", "current", "because", "reason", "explain", "what", "which",
}
JUNK_TOPICS = {"infer", "inspect", "research", "agent", "file", "memory", "project", "data", "code", "test", "tests", "result", "results", "page", "event", "using", "during"}


def ensure_schema(store: SharedMemoryStore) -> None:
    store.connection.executescript(
        """
        CREATE TABLE IF NOT EXISTS knowledge_pages(
            id TEXT PRIMARY KEY, project_id TEXT NOT NULL, slug TEXT NOT NULL, category TEXT NOT NULL,
            title TEXT NOT NULL, body TEXT NOT NULL, proposed_body TEXT, status TEXT NOT NULL,
            confidence REAL NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
            UNIQUE(project_id, slug));
        CREATE TABLE IF NOT EXISTS knowledge_revisions(
            id TEXT PRIMARY KEY, project_id TEXT NOT NULL, page_id TEXT NOT NULL, body TEXT NOT NULL,
            note TEXT NOT NULL, created_at TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS knowledge_sources(
            project_id TEXT NOT NULL, page_id TEXT NOT NULL, memory_id TEXT NOT NULL,
            PRIMARY KEY(project_id, page_id, memory_id));
        CREATE TABLE IF NOT EXISTS briefings(
            id TEXT PRIMARY KEY, project_id TEXT NOT NULL, kind TEXT NOT NULL, title TEXT NOT NULL,
            body TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
        """
    )


def sync_knowledge(store: SharedMemoryStore, root: str) -> dict[str, Any]:
    ensure_schema(store)
    project = store.project(root)
    memories = _memories(store, project)
    desired = _desired_pages(store, project, memories)
    created = updated = preserved = 0
    for slug, page in desired.items():
        current = _page_row(store, project, slug)
        if current is None:
            _insert_page(store, project, page)
            created += 1
            continue
        if current["status"] == "rejected":
            # Developer explicitly rejected this proposal. Do not resurrect it.
            continue
        if current["status"] == "confirmed" and current["body"] != page["body"]:
            store.connection.execute(
                "UPDATE knowledge_pages SET proposed_body=?, confidence=?, updated_at=? WHERE id=?",
                (page["body"], page["confidence"], now(), current["id"]),
            )
            _replace_sources(store, project, current["id"], page["memory_ids"])
            preserved += 1
            continue
        if current["body"] != page["body"] or current["title"] != page["title"]:
            _revise(store, project, current["id"], current["body"], "automatic update preserved the previous body")
            store.connection.execute(
                """UPDATE knowledge_pages SET title=?, body=?, category=?, confidence=?, proposed_body=NULL, updated_at=?
                   WHERE id=?""",
                (page["title"], page["body"], page["category"], page["confidence"], now(), current["id"]),
            )
            updated += 1
        _replace_sources(store, project, current["id"], page["memory_ids"])
    store.connection.commit()
    return {"created": created, "updated": updated, "preserved": preserved, "pages": len(desired)}


def list_projects(store: SharedMemoryStore) -> list[dict[str, Any]]:
    ensure_schema(store)
    rows = store.connection.execute("SELECT id, root, created_at FROM shared_projects ORDER BY created_at").fetchall()
    projects = []
    for row in rows:
        page = _page_row(store, row["id"], "overview")
        projects.append(
            {
                "id": row["id"],
                "root": row["root"],
                "name": row["root"].rstrip("/").split("/")[-1] or row["root"],
                "created_at": row["created_at"],
                "description": _first_sentence(page["body"]) if page else None,
            }
        )
    return projects


def project_root(store: SharedMemoryStore, project_id: str) -> str:
    row = store.connection.execute("SELECT root FROM shared_projects WHERE id=?", (project_id,)).fetchone()
    if row is None:
        raise KeyError("project not found")
    return row["root"]


def home(store: SharedMemoryStore, root: str) -> dict[str, Any]:
    ensure_schema(store)
    documents = _project_documents(store, root)
    try:
        sync_knowledge(store, root)
    except Exception as error:
        store.connection.rollback()
        store._note_sync(root, "sync_error", str(error))
    project = store.project(root)
    pages = {row["slug"]: dict(row) for row in store.connection.execute("SELECT * FROM knowledge_pages WHERE project_id=?", (project,))}
    memories = _memories(store, project)
    activity = timeline(store, root, limit=8)
    tasks = [item for item in memories if item["type"] == "task" and item["status"] not in {"rejected", "superseded"}]
    decisions = [item for item in memories if item["type"] == "decision" and item["status"] not in {"rejected", "superseded"}]
    issues = [item for item in memories if item["type"] == "evidence" and re.search(r"\b(fail\w*|error\w*|blocker\w*|incomplete)\b", item["body"], re.I)]
    description, description_source, description_basis = _purpose(memories, pages, documents)
    structure = _structure(store, root)
    stack = _stack(memories, structure)
    ranked_decisions = _rank_records(decisions)
    latest = activity[0] if activity else None
    open_tasks = [t for t in tasks if t["status"] in {"accepted", "open", "in_progress", "proposed", "under_review"}]
    next_task = open_tasks[0]["body"] if open_tasks else None

    unconfirmed_pages = [p for p in pages.values() if p.get("proposed_body") or p.get("status") == "proposed"]
    next_steps = []
    if issues:
        next_steps.append({
            "title": f"Resolve detected issue: {issues[0]['body'][:120]}",
            "type": "fix",
            "priority": "high",
            "basis": "Error or failure evidence recorded in development history",
        })
    if unconfirmed_pages:
        next_steps.append({
            "title": f"Review AI proposal for '{unconfirmed_pages[0]['title']}'",
            "type": "review",
            "priority": "medium",
            "basis": "Two-step verification pending developer confirmation",
            "slug": unconfirmed_pages[0]["slug"],
        })
    for task in open_tasks[:3]:
        clean_title = re.sub(r"\s*[\(\[]pending approval[\)\]]", "", task["body"], flags=re.I).strip()
        next_steps.append({
            "title": clean_title,
            "type": "task",
            "priority": "medium" if task["status"] in {"accepted", "in_progress"} else "normal",
            "basis": f"Status: {task['status']} (agent: {task.get('agent', 'developer')})",
            "id": task["id"],
        })
    if not next_steps:
        next_steps.append({
            "title": "Define next project milestone or roadmap goals in Roadmap",
            "type": "plan",
            "priority": "low",
            "basis": "No open tasks or failures recorded",
        })

    return {
        "project": {
            "id": project,
            "name": root.rstrip("/").split("/")[-1],
            "root": root,
            "description": description,
            "description_source": description_source,
            "description_basis": description_basis,
            "stack": stack,
            "stack_basis": "named in a memory or observed as a syntactic import" if stack else None,
            "status": _activity_status(latest),
        },
        "snapshot": {
            "purpose": description or "The project's purpose has not been recorded yet.",
            "state": _excerpt(pages.get("implementation")),
            "completed": [item["body"] for item in decisions if item["status"] in {"accepted", "implemented", "verified"}][:6],
            "outstanding": [item["body"] for item in tasks][:6],
            "blockers": [item["body"] for item in issues][:6],
        },
        "resume": {
            "last_activity": latest,
            "working_state": _excerpt(pages.get("implementation")),
            "active_tasks": [item["body"] for item in tasks][:5],
            "unfinished": [item["body"] for item in tasks if item["status"] in {"proposed", "under_review"}][:5],
            "recent_decisions": [item["body"] for item in ranked_decisions[:4]],
            "next_action": next_task,
            "next_action_basis": "newest open task memory" if next_task else None,
            "next_steps": next_steps,
        },
        "activity": activity,
        "structure": structure,
        "highlights": _highlights(store, project, ranked_decisions, structure, documents),
        "documents": documents,
        "sync_error": _sync_error(store, project),
        "pending_reviews_count": len(unconfirmed_pages),
        "indicators": {
            "pages": len(pages),
            "decisions": len(decisions),
            "active_tasks": len(tasks),
            "unresolved_issues": len(issues),
            "recent_updates": len(activity),
        },
    }


def list_pages(store: SharedMemoryStore, root: str, category: str | None = None, query: str | None = None, tier: str | None = None) -> list[dict[str, Any]]:
    ensure_schema(store)
    project = store.project(root)
    rows = [dict(row) for row in store.connection.execute("SELECT * FROM knowledge_pages WHERE project_id=? ORDER BY category, title", (project,))]
    if category:
        rows = [row for row in rows if row["category"] == category]
    if tier:
        rows = [row for row in rows if _tier(row) == tier]
    if query:
        words = [word for word in re.findall(r"[a-z0-9_/-]{4,}", query.lower()) if word not in STOP]
        if words:
            rows = [row for row in rows if any(word in f"{row['title']} {row['body']}".lower() for word in words)]
    rows.sort(key=_page_rank)
    return [_page_public(store, row) for row in rows]


def get_page(store: SharedMemoryStore, root: str, slug: str) -> dict[str, Any]:
    ensure_schema(store)
    project = store.project(root)
    row = _page_row(store, project, slug)
    if row is None:
        raise KeyError("page not found")
    page = _page_public(store, row)
    page["revisions"] = [
        dict(item)
        for item in store.connection.execute(
            "SELECT id, note, created_at FROM knowledge_revisions WHERE page_id=? ORDER BY created_at DESC LIMIT 20",
            (row["id"],),
        )
    ]
    page["backlinks"] = [
        {"slug": item["slug"], "title": item["title"]}
        for item in store.connection.execute(
            "SELECT slug, title FROM knowledge_pages WHERE project_id=? AND slug!=? AND (body LIKE ? OR proposed_body LIKE ?)",
            (project, slug, f"%[[{slug}]]%", f"%[[{slug}]]%"),
        )
    ]
    page["sources"] = _sources(store, project, row["id"])
    return page


def save_page(store: SharedMemoryStore, root: str, slug: str, body: str, title: str | None = None) -> dict[str, Any]:
    ensure_schema(store)
    project = store.project(root)
    row = _page_row(store, project, slug)
    if row is None:
        raise KeyError("page not found")
    text = body.strip()
    if not text:
        raise ValueError("page body is required")
    _revise(store, project, row["id"], row["body"], "edited in MemRL")
    store.connection.execute(
        "UPDATE knowledge_pages SET title=?, body=?, proposed_body=NULL, status='confirmed', updated_at=? WHERE id=?",
        (title.strip() if title else row["title"], text, now(), row["id"]),
    )
    store.connection.commit()
    return get_page(store, root, slug)


def accept_proposal(store: SharedMemoryStore, root: str, slug: str) -> dict[str, Any]:
    page = get_page(store, root, slug)
    text = page.get("proposed_body") or page.get("body")
    return save_page(store, root, page.get("slug") or slug, text, page.get("title"))


def revert_page(store: SharedMemoryStore, root: str, slug: str) -> dict[str, Any]:
    ensure_schema(store)
    project = store.project(root)
    row = _page_row(store, project, slug)
    if row is None:
        raise KeyError("page not found")
    previous = store.connection.execute(
        "SELECT body FROM knowledge_revisions WHERE page_id=? ORDER BY created_at DESC LIMIT 1",
        (row["id"],),
    ).fetchone()
    if previous is None:
        raise ValueError("no earlier revision")
    return save_page(store, root, slug, previous["body"], row["title"])


def graph(store: SharedMemoryStore, root: str) -> dict[str, Any]:
    pages = list_pages(store, root, tier="primary") + list_pages(store, root, tier="supporting")[:24]
    project = store.project(root)
    edges = []
    for page in pages:
        for link in re.findall(r"\[\[([a-z0-9-]+)\]\]", page["body"]):
            edges.append({"source": page["slug"], "target": link, "relation": "link"})
    memories = _memories(store, project)
    by_page: dict[str, set[str]] = {}
    for page in pages:
        by_page[page["slug"]] = {item["id"] for item in _sources(store, project, page["id"])}
    slugs = list(by_page)
    for index, left in enumerate(slugs):
        for right in slugs[index + 1 :]:
            if by_page[left] & by_page[right]:
                edges.append({"source": left, "target": right, "relation": "shared-evidence"})
    for page in pages:
        for source in _sources(store, project, page["id"]):
            edges.append({"source": page["slug"], "target": f"memory:{source['id']}", "relation": "cites"})
    nodes = []
    for page in pages:
        nodes.append({"id": page["slug"], "label": page["title"], "category": page["category"], "status": page["status"], "tier": page.get("tier") or "supporting"})
    for memory in memories:
        if memory["type"] in {"decision", "task", "evidence"} and memory["status"] not in {"rejected", "superseded"}:
            nodes.append({"id": f"memory:{memory['id']}", "label": memory["body"][:80], "category": memory["type"], "status": memory["status"]})
    return {"nodes": nodes[:120], "edges": edges[:200]}


def timeline(store: SharedMemoryStore, root: str, limit: int = 40, category: str | None = None, agent: str | None = None, query: str | None = None, before: str | None = None, since: str | None = None, until: str | None = None) -> list[dict[str, Any]]:
    """Flat activity list. Older history is available by passing the returned cursor to `activity`."""
    from .history import activity as activity_page

    page = activity_page(store, root, limit=limit, category=category, agent=agent, query=query, before=before, since=since, until=until)
    return page["entries"]


def create_briefing(store: SharedMemoryStore, root: str, kind: str) -> dict[str, Any]:
    if kind not in BRIEFING_SECTIONS:
        raise ValueError("unsupported briefing")
    sync_knowledge(store, root)
    project = store.project(root)
    sections = _briefing_sections(store, root, project, kind)
    body = _briefing_markdown(kind, sections)
    identity = secrets.token_hex(16)
    stamp = now()
    title = {"resume": "Resume briefing", "handover": "Project handover", "onboard": "Contributor onboarding"}[kind]
    store.connection.execute(
        "INSERT INTO briefings VALUES (?,?,?,?,?,?,?)",
        (identity, project, kind, title, body, stamp, stamp),
    )
    store.connection.commit()
    context = objective_context(store, root, kind if kind != "onboard" else "onboarding", title)
    return {"id": identity, "kind": kind, "title": title, "body": body, "sections": sections, "agent_context": context}


def save_briefing(store: SharedMemoryStore, root: str, briefing_id: str, body: str) -> dict[str, Any]:
    ensure_schema(store)
    project = store.project(root)
    text = body.strip()
    if not text:
        raise ValueError("briefing body is required")
    changed = store.connection.execute(
        "UPDATE briefings SET body=?, updated_at=? WHERE id=? AND project_id=?",
        (text, now(), briefing_id, project),
    ).rowcount
    store.connection.commit()
    if not changed:
        raise KeyError("briefing not found")
    row = store.connection.execute("SELECT * FROM briefings WHERE id=?", (briefing_id,)).fetchone()
    return dict(row)


def ask(store: SharedMemoryStore, root: str, question: str, objective: str = "development") -> dict[str, Any]:
    question = " ".join(question.split())
    if len(question) < 3:
        raise ValueError("question is required")
    from .answer import assemble, classify, synthesize, try_model

    packet = objective_context(store, root, objective, question)
    classified = classify(question)
    bundle = assemble(store, root, question, classified, packet.get("items") or [])
    drafted = synthesize(bundle)
    drafted, provider = try_model(bundle, drafted)
    if drafted["uncertain"]:
        return {
            "answer": drafted["answer"],
            "sections": [],
            "uncertainties": drafted["uncertainties"],
            "uncertain": True,
            "outcome": "none",
            "intent": classified["intent"],
            "objective": objective,
            "policy": packet.get("policy"),
            "sources": [],
            "fallback": packet.get("fallback"),
            "provider": "stored-records",
            "mode": drafted["mode"],
        }
    return {
        "answer": drafted["answer"],
        "sections": drafted["sections"],
        "uncertainties": drafted["uncertainties"],
        "uncertain": False,
        "outcome": drafted["outcome"],
        "intent": classified["intent"],
        "objective": objective,
        "policy": packet.get("policy"),
        "sources": bundle["evidence"],
        "fallback": packet.get("fallback"),
        "provider": provider or "stored-records",
        "mode": drafted["mode"],
    }


def _optional_answer(question: str, sources: list[dict[str, Any]], draft: str) -> tuple[str, str | None]:
    """Optional rewriter. It receives only the retrieved sources and is not required."""
    url = os.environ.get("MEMRL_ANSWER_URL", "").strip()
    if not url:
        return draft, None
    try:
        request = urllib.request.Request(
            url,
            data=json.dumps({"question": question, "sources": sources, "instruction": "Answer only from the supplied sources. If they are insufficient, say that it is unknown."}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=3) as response:
            data = json.loads(response.read().decode())
    except Exception:
        return draft, None
    text = data.get("answer") if isinstance(data, dict) else None
    if not isinstance(text, str) or not text.strip():
        return draft, None
    return text.strip(), url


def objective_context(store: SharedMemoryStore, root: str, objective: str, task: str) -> dict[str, Any]:
    phrase = OBJECTIVES.get(objective, OBJECTIVES["development"])
    query = f"{phrase}. {task}".strip()
    packet = store.context(root, query, 900, "memrl")
    packet["objective"] = objective if objective in OBJECTIVES else "development"
    packet["retrieval_query"] = query
    return packet


def export_markdown(store: SharedMemoryStore, root: str) -> dict[str, Any]:
    pages = list_pages(store, root)
    return {"files": [{"filename": f"{page['category']}/{page['slug']}.md", "markdown": f"# {page['title']}\n\n{page['body']}\n"} for page in pages]}


def blueprint(store: SharedMemoryStore, root: str) -> dict[str, Any]:
    """Structured project blueprint from documentation and stored memories."""
    ensure_schema(store)
    documents = _project_documents(store, root)
    project = store.project(root)
    memories = _memories(store, project)
    active = [m for m in memories if m["status"] not in {"rejected", "superseded"}]
    pages: dict[str, dict] = {
        row["slug"]: dict(row)
        for row in store.connection.execute(
            "SELECT * FROM knowledge_pages WHERE project_id=?", (project,)
        )
    }
    structure = _structure(store, root)

    # --- overview ---
    description, description_source, description_basis = _purpose(memories, pages, documents)
    conf = 0.9 if description_source == "claim" else 0.6 if description_source else 0.0
    overview = {
        "name": root.rstrip("/").split("/")[-1],
        "description": description,
        "source": description_source or "unknown",
        "confidence": conf,
    }

    # --- goals ---
    claims = [m for m in active if m["type"] == "claim"]
    goals = []
    for claim in claims[:8]:
        goals.append({"text": claim["body"], "source": "claim", "confidence": float(claim.get("confidence") or 0.7)})
    if not goals:
        readme = next((d for d in documents if d.get("role") == "readme"), None)
        if readme:
            goals.append({"text": readme["excerpt"], "source": "readme", "confidence": 0.5})

    # --- stack ---
    stack = _stack(active, structure)

    # --- features ---
    features_out: list[dict[str, Any]] = []
    seen_feature_names: set[str] = set()
    # From semantic graph entities
    try:
        for row in store.connection.execute(
            "SELECT id, name, origin, source_ref FROM project_entities WHERE project_id=? AND kind='feature' ORDER BY created_at LIMIT 20",
            (project,),
        ):
            name = str(row["name"] or "")
            if not name or name.lower() in seen_feature_names:
                continue
            seen_feature_names.add(name.lower())
            evidence_count = store.connection.execute(
                "SELECT COUNT(*) AS n FROM project_relations WHERE project_id=? AND (source_id=? OR target_id=?) AND valid_to IS NULL",
                (project, row["id"], row["id"]),
            ).fetchone()["n"]
            slug = "feature-" + re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:40]
            features_out.append({
                "name": name,
                "description": "",
                "status": str(row["origin"] or "unknown"),
                "evidence_count": int(evidence_count),
                "page_slug": slug if _page_row(store, project, slug) else None,
            })
    except Exception:
        pass
    # From knowledge pages (category=features)
    for page in pages.values():
        if page.get("category") != "features":
            continue
        name = page.get("title") or page.get("slug") or ""
        if not name or name.lower() in seen_feature_names:
            continue
        seen_feature_names.add(name.lower())
        features_out.append({
            "name": name,
            "description": _first_sentence(page.get("body")) or "",
            "status": page.get("status") or "unknown",
            "evidence_count": page.get("source_count") or 0,
            "page_slug": page.get("slug"),
        })

    # --- milestones ---
    tasks = [m for m in active if m["type"] == "task"]
    milestones = [
        {"body": t["body"], "status": t["status"], "created_at": t["created_at"]}
        for t in tasks
        if re.search(r"\b(milestone|v\d|release|launch)\b", t["body"], re.I)
    ]

    # --- decisions ---
    decisions_raw = [m for m in active if m["type"] == "decision"]
    ranked_decisions = _rank_records(decisions_raw)
    decisions_out = [{"body": d["body"], "status": d["status"], "agent": d.get("agent")} for d in ranked_decisions[:6]]

    # --- timeline ---
    timeline_str: str | None = None
    date_pattern = re.compile(r"\b(\d{4}-\d{2}-\d{2}|Q[1-4]\s*\d{4}|[A-Z][a-z]+ \d{4})\b")
    for m in active:
        if date_pattern.search(m.get("body") or ""):
            timeline_str = m["body"][:200]
            break

    # --- gaps ---
    gaps: list[str] = []
    if not description:
        gaps.append("Project purpose not documented")
    if not goals:
        gaps.append("No goals or objectives recorded")
    if not features_out:
        gaps.append("No named features found")
    if not decisions_raw:
        gaps.append("No architectural decisions recorded")
    if not stack:
        gaps.append("Technology stack not identified")

    # --- basis per section ---
    basis = {
        "overview": "documented" if description else "unknown",
        "goals": "documented" if goals else "unknown",
        "stack": "documented" if stack else "inferred",
        "features": "documented" if features_out else "unknown",
        "milestones": "documented" if milestones else "unknown",
        "decisions": "documented" if decisions_raw else "unknown",
    }

    return {
        "overview": overview,
        "goals": goals,
        "stack": stack,
        "features": features_out,
        "milestones": milestones,
        "decisions": decisions_out,
        "timeline": timeline_str,
        "gaps": gaps,
        "basis": basis,
    }


def _clean_feature_candidate(raw_name: str, raw_desc: str = "") -> dict[str, Any]:
    """Normalize and clean feature candidate names, extracting phase, category, and cluster key."""
    text = f"{raw_name} {raw_desc}".strip()

    # 1. Detect phase
    phase = None
    pm = re.search(r"\b(Phase\s+\d+|Milestone\s+\d+)\b", text, re.I)
    if pm:
        phase = pm.group(1).title()

    # 2. Clean name
    name = raw_name.strip()
    name = re.sub(r"^(Phase\s+\d+|Milestone\s+\d+)[:\s-]*", "", name, flags=re.I).strip()
    name = re.sub(r"[:\s-]*(pending approval|proposed|under review|in progress|implemented|verified|completed|done)[\s.]*$", "", name, flags=re.I).strip()

    desc = raw_desc.strip()
    if ":" in name and len(name.split(":", 1)[0].strip()) > 3:
        parts = name.split(":", 1)
        name = parts[0].strip()
        if not desc or len(parts[1].strip()) > len(desc):
            desc = parts[1].strip()

    desc = re.sub(r"^(Phase\s+\d+|Milestone\s+\d+)[:\s-]*", "", desc, flags=re.I).strip()
    desc = re.sub(r"[:\s-]*(pending approval|proposed|under review|in progress|implemented|verified|completed|done)[\s.]*$", "", desc, flags=re.I).strip()

    # Harmonize spelling
    name = re.sub(r"\bfavourites\b", "Favorites", name, flags=re.I)
    name = re.sub(r"\bui\b", "UI", name, flags=re.I)
    name = re.sub(r"\bapi\b", "API", name, flags=re.I)

    # Determine category (Product experience vs Engineering/Foundation)
    combined = f"{name} {desc}".lower()
    foundation_kw = (
        "sqlite", "sqlalchemy", "database", "schema", "seed data", "seeding",
        "fastapi", "backend automated", "test suite", "workspace initialized",
        "vite proxy", "setup", "pydantic", "cors"
    )
    category = "foundation" if any(kw in combined for kw in foundation_kw) else "product"

    # Cluster key for deduplication
    norm = re.sub(r"[^a-z0-9]+", " ", name.lower()).strip()
    words = [
        w for w in norm.split()
        if w not in ("and", "or", "the", "a", "in", "with", "for", "to", "of", "system", "features", "functionality", "pending", "approval")
    ]
    cluster_key = " ".join(words[:2]) if len(words) >= 2 else (words[0] if words else norm)

    return {
        "name": name,
        "description": desc,
        "phase": phase,
        "category": category,
        "cluster_key": cluster_key,
    }


def features_list(store: SharedMemoryStore, root: str) -> dict[str, Any]:
    """Complete, deduplicated feature inventory grouped by domain and phase."""
    ensure_schema(store)
    project = store.project(root)
    raw_candidates: list[dict[str, Any]] = []

    # 1. Direct feature memories
    try:
        feature_memories = store.connection.execute(
            """SELECT id, body, status, agent, source_ref, created_at FROM shared_memories
               WHERE project_id=? AND (body LIKE 'Feature:%' OR body LIKE 'feature:%')
                 AND status NOT IN ('rejected', 'superseded')
               ORDER BY created_at""",
            (project,),
        ).fetchall()
        for mem in feature_memories:
            body = mem["body"] or ""
            m = re.match(r"^feature:\s*([^:\n]+)(?::\s*(.*))?$", body, re.I)
            if m:
                p1 = m.group(1).strip()
                p2 = (m.group(2) or "").strip()
                raw_name = p1
                raw_desc = p2
            else:
                raw_name = body.split(".")[0].strip()
                raw_desc = ""
            if not raw_name:
                continue
            status = mem["status"] or "implemented"
            raw_candidates.append({
                "name": raw_name,
                "description": raw_desc,
                "status": status,
                "evidence_count": 1,
                "source": "memory",
            })
    except Exception:
        pass

    # 2. From knowledge pages (category=features)
    try:
        for row in store.connection.execute(
            "SELECT * FROM knowledge_pages WHERE project_id=? AND category='features'", (project,)
        ):
            page = dict(row)
            name = page.get("title") or page.get("slug") or ""
            if not name:
                continue
            sources = _sources(store, project, page["id"])
            status = page.get("status") or "unknown"
            raw_candidates.append({
                "name": name,
                "description": _first_sentence(page.get("body")) or "",
                "status": status,
                "evidence_count": len(sources),
                "page_slug": page.get("slug"),
                "source": "knowledge_page",
            })
    except Exception:
        pass

    # 3. From semantic graph entities
    try:
        for row in store.connection.execute(
            "SELECT id, name, origin, source_ref FROM project_entities WHERE project_id=? AND kind='feature' ORDER BY created_at",
            (project,),
        ):
            name = str(row["name"] or "")
            if not name:
                continue
            evidence_count = store.connection.execute(
                "SELECT COUNT(*) AS n FROM project_relations WHERE project_id=? AND (source_id=? OR target_id=?) AND valid_to IS NULL",
                (project, row["id"], row["id"]),
            ).fetchone()["n"]
            status = str(row["origin"] or "unknown")
            raw_candidates.append({
                "name": name,
                "description": "",
                "status": status,
                "evidence_count": int(evidence_count),
                "source": "semantic",
            })
    except Exception:
        pass

    # 4. Cluster & Deduplicate into Canonical Features
    clusters: dict[str, dict[str, Any]] = {}
    for cand in raw_candidates:
        meta = _clean_feature_candidate(cand["name"], cand.get("description", ""))
        ck = meta["cluster_key"]
        if not ck:
            continue

        cand_status = str(cand.get("status", "proposed")).lower()
        is_implemented = cand_status in {"implemented", "verified", "accepted", "done"}

        if ck not in clusters:
            slug = "feature-" + re.sub(r"[^a-z0-9]+", "-", meta["name"].lower()).strip("-")[:40]
            clusters[ck] = {
                "name": meta["name"],
                "description": meta["description"] or f"{meta['name']} capability.",
                "status": "implemented" if is_implemented else "proposed",
                "category": meta["category"],
                "phase": meta["phase"],
                "evidence_count": max(1, cand.get("evidence_count", 1)),
                "page_slug": cand.get("page_slug") or (slug if _page_row(store, project, slug) else None),
                "source": cand.get("source", "memory"),
                "sub_features": set(),
                "decisions": [],
                "sessions": [],
            }
        else:
            entry = clusters[ck]
            entry["evidence_count"] += cand.get("evidence_count", 1)
            if is_implemented:
                entry["status"] = "implemented"
            if meta["phase"] and not entry["phase"]:
                entry["phase"] = meta["phase"]
            # Prefer specific descriptions over generic auto-generated page boilerplate
            new_desc = meta["description"]
            is_boilerplate = "appears in stored project memory" in new_desc.lower() or "is a feature name" in new_desc.lower()
            entry_is_boilerplate = "appears in stored project memory" in entry["description"].lower() or "is a feature name" in entry["description"].lower()
            if entry_is_boilerplate and not is_boilerplate and new_desc:
                entry["description"] = new_desc
            elif not is_boilerplate and len(new_desc) > len(entry["description"]):
                entry["description"] = new_desc
            # Track sub-features/variations
            clean_sub = meta["name"].strip()
            if clean_sub.lower() != entry["name"].lower() and len(clean_sub) > 3:
                entry["sub_features"].add(clean_sub)
            if cand.get("page_slug") and not entry["page_slug"]:
                entry["page_slug"] = cand.get("page_slug")

    # 5. Automatic Completion: Correlate features with verified tasks and completed phases
    try:
        verified_task_rows = store.connection.execute(
            """SELECT body FROM shared_memories
               WHERE project_id=? AND type='task'
                 AND status IN ('verified', 'implemented', 'accepted', 'done', 'completed')""",
            (project,),
        ).fetchall()
        verified_texts = [
            re.sub(r"[^a-z0-9]+", " ", (r["body"] or "").lower()).strip()
            for r in verified_task_rows
        ]

        # Check phase tasks
        phase1_done = any("phase 1" in vt for vt in verified_texts)

        for entry in clusters.values():
            if entry["status"] == "implemented":
                continue

            # If Phase 1 tasks are verified, mark Phase 1 & initial foundation features implemented
            if phase1_done and entry.get("phase") == "Phase 1":
                entry["status"] = "implemented"
                continue

            norm_name = re.sub(r"[^a-z0-9]+", " ", entry["name"].lower()).strip()
            name_words = set(w for w in norm_name.split() if len(w) > 3)

            for vt in verified_texts:
                if norm_name in vt or vt in norm_name:
                    entry["status"] = "implemented"
                    break
                if name_words and len(name_words.intersection(vt.split())) >= len(name_words):
                    entry["status"] = "implemented"
                    break
                if any(re.sub(r"[^a-z0-9]+", " ", s.lower()).strip() in vt for s in entry.get("sub_features", [])):
                    entry["status"] = "implemented"
                    break
    except Exception:
        pass

    features_out: list[dict[str, Any]] = []
    # Sort: Phase order first (Phase 1, 2, 3...), then product before foundation, then name
    def _sort_key(item: dict[str, Any]) -> tuple:
        phase_str = item.get("phase") or ""
        phase_num = int(re.search(r"\d+", phase_str).group(0)) if re.search(r"\d+", phase_str) else 99
        cat_order = 0 if item.get("category") == "product" else 1
        return (phase_num, cat_order, item["name"])

    for c in clusters.values():
        c["sub_features"] = sorted(list(c["sub_features"]))
        features_out.append(c)

    features_out.sort(key=_sort_key)

    counts = {
        "total": len(features_out),
        "implemented": len([f for f in features_out if f["status"] == "implemented"]),
        "proposed": len([f for f in features_out if f["status"] != "implemented"]),
        "unknown": 0,
        "product_count": len([f for f in features_out if f.get("category") == "product"]),
        "foundation_count": len([f for f in features_out if f.get("category") == "foundation"]),
    }

    return {"features": features_out, "progress": counts}


def roadmap(store: SharedMemoryStore, root: str) -> dict[str, Any]:
    """Tasks, milestones, deadlines from stored memories."""
    ensure_schema(store)
    project = store.project(root)
    memories = _memories(store, project)
    active = [m for m in memories if m["status"] not in {"rejected", "superseded"}]

    tasks_raw = [m for m in active if m["type"] == "task"]
    tasks_out = [
        {"id": t["id"], "body": t["body"], "status": t["status"], "created_at": t["created_at"], "agent": t.get("agent")}
        for t in tasks_raw
    ]

    milestone_pattern = re.compile(r"\b(milestone|v\d|release|launch|phase\s+\d+)\b", re.I)
    milestones_out = [t for t in tasks_out if milestone_pattern.search(t["body"])]

    decisions_raw = [m for m in active if m["type"] == "decision"]
    ranked = _rank_records(decisions_raw)
    decisions_out = [
        {"id": d["id"], "body": d["body"], "status": d["status"], "created_at": d["created_at"]}
        for d in ranked[:10]
    ]

    done_statuses = {"done", "implemented", "verified", "completed", "closed"}
    total = len(tasks_raw)
    done = sum(1 for t in tasks_raw if str(t.get("status") or "").lower() in done_statuses)
    pct = round((done / total * 100) if total else 0, 1)

    # Group tasks by Phase/Milestone for a structured, human-friendly roadmap
    phases_dict: dict[str, dict[str, Any]] = {}
    standalone_tasks: list[dict[str, Any]] = []

    for t in tasks_out:
        body = t["body"]
        phase_m = re.match(r"^\[?(Phase\s+\d+|Milestone\s+\d+)\]?:?\s*(.+)", body, re.I)
        if phase_m:
            p_key = phase_m.group(1).title()
            p_detail = phase_m.group(2).strip()
            clean_detail = re.sub(r"\s*[\(\[]pending approval[\)\]]", "", p_detail, flags=re.I).strip()
            if p_key not in phases_dict:
                phases_dict[p_key] = {
                    "id": f"phase-{re.sub(r'[^a-z0-9]+', '-', p_key.lower())}",
                    "name": p_key,
                    "title": p_key,
                    "status": "planned",
                    "total": 0,
                    "done": 0,
                    "tasks": [],
                }
            if not body.startswith("[") and clean_detail:
                phases_dict[p_key]["title"] = f"{p_key}: {clean_detail}"

            clean_body = clean_detail if not body.startswith("[") else body.split("] ", 1)[-1]
            clean_body = re.sub(r"\s*[\(\[]pending approval[\)\]]", "", clean_body, flags=re.I).strip()
            phases_dict[p_key]["tasks"].append({**t, "clean_body": clean_body})
            phases_dict[p_key]["total"] += 1
            if str(t.get("status") or "").lower() in done_statuses:
                phases_dict[p_key]["done"] += 1
        else:
            clean_standalone = re.sub(r"\s*[\(\[]pending approval[\)\]]", "", t["body"], flags=re.I).strip()
            standalone_tasks.append({**t, "clean_body": clean_standalone})

    phases_out = []
    for p in phases_dict.values():
        if p["done"] == p["total"] and p["total"] > 0:
            p["status"] = "completed"
        elif p["done"] > 0:
            p["status"] = "in_progress"
        else:
            p["status"] = "planned"
        phases_out.append(p)

    def _phase_num(p: dict[str, Any]) -> int:
        m = re.search(r"\d+", p.get("name", ""))
        return int(m.group(0)) if m else 999

    phases_out.sort(key=_phase_num)

    return {
        "tasks": tasks_out,
        "milestones": milestones_out,
        "phases": phases_out,
        "standalone_tasks": standalone_tasks,
        "decisions": decisions_out,
        "progress": {
            "total_tasks": total,
            "done_tasks": done,
            "percentage": pct,
        },
    }


def _desired_pages(store: SharedMemoryStore, project: str, memories: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    active = [item for item in memories if item["status"] not in {"rejected", "superseded"}]
    pages: dict[str, dict[str, Any]] = {}
    for category, types in CATEGORY_TYPES.items():
        chosen = [item for item in active if item["type"] in types] if types else []
        if category == "dependencies":
            chosen = [item for item in active if re.search(r"\b(depend|package|library|sqlite|fastapi|python)\b", item["body"], re.I)]
        if category == "documentation":
            chosen = [item for item in active if re.search(r"\b(readme|docs|documentation|setup|install|run)\b", item["body"], re.I)]
        if chosen:
            pages[category] = _compile(category, category.replace("-", " ").title(), category, chosen)
    agents: dict[str, int] = {}
    for item in active:
        agents[item["agent"]] = agents.get(item["agent"], 0) + 1
    if agents:
        lines = ["Observed contributors are agents recorded on stored memories.", ""]
        memory_ids = [item["id"] for item in active[:12]]
        for name, count in sorted(agents.items()):
            lines.append(f"- {name}: {count} stored memories")
        pages["people"] = {
            "slug": "people",
            "title": "People and ownership",
            "category": "people",
            "body": "\n".join(lines) + "\n\nNames here are agent identifiers already stored with memories, not inferred personal names.",
            "confidence": 0.4,
            "memory_ids": memory_ids,
        }
    sessions = store.connection.execute(
        "SELECT session_id, COUNT(*) AS n, MAX(created_at) AS latest FROM shared_events WHERE project_id=? AND session_id!='' GROUP BY session_id ORDER BY latest DESC LIMIT 12",
        (project,),
    ).fetchall()
    if sessions:
        lines = ["Development sessions observed from captured events.", ""]
        for row in sessions:
            lines.append(f"- Session {row['session_id']}: {row['n']} captured events, latest {row['latest']}")
        pages["sessions"] = {
            "slug": "sessions",
            "title": "Sessions",
            "category": "sessions",
            "body": "\n".join(lines),
            "confidence": 0.45,
            "memory_ids": [],
        }
    counts: dict[str, list[dict[str, Any]]] = {}
    for item in active:
        for token in _tokens(item["body"]):
            counts.setdefault(token, []).append(item)
    topics = sorted(((token, rows) for token, rows in counts.items() if len(rows) >= 3 and token not in JUNK_TOPICS and len(token) >= 5), key=lambda pair: len(pair[1]), reverse=True)[:8]
    for token, rows in topics:
        slug = "topic-" + token.replace("/", "-")
        unique = []
        seen = set()
        for item in rows:
            if item["id"] in seen:
                continue
            seen.add(item["id"])
            unique.append(item)
        pages[slug] = _compile(slug, token, "implementation", unique[:12], related="[[implementation]] [[decisions]]")
    try:
        from .graph import file_pages
        from .semantic import semantic_pages

        pages.update(file_pages(store, project))
        pages.update(semantic_pages(store, project))
    except Exception:
        pass
    return pages


def _compile(slug: str, title: str, category: str, memories: list[dict[str, Any]], related: str = "") -> dict[str, Any]:
    lines = [
        memories[0]["body"],
        "",
        "Compiled from stored memories. This page is proposed until you accept it.",
        "",
    ]
    if related:
        lines.extend([f"Related: {related}", ""])
    for item in memories[:12]:
        lines.append(f"## {item['body'][:90]}")
        lines.append("")
        lines.append(item["body"])
        lines.append("")
        lines.append(f"- Status: {item['status']}")
        lines.append(f"- Memory: {item['id']}")
        lines.append(f"- Recorded by: {item['agent']}")
        if item.get("source_ref"):
            lines.append(f"- Source: {item['source_ref']}")
        lines.append("")
    if len(memories) > 12:
        lines.append(f"{len(memories) - 12} more stored memories match this page.")
    confidence = sum(float(item.get("confidence") or 0.5) for item in memories) / len(memories)
    return {
        "slug": slug,
        "title": title[:80],
        "category": category if category in CATEGORIES or category == "implementation" else "implementation",
        "body": "\n".join(lines).strip() + "\n",
        "confidence": round(confidence, 3),
        "memory_ids": [item["id"] for item in memories],
    }


def _insert_page(store: SharedMemoryStore, project: str, page: dict[str, Any]) -> None:
    identity = secrets.token_hex(16)
    stamp = now()
    store.connection.execute(
        "INSERT INTO knowledge_pages VALUES (?,?,?,?,?,?,?,?,?,?,?)",
        (identity, project, page["slug"], page["category"], page["title"], page["body"], None, "proposed", page["confidence"], stamp, stamp),
    )
    _revise(store, project, identity, page["body"], "created from stored memories")
    _replace_sources(store, project, identity, page["memory_ids"])


def _revise(store: SharedMemoryStore, project: str, page_id: str, body: str, note: str) -> None:
    store.connection.execute(
        "INSERT INTO knowledge_revisions VALUES (?,?,?,?,?,?)",
        (secrets.token_hex(16), project, page_id, body, note, now()),
    )


def _replace_sources(store: SharedMemoryStore, project: str, page_id: str, memory_ids: list[str]) -> None:
    store.connection.execute("DELETE FROM knowledge_sources WHERE project_id=? AND page_id=?", (project, page_id))
    store.connection.executemany(
        "INSERT OR IGNORE INTO knowledge_sources VALUES (?,?,?)",
        [(project, page_id, memory_id) for memory_id in memory_ids],
    )


def _page_row(store: SharedMemoryStore, project: str, slug: str) -> dict[str, Any] | None:
    row = store.connection.execute("SELECT * FROM knowledge_pages WHERE project_id=? AND (slug=? OR id=?)", (project, slug, slug)).fetchone()
    return dict(row) if row else None


def _page_public(store: SharedMemoryStore, row: dict[str, Any]) -> dict[str, Any]:
    sources = _sources(store, row["project_id"], row["id"])
    return {
        "id": row["id"],
        "slug": row["slug"],
        "category": row["category"],
        "title": row["title"],
        "body": row["body"],
        "proposed_body": row["proposed_body"],
        "status": row["status"],
        "confidence": row["confidence"],
        "updated_at": row["updated_at"],
        "source_count": len(sources),
        "tier": _tier(row),
    }


def _sources(store: SharedMemoryStore, project: str, page_id: str) -> list[dict[str, Any]]:
    return [
        dict(row)
        for row in store.connection.execute(
            """SELECT m.id, m.type, m.status, m.body, m.agent, m.source_ref, m.session_id, m.created_at
               FROM knowledge_sources s JOIN shared_memories m ON m.id=s.memory_id
               WHERE s.project_id=? AND s.page_id=?""",
            (project, page_id),
        )
    ]


def _memories(store: SharedMemoryStore, project: str) -> list[dict[str, Any]]:
    return [dict(row) for row in store.connection.execute("SELECT * FROM shared_memories WHERE project_id=? ORDER BY updated_at DESC", (project,))]


def _tokens(text: str) -> set[str]:
    return {word for word in re.findall(r"[a-z][a-z0-9_/-]{4,}", text.lower()) if word not in STOP}


def _excerpt(page: dict[str, Any] | None) -> str | None:
    if not page:
        return None
    sentence = _first_sentence(page["body"])
    return sentence or None


def _first_sentence(text: str | None) -> str | None:
    if not text:
        return None
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or line.startswith("-") or line.startswith("Compiled") or line.startswith("Related:"):
            continue
        return line[:280]
    return None


def _project_documents(store: SharedMemoryStore, root: str) -> list[dict[str, str]]:
    try:
        from .documents import ingest_project_docs

        return ingest_project_docs(store, root)
    except Exception:
        return []


def _purpose(memories: list[dict[str, Any]], pages: dict[str, dict[str, Any]], documents: list[dict[str, str]]) -> tuple[str | None, str | None, str | None]:
    claims = [
        item for item in memories
        if item["type"] == "claim"
        and item["status"] not in {"rejected", "superseded"}
        and not re.match(r"^\[?(phase|milestone)\s+\d+", item["body"], re.I)
        and not item["body"].lower().startswith("technology stack:")
    ]
    if claims:
        # Prefer claims that are full descriptive statements over short phrases
        best_claim = max(claims, key=lambda c: len(c.get("body") or ""))
        return _first_sentence(best_claim["body"]), "claim", "Recorded in a stored claim."
    purpose_page = pages.get("project-understanding") or pages.get("overview")
    description = _first_sentence(purpose_page["body"]) if purpose_page else None
    if description and (
        description.lower().startswith("agent modified")
        or description.lower().startswith("no stored claim describes")
        or description.lower().startswith("stated in readme")
    ):
        description = None
    if description:
        source = "project-understanding" if "project-understanding" in pages else "overview"
        return description, source, "Recorded in stored project knowledge."
    readme = next((item for item in documents if item.get("role") == "readme"), None)
    if readme:
        return readme["excerpt"], "readme", f"Stated in {readme['path']}. This is the document's wording, not a recorded decision."
    return None, None, None


STATUS_RANK = {"verified": 0, "implemented": 1, "accepted": 2, "under_review": 3, "proposed": 4}
CATEGORY_RANK = {"overview": 0, "architecture": 1, "features": 2, "decisions": 3, "issues": 4, "concepts": 5, "implementation": 6}


def _rank_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    def _decision_score(item: dict[str, Any]) -> int:
        body = str(item.get("body") or "").lower()
        # Deprioritize syntax migrations and minor framework version warnings
        if any(k in body for k in ("pydantic v2 migration", "configdict", "deprecated", "class config", "runtime warning")):
            return 10
        # Prioritize human experience, design aesthetic, seed data, and core feature architecture
        if any(k in body for k in ("design system", "aesthetic", "tokens", "seed", "curated", "tracks", "playlists", "favorites", "player", "offline", "embedded", "cascade rules", "ui", "ux")):
            return 0
        return 5

    fresh = sorted(records, key=lambda item: item.get("updated_at") or "", reverse=True)
    by_status = sorted(fresh, key=lambda item: STATUS_RANK.get(str(item.get("status")), 9))
    return sorted(by_status, key=_decision_score)


def _page_rank(row: dict[str, Any]) -> tuple[int, int, str]:
    return (STATUS_RANK.get(str(row.get("status")), 9), CATEGORY_RANK.get(str(row.get("category")), 9), str(row.get("title") or ""))


def _highlights(store: SharedMemoryStore, project: str, decisions: list[dict[str, Any]], structure: dict[str, Any], documents: list[dict[str, str]]) -> dict[str, Any]:
    features = []
    for feature in structure.get("features") or []:
        mentions = store.connection.execute(
            "SELECT COUNT(*) AS n FROM shared_memories WHERE project_id=? AND lower(body) LIKE ? AND status NOT IN ('rejected', 'superseded')",
            (project, f"%{str(feature.get('name') or '').lower()}%"),
        ).fetchone()["n"]
        features.append({**feature, "mentions": int(mentions)})
    features.sort(key=lambda item: item["mentions"], reverse=True)
    imported = [
        {"name": row["name"], "mentions": row["n"]}
        for row in store.connection.execute(
            """SELECT t.name AS name, COUNT(*) AS n
               FROM project_relations r JOIN project_entities t ON t.id=r.target_id
               WHERE r.project_id=? AND r.relation='module_imports_module' AND r.valid_to IS NULL
               GROUP BY t.id ORDER BY n DESC, t.name LIMIT 6""",
            (project,),
        )
    ]
    problems = structure.get("problems") or []
    return {
        "features": features[:4],
        "feature_count": len(features),
        "decisions": [item["body"] for item in decisions[:4]],
        "decision_count": len(decisions),
        "imported": imported,
        "problems": [item.get("name") for item in problems[:3]],
        "problem_count": len(problems),
        "documents": documents,
    }


def _collapse_repeated_quotes(sources: list[dict[str, Any]]) -> list[dict[str, Any]]:
    kept = []
    seen: dict[str, int] = {}
    for item in sources:
        quote = _readable_quote(item.get("text") or "").lower()
        if len(quote) >= 24 and quote in seen:
            previous = kept[seen[quote]]
            if len(item.get("text") or "") > len(previous.get("text") or ""):
                kept[seen[quote]] = item
            continue
        if len(quote) >= 24:
            seen[quote] = len(kept)
        kept.append(item)
    return kept


def _stack(memories: list[dict[str, Any]], structure: dict[str, Any] | None = None) -> list[dict[str, str]]:
    found = []
    seen = set()
    for item in memories:
        match = re.search(r"Declared dependencies in ([^:]+):\s*(.+)", item.get("body") or "")
        if not match:
            continue
        for name in match.group(2).rstrip(".").split(","):
            label = name.strip()
            if label and label.lower() not in seen:
                found.append({"name": label, "basis": f"declared in {match.group(1).strip()}"})
                seen.add(label.lower())
    blob = "\n".join(item["body"] for item in memories).lower()
    for term in STACK_TERMS:
        if term.lower() in seen:
            continue
        if re.search(rf"(?<![a-z0-9]){re.escape(term.lower())}(?![a-z0-9])", blob):
            found.append({"name": term, "basis": "named in a stored memory"})
            seen.add(term.lower())
    for item in (structure or {}).get("imports") or []:
        name = str(item.get("target") or "")
        if name and name.lower() not in seen:
            found.append({"name": name, "basis": "syntactic import, not a declared dependency"})
            seen.add(name.lower())
    return found[:12]


def _tier(row: dict[str, Any]) -> str:
    slug = str(row.get("slug") or "")
    title = str(row.get("title") or "").lower().strip()
    if any(token in slug.lower() for token in (".png", ".log", ".csv", ".json", ".jpg")):
        return "evidence"
    if slug.startswith("topic-") and (title in JUNK_TOPICS or len(title) < 5):
        return "evidence"
    if slug.startswith("file-") or slug.startswith("topic-"):
        return "supporting"
    if row.get("category") in {"people", "sessions", "experiments", "documentation", "dependencies", "tasks"}:
        return "supporting"
    if row.get("category") in {"overview", "architecture", "features", "decisions", "issues", "concepts", "implementation"}:
        return "primary"
    return "supporting"


def _subject_tokens(question: str) -> list[str]:
    tokens = []
    for word in re.findall(r"[a-z0-9_]+", question.lower()):
        if len(word) < 4 or word in QUESTION_STOP or word in tokens:
            continue
        tokens.append(word)
    return tokens[:8]


def _mentions(text: str, tokens: list[str]) -> bool:
    blob = text.lower()
    return any(token in blob for token in tokens)


def _matching_sources(store: SharedMemoryStore, root: str, question: str, subjects: list[str], retrieved: list[dict[str, Any]]) -> list[dict[str, Any]]:
    project = store.project(root)
    sources: list[dict[str, Any]] = []
    if subjects:
        for row in store.connection.execute(
            "SELECT id, type, status, body FROM shared_memories WHERE project_id=? AND status NOT IN ('rejected') ORDER BY updated_at DESC LIMIT 80",
            (project,),
        ):
            if _mentions(row["body"] or "", subjects):
                sources.append({"kind": "memory", "id": row["id"], "status": row["status"], "text": row["body"], "memory_type": row["type"]})
        for page in list_pages(store, root):
            if page["tier"] == "evidence":
                continue
            if _mentions(f"{page['title']} {page['body']}", subjects):
                sources.append({"kind": "page", "id": page["slug"], "status": page["status"], "text": _first_sentence(page["body"]) or page["title"]})
    else:
        for item in retrieved[:4]:
            sources.append({"kind": "memory", "id": item["id"], "status": item.get("status"), "text": item.get("body"), "memory_type": item.get("type")})
    try:
        from .graph import graph_sources

        for item in graph_sources(store, root, question):
            if not subjects or _mentions(item.get("text") or "", subjects):
                sources.append(item)
    except Exception:
        pass
    deduped = []
    seen = set()
    for item in sources:
        key = (item.get("kind"), item.get("id"), (item.get("text") or "")[:80])
        if key in seen:
            continue
        seen.add(key)
        deduped.append(item)
    order = {"memory-link": 0, "relation": 1, "feature": 2, "decision": 3, "problem": 4, "page": 5, "memory": 6}
    deduped.sort(key=lambda item: order.get(str(item.get("kind")), 6))
    return _collapse_repeated_quotes(deduped)[:8]


def _outcome(question: str, sources: list[dict[str, Any]]) -> str:
    why = bool(re.search(r"\b(why|choose|chose|reason)\b", question.lower()))
    decisions = [item for item in sources if item.get("memory_type") == "decision" or item.get("kind") == "decision"]
    if why and decisions and not any(re.search(r"\b(because|so that|in order to)\b", item.get("text") or "", re.I) for item in decisions):
        return "missing-rationale"
    if why and decisions:
        return "answer"
    return "partial"


def _compose_answer(question: str, sources: list[dict[str, Any]]) -> tuple[str, bool]:
    if not sources:
        return "Nothing stored matches this yet. A decision, feature note, or captured change that mentions the subject would give MemRL something to cite.", True
    decisions = [item for item in sources if item.get("memory_type") == "decision" or item.get("kind") == "decision"]
    why = bool(re.search(r"\b(why|choose|chose|reason)\b", question.lower()))
    if why and decisions:
        quote = _readable_quote(decisions[0].get("text") or "")
        if re.search(r"\b(because|so that|in order to)\b", quote, re.I):
            return f"The stored decision includes a reason: {quote}", False
        return f"A decision is stored, but it does not explain why. It says: {quote}", False
    lines = ["These records match the question. Anything they do not say is still unknown."]
    for item in sources[:4]:
        lines.append(f"- {_readable_quote(item.get('text') or '')}")
    return "\n".join(lines), False


def _readable_quote(text: str) -> str:
    body = re.sub(r"^(decision|feature|problem|concept|memory)\s+[^:]{0,180}:\s*", "", (text or "").strip(), count=1, flags=re.I)
    body = re.sub(r"\s*Sessions:.*$", "", body)
    body = re.sub(r"\s*Evidence\s+\S+\.?$", "", body)
    return body.strip(" .")[:280]


def _briefing_sections(store: SharedMemoryStore, root: str, project: str, kind: str) -> list[dict[str, Any]]:
    panel = home(store, root)
    structure = panel.get("structure") or {}
    known = []
    missing = []
    purpose = panel["project"].get("description")
    
    # 1. Project Purpose (common foundation)
    if purpose:
        basis = panel["project"].get("description_basis") or ""
        known.append({"title": "What this project is", "grounded": True, "text": f"{purpose} {basis}".strip(), "page": panel["project"].get("description_source"), "sources": [], "status": "stored"})
    else:
        missing.append("Project purpose")

    architecture = next((item for item in panel.get("documents") or [] if item.get("role") == "architecture"), None)
    features = [item.get("name") for item in structure.get("features") or [] if item.get("name")]
    imports = [f"{item.get('source')} imports {item.get('target')}" for item in (structure.get("imports") or [])[:6]]
    decisions = [item["body"] for item in _memories(store, project) if item["type"] == "decision" and item["status"] not in {"rejected", "superseded"}][:4]
    tasks = panel["snapshot"].get("outstanding") or []
    completed = panel["snapshot"].get("completed") or []
    problems = [item.get("name") for item in structure.get("problems") or [] if item.get("name")]
    stack_items = panel["project"].get("stack") or []

    # 2. Kind-specific briefing specialization:
    # ----------------------------------------------------
    # A. RESUME: Focus on jumping back into the flow of work (recent activity, immediate unfinished tasks, active blockers)
    if kind == "resume":
        activity = panel["resume"].get("last_activity")
        if activity:
            known.append({"title": "Most recent activity", "grounded": True, "text": f"{activity.get('title')} ({activity.get('at')})", "page": None, "sources": [], "status": "observed"})
        if tasks:
            known.append({"title": "Unfinished work & immediate tasks", "grounded": True, "text": " ".join(tasks[:4]), "page": "tasks", "sources": [], "status": "stored"})
        else:
            missing.append("Unfinished work")
        if decisions:
            known.append({"title": "Recent architectural decisions", "grounded": True, "text": " ".join(decisions[:3]), "page": "decisions", "sources": [], "status": "stored"})
        if problems:
            known.append({"title": "Recorded problems & blockers", "grounded": True, "text": "; ".join(problems[:4]), "page": None, "sources": [], "status": "stored"})
        if stack_items:
            known.append({"title": "Active technologies", "grounded": True, "text": ", ".join(item["name"] for item in stack_items[:8]), "page": None, "sources": [], "status": "observed"})

    # ----------------------------------------------------
    # B. HANDOVER: Comprehensive delivery package for another developer/agent (architecture, verified features, roadmap progress, technical rationale, open work)
    elif kind == "handover":
        if architecture:
            known.append({"title": "System architecture", "grounded": True, "text": architecture["excerpt"], "page": architecture["path"], "sources": [], "status": "observed"})
        if features:
            known.append({"title": "Implemented features & capabilities", "grounded": True, "text": ", ".join(features), "page": "features", "sources": [], "status": "observed"})
        if decisions:
            known.append({"title": "Key technical decisions & rationale", "grounded": True, "text": " ".join(decisions), "page": "decisions", "sources": [], "status": "stored"})
        if tasks:
            known.append({"title": "Outstanding handover tasks", "grounded": True, "text": " ".join(tasks[:5]), "page": "tasks", "sources": [], "status": "stored"})
        if stack_items:
            known.append({"title": "Technology stack & dependencies", "grounded": True, "text": ", ".join(item["name"] for item in stack_items), "page": "dependencies", "sources": [], "status": "observed"})
        if imports:
            known.append({"title": "Observed repository connections", "grounded": True, "text": "; ".join(imports) + ". Syntactic module relationships observed across the repository.", "page": "architecture-connections", "sources": [], "status": "observed"})
        if problems:
            known.append({"title": "Known issues & edge cases", "grounded": True, "text": "; ".join(problems[:4]), "page": "issues", "sources": [], "status": "stored"})

    # ----------------------------------------------------
    # C. ONBOARD: Orientation guide for a new contributor (getting started, structure, stack, conventions, first steps)
    elif kind == "onboard":
        if stack_items:
            known.append({"title": "Technology stack & prerequisites", "grounded": True, "text": ", ".join(item["name"] for item in stack_items), "page": "dependencies", "sources": [], "status": "observed"})
        if architecture:
            known.append({"title": "Architecture & repository structure", "grounded": True, "text": architecture["excerpt"], "page": architecture["path"], "sources": [], "status": "observed"})
        if decisions:
            known.append({"title": "Established conventions & core decisions", "grounded": True, "text": " ".join(decisions[:3]), "page": "decisions", "sources": [], "status": "stored"})
        if features:
            known.append({"title": "Existing capabilities overview", "grounded": True, "text": ", ".join(features[:10]), "page": "features", "sources": [], "status": "observed"})
        if tasks:
            known.append({"title": "Where to start & open work", "grounded": True, "text": " ".join(tasks[:3]), "page": "tasks", "sources": [], "status": "stored"})

    if missing:
        known.append({"title": "Not yet documented", "grounded": False, "text": ", ".join(missing) + ".", "page": None, "sources": [], "status": "unknown"})
    return known


def _structure(store: SharedMemoryStore, root: str) -> dict[str, Any]:
    try:
        from .graph import structure

        return structure(store, root)
    except Exception:
        return {"files": [], "modules": [], "commits": [], "features": [], "imports": [], "git": False}


def _sync_error(store: SharedMemoryStore, project: str) -> dict[str, Any] | None:
    from .history import latest_sync_error

    return latest_sync_error(store, project)


def _activity_status(latest: dict[str, Any] | None) -> dict[str, str]:
    if latest is None:
        return {"label": "no captured activity", "basis": "no meaningful stored events or decision memories"}
    return {"label": "activity recorded", "basis": f"latest meaningful record at {latest['at']}"}


def _event_title(normalized: dict[str, Any]) -> str:
    kind = normalized["kind"]
    if kind == "git":
        return normalized.get("commit_subject") or "Git activity recorded"
    if kind == "test_result":
        outcome = "passed" if normalized.get("success") is True else "failed" if normalized.get("success") is False else "ran"
        return f"Tests {outcome}"
    if kind == "error":
        return "Failure observed"
    return kind


def _page_for_kind(kind: str) -> str | None:
    return {"git": "implementation", "test_result": "issues", "error": "issues"}.get(kind)


def _briefing_markdown(kind: str, sections: list[dict[str, Any]]) -> str:
    title = {"resume": "Resume briefing", "handover": "Project handover", "onboard": "Contributor onboarding"}[kind]
    lines = [f"# {title}", "", "Known information comes first. Missing topics are listed once.", ""]
    for section in sections:
        lines.append(f"## {section['title']}")
        lines.append("")
        lines.append(section["text"])
        if section.get("page"):
            lines.append("")
            lines.append(f"Source page: {section['page']}.")
        lines.append("")
    return "\n".join(lines).strip() + "\n"


def pending_reviews(store: SharedMemoryStore, root: str, filter_status: str = "proposed") -> dict[str, Any]:
    """List all AI-proposed or historical knowledge pages and memories with status filtering."""
    ensure_schema(store)
    project = store.project(root)

    # Calculate status counts across memories and content pages
    clean_cat_sql = """category NOT IN ('evidence', 'experiments', 'concepts', 'dependencies', 'documentation', 'people')
    AND slug NOT LIKE 'topic-%' AND slug NOT LIKE 'file-%' AND slug NOT LIKE 'concept-%'
    AND slug NOT LIKE 'decision-%' AND slug NOT LIKE 'problem-%' AND slug NOT LIKE 'feature-%'
    AND slug NOT IN ('decisions', 'architecture', 'project-understanding', 'tasks', 'implementation', 'overview')"""
    
    # Exclude granular task items from the review center, only surface milestone/phase level proposals
    task_filter_sql = "(type != 'task' OR body LIKE 'Milestone %' OR body LIKE 'Phase %' OR body LIKE '[Phase %' OR body LIKE '[Milestone %')"

    pending_p_count = store.connection.execute(
        f"SELECT COUNT(*) AS n FROM knowledge_pages WHERE project_id=? AND (proposed_body IS NOT NULL OR status='proposed') AND {clean_cat_sql}",
        (project,),
    ).fetchone()["n"]
    pending_m_count = store.connection.execute(
        f"SELECT COUNT(*) AS n FROM shared_memories WHERE project_id=? AND status IN ('proposed', 'under_review') AND type IN ('task', 'decision', 'claim', 'feature', 'issue', 'problem') AND {task_filter_sql}",
        (project,),
    ).fetchone()["n"]
    
    confirmed_p_count = store.connection.execute(
        f"SELECT COUNT(*) AS n FROM knowledge_pages WHERE project_id=? AND status IN ('confirmed', 'accepted') AND {clean_cat_sql}",
        (project,),
    ).fetchone()["n"]
    confirmed_m_count = store.connection.execute(
        f"SELECT COUNT(*) AS n FROM shared_memories WHERE project_id=? AND status IN ('accepted', 'confirmed', 'verified', 'done') AND type IN ('task', 'decision', 'claim', 'feature', 'issue', 'problem') AND {task_filter_sql}",
        (project,),
    ).fetchone()["n"]

    rejected_p_count = store.connection.execute(
        f"SELECT COUNT(*) AS n FROM knowledge_pages WHERE project_id=? AND status='rejected' AND {clean_cat_sql}",
        (project,),
    ).fetchone()["n"]
    rejected_m_count = store.connection.execute(
        f"SELECT COUNT(*) AS n FROM shared_memories WHERE project_id=? AND status='rejected' AND type IN ('task', 'decision', 'claim', 'feature', 'issue', 'problem') AND {task_filter_sql}",
        (project,),
    ).fetchone()["n"]

    counts = {
        "pending": int(pending_p_count + pending_m_count),
        "confirmed": int(confirmed_p_count + confirmed_m_count),
        "rejected": int(rejected_p_count + rejected_m_count),
    }

    # Query for the requested filter
    norm_filter = (filter_status or "proposed").lower()
    if norm_filter in {"confirmed", "accepted"}:
        p_where = f"status IN ('confirmed', 'accepted') AND {clean_cat_sql}"
        m_where = f"status IN ('accepted', 'confirmed', 'verified', 'done') AND type IN ('task', 'decision', 'claim', 'feature', 'issue', 'problem') AND {task_filter_sql}"
    elif norm_filter == "rejected":
        p_where = f"status='rejected' AND {clean_cat_sql}"
        m_where = f"status='rejected' AND type IN ('task', 'decision', 'claim', 'feature', 'issue', 'problem') AND {task_filter_sql}"
    elif norm_filter == "all":
        p_where = clean_cat_sql
        m_where = f"type IN ('task', 'decision', 'claim', 'feature', 'issue', 'problem') AND {task_filter_sql}"
    else:  # proposed
        p_where = f"(proposed_body IS NOT NULL OR status='proposed') AND {clean_cat_sql}"
        m_where = f"status IN ('proposed', 'under_review') AND type IN ('task', 'decision', 'claim', 'feature', 'issue', 'problem') AND {task_filter_sql}"

    page_rows = store.connection.execute(
        f"""SELECT id, slug, category, title, body, proposed_body, status, confidence, updated_at
           FROM knowledge_pages
           WHERE project_id=? AND {p_where}
           ORDER BY updated_at DESC LIMIT 50""",
        (project,),
    ).fetchall()

    pending_pages = []
    for row in page_rows:
        item = dict(row)
        sources = _sources(store, project, item["id"])
        item["sources"] = sources
        item["is_new"] = item["status"] == "proposed" and item["proposed_body"] is None
        pending_pages.append(item)

    memory_rows = store.connection.execute(
        f"""SELECT id, type, status, body, agent, source_ref, confidence, created_at, session_id
           FROM shared_memories
           WHERE project_id=? AND {m_where}
           ORDER BY created_at DESC LIMIT 60""",
        (project,),
    ).fetchall()
    pending_memories = [dict(row) for row in memory_rows]

    return {
        "pending_pages": pending_pages,
        "pending_memories": pending_memories,
        "counts": counts,
        "filter": norm_filter,
        "total": len(pending_pages) + len(pending_memories),
    }


def restore_review(store: SharedMemoryStore, root: str, target_type: str, target_id: str) -> dict[str, Any]:
    """Restore a rejected or confirmed review item back to proposed for reconsideration."""
    ensure_schema(store)
    project = store.project(root)
    if target_type == "page":
        changed = store.connection.execute(
            "UPDATE knowledge_pages SET status='proposed', updated_at=? WHERE (slug=? OR id=?) AND project_id=?",
            (now(), target_id, target_id, project),
        ).rowcount
        store.connection.commit()
        if not changed:
            raise KeyError(f"page {target_id} not found")
        return {"slug": target_id, "status": "proposed"}
    elif target_type in {"memory", "task", "decision", "claim", "feature", "issue", "problem"}:
        changed = store.connection.execute(
            "UPDATE shared_memories SET status='proposed', updated_at=? WHERE id=? AND project_id=?",
            (now(), target_id, project),
        ).rowcount
        store.connection.commit()
        if not changed:
            raise KeyError(f"memory {target_id} not found")
        return {"id": target_id, "status": "proposed"}
    raise ValueError(f"unsupported target_type: {target_type}")


def confirm_review(store: SharedMemoryStore, root: str, target_type: str, target_id: str) -> dict[str, Any]:
    """Confirm an AI-proposed update (two-step verification step 2)."""
    ensure_schema(store)
    project = store.project(root)
    if target_type == "page":
        return accept_proposal(store, root, target_id)
    elif target_type in {"memory", "task", "decision", "claim", "feature", "issue", "problem"}:
        row = store.connection.execute(
            "SELECT body FROM shared_memories WHERE id=? AND project_id=?",
            (target_id, project),
        ).fetchone()
        clean_b = None
        if row and row["body"]:
            clean_b = re.sub(r"\s*[\(\[]pending approval[\)\]]", "", row["body"], flags=re.I).strip()

        if clean_b and clean_b != row["body"]:
            changed = store.connection.execute(
                "UPDATE shared_memories SET status='accepted', body=?, updated_at=? WHERE id=? AND project_id=?",
                (clean_b, now(), target_id, project),
            ).rowcount
        else:
            changed = store.connection.execute(
                "UPDATE shared_memories SET status='accepted', updated_at=? WHERE id=? AND project_id=?",
                (now(), target_id, project),
            ).rowcount
        store.connection.commit()
        if not changed:
            raise KeyError(f"memory {target_id} not found")
        return {"id": target_id, "status": "accepted"}
    raise ValueError(f"unsupported target_type: {target_type}")


def reject_review(store: SharedMemoryStore, root: str, target_type: str, target_id: str) -> dict[str, Any]:
    """Reject an AI-proposed update."""
    ensure_schema(store)
    project = store.project(root)
    if target_type == "page":
        page = _page_row(store, project, target_id)
        if not page:
            raise KeyError("page not found")
        if page["proposed_body"]:
            store.connection.execute(
                "UPDATE knowledge_pages SET proposed_body=NULL, updated_at=? WHERE id=?",
                (now(), page["id"]),
            )
        else:
            store.connection.execute(
                "UPDATE knowledge_pages SET status='rejected', updated_at=? WHERE id=?",
                (now(), page["id"]),
            )
        store.connection.commit()
        return {"slug": target_id, "status": "rejected"}
    elif target_type in {"memory", "task", "decision", "claim", "feature", "issue", "problem"}:
        changed = store.connection.execute(
            "UPDATE shared_memories SET status='rejected', updated_at=? WHERE id=? AND project_id=?",
            (now(), target_id, project),
        )
        store.connection.commit()
        if not changed:
            raise KeyError(f"memory {target_id} not found")
        return {"id": target_id, "status": "rejected"}
    raise ValueError(f"unsupported target_type: {target_type}")


def add_task(store: SharedMemoryStore, root: str, body: str, status: str = "accepted") -> dict[str, Any]:
    """Add a task directly to project memory."""
    ensure_schema(store)
    text = body.strip()
    if not text:
        raise ValueError("task body is required")
    return store.record(
        root,
        {
            "type": "task",
            "body": text,
            "agent": "developer",
            "status": status,
            "confidence": 1.0,
        },
        human=True,
    )


def update_task_status(store: SharedMemoryStore, root: str, task_id: str, status: str) -> dict[str, Any]:
    """Update a task's status (accepted, in_progress, done, verified, etc.)."""
    ensure_schema(store)
    project = store.project(root)
    valid_statuses = {"proposed", "under_review", "accepted", "in_progress", "done", "implemented", "verified", "closed"}
    clean_status = status.strip().lower()
    if clean_status not in valid_statuses:
        raise ValueError(f"invalid task status: {status}")
    changed = store.connection.execute(
        "UPDATE shared_memories SET status=?, updated_at=? WHERE id=? AND project_id=?",
        (clean_status, now(), task_id, project),
    ).rowcount
    store.connection.commit()
    if not changed:
        raise KeyError(f"task {task_id} not found")
    return {"id": task_id, "status": clean_status}


def update_feature_status(
    store: SharedMemoryStore, root: str, feature_name: str, status: str, note: str = ""
) -> dict[str, Any]:
    """Manually mark a feature as implemented, verified, or planned from the UI."""
    ensure_schema(store)
    project = store.project(root)
    clean_name = feature_name.strip()
    status_clean = "implemented" if status in {"implemented", "verified", "done"} else "proposed"

    # 1. Update any existing feature observations or tasks matching this name
    updated = store.connection.execute(
        """UPDATE shared_memories
           SET status=?, updated_at=?
           WHERE project_id=? AND (body LIKE ? OR body LIKE ?)""",
        (status_clean, now(), project, f"Feature: {clean_name}%", f"feature: {clean_name}%"),
    ).rowcount

    # 2. Record manual testing evidence memory so the state persists permanently
    body_text = (
        f"Feature '{clean_name}' manually tested and marked as {status_clean}."
        if not note
        else f"Feature '{clean_name}' marked as {status_clean}: {note}"
    )
    store.record(
        root,
        {
            "type": "evidence" if status_clean == "implemented" else "observation",
            "body": body_text,
            "status": status_clean,
            "agent": "developer-ui",
            "source_ref": "manual-testing",
            "confidence": 1.0,
        },
        human=True,
    )
    store.connection.commit()
    return {"name": clean_name, "status": status_clean}


def add_decision(store: SharedMemoryStore, root: str, body: str, rationale: str = "") -> dict[str, Any]:
    """Add or enrich an architectural decision in project memory."""
    ensure_schema(store)
    text = body.strip()
    if not text:
        raise ValueError("decision text is required")
    if rationale.strip():
        full_text = f"{text} because {rationale.strip()}"
    else:
        full_text = text
    return store.record(
        root,
        {
            "type": "decision",
            "body": full_text,
            "agent": "developer",
            "status": "accepted",
            "confidence": 1.0,
        },
        human=True,
    )

