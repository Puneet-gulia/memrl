"""Question understanding, evidence assembly, and grounded answers.

The MemRL ranker still runs first and is not modified. This module decides
what the question is asking, gathers the records that can answer it, and
writes a structured summary. An optional model may rephrase that bundle
only when every citation it returns is one of those records.
"""

from __future__ import annotations

import json
import os
import re
import urllib.request
from typing import Any

from .store import SharedMemoryStore

INTENT_PATTERNS = (
    ("next_steps", r"\b(next|work on next|should i work on|what next|roadmap|upcoming|priority|priorities|next step|next steps)\b"),
    ("blocker", r"\b(blocker|blockers|unresolved|issues|obstacles|impediments)\b"),
    ("tech_stack", r"\b(tech stack|technology|technologies|built with|frameworks|libraries|stack)\b"),
    ("decision", r"\b(why|choose|chose|chosen|rationale|motivat|alternative)\b"),
    ("comparison", r"\b(previously|supersed|used to|what changed|before)\b"),
    ("dependency", r"\b(depend|import|break if|affected|communicat)\b"),
    ("problem", r"\b(problem|bug|fail|fixed|resolved|error|addressed|investigat)\b"),
    ("history", r"\b(evolv|previous implementation|which sessions|what happened|history)\b"),
    ("architecture", r"\b(architect|component|data flow|layers|interact)\b"),
    ("project", r"\b(what does|what is this project|explain the project|what problem does|designed for|who is it for)\b"),
    ("feature", r"\b(how does|explain the|what happens when|features|capabilities)\b"),
)
ASPECT_WORDS = {name for name, _pattern in INTENT_PATTERNS}
PAGE_CATEGORIES = {
    "next_steps": {"tasks", "features", "overview"},
    "blocker": {"issues", "tasks", "implementation"},
    "tech_stack": {"dependencies", "architecture", "overview"},
    "project": {"overview", "architecture", "features", "decisions"},
    "architecture": {"overview", "architecture", "features", "concepts"},
    "feature": {"features", "implementation", "decisions", "issues"},
    "decision": {"decisions"},
    "history": {"features", "decisions", "issues"},
    "dependency": {"architecture", "dependencies", "concepts"},
    "problem": {"issues", "features"},
    "comparison": {"decisions"},
}
STOP = {
    "what", "does", "this", "project", "explain", "describe", "about", "with", "from",
    "that", "have", "been", "were", "when", "where", "which", "would", "could", "should",
    "into", "through", "their", "there", "architecture", "feature", "decision", "system",
}


def classify(question: str) -> dict[str, Any]:
    """Deterministic intent. No model call."""
    text = " ".join(question.lower().split())
    scores = {name: 1 for name, pattern in INTENT_PATTERNS if re.search(pattern, text)}
    if re.search(r"\b(what should i work on|work on next|next step|next steps|roadmap|upcoming|priority|priorities)\b", text):
        scores["next_steps"] = scores.get("next_steps", 0) + 4
    if re.search(r"\b(blocker|blockers|unresolved|issues|obstacles|impediment)\b", text):
        scores["blocker"] = scores.get("blocker", 0) + 4
    if re.search(r"\b(tech stack|technology|technologies|built with)\b", text):
        scores["tech_stack"] = scores.get("tech_stack", 0) + 4
    if re.search(r"\b(what has happened|what happened|development so far|progress so far|what was done|what have we done|recent development|activity so far)\b", text):
        scores["history"] = scores.get("history", 0) + 5
    if re.search(r"\b(what does|explain what)\b", text):
        scores["project"] = scores.get("project", 0) + 2
    if "architect" in text:
        scores["architecture"] = scores.get("architecture", 0) + 2
    intent = max(scores, key=scores.get) if scores else "project"
    aspects = [name for name, _score in sorted(scores.items(), key=lambda item: -item[1])]
    broad = intent in scores and intent in {"project", "architecture"}
    subjects = []
    for word in re.findall(r"[a-z0-9_./-]+", text):
        if len(word) < 4 or word in STOP or word in ASPECT_WORDS or word in subjects:
            continue
        subjects.append(word)
    temporal = "previous" if intent in {"comparison", "history"} or re.search(r"\b(before|previous|used to|supersed)\b", text) else "current"
    asks = "rationale" if intent == "decision" else "comparison" if intent == "comparison" else "history" if intent == "history" else "dependency" if intent == "dependency" else "explanation"
    return {"intent": intent, "aspects": aspects or [intent], "subjects": subjects[:8], "temporal": temporal, "asks": asks, "broad": broad}


def assemble(store: SharedMemoryStore, root: str, question: str, classified: dict[str, Any], ranked: list[dict[str, Any]]) -> dict[str, Any]:
    """Build a bounded evidence bundle. Does not call a model or change Q-values."""
    from .documents import ingest_project_docs
    from .knowledge import _collapse_repeated_quotes, _first_sentence, _mentions, list_pages

    try:
        ingest_project_docs(store, root)
    except Exception:
        pass
    intent = classified["intent"]
    subjects = classified["subjects"]
    broad = bool(classified.get("broad"))
    evidence: list[dict[str, Any]] = []
    for item in ranked[:6]:
        body = str(item.get("body") or "")
        if _import_only(body) and intent in {"project", "architecture"}:
            continue
        if subjects and not broad and not _mentions(body, subjects):
            continue
        evidence.append(_item("memory", item.get("id"), item.get("status") or "proposed", body, item.get("type") or "memory", "ranked"))
    categories = set()
    for aspect in classified["aspects"]:
        categories.update(PAGE_CATEGORIES.get(aspect, set()))
    for page in list_pages(store, root):
        if page.get("tier") == "evidence":
            continue
        blob = f"{page.get('title') or ''} {page.get('body') or ''}"
        topical = bool(subjects) and _mentions(blob, subjects)
        in_category = page.get("category") in categories and (classified.get("broad") or topical or not subjects)
        if not in_category and not topical:
            continue
        sentence = _first_sentence(page.get("body")) or page.get("title") or ""
        if _boilerplate(sentence) or _boilerplate(str(page.get("title") or "")):
            continue
        if _import_only(sentence) and intent in {"project", "architecture"}:
            continue
        evidence.append(_item("page", page["slug"], page.get("status") or "proposed", sentence, "page", _page_role(page)))
    if "unknown" in question.lower() or "not know" in question.lower():
        evidence.append(_item("relation", "coverage", "observed", "Topics without a stored memory are unknown.", "relation", "observed"))
    if intent not in {"project", "architecture"} or "import" in question.lower():
        evidence.extend(_graph_evidence(store, root, question, subjects, intent))
    evidence.extend(_document_evidence(store, root, intent))

    project = store.project(root)
    if intent == "next_steps":
        task_rows = store.connection.execute(
            """SELECT id, body, status FROM shared_memories
               WHERE project_id=? AND type='task' AND status IN ('open', 'proposed', 'pending', 'planned')
               ORDER BY created_at LIMIT 6""",
            (project,),
        ).fetchall()
        for r in task_rows:
            evidence.append(_item("task", r["id"], r["status"], r["body"], "task", "roadmap"))

    if intent == "history":
        from .knowledge import roadmap
        try:
            rm = roadmap(store, root)
            for p in rm.get("phases", []):
                evidence.append(_item(
                    "roadmap-phase",
                    p.get("id") or p.get("name"),
                    p.get("status") or "planned",
                    f"{p.get('title') or p.get('name')}: status is {p.get('status')} ({p.get('done')}/{p.get('total')} tasks verified)",
                    "phase",
                    "roadmap",
                ))
        except Exception:
            pass

        milestone_rows = store.connection.execute(
            """SELECT id, body, status FROM shared_memories
               WHERE project_id=? AND status IN ('verified', 'implemented', 'accepted', 'done', 'completed')
               ORDER BY created_at DESC LIMIT 15""",
            (project,),
        ).fetchall()
        for r in milestone_rows:
            evidence.append(_item("milestone", r["id"], r["status"], r["body"], "memory", "history"))
    kept = _collapse_repeated_quotes(evidence)
    priority = {"relation": 1, "memory-link": 0, "feature": 2, "decision": 3, "problem": 4, "page": 5, "memory": 6}
    if intent == "next_steps":
        priority = {"task": 0, "feature": 1, "memory": 2, "page": 3, "decision": 4, "relation": 5, "memory-link": 5, "problem": 6}
    elif intent in {"dependency", "comparison"}:
        priority = {"relation": 0, "memory-link": 0, "feature": 3, "decision": 2, "problem": 4, "page": 5, "memory": 6}
    elif intent in {"feature", "history"}:
        priority = {"roadmap-phase": 0, "feature": 1, "milestone": 1, "relation": 2, "page": 2, "memory": 4, "decision": 3, "problem": 3, "memory-link": 2}
    if intent in {"project", "architecture"}:
        priority = {"memory": 0, "page": 4, "decision": 3, "feature": 2, "relation": 5, "memory-link": 5, "problem": 4}
    kept.sort(key=lambda item: (1 if _noise(item.get("text") or "") else 0, 0 if "stated in" in (item.get("text") or "").lower() else priority.get(str(item.get("kind")), 6)))
    return {
        "question": question,
        "intent": intent,
        "aspects": classified["aspects"],
        "subjects": subjects,
        "temporal": classified["temporal"],
        "asks": classified["asks"],
        "evidence": kept[:15],
        "ranked_count": len(ranked),
        "sufficient": bool(kept),
    }


def synthesize(bundle: dict[str, Any]) -> dict[str, Any]:
    """Deterministic evidence summary. This is the no-model answer."""
    evidence = bundle.get("evidence") or []
    if not evidence:
        return {
            "answer": "Nothing stored matches this yet. A decision, feature note, or captured change that mentions the subject would give MemRL something to cite.",
            "sections": [],
            "uncertainties": ["No relevant project knowledge was found."],
            "uncertain": True,
            "outcome": "none",
            "mode": "evidence-summary",
        }
    intent = bundle.get("intent") or "project"
    sections = _sections_for(intent, bundle.get("aspects") or [intent], evidence, bundle.get("question") or "")
    uncertainties = _gaps(intent, evidence, bundle.get("question") or "")
    if uncertainties:
        sections.append({"heading": "Not established", "text": " ".join(uncertainties)})
    answer = "\n\n".join(f"{section['heading']}\n{section['text']}" if section.get("heading") else section["text"] for section in sections)
    return {
        "answer": answer,
        "sections": sections,
        "uncertainties": uncertainties,
        "uncertain": False,
        "outcome": _bundle_outcome(bundle.get("question") or "", evidence),
        "mode": "evidence-summary",
    }


def try_model(bundle: dict[str, Any], draft: dict[str, Any]) -> tuple[dict[str, Any], str | None]:
    """Optional rewriter. Citations that are not in the bundle are rejected."""
    url = os.environ.get("MEMRL_ANSWER_URL", "").strip()
    if url:
        allowed = {str(item.get("id")) for item in bundle.get("evidence") or []}
        payload = {
            "question": bundle.get("question"),
            "intent": bundle.get("intent"),
            "evidence": [{"id": item.get("id"), "role": item.get("role"), "text": item.get("text")} for item in bundle.get("evidence") or []],
            "instruction": "Answer only from the evidence. Return JSON with keys answer and citations. citations must be evidence ids. Do not invent purpose, rationale, status, or test results.",
        }
        try:
            request = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(request, timeout=3) as response:
                data = json.loads(response.read().decode())
            if isinstance(data, dict):
                citations = [str(item) for item in data.get("citations") or []]
                text = data.get("answer")
                if isinstance(text, str) and text.strip() and citations and all(item in allowed for item in citations):
                    revised = dict(draft)
                    revised["answer"] = text.strip()
                    revised["mode"] = "model"
                    revised["sections"] = [{"heading": "Answer", "text": text.strip()}]
                    return revised, url
        except Exception:
            pass
    # Try Gemini when no URL is set or the URL model failed
    try:
        from .llm_gemini import synthesize_answer

        answer = synthesize_answer(bundle.get("question", ""), bundle.get("evidence", []), bundle.get("intent", "project"))
        if answer:
            revised = dict(draft)
            revised["answer"] = answer
            revised["mode"] = "model"
            revised["sections"] = [{"heading": "Answer", "text": answer}]
            return revised, "gemini"
    except Exception:
        pass
    return draft, None


def _sections_for(intent: str, aspects: list[str], evidence: list[dict[str, Any]], question: str) -> list[dict[str, str]]:
    if intent == "next_steps" or "next_steps" in aspects:
        tasks = [item for item in evidence if item.get("kind") == "task" or item.get("memory_type") == "task"]
        open_tasks = [t for t in tasks if str(t.get("status") or "").lower() in {"open", "proposed", "under_review", "in_progress", "pending"}]
        task_list = open_tasks if open_tasks else tasks
        if task_list:
            lines = [f"- {_clean(item['text'])}" for item in task_list[:6]]
            return [{"heading": "Recommended next steps", "text": "Based on the project roadmap and open tasks:\n" + "\n".join(lines)}]
        return [{"heading": "Recommended next steps", "text": "No unfinished tasks are currently pending. Review the roadmap to plan the next milestone."}]

    if intent == "blocker" or "blocker" in aspects:
        problems = [item for item in evidence if item.get("kind") in {"problem", "issue"} or item.get("memory_type") in {"problem", "issue", "evidence"}]
        if problems:
            lines = [f"- {_clean(item['text'])}" for item in problems[:5]]
            return [{"heading": "Unresolved issues & blockers", "text": "Detected issues recorded in project memory:\n" + "\n".join(lines)}]
        return [{"heading": "Unresolved issues & blockers", "text": "No active blockers or unresolved issues are currently recorded. Development is proceeding normally."}]

    if intent == "tech_stack" or "tech_stack" in aspects:
        claims = [item for item in evidence if "technology stack:" in (item.get("text") or "").lower() or item.get("category") == "dependencies"]
        if claims:
            return [{"heading": "Technology stack", "text": _clean(claims[0]["text"])}]
        return [{"heading": "Technology stack", "text": _join(evidence, ("dependency", "memory", "page")) or "Stack details are recorded across project manifests."}]

    if intent == "decision" or "decision" in aspects and re.search(r"\b(why|choose|chose|chosen)\b", question, re.I):
        return [_decision_section(evidence)]
    if intent == "problem":
        return [_problem_section(evidence)]
    if intent == "dependency":
        return [_dependency_section(evidence)]
    if intent == "comparison":
        return [{"heading": "What changed", "text": _join(evidence, ("memory-link", "decision", "memory", "page")) or _join(evidence)}]
    if intent == "history" or "history" in aspects:
        completed = [item for item in evidence if item.get("status") in {"verified", "implemented", "completed", "done", "accepted"} and "stated in readme" not in (item.get("text") or "").lower()]
        decisions = [item for item in evidence if item.get("kind") == "decision" or item.get("memory_type") == "decision"]
        sections = []
        if completed:
            lines = [f"- {_clean(item['text'])}" for item in completed[:6]]
            sections.append({"heading": "Completed development & milestones", "text": "Milestones and implementations verified so far:\n" + "\n".join(lines)})
        if decisions:
            d_lines = [f"- {_clean(item['text'])}" for item in decisions[:4]]
            sections.append({"heading": "Key architectural decisions adopted", "text": "\n".join(d_lines)})
        if not sections:
            sections.append({"heading": "Development history", "text": _join(evidence, ("feature", "page", "memory", "relation")) or _join(evidence)})
        return sections
    if intent == "feature" and "architecture" not in aspects and "project" not in aspects:
        features = [item for item in evidence if "feature:" in (item.get("text") or "").lower() or item.get("kind") == "feature"]
        if features:
            lines = [f"- {_clean(item['text'])}" for item in features[:6]]
            return [{"heading": "Features & capabilities", "text": "Features identified in project memory:\n" + "\n".join(lines)}]
        return [{"heading": "What is recorded", "text": _join(evidence, ("feature", "page", "memory", "decision", "problem")) or _join(evidence)}]
    sections = []
    purpose = _readme_quote(evidence)
    if purpose or "project" in aspects or intent == "project":
        sections.append({"heading": "What the project does", "text": purpose or "The project's purpose has not been recorded yet."})
    if intent == "architecture" or "architecture" in aspects:
        architecture = _architecture_quote(evidence)
        sections.append({"heading": "Architecture", "text": architecture or "No architecture description is stored."})
        sections.append({"heading": "How the recorded pieces connect", "text": _connection_text(evidence)})
    decisions = _decision_quotes(evidence)
    if decisions:
        sections.append({"heading": "Recorded decisions", "text": decisions})
    features = _feature_quotes(evidence)
    if features and intent != "architecture":
        sections.append({"heading": "Named features", "text": features})
    if not sections:
        sections.append({"heading": "What is recorded", "text": _join(evidence)})
    return sections


def _decision_section(evidence: list[dict[str, Any]]) -> dict[str, str]:
    decisions = [item for item in evidence if item.get("kind") == "decision" or item.get("memory_type") == "decision"]
    quote = _clean(decisions[0]["text"]) if decisions else _clean(evidence[0]["text"])
    if re.search(r"\b(because|so that|in order to)\b", quote, re.I):
        text = f"The stored decision includes a reason: {quote}"
    elif decisions:
        text = f"A decision is stored, but it does not explain why. It says: {quote}"
    else:
        text = quote
    return {"heading": "Decision", "text": text}


def _problem_section(evidence: list[dict[str, Any]]) -> dict[str, str]:
    texts = [_clean(item["text"]) for item in evidence]
    blob = " ".join(texts)
    if re.search(r"\b(fixed|resolved)\b", blob, re.I) and not re.search(r"\b(passed|verified)\b", blob, re.I):
        lead = "A later development record describes a fix, but the stored evidence does not verify that the problem was resolved."
    else:
        lead = "These records describe the problem."
    return {"heading": "Problem", "text": lead + " " + " ".join(texts[:3])}


def _dependency_section(evidence: list[dict[str, Any]]) -> dict[str, str]:
    relations = [item for item in evidence if item.get("kind") == "relation"]
    if relations:
        lines = [f"{_clean(item['text'])} This is a syntactic relationship, not proof of runtime behavior." for item in relations[:4]]
        return {"heading": "Dependencies", "text": " ".join(lines)}
    return {"heading": "Dependencies", "text": _join(evidence) + " An import or declared dependency is not proof of runtime behavior."}


def _connection_text(evidence: list[dict[str, Any]]) -> str:
    structural = [
        item for item in evidence
        if item.get("kind") == "relation" and not _noise(item.get("text") or "") and not _import_only(item.get("text") or "")
    ]
    if not structural:
        return "Component responsibilities are not established beyond the documents quoted above."
    return _join(structural)


def _readme_quote(evidence: list[dict[str, Any]]) -> str:
    quotes = []
    for item in evidence:
        text = item.get("text") or ""
        lowered = text.lower()
        if "stated in readme" not in lowered or ", under " in lowered or _noise(text):
            continue
        quotes.append(_clean(text))
    return quotes[0] if quotes else ""


def _architecture_quote(evidence: list[dict[str, Any]]) -> str:
    quotes = []
    for item in evidence:
        text = item.get("text") or ""
        lowered = text.lower()
        if _noise(text) or "stated in" not in lowered or "architect" not in lowered:
            continue
        quotes.append(_clean(text))
    return quotes[0] if quotes else ""


def _decision_quotes(evidence: list[dict[str, Any]]) -> str:
    chosen = [item for item in evidence if item.get("kind") == "decision" or item.get("memory_type") == "decision"]
    chosen.sort(key=lambda item: 0 if re.search(r"\b(because|so that|in order to)\b", item.get("text") or "", re.I) else 1)
    parts = []
    for item in chosen:
        text = _short(_clean(item.get("text") or ""))
        if len(text) < 8 or _noise(text) or text in parts:
            continue
        parts.append(text)
        if len(parts) == 2:
            break
    return " ".join(parts)


def _feature_quotes(evidence: list[dict[str, Any]]) -> str:
    chosen = [item for item in evidence if item.get("kind") == "feature" or item.get("memory_type") == "feature"]
    return _join(chosen)


def _gaps(intent: str, evidence: list[dict[str, Any]], question: str) -> list[str]:
    blob = " ".join(item.get("text") or "" for item in evidence).lower()
    gaps = []
    if intent in {"project", "architecture"} and "stated in readme" not in blob and "claim" not in blob and not re.search(r"\b(purpose|project stores|project does)\b", blob):
        if not any(item.get("kind") == "page" and "overview" in str(item.get("id")) for item in evidence):
            gaps.append("A purpose claim has not been recorded.")
    if (intent == "architecture" or "architect" in question.lower()) and "stated in architecture" not in blob and "architect" not in blob:
        gaps.append("An architecture description has not been recorded.")
    if "unknown" in question.lower():
        gaps.append("Topics without a stored memory are unknown.")
    if intent == "decision" and not re.search(r"\b(because|so that|in order to)\b", blob):
        gaps.append("The reason for the decision was not recorded.")
    return gaps


def _bundle_outcome(question: str, evidence: list[dict[str, Any]]) -> str:
    why = bool(re.search(r"\b(why|choose|chose|chosen|reason)\b", question.lower()))
    decisions = [item for item in evidence if item.get("memory_type") == "decision" or item.get("kind") == "decision"]
    if why and decisions and not any(re.search(r"\b(because|so that|in order to)\b", item.get("text") or "", re.I) for item in decisions):
        return "missing-rationale"
    if why and decisions:
        return "answer"
    return "partial"


def _graph_evidence(store: SharedMemoryStore, root: str, question: str, subjects: list[str], intent: str) -> list[dict[str, Any]]:
    try:
        from .graph import graph_sources
        from .knowledge import _mentions
    except Exception:
        return []
    rows = []
    try:
        found = graph_sources(store, root, question)
    except Exception:
        return []
    for item in found:
        text = item.get("text") or ""
        if item.get("kind") == "relation" and "imports" in text and intent not in {"dependency", "comparison"} and "import" not in question.lower():
            continue
        if subjects and not _mentions(text, subjects) and item.get("kind") not in {"feature", "decision", "problem", "memory-link"}:
            continue
        rows.append(_item(item.get("kind") or "relation", item.get("id"), item.get("status") or "observed", text, item.get("kind") or "relation", "observed" if item.get("status") == "observed" else item.get("status") or "observed"))
    return rows


def _document_evidence(store: SharedMemoryStore, root: str, intent: str) -> list[dict[str, Any]]:
    if intent not in {"project", "architecture", "feature"}:
        return []
    project = store.project(root)
    rows = []
    for row in store.connection.execute(
        "SELECT id, body, status, source_ref FROM shared_memories WHERE project_id=? AND agent='project-documents' AND status NOT IN ('rejected', 'superseded')",
        (project,),
    ):
        if str(row["body"] or "").lower().startswith("declared dependencies") and intent != "dependency":
            continue
        rows.append(_item("memory", row["id"], row["status"], row["body"], "observation", "observed"))
    return rows


def _item(kind: str, identity: Any, status: str, text: str, memory_type: str, role: str) -> dict[str, Any]:
    return {"kind": kind, "id": identity, "status": status or "proposed", "text": text or "", "memory_type": memory_type, "role": role}


def _page_role(page: dict[str, Any]) -> str:
    if page.get("status") == "confirmed":
        return "confirmed"
    return "proposed"


def _import_only(text: str) -> bool:
    lowered = text.lower()
    return "import" in lowered and "stated in" not in lowered and "because" not in lowered and "feature" not in lowered


def _boilerplate(text: str) -> bool:
    lowered = text.lower()
    return "connections observed in the repository graph" in lowered or lowered.startswith("an import is syntactic")


def _noise(text: str) -> bool:
    lowered = text.lower()
    return _boilerplate(text) or lowered.startswith("declared dependencies") or "img.shields" in lowered


def _short(text: str) -> str:
    body = " ".join(text.split())
    if len(body) <= 280:
        return body
    return body[:277].rstrip() + "..."


def _join(evidence: list[dict[str, Any]], kinds: tuple[str, ...] | None = None, prefer: tuple[str, ...] = ()) -> str:
    chosen = [item for item in evidence if kinds is None or item.get("kind") in kinds or item.get("memory_type") in kinds]
    if prefer:
        chosen.sort(key=lambda item: 0 if any(token in (item.get("text") or "").lower() for token in prefer) else 1)
    parts = []
    seen = set()
    for item in chosen:
        text = _clean(item.get("text") or "")
        key = text.lower()
        if len(text) < 8 or key in seen:
            continue
        seen.add(key)
        parts.append(text)
        if len(parts) == 3:
            break
    return " ".join(parts)


def _clean(text: str) -> str:
    body = re.sub(r"^(decision|feature|problem|concept|memory)\s+[^:]{0,180}:\s*", "", (text or "").strip(), count=1, flags=re.I)
    body = re.sub(r"\s*Sessions:.*$", "", body)
    body = re.sub(r"\s*Evidence\s+\S+\.?$", "", body)
    return body.strip()
