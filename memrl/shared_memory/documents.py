"""Quote a few project documents when a repository is opened.

These memories are observed wording from files. They do not replace a claim
or a decision someone recorded later.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .store import SharedMemoryStore, now

READMES = ("README.md", "README.rst", "README.txt", "README")
ARCHITECTURES = ("ARCHITECTURE.md", "architecture.md", "docs/architecture.md", "docs/ARCHITECTURE.md")
AGENT = "project-documents"


def ingest_project_docs(store: SharedMemoryStore, root: str) -> list[dict[str, str]]:
    """Read the README, one architecture note, and dependency manifests. Idempotent."""
    base = Path(root).expanduser().resolve()
    if not base.is_dir():
        return []
    found: list[dict[str, str]] = []
    readme = _first_file(base, READMES)
    readme_text = _read(readme) if readme else ""
    if readme and readme_text:
        excerpt = _prose_excerpt(readme_text)
        if excerpt:
            found.append(_store_quote(store, root, _relative(base, readme), "readme", f"Stated in {readme.name}: {excerpt}"))
        # Deterministic extraction of decisions, roadmap, features, and stack from README
        _extract_markdown_entities(store, root, readme_text, _relative(base, readme))
    # Optional Gemini blueprint extraction from readme
    if readme_text:
        try:
            from .llm_gemini import extract_blueprint

            result = extract_blueprint(readme_text, root.rstrip("/").split("/")[-1])
            if result:
                if result.get("purpose"):
                    store.record(root, {"type": "claim", "body": result["purpose"], "agent": "gemini-blueprint", "confidence": 0.8})
                for goal in (result.get("goals") or [])[:5]:
                    # Route milestone or phase goals to tasks, keeping claims for true project objectives
                    if re.match(r"^\[?(phase|milestone)\s+\d+", goal, re.I):
                        store.record(root, {"type": "task", "body": goal, "agent": "gemini-blueprint", "confidence": 0.85})
                    else:
                        store.record(root, {"type": "claim", "body": goal, "agent": "gemini-blueprint", "confidence": 0.75})
                for task in (result.get("tasks") or [])[:8]:
                    store.record(root, {"type": "task", "body": task, "agent": "gemini-blueprint", "confidence": 0.7})
                for feature in (result.get("features") or [])[:10]:
                    body = f"Feature: {feature['name']}: {feature.get('description', '')}".strip(": ")
                    store.record(root, {"type": "observation", "body": body, "agent": "gemini-blueprint", "confidence": 0.7})
        except Exception:
            pass
    architecture = _first_file(base, ARCHITECTURES)
    if architecture:
        excerpt = _prose_excerpt(_read(architecture))
        if excerpt:
            relative = _relative(base, architecture)
            found.append(_store_quote(store, root, relative, "architecture", f"Stated in {relative}: {excerpt}"))
    elif readme and readme_text:
        diagram = _architecture_from_readme(readme_text, readme.name)
        if diagram:
            found.append(_store_quote(store, root, f"{_relative(base, readme)}#architecture", "architecture", diagram))
    for relative, names in _manifests(base):
        if names:
            listed = ", ".join(names[:24])
            found.append(_store_quote(store, root, relative, "dependencies", f"Declared dependencies in {relative}: {listed}."))
    return [item for item in found if item]


def _first_file(base: Path, relatives: tuple[str, ...]) -> Path | None:
    for relative in relatives:
        path = _safe(base, relative)
        if path is not None and path.is_file() and path.stat().st_size <= 200_000:
            return path
    return None


def _safe(base: Path, relative: str) -> Path | None:
    root = base if base.is_absolute() else base.resolve()
    path = (root / relative).resolve()
    try:
        path.relative_to(root.resolve())
    except ValueError:
        return None
    return path


def _relative(base: Path, path: Path) -> str:
    try:
        return path.resolve().relative_to(base.resolve()).as_posix()
    except ValueError:
        return path.name


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _prose_excerpt(text: str) -> str:
    blocks = _prose_blocks(text)
    if not blocks:
        return ""
    chosen = next((block for block in blocks if re.search(r"\b(is an|is a)\b", block, re.I)), blocks[0])
    return chosen[:400]


def _architecture_from_readme(text: str, name: str) -> str | None:
    title, body = _section(text, "architect")
    if not body:
        return None
    prose = _prose_excerpt(body)
    if prose:
        return f"Stated in {name}, under {title}: {prose}"[:400]
    labels = _diagram_labels(body)
    if not labels:
        return None
    return f"Stated in {name}, under {title}: the diagram names {'; '.join(labels[:8])}."[:400]


def _extract_markdown_entities(store: SharedMemoryStore, root: str, text: str, source_name: str) -> None:
    if not text:
        return

    # 1. Decisions extraction
    dec_match = re.search(r"##+ (?:[^\n]*?decisions?[^\n]*?)\s*(.*?)(?=\n##+ |\Z)", text, re.DOTALL | re.I)
    if dec_match:
        dec_body = dec_match.group(1)
        items = re.findall(r"(?:^\d+\.|\*|-)\s+\*\*([^*]+)\*\*:\s*(.*?)(?=\n\d+\.|\n\* |\n- |\n\n##+ |\Z)", dec_body, re.DOTALL | re.M)
        for title, desc in items:
            clean_title = title.strip()
            clean_desc = re.sub(r"\s+", " ", desc).strip("- \n\t")
            if clean_title and clean_desc:
                body = f"{clean_title}: {clean_desc}"
                store.record(
                    root,
                    {
                        "type": "decision",
                        "body": body[:500],
                        "agent": "project-documents",
                        "source_ref": f"doc:{source_name}#decisions",
                        "status": "accepted",
                        "confidence": 0.9,
                    },
                    human=True,
                )

    # 2. Roadmap / Tasks & Milestones extraction
    # Scan the entire document line by line so subheadings (###) or diverse sections don't truncate tasks
    lines = text.splitlines()
    current_phase = None
    for line in lines:
        # Check for Phase headings e.g. "### Phase 1: ..." or "## Milestone 1: ..."
        phase_head_m = re.match(r"^#{2,4}\s+(Phase\s+\d+|Milestone\s+\d+):\s*(.+)", line, re.I)
        if phase_head_m:
            current_phase = phase_head_m.group(1).strip()
            p_title = phase_head_m.group(2).strip()
            p_done = "completed" in p_title.lower() or "done" in p_title.lower()
            store.record(
                root,
                {
                    "type": "task",
                    "body": f"{current_phase}: {p_title}",
                    "agent": "project-documents",
                    "source_ref": f"doc:{source_name}#roadmap",
                    "status": "verified" if p_done else "proposed",
                    "confidence": 0.9,
                },
                human=True,
            )
            continue

        # Check for checklist items e.g. "- [x] **Phase 1: ...**" or "  - [x] Workspace initialized"
        check_m = re.match(r"^[ \t]*-\s+\[([ xX])\]\s+(.+)", line)
        if check_m:
            done = check_m.group(1).lower() == "x"
            body = re.sub(r"[*`]", "", check_m.group(2)).strip()
            phase_m = re.match(r"^(Phase\s+\d+|Milestone\s+\d+):\s*([^(\n]+)", body, re.I)
            if phase_m:
                current_phase = phase_m.group(1).strip()
                title = phase_m.group(2).strip()
                status = "verified" if done else "proposed"
                store.record(
                    root,
                    {
                        "type": "task",
                        "body": body[:300],
                        "agent": "project-documents",
                        "source_ref": f"doc:{source_name}#roadmap",
                        "status": status,
                        "confidence": 0.9,
                    },
                    human=True,
                )
            else:
                task_title = body.split("(")[0].strip()
                status = "verified" if done else "open"
                prefix = f"[{current_phase}] " if current_phase else ""
                store.record(
                    root,
                    {
                        "type": "task",
                        "body": f"{prefix}{body}"[:300],
                        "agent": "project-documents",
                        "source_ref": f"doc:{source_name}#roadmap",
                        "status": status,
                        "confidence": 0.85,
                    },
                    human=True,
                )

    # 3. Direct Features extraction
    feat_match = re.search(r"##+ (?:[^\n]*?features?[^\n]*?)\s*(.*?)(?=\n##+ |\Z)", text, re.DOTALL | re.I)
    if feat_match:
        feat_body = feat_match.group(1)
        feat_items = re.findall(r"(?:^\d+\.|\*|-)\s+\*\*([^*]+)\*\*:\s*(.*?)(?=\n\d+\.|\n\* |\n- |\n\n##+ |\Z)", feat_body, re.DOTALL | re.M)
        for name, desc in feat_items:
            clean_name = name.strip()
            clean_desc = re.sub(r"\s+", " ", desc).strip("- \n\t")
            if clean_name and not clean_name.lower().startswith("phase"):
                body = f"Feature: {clean_name}: {clean_desc or clean_name}"
                store.record(
                    root,
                    {
                        "type": "observation",
                        "body": body[:400],
                        "agent": "project-documents",
                        "source_ref": f"doc:{source_name}#features",
                        "status": "implemented",
                        "confidence": 0.85,
                    },
                    human=True,
                )

    # 4. Tech stack extraction
    stack_match = re.search(r"##+ (?:[^\n]*?(?:technology stack|tech stack|technologies|built with)[^\n]*?)\s*(.*?)(?=\n##+ |\Z)", text, re.DOTALL | re.I)
    if stack_match:
        stack_body = stack_match.group(1)
        stack_lines = re.findall(r"-\s+\*\*([^*]+)\*\*:\s*(.+)", stack_body)
        if stack_lines:
            combined = "; ".join(f"{cat.strip()}: {tech.strip()}" for cat, tech in stack_lines)
            body = f"Technology Stack: {combined}"
            store.record(
                root,
                {
                    "type": "claim",
                    "body": body[:500],
                    "agent": "project-documents",
                    "source_ref": f"doc:{source_name}#stack",
                    "status": "accepted",
                    "confidence": 0.9,
                },
                human=True,
            )


def _section(text: str, needle: str) -> tuple[str | None, str]:
    lines = text.splitlines()
    start = None
    title = None
    for index, line in enumerate(lines):
        heading = re.match(r"^#{1,6}\s+(.+?)\s*$", line.strip())
        if heading and needle in heading.group(1).lower():
            start = index + 1
            title = heading.group(1).strip()
            break
    if start is None or title is None:
        return None, ""
    body = []
    for line in lines[start:]:
        if re.match(r"^#{1,6}\s+", line.strip()) or line.strip() in {"---", "***"}:
            break
        body.append(line)
    return title, "\n".join(body)


def _prose_blocks(text: str) -> list[str]:
    blocks: list[list[str]] = []
    current: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if _skip_line(stripped):
            if current:
                blocks.append(current)
                current = []
            continue
        item = re.sub(r"^\d+\.\s+", "", stripped)
        item = re.sub(r"^[-*]\s+", "", item)
        current.append(item)
    if current:
        blocks.append(current)
    prose = []
    for block in blocks:
        excerpt = re.sub(r"\s+", " ", " ".join(block)).strip()
        excerpt = re.sub(r"\*+", "", excerpt)
        if sum(character.isalpha() for character in excerpt) >= 24 and "img.shields.io" not in excerpt and re.search(r"[.?!]", excerpt):
            prose.append(excerpt)
    return prose


def _skip_line(stripped: str) -> bool:
    if not stripped or stripped.startswith("#") or stripped.startswith("```") or stripped.startswith("|"):
        return True
    if stripped in {"---", "***"} or stripped.startswith("[!") or stripped.startswith("!["):
        return True
    if "img.shields.io" in stripped:
        return True
    return sum(character in "│┌┐└┘├┤┬┴┼─▼" for character in stripped) >= 2


def _diagram_labels(text: str) -> list[str]:
    rows: list[list[str]] = []
    for line in text.splitlines():
        if line.strip().startswith("```"):
            continue
        cleaned = re.sub(r"[│┌┐└┘├┤┬┴┼─▼|_]+", " ", line)
        cells = []
        for part in re.split(r"\s{2,}", cleaned):
            label = part.strip(" -")
            letters = sum(character.isalpha() for character in label)
            if not label or "http" in label or (letters < 4 and not label.startswith("(")):
                continue
            cells.append(label)
        if not cells:
            continue
        if rows and all(cell.startswith("(") for cell in cells):
            for index, cell in enumerate(cells):
                if index < len(rows[-1]):
                    rows[-1][index] = f"{rows[-1][index]} {cell}"
            continue
        rows.append(cells)
    labels = []
    for row in rows:
        for label in row:
            if label not in labels:
                labels.append(label)
    return labels


def _manifests(base: Path) -> list[tuple[str, list[str]]]:
    found = []
    package = _safe(base, "package.json")
    if package and package.is_file():
        found.append(("package.json", _package_names(_read(package))))
    project = _safe(base, "pyproject.toml")
    if project and project.is_file():
        found.append(("pyproject.toml", _pyproject_names(_read(project))))
    requirements = _safe(base, "requirements.txt")
    if requirements and requirements.is_file():
        found.append(("requirements.txt", _requirement_names(_read(requirements))))
    return found


def _package_names(text: str) -> list[str]:
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return []
    names = []
    for key in ("dependencies", "devDependencies"):
        block = data.get(key) if isinstance(data, dict) else None
        if isinstance(block, dict):
            names.extend(str(name) for name in block)
    return _unique(names)


def _pyproject_names(text: str) -> list[str]:
    match = re.search(r"(?ms)^dependencies\s*=\s*\[(.*?)\]", text)
    if not match:
        return []
    names = []
    for left, right in re.findall(r'"([^"]+)"|\'([^\']+)\'', match.group(1)):
        names.append((left or right).split("[", 1)[0].strip())
    return _unique(names)


def _requirement_names(text: str) -> list[str]:
    names = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith(("#", "-")):
            continue
        name = re.split(r"[<>=\[]", stripped, maxsplit=1)[0].strip()
        if name:
            names.append(name)
    return _unique(names)


def _unique(names: list[str]) -> list[str]:
    seen = set()
    ordered = []
    for name in names:
        key = name.lower()
        if key in seen or not name:
            continue
        seen.add(key)
        ordered.append(name)
    return ordered[:24]


def _store_quote(store: SharedMemoryStore, root: str, relative: str, role: str, body: str) -> dict[str, str]:
    project = store.project(root)
    source = f"doc:{relative}"
    existing = store.connection.execute(
        "SELECT id, body FROM shared_memories WHERE project_id=? AND source_ref=? AND agent=? ORDER BY created_at LIMIT 1",
        (project, source, AGENT),
    ).fetchone()
    if existing and existing["body"] == body:
        return {"path": relative, "role": role, "excerpt": body}
    if existing:
        store.connection.execute(
            "UPDATE shared_memories SET body=?, updated_at=? WHERE id=?",
            (body, now(), existing["id"]),
        )
        store.connection.commit()
        return {"path": relative, "role": role, "excerpt": body}
    store.record(
        root,
        {"type": "observation", "body": body, "agent": AGENT, "source_ref": source, "confidence": 0.7, "metadata": {"document": role}},
    )
    return {"path": relative, "role": role, "excerpt": body}
