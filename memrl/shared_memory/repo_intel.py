"""Observed repository facts from Git and tree-sitter.

Parsers run only on paths MemRL already knows were touched. A missing git
checkout or an unsupported language returns an empty observation, not a guess.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

DIFF_CAP = 4000
HASH_RE = re.compile(r"\b[0-9a-f]{7,40}\b")


def repository(root: str) -> Any | None:
    try:
        from git import InvalidGitRepositoryError, Repo
    except ImportError:
        return None
    try:
        return Repo(root)
    except (InvalidGitRepositoryError, Exception):
        return None


def hashes_in_text(text: str, repo: Any | None) -> list[str]:
    if repo is None:
        return []
    found: list[str] = []
    for match in HASH_RE.findall(text.lower()):
        try:
            commit = repo.commit(match)
        except Exception:
            continue
        full = commit.hexsha
        if full not in found:
            found.append(full)
    return found


def read_commit(repo: Any, hexsha: str) -> dict[str, Any] | None:
    try:
        commit = repo.commit(hexsha)
    except Exception:
        return None
    files: list[dict[str, Any]] = []
    parent = commit.parents[0] if commit.parents else None
    try:
        from git.diff import DiffConstants

        other = parent if parent is not None else DiffConstants.NULL_TREE
        diffs = commit.diff(other, create_patch=True)
    except Exception:
        diffs = []
    for diff in list(diffs)[:30]:
        path = diff.b_path or diff.a_path
        if not path:
            continue
        patch = ""
        try:
            raw = diff.diff or b""
            patch = raw.decode("utf-8", errors="replace")[:DIFF_CAP]
        except Exception:
            patch = ""
        files.append({"path": path, "patch": patch, "deleted": bool(getattr(diff, "deleted_file", False) or diff.b_path is None)})
    return {
        "hash": commit.hexsha,
        "parents": [item.hexsha for item in commit.parents],
        "message": commit.message.strip()[:500],
        "author": getattr(commit.author, "name", "") or "",
        "authored_at": commit.authored_datetime.isoformat(),
        "committed_at": commit.committed_datetime.isoformat(),
        "files": files,
    }


def pending_commits(repo: Any, last_hash: str | None, limit: int) -> list[str]:
    """Oldest unprocessed commits first, so a cursor can resume."""
    revision = "HEAD"
    try:
        ordered = [commit.hexsha for commit in repo.iter_commits(revision)]
    except Exception:
        return []
    ordered.reverse()
    if last_hash and last_hash in ordered:
        ordered = ordered[ordered.index(last_hash) + 1 :]
    elif last_hash:
        ordered = [item for item in ordered if item != last_hash]
    return ordered[: max(1, min(limit, 100))]


def blob_bytes(repo: Any, hexsha: str, relative: str) -> bytes | None:
    try:
        commit = repo.commit(hexsha)
        node = commit.tree / relative
        return node.data_stream.read()
    except Exception:
        return None


def parse_file(root: str, relative: str) -> dict[str, Any]:
    path = _safe_path(root, relative)
    if path is None or not path.is_file():
        return {"path": relative, "supported": False, "reason": "missing", "imports": [], "symbols": []}
    try:
        return parse_source(relative, path.read_bytes())
    except Exception as error:
        return {"path": relative, "supported": False, "reason": str(error), "imports": [], "symbols": []}


def parse_source(relative: str, source: bytes) -> dict[str, Any]:
    suffix = Path(relative).suffix.lower()
    if suffix == ".py":
        return _parse(source, relative, "python")
    if suffix in {".js", ".jsx", ".mjs", ".cjs"}:
        return _parse(source, relative, "javascript")
    if suffix in {".ts", ".tsx"}:
        return _parse(source, relative, "typescript" if suffix == ".ts" else "tsx")
    return {"path": relative.replace("\\", "/"), "supported": False, "reason": "unsupported language", "imports": [], "symbols": []}


def _parse(source: bytes, relative: str, language: str) -> dict[str, Any]:
    parser = _parser(language)
    if parser is None:
        return {"path": relative, "supported": False, "reason": "parser unavailable", "imports": [], "symbols": []}
    try:
        tree = parser.parse(source)
    except Exception as error:
        return {"path": relative, "supported": False, "reason": str(error), "imports": [], "symbols": []}
    imports: list[str] = []
    symbols: list[dict[str, str]] = []
    _walk(tree.root_node, source, imports, symbols)
    return {
        "path": relative.replace("\\", "/"),
        "supported": True,
        "reason": language,
        "imports": _unique(imports)[:40],
        "symbols": symbols[:80],
    }


def _parser(language: str) -> Any | None:
    try:
        from tree_sitter import Language, Parser
    except ImportError:
        return None
    try:
        if language == "python":
            import tree_sitter_python as grammar

            lang = Language(grammar.language())
        elif language == "javascript":
            import tree_sitter_javascript as grammar

            lang = Language(grammar.language())
        else:
            import tree_sitter_typescript as grammar

            lang = Language(grammar.language_tsx() if language == "tsx" else grammar.language_typescript())
    except Exception:
        return None
    try:
        return Parser(lang)
    except TypeError:
        parser = Parser()
        parser.set_language(lang)
        return parser


def _walk(node: Any, source: bytes, imports: list[str], symbols: list[dict[str, str]]) -> None:
    kind = node.type
    if kind in {"function_definition", "function_declaration", "method_definition"}:
        name = node.child_by_field_name("name")
        if name is not None:
            symbols.append({"kind": "function", "name": _text(name, source)})
    elif kind in {"class_definition", "class_declaration"}:
        name = node.child_by_field_name("name")
        if name is not None:
            symbols.append({"kind": "class", "name": _text(name, source)})
    elif kind in {"import_statement", "import_from_statement"}:
        module = _python_module(node, source)
        if module:
            imports.append(module)
    elif kind == "import_statement" or kind == "import_declaration":
        pass
    if kind in {"import_statement", "import_declaration"} and node.type in {"import_statement", "import_declaration"}:
        for child in node.children:
            if child.type == "string":
                imports.append(_text(child, source).strip("'\""))
    for child in node.children:
        _walk(child, source, imports, symbols)


def _python_module(node: Any, source: bytes) -> str:
    if node.type == "import_from_statement":
        module = node.child_by_field_name("module_name")
        if module is not None:
            return _text(module, source)
        dotted = [child for child in node.children if child.type in {"dotted_name", "relative_import"}]
        return _text(dotted[0], source) if dotted else ""
    names = [child for child in node.children if child.type in {"dotted_name", "aliased_import"}]
    if not names:
        return ""
    text = _text(names[0], source)
    return text.split(" as ")[0].strip()


def _text(node: Any, source: bytes) -> str:
    return source[node.start_byte : node.end_byte].decode("utf-8", errors="replace")


def _safe_path(root: str, relative: str) -> Path | None:
    if not relative or relative == "path not recorded":
        return None
    root_path = Path(root).resolve()
    candidate = Path(relative)
    if not candidate.is_absolute():
        candidate = root_path / candidate
    try:
        resolved = candidate.resolve()
    except Exception:
        return None
    if root_path != resolved and root_path not in resolved.parents:
        return None
    return resolved


def _unique(items: list[str]) -> list[str]:
    seen: list[str] = []
    for item in items:
        cleaned = item.strip()
        if cleaned and cleaned not in seen:
            seen.append(cleaned)
    return seen
