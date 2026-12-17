"""Normalize Cursor, Antigravity, Claude Code, and Codex hook payloads."""

from __future__ import annotations

import re
from typing import Any

AGENTS = {"cursor", "antigravity", "claude", "codex"}


def detect_agent(payload: dict[str, Any]) -> str:
    for key in ("agent", "source"):
        value = str(payload.get(key) or "").strip().lower().replace("_", "-")
        if value in {"claude-code", "claude"}:
            return "claude"
        if value in AGENTS:
            return value
    if payload.get("hook_event_name") and not payload.get("hookEventName"):
        if payload.get("transcript_path") or payload.get("permission_mode"):
            return "claude"
        return "cursor"
    if payload.get("hookEventName"):
        return "antigravity"
    if payload.get("thread_id") and payload.get("turn_id"):
        return "codex"
    return "unknown"


def _tool(payload: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    tool = payload.get("toolCall") or payload.get("tool_call") or payload.get("tool") or {}
    if isinstance(tool, str):
        tool = {"name": tool}
    if not isinstance(tool, dict):
        tool = {}
    name = str(tool.get("name") or payload.get("tool_name") or payload.get("toolName") or "")
    args = tool.get("arguments") or tool.get("args") or payload.get("tool_input") or payload.get("toolInput") or {}
    if not isinstance(args, dict):
        args = {}
    return name, args


def _paths(payload: dict[str, Any], args: dict[str, Any]) -> list[str]:
    found: list[str] = []
    for source in (args, payload):
        for key in ("file_path", "filePath", "path", "target_file", "file"):
            value = source.get(key)
            if isinstance(value, str) and value.strip():
                found.append(value.strip())
        for key in ("file_paths", "filePaths", "paths", "workspacePaths", "workspace_roots"):
            value = source.get(key)
            if isinstance(value, list):
                found.extend(str(item).strip() for item in value if str(item).strip())
    unique: list[str] = []
    for item in found:
        if item not in unique:
            unique.append(item)
    return unique[:8]


def _hint(payload: dict[str, Any], args: dict[str, Any]) -> str:
    """Short agent-authored hints only. Raw command output is not a hint."""
    for source in (payload, args):
        for key in ("summary", "decision", "commit_message", "commitMessage", "description"):
            value = source.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()[:400]
    return ""


def normalize_event(event: dict[str, Any]) -> dict[str, Any]:
    payload = event.get("payload") if isinstance(event.get("payload"), dict) else event
    payload = payload if isinstance(payload, dict) else {}
    name, args = _tool(payload)
    command = str(args.get("command") or args.get("cmd") or "")[:500]
    raw_kind = str(event.get("kind") or payload.get("hook_event_name") or payload.get("hookEventName") or "event")
    error = payload.get("error") or payload.get("error_message") or payload.get("errorMessage")
    response = payload.get("tool_response") if isinstance(payload.get("tool_response"), str) else ""
    if not response and isinstance(payload.get("output"), str):
        response = payload["output"]
    probe = f"{command}\n{response[:500]}\n{error or ''}".lower()
    success: bool | None = None
    if any(token in probe for token in ("traceback", "error:", "failed", "failure")):
        success = False
    if re.search(r"\b\d+\s+passed\b", probe) or "all tests passed" in probe:
        success = True
    kind = _classify(raw_kind, name, command, success, bool(error))
    subject = _commit_subject(command)
    return {
        "agent": str(event.get("agent") or detect_agent(payload)),
        "session_id": str(
            event.get("session_id")
            or payload.get("session_id")
            or payload.get("conversationId")
            or payload.get("conversation_id")
            or ""
        ),
        "raw_kind": raw_kind,
        "kind": kind,
        "tool": name,
        "paths": _paths(payload, args),
        "command": command,
        "commit_subject": subject,
        "success": success,
        "failed": bool(error) or success is False,
        "hint": _hint(payload, args),
        "result_summary": _result_summary(response),
    }


def _classify(raw_kind: str, tool: str, command: str, success: bool | None, failed: bool) -> str:
    lowered = raw_kind.lower()
    tool_name = tool.lower()
    command_lower = command.lower()
    if lowered in {"sessionstart", "session_start"}:
        return "session_start"
    if lowered in {"stop", "sessionend", "session_end"}:
        return "session_stop"
    if re.search(r"\bgit\s+(commit|checkout|switch|merge|rebase)\b", command_lower):
        return "git"
    if "pytest" in command_lower or "pytest" in tool_name or re.search(r"\b(npm|pnpm|yarn)\s+test\b", command_lower) or "test" == tool_name:
        return "test_result"
    if tool_name in {"delete", "delete_file", "remove"} or command_lower.startswith("rm "):
        return "file_delete"
    if tool_name in {"rename", "move"} or command_lower.startswith("mv "):
        return "file_rename"
    if lowered in {"afterfileedit", "posttooluse", "afterfilewrite"} and tool_name in {"", "write", "edit", "apply_patch", "search_replace", "multiedit"}:
        if tool_name or lowered == "afterfileedit":
            return "file_edit"
    if tool_name in {"write", "edit", "apply_patch", "search_replace", "multiedit"}:
        return "file_edit"
    if failed or "error" in lowered or "failure" in lowered:
        return "error"
    if tool_name or command:
        return "tool_use"
    return "event"


def _commit_subject(command: str) -> str:
    match = re.search(r"""\bgit\s+commit\b.*(?:-m|--message)\s+(['"])(.*?)\1""", command)
    if not match:
        return ""
    return match.group(2).strip()[:180]


def _result_summary(response: str) -> str:
    text = " ".join(response.split())
    if not text:
        return ""
    if len(text) > 160:
        return ""
    if re.search(r"\b(passed|failed|error)\b", text, re.I):
        return text
    return ""
