from __future__ import annotations

import json
import os
import sys
import urllib.request
from pathlib import Path

from .normalize import detect_agent
from .store import SharedMemoryStore

OUTBOX_LIMIT = 2000


def shared_dir() -> Path:
    """Same directory the daemon uses for SQLite and the local token."""
    return Path(os.environ.get("MEMRL_SHARED_DATA_DIR", "~/.local/share/memrl")).expanduser()


def database_path() -> str:
    return str(shared_dir() / "shared_memory.sqlite3")


def render_session_context(payload: dict, text: str) -> dict:
    if not text:
        return {}
    agent = detect_agent(payload)
    event = payload.get("hookEventName") or payload.get("hook_event_name")
    if agent == "claude":
        return {"hookSpecificOutput": {"hookEventName": "SessionStart", "additionalContext": text}}
    if agent == "codex":
        return {"additional_context": text, "systemMessage": text}
    if agent == "cursor" or event == "sessionStart":
        return {"additional_context": text}
    return {"injectSteps": [{"ephemeralMessage": text}]}


def output_for(payload):
    event = payload.get("hookEventName") or payload.get("hook_event_name")
    roots = payload.get("workspacePaths") or payload.get("workspace_roots") or []
    root = roots[0] if roots else payload.get("cwd") or os.environ.get("MEMRL_PROJECT_ROOT")
    if event in {"sessionStart", "SessionStart"} and root:
        packet = SharedMemoryStore(database_path()).bootstrap(root)
        return render_session_context(payload, packet["text"])
    return {"decision": "allow"} if event in {"Stop", "stop"} else {}


def main():
    payload = {}
    try:
        payload = json.load(sys.stdin)
        roots = payload.get("workspacePaths") or payload.get("workspace_roots") or []
        root = roots[0] if roots else payload.get("cwd") or os.environ.get("MEMRL_PROJECT_ROOT")
        token_file = shared_dir() / "daemon.token"
        secret = os.environ.get("MEMRL_TOKEN") or (token_file.read_text().strip() if token_file.exists() else "")
        if root and secret:
            event = {
                "project_root": root,
                "kind": payload.get("hook_event_name") or payload.get("hookEventName") or "hook",
                "session_id": payload.get("session_id") or payload.get("conversationId") or payload.get("conversation_id"),
                "agent": detect_agent(payload),
                "payload": payload,
            }
            deliver(event, secret)
    except Exception as error:
        print(f"MemRL hook capture failed: {error}", file=sys.stderr)
    print(json.dumps(output_for(payload)))


def deliver(event, secret):
    outbox = Path(os.path.expanduser("~/.local/share/memrl/outbox.jsonl"))
    outbox.parent.mkdir(parents=True, exist_ok=True)
    pending = []
    if outbox.exists():
        pending = [json.loads(line) for line in outbox.read_text().splitlines() if line.strip()]
    pending.append(event)
    if len(pending) > OUTBOX_LIMIT:
        pending = pending[-OUTBOX_LIMIT:]
    remaining = []
    for item in pending:
        try:
            request = urllib.request.Request(
                os.environ.get("MEMRL_URL", "http://127.0.0.1:8765") + "/v1/events",
                data=json.dumps(item).encode(),
                headers={"Content-Type": "application/json", "X-MemRL-Token": secret},
                method="POST",
            )
            urllib.request.urlopen(request, timeout=2).close()
        except Exception:
            remaining.append(item)
    outbox.write_text("".join(json.dumps(item) + "\n" for item in remaining))


if __name__ == "__main__":
    main()
