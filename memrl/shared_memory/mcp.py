from __future__ import annotations

import json
import os
import sys
import urllib.request

TOOLS = [
    {
        "name": "memory_context",
        "description": "Retrieve project decisions, architecture, and roadmap items relevant to your specific current task or prompt. Pass your specific prompt goal into 'task' to get tailored context instead of generic info.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "task": {"type": "string", "description": "The specific feature, bug, or topic you are working on in this turn"},
                "budget_tokens": {"type": "integer", "description": "Token budget (default 800)"},
                "policy": {"type": "string"},
                "session_id": {"type": "string"},
            },
        },
    },
    {
        "name": "memory_search",
        "description": "Search verified project memory for specific decisions, previous bug fixes, or feature details. Results are grounded project facts.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Keywords or question to search"},
                "limit": {"type": "integer"},
                "policy": {"type": "string"},
            },
            "required": ["query"],
        },
    },
    {
        "name": "memory_record",
        "description": (
            "Record durable project knowledge into MemRL so the dashboard, roadmap, and other agents stay updated. "
            "Follow these rules: "
            "1. Technical / Architectural decisions: type='decision', body='<Choice made> because <detailed rationale>'. "
            "2. Planned tasks or milestones: type='task', body='Phase X: <Task or milestone description>'. "
            "3. Implemented features: type='observation', body='Feature: <Name>: <What was built and key files>'. "
            "4. Core project purpose: type='claim', body='<Project Name> is <one-sentence description>.' "
            "5. Bug fixes: type='observation', body='Fixed bug: <description of fix>'"
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "type": {
                    "type": "string",
                    "enum": ["decision", "task", "observation", "claim", "evidence"],
                    "description": "The category of memory being recorded",
                },
                "body": {
                    "type": "string",
                    "description": "The durable statement. Must follow formatting rules (e.g. 'Feature: Name: Desc' or 'Decision because rationale')",
                },
                "source_ref": {"type": "string", "description": "Optional file or commit reference, e.g. 'src/auth.ts'"},
                "confidence": {"type": "number", "description": "Confidence score from 0.0 to 1.0 (default 0.8)"},
            },
            "required": ["type", "body"],
        },
    },
    {
        "name": "memory_feedback",
        "description": "Record feedback on whether a retrieved memory was useful (+1.0 reward) or misleading (-1.0 penalty). Trains the MemRL retrieval ranker.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "memory_id": {"type": "string"},
                "signal": {"type": "string", "enum": ["useful", "not_useful", "misleading", "superseded"]},
                "note": {"type": "string"},
            },
            "required": ["memory_id", "signal"],
        },
    },
]


def call(path, payload):
    root, secret = os.environ.get("MEMRL_PROJECT_ROOT"), os.environ.get("MEMRL_TOKEN")
    if not root or not secret:
        raise RuntimeError("MEMRL_PROJECT_ROOT and MEMRL_TOKEN are required")
    request = urllib.request.Request(
        os.environ.get("MEMRL_URL", "http://127.0.0.1:8765") + path,
        data=json.dumps({**payload, "project_root": root}).encode(),
        headers={"Content-Type": "application/json", "X-MemRL-Token": secret},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=3) as response:
        return json.load(response)


def reply(identity, result=None, error=None):
    print(json.dumps({"jsonrpc": "2.0", "id": identity, "error" if error else "result": {"code": -32000, "message": error} if error else result}), flush=True)


def main():
    routes = {"memory_context": "/v1/context", "memory_search": "/v1/search", "memory_record": "/v1/memory"}
    for line in sys.stdin:
        request = {}
        try:
            request = json.loads(line)
            method = request.get("method")
            identity = request.get("id")
            if method == "initialize":
                reply(identity, {"protocolVersion": "2025-06-18", "capabilities": {"tools": {}}, "serverInfo": {"name": "memrl", "version": "1.1.0"}})
            elif method == "notifications/initialized":
                continue
            elif method == "tools/list":
                reply(identity, {"tools": TOOLS})
            elif method == "tools/call":
                params = request["params"]
                name = params["name"]
                arguments = dict(params.get("arguments") or {})
                if name == "memory_feedback":
                    memory_id = arguments.pop("memory_id")
                    reply(identity, {"content": [{"type": "text", "text": json.dumps(call(f"/v1/memory/{memory_id}/feedback", arguments))}]})
                else:
                    reply(identity, {"content": [{"type": "text", "text": json.dumps(call(routes[name], arguments))}]})
            elif identity is not None:
                reply(identity, error="method not found")
        except Exception as error:
            reply(request.get("id"), error=str(error))


if __name__ == "__main__":
    main()
