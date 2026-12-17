from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import urllib.request
from pathlib import Path

from .store import SharedMemoryStore, token

TEMPLATES = (
    ("integrations/cursor/hooks.json", ".cursor/hooks.json"),
    ("integrations/cursor/mcp.json", ".cursor/mcp.json"),
    ("integrations/cursor/memrl.mdc", ".cursor/rules/memrl.mdc"),
    ("integrations/agents/MEMRL.md", ".agents/MEMRL.md"),
    ("integrations/claude/settings.json", ".claude/settings.json"),
    ("integrations/codex/hooks.json", ".codex/hooks.json"),
    ("integrations/antigravity/hooks.json", ".agents/hooks.json"),
    ("integrations/antigravity/mcp_config.json", ".agents/mcp_config.json"),
)


def main():
    parser = argparse.ArgumentParser(prog="memrl-shared")
    parser.add_argument("--data-dir", default=os.environ.get("MEMRL_SHARED_DATA_DIR", "~/.local/share/memrl"))
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("token")
    serve = commands.add_parser("serve")
    serve.add_argument("--port", type=int, default=8765)
    importer = commands.add_parser("import-research")
    importer.add_argument("--repo-root", required=True)
    events = commands.add_parser("events")
    events.add_argument("--repo-root", required=True)
    events.add_argument("--limit", type=int, default=20)
    memories = commands.add_parser("memories")
    memories.add_argument("--repo-root", required=True)
    memories.add_argument("--limit", type=int, default=50)
    consolidate = commands.add_parser("consolidate")
    consolidate.add_argument("--repo-root", required=True)
    backup = commands.add_parser("backup")
    backup.add_argument("--dest", required=True)
    commands.add_parser("doctor")
    evaluate = commands.add_parser("evaluate")
    evaluate.add_argument("--seed", type=int, default=0)
    workspace = commands.add_parser("os")
    workspace.add_argument("--port", type=int, default=8765)
    workspace.add_argument("--dev", action="store_true", help="Run web UI in development mode with hot reload")
    setup = commands.add_parser("setup")
    setup.add_argument("--repo-root", default=".")
    setup.add_argument("--apply", action="store_true")
    feedback = commands.add_parser("feedback")
    feedback.add_argument("--repo-root", required=True)
    feedback.add_argument("--memory-id", required=True)
    feedback.add_argument("--signal", required=True)
    feedback.add_argument("--note", default="")
    backfill_cmd = commands.add_parser("backfill")
    backfill_cmd.add_argument("--repo-root", required=True)
    backfill_cmd.add_argument("--limit", type=int, default=30)
    args = parser.parse_args()
    directory = Path(args.data_dir).expanduser()
    if args.command == "token":
        print(token(directory))
        return
    if args.command == "serve":
        import uvicorn
        from .service import create_app

        uvicorn.run(create_app(directory), host="127.0.0.1", port=args.port)
        return
    if args.command == "os":
        _launch_os(directory, args.port, dev=args.dev)
        return
    if args.command == "doctor":
        _doctor(directory)
        return
    if args.command == "evaluate":
        from .evaluate import compare_policies

        print(json.dumps(compare_policies(args.seed), indent=2))
        return
    if args.command == "setup":
        _setup(Path(args.repo_root).resolve(), directory, args.apply)
        return
    if args.command == "backup":
        store = SharedMemoryStore(directory / "shared_memory.sqlite3")
        print(store.backup(Path(args.dest).expanduser()))
        return
    store = SharedMemoryStore(directory / "shared_memory.sqlite3")
    if args.command == "events":
        print(json.dumps(store.recent_events(args.repo_root, args.limit), indent=2))
        return
    if args.command == "memories":
        print(json.dumps({"memories": store.memories(args.repo_root, args.limit), "links": store.links(args.repo_root)}, indent=2))
        return
    if args.command == "consolidate":
        print(json.dumps(store.consolidate(args.repo_root)))
        return
    if args.command == "feedback":
        print(json.dumps(store.feedback(args.repo_root, args.memory_id, args.signal, "cli", args.note)))
        return
    if args.command == "backfill":
        from .graph import backfill

        print(json.dumps(backfill(store, args.repo_root, args.limit), indent=2))
        return
    root = Path(args.repo_root).resolve()
    count = 0
    exp_dir = root / "experiments" if (root / "experiments").exists() else root / "archive" / "experiments"
    for path in exp_dir.glob("**/results/**/*"):
        if path.is_file() and path.suffix in {".csv", ".json", ".jsonl", ".md"}:
            reference = str(path.relative_to(root))
            digest = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
            store.record(
                str(root),
                {
                    "type": "experiment_result",
                    "body": f"Research artifact: {reference} (sha256:{digest}). Inspect source for detailed metrics; do not infer unrecorded conclusions.",
                    "source_ref": reference,
                    "agent": "research-import",
                },
                human=True,
            )
            count += 1
    print(f"Imported {count} research artifacts")


def _launch_os(directory: Path, port: int, dev: bool = False) -> None:
    import subprocess
    import sys

    web = Path(__file__).resolve().parents[2] / "web"
    env = os.environ.copy()
    from .llm_gemini import is_available, _get_model, _get_api_key
    gemini_key = _get_api_key()
    if gemini_key:
        env["GEMINI_API_KEY"] = gemini_key
        env["MEMRL_GEMINI_API_KEY"] = gemini_key
        print(f"MemRL Gemini active: {_get_model()}")
    else:
        print("MemRL Gemini: offline mode (no API key detected, using local deterministic engine)")
    env["MEMRL_SHARED_DATA_DIR"] = str(directory)
    env["MEMRL_TOKEN"] = token(directory)
    env["MEMRL_URL"] = f"http://127.0.0.1:{port}"
    api = subprocess.Popen(
        [sys.executable, "-m", "memrl.shared_memory.cli", "--data-dir", str(directory), "serve", "--port", str(port)],
        env=env,
    )
    print(f"MemRL memory daemon http://127.0.0.1:{port}")
    print("MemRL interface http://127.0.0.1:3000")
    try:
        build_id = web / ".next" / "BUILD_ID"
        if dev:
            if build_id.exists():
                shutil.rmtree(web / ".next", ignore_errors=True)
            subprocess.call(["npm", "run", "dev"], cwd=web, env=env)
        elif build_id.exists():
            subprocess.call(["npm", "run", "start"], cwd=web, env=env)
        else:
            subprocess.call(["npm", "run", "build"], cwd=web, env=env)
            subprocess.call(["npm", "run", "start"], cwd=web, env=env)
    finally:
        api.terminate()


def _doctor(directory: Path) -> None:
    database = directory / "shared_memory.sqlite3"
    secret = directory / "daemon.token"
    print(f"data_dir={directory}")
    print(f"database={'present' if database.exists() else 'missing'}")
    if secret.exists():
        mode = oct(secret.stat().st_mode & 0o777)
        print(f"token=present mode={mode}")
    else:
        print("token=missing")
    from .llm_gemini import is_available, _get_model
    if is_available():
        print(f"gemini_api_key=present model={_get_model()}")
    else:
        print("gemini_api_key=missing (set GEMINI_API_KEY to activate Gemini 3.5 Flash Lite)")
    try:
        with urllib.request.urlopen("http://127.0.0.1:8765/health", timeout=1) as response:
            print(f"daemon={response.read().decode().strip()}")
    except Exception as error:
        print(f"daemon=unreachable ({error})")


def _setup(root: Path, directory: Path, apply: bool) -> None:
    local_token = token(directory)
    print(local_token)
    print("default_policy=memrl")
    print("fallback_policy=hybrid-v1")
    print("daemon=memrl-shared serve")
    print("mcp=python3 -m memrl.shared_memory.launch_mcp")
    print("hook=python3 -m memrl.shared_memory.hook")
    if not apply:
        print("Pass --apply to copy missing integration files into the repository.")
        return
    package_root = Path(__file__).resolve().parents[2]
    for source_name, destination_name in TEMPLATES:
        source = package_root / source_name
        destination = root / destination_name
        if not source.exists():
            print(f"skip missing template {source_name}")
            continue
        if destination.exists():
            print(f"keep {destination_name}")
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        content = source.read_text(encoding="utf-8")
        content = content.replace("REPLACE_WITH_PROJECT_ROOT", str(root))
        content = content.replace("REPLACE_WITH_LOCAL_TOKEN", local_token)
        destination.write_text(content, encoding="utf-8")
        print(f"installed {destination_name}")


if __name__ == "__main__":
    main()
