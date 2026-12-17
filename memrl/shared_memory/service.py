from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from .store import SharedMemoryStore, token


def create_app(data_dir: str | Path | None = None):
    from fastapi import FastAPI, Header, HTTPException

    directory = Path(data_dir or os.environ.get("MEMRL_SHARED_DATA_DIR", "~/.local/share/memrl")).expanduser()
    store = SharedMemoryStore(directory / "shared_memory.sqlite3")
    secret = os.environ.get("MEMRL_TOKEN") or token(directory)
    app = FastAPI(title="MemRL shared memory", docs_url=None, redoc_url=None)

    def auth(value: str | None):
        if value != secret:
            raise HTTPException(401, "invalid MemRL token")

    def root_of(payload: dict[str, Any]) -> str:
        root = str(payload.get("project_root") or "")
        if not root:
            raise HTTPException(422, "project_root is required")
        return root

    @app.get("/health")
    def health():
        return {"status": "ok", "policy_default": "memrl", "fallback_policy": "hybrid-v1"}

    @app.post("/v1/events")
    def event(payload: dict[str, Any], x_memrl_token: str | None = Header(default=None)):
        auth(x_memrl_token)
        root = root_of(payload)
        payload.pop("project_root", None)
        return store.event(root, payload)

    @app.post("/v1/memory")
    def record(payload: dict[str, Any], x_memrl_token: str | None = Header(default=None)):
        auth(x_memrl_token)
        root = root_of(payload)
        payload.pop("project_root", None)
        try:
            return store.record(root, payload)
        except ValueError as error:
            raise HTTPException(422, str(error)) from error

    @app.post("/v1/memory/{memory_id}/transition")
    def transition(memory_id: str, payload: dict[str, Any], x_memrl_token: str | None = Header(default=None)):
        auth(x_memrl_token)
        try:
            return store.transition(str(payload["project_root"]), memory_id, str(payload["status"]))
        except (KeyError, ValueError) as error:
            raise HTTPException(422, str(error)) from error

    @app.post("/v1/memory/{memory_id}/feedback")
    def feedback(memory_id: str, payload: dict[str, Any], x_memrl_token: str | None = Header(default=None)):
        auth(x_memrl_token)
        try:
            return store.feedback(root_of(payload), memory_id, str(payload["signal"]), str(payload.get("agent") or "user"), str(payload.get("note") or ""))
        except (KeyError, ValueError) as error:
            raise HTTPException(422, str(error)) from error

    @app.post("/v1/context")
    def context(payload: dict[str, Any], x_memrl_token: str | None = Header(default=None)):
        auth(x_memrl_token)
        return store.context(root_of(payload), str(payload.get("task", "")), int(payload.get("budget_tokens", 800)), payload.get("policy"), payload.get("session_id"))

    @app.post("/v1/search")
    def search(payload: dict[str, Any], x_memrl_token: str | None = Header(default=None)):
        auth(x_memrl_token)
        return store.search(root_of(payload), str(payload["query"]), int(payload.get("limit", 10)), payload.get("policy"))

    @app.post("/v1/memories")
    def memories(payload: dict[str, Any], x_memrl_token: str | None = Header(default=None)):
        auth(x_memrl_token)
        return {"memories": store.memories(root_of(payload), int(payload.get("limit", 50))), "links": store.links(root_of(payload))}

    @app.post("/v1/consolidate")
    def consolidate(payload: dict[str, Any], x_memrl_token: str | None = Header(default=None)):
        auth(x_memrl_token)
        return store.consolidate(root_of(payload))

    from . import knowledge

    def project_root(project_id: str) -> str:
        try:
            return knowledge.project_root(store, project_id)
        except KeyError as error:
            raise HTTPException(404, "project not found") from error

    @app.get("/v1/os/projects")
    def os_projects(x_memrl_token: str | None = Header(default=None)):
        auth(x_memrl_token)
        return {"projects": knowledge.list_projects(store)}

    @app.post("/v1/os/projects")
    def os_open_project(payload: dict[str, Any], x_memrl_token: str | None = Header(default=None)):
        auth(x_memrl_token)
        root = root_of(payload)
        identity = store.project(root)
        from .documents import ingest_project_docs

        ingest_project_docs(store, root)
        knowledge.sync_knowledge(store, root)
        return {"id": identity, "root": root}

    @app.get("/v1/os/projects/{project_id}/home")
    def os_home(project_id: str, x_memrl_token: str | None = Header(default=None)):
        auth(x_memrl_token)
        return knowledge.home(store, project_root(project_id))

    @app.post("/v1/os/projects/{project_id}/sync")
    def os_sync(project_id: str, x_memrl_token: str | None = Header(default=None)):
        auth(x_memrl_token)
        return knowledge.sync_knowledge(store, project_root(project_id))

    @app.get("/v1/os/projects/{project_id}/pages")
    def os_pages(project_id: str, category: str | None = None, q: str | None = None, tier: str | None = "primary", x_memrl_token: str | None = Header(default=None)):
        auth(x_memrl_token)
        return {"pages": knowledge.list_pages(store, project_root(project_id), category, q, None if tier in {None, "", "all"} else tier), "categories": ["overview", "architecture", "features", "implementation", "decisions", "issues", "concepts"]}

    @app.get("/v1/os/projects/{project_id}/pages/{slug}")
    def os_page(project_id: str, slug: str, x_memrl_token: str | None = Header(default=None)):
        auth(x_memrl_token)
        try:
            return knowledge.get_page(store, project_root(project_id), slug)
        except KeyError as error:
            raise HTTPException(404, "page not found") from error

    @app.put("/v1/os/projects/{project_id}/pages/{slug}")
    def os_save_page(project_id: str, slug: str, payload: dict[str, Any], x_memrl_token: str | None = Header(default=None)):
        auth(x_memrl_token)
        try:
            return knowledge.save_page(store, project_root(project_id), slug, str(payload.get("body") or ""), payload.get("title"))
        except KeyError as error:
            raise HTTPException(404, "page not found") from error
        except ValueError as error:
            raise HTTPException(422, str(error)) from error

    @app.post("/v1/os/projects/{project_id}/pages/{slug}/accept")
    def os_accept(project_id: str, slug: str, x_memrl_token: str | None = Header(default=None)):
        auth(x_memrl_token)
        try:
            return knowledge.accept_proposal(store, project_root(project_id), slug)
        except KeyError as error:
            raise HTTPException(404, "page not found") from error

    @app.post("/v1/os/projects/{project_id}/pages/{slug}/revert")
    def os_revert(project_id: str, slug: str, x_memrl_token: str | None = Header(default=None)):
        auth(x_memrl_token)
        try:
            return knowledge.revert_page(store, project_root(project_id), slug)
        except (KeyError, ValueError) as error:
            raise HTTPException(422, str(error)) from error

    @app.get("/v1/os/projects/{project_id}/graph")
    def os_graph(project_id: str, x_memrl_token: str | None = Header(default=None)):
        auth(x_memrl_token)
        return knowledge.graph(store, project_root(project_id))

    @app.get("/v1/os/projects/{project_id}/structure")
    def os_structure(project_id: str, x_memrl_token: str | None = Header(default=None)):
        auth(x_memrl_token)
        from .graph import structure

        return structure(store, project_root(project_id))

    @app.get("/v1/os/projects/{project_id}/search")
    def os_search(project_id: str, q: str = "", x_memrl_token: str | None = Header(default=None)):
        auth(x_memrl_token)
        from .graph import search_project

        return {"hits": search_project(store, project_root(project_id), q)}

    @app.post("/v1/os/projects/{project_id}/backfill")
    def os_backfill(project_id: str, limit: int = 30, x_memrl_token: str | None = Header(default=None)):
        auth(x_memrl_token)
        from .graph import backfill

        return backfill(store, project_root(project_id), limit)

    @app.get("/v1/os/projects/{project_id}/timeline")
    def os_timeline(
        project_id: str,
        category: str | None = None,
        agent: str | None = None,
        q: str | None = None,
        before: str | None = None,
        since: str | None = None,
        until: str | None = None,
        limit: int = 40,
        x_memrl_token: str | None = Header(default=None),
    ):
        auth(x_memrl_token)
        from .history import activity, sessions

        root = project_root(project_id)
        page = activity(store, root, limit=limit, category=category, agent=agent, query=q, before=before, since=since, until=until)
        grouped = sessions(store, root, limit=20, agent=agent, query=q, before=before, since=since, until=until, category=category)
        return {**page, "sessions": grouped["sessions"], "session_next_before": grouped["next_before"], "session_has_more": grouped["has_more"]}

    @app.get("/v1/os/projects/{project_id}/sessions/{session_id}")
    def os_session(project_id: str, session_id: str, x_memrl_token: str | None = Header(default=None)):
        auth(x_memrl_token)
        from .history import session_detail

        try:
            return session_detail(store, project_root(project_id), session_id)
        except KeyError as error:
            raise HTTPException(404, "session not found") from error

    @app.get("/v1/os/projects/{project_id}/memories/{memory_id}")
    def os_memory(project_id: str, memory_id: str, x_memrl_token: str | None = Header(default=None)):
        auth(x_memrl_token)
        from .history import memory_detail

        try:
            return memory_detail(store, project_root(project_id), memory_id)
        except KeyError as error:
            raise HTTPException(404, "memory not found") from error

    @app.post("/v1/os/projects/{project_id}/memories/{memory_id}/feedback")
    def os_memory_feedback(project_id: str, memory_id: str, payload: dict[str, Any], x_memrl_token: str | None = Header(default=None)):
        auth(x_memrl_token)
        try:
            return store.feedback(project_root(project_id), memory_id, str(payload.get("signal") or ""), str(payload.get("agent") or "user"), str(payload.get("note") or ""))
        except (KeyError, ValueError) as error:
            raise HTTPException(422, str(error)) from error

    @app.post("/v1/os/projects/{project_id}/briefings")
    def os_briefing(project_id: str, payload: dict[str, Any], x_memrl_token: str | None = Header(default=None)):
        auth(x_memrl_token)
        try:
            return knowledge.create_briefing(store, project_root(project_id), str(payload.get("kind") or ""))
        except ValueError as error:
            raise HTTPException(422, str(error)) from error

    @app.put("/v1/os/projects/{project_id}/briefings/{briefing_id}")
    def os_save_briefing(project_id: str, briefing_id: str, payload: dict[str, Any], x_memrl_token: str | None = Header(default=None)):
        auth(x_memrl_token)
        try:
            return knowledge.save_briefing(store, project_root(project_id), briefing_id, str(payload.get("body") or ""))
        except KeyError as error:
            raise HTTPException(404, "briefing not found") from error
        except ValueError as error:
            raise HTTPException(422, str(error)) from error

    @app.post("/v1/os/projects/{project_id}/ask")
    def os_ask(project_id: str, payload: dict[str, Any], x_memrl_token: str | None = Header(default=None)):
        auth(x_memrl_token)
        try:
            return knowledge.ask(store, project_root(project_id), str(payload.get("question") or ""), str(payload.get("objective") or "development"))
        except ValueError as error:
            raise HTTPException(422, str(error)) from error

    @app.get("/v1/os/projects/{project_id}/export")
    def os_export(project_id: str, x_memrl_token: str | None = Header(default=None)):
        auth(x_memrl_token)
        return knowledge.export_markdown(store, project_root(project_id))

    @app.get("/v1/os/projects/{project_id}/blueprint")
    def os_blueprint(project_id: str, x_memrl_token: str | None = Header(default=None)):
        auth(x_memrl_token)
        return knowledge.blueprint(store, project_root(project_id))

    @app.get("/v1/os/projects/{project_id}/features")
    def os_features(project_id: str, x_memrl_token: str | None = Header(default=None)):
        auth(x_memrl_token)
        return knowledge.features_list(store, project_root(project_id))

    @app.post("/v1/os/projects/{project_id}/features/status")
    def os_update_feature_status(project_id: str, payload: dict[str, Any], x_memrl_token: str | None = Header(default=None)):
        auth(x_memrl_token)
        feature_name = str(payload.get("name") or "")
        new_status = str(payload.get("status") or "implemented")
        note = str(payload.get("note") or "")
        return knowledge.update_feature_status(store, project_root(project_id), feature_name, new_status, note)

    @app.get("/v1/os/projects/{project_id}/roadmap")
    def os_roadmap(project_id: str, x_memrl_token: str | None = Header(default=None)):
        auth(x_memrl_token)
        return knowledge.roadmap(store, project_root(project_id))

    @app.get("/v1/os/projects/{project_id}/reviews")
    def os_reviews(project_id: str, status: str = "proposed", x_memrl_token: str | None = Header(default=None)):
        auth(x_memrl_token)
        return knowledge.pending_reviews(store, project_root(project_id), filter_status=status)

    @app.post("/v1/os/projects/{project_id}/reviews/confirm")
    def os_confirm_review(project_id: str, payload: dict[str, Any], x_memrl_token: str | None = Header(default=None)):
        auth(x_memrl_token)
        try:
            return knowledge.confirm_review(store, project_root(project_id), str(payload.get("target_type") or ""), str(payload.get("target_id") or ""))
        except (KeyError, ValueError) as error:
            raise HTTPException(422, str(error)) from error

    @app.post("/v1/os/projects/{project_id}/reviews/reject")
    def os_reject_review(project_id: str, payload: dict[str, Any], x_memrl_token: str | None = Header(default=None)):
        auth(x_memrl_token)
        try:
            return knowledge.reject_review(store, project_root(project_id), str(payload.get("target_type") or ""), str(payload.get("target_id") or ""))
        except (KeyError, ValueError) as error:
            raise HTTPException(422, str(error)) from error

    @app.post("/v1/os/projects/{project_id}/reviews/restore")
    def os_restore_review(project_id: str, payload: dict[str, Any], x_memrl_token: str | None = Header(default=None)):
        auth(x_memrl_token)
        try:
            return knowledge.restore_review(store, project_root(project_id), str(payload.get("target_type") or ""), str(payload.get("target_id") or ""))
        except (KeyError, ValueError) as error:
            raise HTTPException(422, str(error)) from error

    @app.post("/v1/os/projects/{project_id}/tasks")
    def os_add_task(project_id: str, payload: dict[str, Any], x_memrl_token: str | None = Header(default=None)):
        auth(x_memrl_token)
        try:
            return knowledge.add_task(store, project_root(project_id), str(payload.get("body") or ""), str(payload.get("status") or "accepted"))
        except ValueError as error:
            raise HTTPException(422, str(error)) from error

    @app.post("/v1/os/projects/{project_id}/tasks/{task_id}/status")
    @app.patch("/v1/os/projects/{project_id}/tasks/{task_id}")
    def os_update_task_status(project_id: str, task_id: str, payload: dict[str, Any], x_memrl_token: str | None = Header(default=None)):
        auth(x_memrl_token)
        try:
            return knowledge.update_task_status(store, project_root(project_id), task_id, str(payload.get("status") or ""))
        except KeyError as error:
            raise HTTPException(404, str(error)) from error
        except ValueError as error:
            raise HTTPException(422, str(error)) from error

    @app.post("/v1/os/projects/{project_id}/decisions")
    def os_add_decision(project_id: str, payload: dict[str, Any], x_memrl_token: str | None = Header(default=None)):
        auth(x_memrl_token)
        try:
            return knowledge.add_decision(store, project_root(project_id), str(payload.get("body") or ""), str(payload.get("rationale") or ""))
        except ValueError as error:
            raise HTTPException(422, str(error)) from error

    return app
