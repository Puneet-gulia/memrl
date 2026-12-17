"""Optional Gemini LLM integration for project understanding and answer synthesis.

Activated by setting MEMRL_GEMINI_API_KEY environment variable.
Provides: document blueprint extraction, answer synthesis.
Falls back gracefully when unavailable.
"""
from __future__ import annotations

import json
import os
import re
from typing import Any


from pathlib import Path
import ssl
import urllib.request
import urllib.error

def _get_ssl_context():
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        pass
    try:
        return ssl.create_default_context()
    except Exception:
        return ssl._create_unverified_context()

def _get_api_key() -> str:
    key = os.environ.get("MEMRL_GEMINI_API_KEY", "").strip() or os.environ.get("GEMINI_API_KEY", "").strip()
    if key:
        return key
    # Auto-discover from common .env file locations
    candidates = (
        Path.cwd() / ".env",
        Path.cwd() / "web" / ".env.local",
        Path.cwd() / "web" / ".env",
        Path(__file__).resolve().parents[2] / ".env",
        Path(__file__).resolve().parents[2] / "web" / ".env.local",
        Path("~/.local/share/memrl/.env").expanduser(),
    )
    for p in candidates:
        if p.is_file():
            try:
                for line in p.read_text(encoding="utf-8").splitlines():
                    line = line.strip()
                    if line.startswith("#") or not line or "=" not in line:
                        continue
                    k, v = line.split("=", 1)
                    k = k.strip()
                    v = v.strip().strip("'\"")
                    if k in ("GEMINI_API_KEY", "MEMRL_GEMINI_API_KEY") and v:
                        return v
            except Exception:
                pass
    return ""


def _get_model() -> str:
    return (
        os.environ.get("MEMRL_GEMINI_MODEL", "").strip()
        or os.environ.get("GEMINI_MODEL", "").strip()
        or "gemini-3.5-flash-lite"
    )


def is_available() -> bool:
    return bool(_get_api_key())


def _call_generate(contents: str, config: dict[str, Any] | None = None) -> str | None:
    api_key = _get_api_key()
    if not api_key:
        return None

    primary = _get_model()
    candidates = [primary]
    for m in ("gemini-3.5-flash-lite", "gemini-2.5-flash-lite", "gemini-2.0-flash-lite", "gemini-2.0-flash"):
        if m not in candidates:
            candidates.append(m)

    # 1. Try google.genai if installed
    try:
        from google import genai
        client = genai.Client(api_key=api_key)
        for m in candidates:
            try:
                kwargs: dict[str, Any] = {"model": m, "contents": contents}
                if config:
                    kwargs["config"] = config
                resp = client.models.generate_content(**kwargs)
                if resp and resp.text:
                    return resp.text.strip()
            except Exception as err:
                if "404" in str(err) or "not found" in str(err).lower():
                    continue
                break
    except Exception:
        pass

    # 2. Universal direct REST API (Zero external dependencies, pure standard library)
    for m in candidates:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{m}:generateContent?key={api_key}"
        payload: dict[str, Any] = {
            "contents": [{"parts": [{"text": contents}]}]
        }
        if config and config.get("response_mime_type") == "application/json":
            payload["generationConfig"] = {"responseMimeType": "application/json"}

        ssl_context = _get_ssl_context()
        body_bytes = json.dumps(payload).encode("utf-8")
        try:
            req = urllib.request.Request(
                url,
                data=body_bytes,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                resp_handle = urllib.request.urlopen(req, timeout=12, context=ssl_context)
            except urllib.error.URLError as ssl_err:
                err_msg = str(ssl_err).lower()
                if "certificate" in err_msg or "ssl" in err_msg or "verify failed" in err_msg:
                    req_retry = urllib.request.Request(
                        url,
                        data=body_bytes,
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    resp_handle = urllib.request.urlopen(req_retry, timeout=12, context=ssl._create_unverified_context())
                else:
                    raise ssl_err

            with resp_handle as response:
                data = json.loads(response.read().decode("utf-8"))
                candidates_list = data.get("candidates") or []
                if candidates_list:
                    parts = candidates_list[0].get("content", {}).get("parts", [])
                    if parts and "text" in parts[0]:
                        text_res = parts[0]["text"].strip()
                        print(f"[MemRL LLM] Gemini ({m}) response generated successfully.")
                        return text_res
        except urllib.error.HTTPError as err:
            if err.code == 404:
                # Model name not found on this endpoint, try next candidate
                continue
            # Auth or quota error
            print(f"[MemRL LLM] Gemini HTTP error ({err.code}): {err.reason}")
            break
        except Exception as err:
            print(f"[MemRL LLM] Gemini call failed: {err}")
            break
    return None


def extract_blueprint(doc_text: str, project_name: str) -> dict[str, Any] | None:
    """Extract structured blueprint from project documentation using Gemini."""
    if not is_available():
        return None
    try:
        prompt = f"""You are analyzing a software project called "{project_name}".

Given the following project documentation, extract structured information.
Return ONLY valid JSON with these exact keys:
- "purpose": one sentence describing what the project does (or null if not stated)
- "goals": list of strings, the project's goals/objectives (empty if not stated)
- "features": list of {{"name": str, "description": str, "status": "planned"|"mentioned"|"unknown"}}
- "milestones": list of {{"name": str, "deadline": str|null, "description": str}}
- "architecture": one paragraph describing the architecture (or null if not stated)
- "stack": list of technology names mentioned
- "tasks": list of open tasks or TODOs mentioned

Do NOT invent information. Only extract what is explicitly stated.
Return null for anything not mentioned.

Documentation:
{doc_text[:8000]}"""

        text = _call_generate(
            contents=prompt,
            config={"response_mime_type": "application/json"},
        )
        if not text:
            return None
        match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
        if match:
            text = match.group(1)
        return json.loads(text)
    except Exception as err:
        print(f"[MemRL LLM] Blueprint extraction failed: {err}")
        return None


def synthesize_answer(question: str, evidence: list[dict[str, Any]], intent: str) -> str | None:
    """Synthesize a grounded answer from evidence using Gemini."""
    if not is_available() or not evidence:
        return None
    try:
        evidence_text = "\n".join(
            f"- [{item.get('kind', 'memory')}] {item.get('text', '')}" for item in evidence[:15]
        )
        prompt = f"""You are answering a question about a software project using ONLY the stored evidence below.

Question: {question}
Intent: {intent}

Evidence from project memory:
{evidence_text}

Rules:
1. Only use information from the evidence above
2. If the evidence doesn't answer the question, say so clearly
3. Do not invent facts, rationale, or status
4. Keep the answer concise (2-4 sentences)
5. If a decision lacks a "because" clause, state that the reason was not recorded

Answer:"""

        return _call_generate(contents=prompt)
    except Exception as err:
        print(f"[MemRL LLM] Answer synthesis failed: {err}")
        return None
