# MemRL Architecture Specification

MemRL is a local-first Project Companion for software developers. It understands a project's codebase, documentation, and development activity to answer five fundamental questions:
1. What is this project, and what is it trying to achieve?
2. What features does it contain, and how are they structured?
3. How much progress has been made?
4. What has happened during development so far?
5. What should I work on next?

---

## 1. System Overview

MemRL consists of three primary layers:
1. **Local-First Persistence & Retrieval Layer**: SQLite database (`shared_memory.sqlite3`) managed by `SharedMemoryStore`, with outcome-driven tabular Q-learning memory retrieval.
2. **FastAPI Daemon Service**: REST API (`/v1/os/*`, `/v1/events`, `/v1/memory`) providing project lifecycle, document ingestion, semantic compilation, and grounded synthesis.
3. **Next.js Companion Dashboard**: A polished web application providing the human-facing interface across **Overview**, **Features**, **Roadmap**, **Activity**, **Ask MemRL**, **Continuity**, and **Knowledge**.

```
┌──────────────────────────────────────────────────────────────────────┐
│           Cursor, Antigravity, Claude Code & Codex Agents            │
│  Hooks (.cursor/, .agents/, .claude/, .codex/) & MCP stdio server    │
└──────────────────────────────────┬───────────────────────────────────┘
                                   │ Development Events & Context
                                   ▼
┌──────────────────────────────────────────────────────────────────────┐
│                    MemRL FastAPI Daemon (:8765)                      │
│  ┌───────────────────────┬────────────────────────────────────────┐  │
│  │ Document Ingestion    │ Semantic Entity Graph                  │  │
│  ├───────────────────────┼────────────────────────────────────────┤  │
│  │ Two-Step Verification │ Grounded Ask & Continuity Synthesizer  │  │
│  └───────────────────────┴────────────────────────────────────────┘  │
│                                  │                                   │
│       ┌──────────────────────────┴──────────────────────────┐        │
│       ▼                                                     ▼        │
│  Tabular Q-Learning                                 ACID SQLite Store│
│  Retrieval Engine                                   (WAL Mode)       │
└──────────────────────────────────┬───────────────────────────────────┘
                                   │ REST / Next.js Proxy
                                   ▼
┌──────────────────────────────────────────────────────────────────────┐
│                      Next.js Dashboard (:3000)                       │
│ Overview │ Features │ Roadmap │ Activity │ Ask │ Continuity │ Knowl. │
└──────────────────────────────────────────────────────────────────────┘
```

---

## 2. Core Components

### A. SharedMemoryStore (`memrl/shared_memory/store.py`)
Provides ACID transactional persistence in SQLite using WAL mode:
* `shared_projects`: Tracks project roots and deterministic SHA-256 identities.
* `shared_memories`: Stores atomic memory items (`observation`, `claim`, `proposal`, `decision`, `task`, `evidence`). Each record tracks `status` (`proposed`, `under_review`, `accepted`, `implemented`, `verified`, `superseded`, `rejected`), confidence, token cost, agent, and source provenance.
* `shared_events`: Ingests raw events from IDE hooks with deduplication digests.
* `knowledge_pages`: Stores compiled human-readable pages with Markdown bodies, proposed bodies, and version revisions.
* `memory_utility` & `learning_episodes`: Tracks Bellman Q-values and outcome rewards for memory items under the MemRL retrieval policy.

### B. Two-Step Verification
A foundational invariant of MemRL:
1. **AI Proposes**: When documentation changes or development events occur, MemRL extracts proposed updates (`status = 'proposed'`, or `proposed_body` on knowledge pages).
2. **Developer Confirms**: Proposed changes appear under the **Pending reviews** section of the Overview and in the Page Editor. Only explicit developer confirmation moves items to confirmed status (`accepted`, `implemented`, `verified`). Confirmed records are never silently overwritten.

### C. Reinforcement Learning Retrieval (`memrl/shared_memory/research_rl.py`)
MemRL uses an outcome-driven tabular Q-learning retrieval manager under strict token budgets:
* Filters eligible memories by cosine similarity against query embeddings.
* Selects retrieval candidates using learned utility estimates ($Q$-values).
* Falls back gracefully to `hybrid-v1` lexical/recency ranking when embedding thresholds or cold-start conditions require it.
* Updates memory values through delayed task feedback and supersession penalties.

### D. Document Ingestion & Blueprint Extraction (`documents.py`, `knowledge.py`)
* Automatically scans `README.md`, `ARCHITECTURE.md`, and package manifests (`pyproject.toml`, `package.json`, `requirements.txt`).
* Extracts structured blueprint data: project purpose, stated goals, technology stack, named features, milestones, and open tasks.
* Distinctly tags information as **documented**, **inferred**, or **unknown**.

### E. Development Intelligence & Session Clustering (`history.py`, `extract.py`)
* Normalizes IDE hook events from Cursor and Antigravity (file edits, deletions, git commits, test executions).
* Clusters chronological activities into coherent development sessions based on temporal proximity and session identifiers.
* Generates grounded session summaries highlighting affected files, test results, and newly captured decisions.

### F. Grounded Synthesis & Ask MemRL (`answer.py`, `llm_gemini.py`)
* Classifies user intent (architecture, decision rationale, dependency, history, feature).
* Gathers candidate records via the MemRL retrieval engine.
* Produces grounded answers strictly citing stored records. If rationale was never written down, MemRL explicitly reports that the reason is unknown rather than hallucinating an explanation.
