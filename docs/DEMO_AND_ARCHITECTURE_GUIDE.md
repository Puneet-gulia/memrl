# MemRL: Technical Architecture, RL Retrieval Pipeline & Demo Preparation Guide

This guide is designed to thoroughly prepare you for demonstrating and presenting the **MemRL** platform. It provides an end-to-end breakdown of the project: high-level vision, mathematical and reinforcement learning foundations, code architecture with file-by-file explanations, the lifecycle of a memory, two-step verification, and a turn-by-turn demo walkthrough.

---

## Table of Contents
1. [Executive Summary: What is MemRL?](#1-executive-summary-what-is-memrl)
2. [High-Level System Architecture](#2-high-level-system-architecture)
3. [Deep Dive: Reinforcement Learning & The Retrieval Pipeline](#3-deep-dive-reinforcement-learning--the-retrieval-pipeline)
4. [File-by-File Code Structure & Directory Guide](#4-file-by-file-code-structure--directory-guide)
5. [End-to-End Data & Execution Lifecycle](#5-end-to-end-data--execution-lifecycle)
6. [The 5 Core Product Experiences (Demo Walkthrough)](#6-the-5-core-product-experiences-demo-walkthrough)
7. [Demo Script & Anticipated Q&A](#7-demo-script--anticipated-qa)

---

## 1. Executive Summary: What is MemRL?

### The Problem in Modern AI Software Engineering
Today, AI coding assistants (like Cursor, Claude Code, Codex, and Antigravity) are stateless across sessions. When an agent enters a repository:
- It repeatedly wastes thousands of prompt tokens exploring directory structures and re-parsing packages.
- It frequently hallucinates previous architectural choices, reverts past decisions, and overwrites established conventions.
- Standard RAG approaches (naive vector databases) treat all chunks equally: an outdated comment or test fixture is ranked with the same priority as a core production architectural decision.

### The MemRL Solution
**MemRL is a local-first Project Companion and Knowledge OS.** It maintains continuous, durable project memory across multi-agent development sessions. 

Instead of treating memory as a dumb vector index, MemRL models memory as a **Reinforcement Learning problem**:
1. **Reinforced Retrieval (MemTensor / Q-Learning)**: MemRL learns which memories actually produce successful developer outcomes and elevates high-utility memories under strict token budgets.
2. **Deterministic Fallbacks (`hybrid-v1`)**: Safe, bounded baseline scoring combining semantic relevance, lexical matching, status tier, and freshness.
3. **Two-Step Human Verification**: AI agents propose knowledge and memories; human developers confirm them into immutable project ground truth.
4. **Continuity & Handover Engine**: Automatically generates structured briefings for returning developers (**Resume**), new agents/teams (**Handover**), and contributors (**Onboarding**).

---

## 2. High-Level System Architecture

MemRL operates as an unobtrusive local daemon connecting IDEs, local storage, LLM synthesizers, and a real-time web dashboard:

```
┌────────────────────────────────────────────────────────────────────────┐
│                        AGENT / IDE ECOSYSTEM                           │
│     Cursor (.cursor)  │  Claude Code (.claude)  │  Antigravity/Codex   │
└──────────────────────────────────┬─────────────────────────────────────┘
                                   │
              MCP Tools & Hooks    │ (memory_context, memory_record,
              (stdio & HTTP)       │  SessionStart, PostToolUse)
                                   ▼
┌────────────────────────────────────────────────────────────────────────┐
│                        MemRL SHARED MEMORY DAEMON                      │
│                           (FastAPI @ 8765)                             │
│                                                                        │
│  ┌─────────────────────────┐             ┌──────────────────────────┐  │
│  │   RL Retrieval Engine   │             │   Semantic Knowledge OS  │  │
│  │   (Cosine + Q-Learning) │             │  (Pages, Graph, Reviews) │  │
│  └───────────┬─────────────┘             └────────────┬─────────────┘  │
│              │                                        │                │
│              └───────────────────┬────────────────────┘                │
│                                  │                                     │
│                                  ▼                                     │
│                Local SQLite WAL Store (~/.local/share/memrl)           │
│           (shared_memories, knowledge_pages, project_entities)         │
└──────────────────────────────────┬─────────────────────────────────────┘
                                   │
                           REST API│ (/v1/os/projects/*)
                                   ▼
┌────────────────────────────────────────────────────────────────────────┐
│                        NEXT.JS MISSION CONTROL WEB UI                  │
│                             (localhost:3000)                           │
│   • Developer Review Center   • Delivery Phases & Roadmap              │
│   • Continuity / Handover     • Ask MemRL Evidence Search              │
│   • Semantic Knowledge Graph  • Activity Timeline & Git Backfill       │
└────────────────────────────────────────────────────────────────────────┘
```

---

## 3. Deep Dive: Reinforcement Learning & The Retrieval Pipeline

The heart of MemRL is its retrieval policy engine located in [`memrl/shared_memory/`](file:///Users/puneetgulia/.gemini/antigravity/scratch/MemRL/memrl/shared_memory/).

### 3.1 Why Reinforcement Learning for Memory?
In an active software repository, memory capacity is constrained by prompt context budgets. When an agent asks for context:
- Simple similarity often retrieves irrelevant syntactically similar items.
- MemRL frames memory retrieval as a **contextual bandit / tabular Q-learning problem**:
  - **State**: The incoming task/query embedding and project scope.
  - **Action**: Selecting a subset of memories to pack into the prompt token budget.
  - **Reward**: Explicit feedback (`useful` / `not_useful`), human verification (`accepted` / `rejected`), or indirect downstream success (passing tests, merged PRs).

### 3.2 The Two-Stage RL Retrieval Algorithm
Located in [`memrl/shared_memory/research_rl.py`](file:///Users/puneetgulia/.gemini/antigravity/scratch/MemRL/memrl/shared_memory/research_rl.py) and [`memrl/shared_memory/store.py`](file:///Users/puneetgulia/.gemini/antigravity/scratch/MemRL/memrl/shared_memory/store.py):

```
Incoming Query / Task Prompt
             │
             ▼
[Stage 1: Cosine Similarity Filter]  ──> Prunes to top candidate_k memories
             │
             ▼
[Stage 2: Joint Similarity & Q-Value Ranking]
  • z(sim) = normalized semantic similarity
  • z(Q)   = normalized learned utility Q-value
  • score  = weight_sim * z(sim) + weight_q * z(Q)
             │
             ▼
[Epsilon-Greedy Exploration (ε)] ──> With probability ε, explores under-retrieved memories
             │
             ▼
[Context Packer (`_pack`)]       ──> Packs items within token budget (e.g. 800-1200 tokens)
```

1. **Stage 1 (Similarity Pool)**:
   [`similarity_pool()`](file:///Users/puneetgulia/.gemini/antigravity/scratch/MemRL/memrl/shared_memory/research_rl.py#L205):
   - Computes cosine similarity between query embedding and stored memory vectors:
     $$\text{sim}(q, m) = \frac{\mathbf{v}_q \cdot \mathbf{v}_m}{\|\mathbf{v}_q\| \|\mathbf{v}_m\|}$$
   - Filters candidate items by similarity threshold and keeps the top `candidate_k` items.

2. **Stage 2 (Joint Scoring)**:
   [`select_memrl()`](file:///Users/puneetgulia/.gemini/antigravity/scratch/MemRL/memrl/shared_memory/research_rl.py#L147):
   - Combines normalized similarity and Q-value:
     $$\text{score}(m) = w_{\text{sim}} \cdot z(\text{sim}) + w_q \cdot z(Q_m)$$
   - Where $w_{\text{sim}} = 0.5$ and $w_q = 0.5$ by default.
   - If recency boost is enabled, recent items receive an additive adjustment.

3. **$\epsilon$-Greedy Exploration**:
   - With probability $\epsilon$ (default $0.05$ to $0.10$), the agent samples across the candidate pool to give newly proposed or rarely tested memories an opportunity to prove their utility.
   - For deterministic evaluations, $\epsilon = 0.0$.

4. **One-Step Q-Learning Update**:
   [`q_learning_update()`](file:///Users/puneetgulia/.gemini/antigravity/scratch/MemRL/memrl/shared_memory/research_rl.py#L90):
   When developer feedback arrives:
   $$Q_{t+1}(m) = Q_t(m) + \alpha \cdot \left[ R - Q_t(m) \right]$$
   - Direct feedback (`useful` / `not_useful`): $R \in \{+1.0, -1.0\}$.
   - Indirect feedback (passing automated pytest suites): $R = +0.1$ (`reward_merge_gain`).

### 3.3 Safe Deterministic Fallback (`hybrid-v1`)
Located in [`memrl/shared_memory/policies.py`](file:///Users/puneetgulia/.gemini/antigravity/scratch/MemRL/memrl/shared_memory/policies.py):
If the embedding service is unavailable or similarity threshold produces zero candidates, MemRL immediately falls back to `hybrid-v1`:
$$\text{score} = \text{WEIGHT}(status) + 3 \times \text{lexical\_matches} + 2 \times \text{type\_bonus} + 2 \times \text{confidence}$$
- **Status Weights**:
  - `verified`: **+8**
  - `implemented`: **+6**
  - `accepted` (Human confirmed): **+5**
  - `under_review`: **+2**
  - `proposed`: **+1**
  - `rejected`: **-5** (Permanently stripped from eligible context)
  - `superseded`: **-6** (Excluded)

---

## 4. File-by-File Code Structure & Directory Guide

### Core Python Daemon (`memrl/`)

| File Path | Description & Responsibility | Key Functions / Classes |
| :--- | :--- | :--- |
| [`memrl/shared_memory/service.py`](file:///Users/puneetgulia/.gemini/antigravity/scratch/MemRL/memrl/shared_memory/service.py) | **FastAPI Daemon Server (Port 8765)**. Exposes OS REST API endpoints for projects, reviews, roadmap, context, briefings, and knowledge pages. | `create_app()`, `os_reviews()`, `context()`, `os_roadmap()` |
| [`memrl/shared_memory/store.py`](file:///Users/puneetgulia/.gemini/antigravity/scratch/MemRL/memrl/shared_memory/store.py) | **Central SQLite Memory Store & Context Packing**. Handles connection pooling, table schemas, memory insertion, and prompt budget packing. | `SharedMemoryStore`, `record()`, `context()`, `bootstrap()`, `_pack()` |
| [`memrl/shared_memory/research_rl.py`](file:///Users/puneetgulia/.gemini/antigravity/scratch/MemRL/memrl/shared_memory/research_rl.py) | **Reinforcement Learning Engine**. Implements cosine scoring, Q-value estimation, epsilon-greedy sampling, and Q-learning updates. | `select_memrl()`, `similarity_pool()`, `q_learning_update()`, `RLConfig` |
| [`memrl/shared_memory/policies.py`](file:///Users/puneetgulia/.gemini/antigravity/scratch/MemRL/memrl/shared_memory/policies.py) | **Policy Resolver & Fallback Logic**. Implements `hybrid-v1`, `fifo`, and `lru` deterministic scoring algorithms. | `resolve()`, `order()`, `_hybrid()` |
| [`memrl/shared_memory/knowledge.py`](file:///Users/puneetgulia/.gemini/antigravity/scratch/MemRL/memrl/shared_memory/knowledge.py) | **Knowledge OS & Two-Step Verification**. Compiles knowledge pages, manages review queues, roadmaps, and continuity briefings. | `pending_reviews()`, `confirm_review()`, `create_briefing()`, `home()`, `roadmap()` |
| [`memrl/shared_memory/mcp.py`](file:///Users/puneetgulia/.gemini/antigravity/scratch/MemRL/memrl/shared_memory/mcp.py) | **Model Context Protocol (MCP) Server**. Exposes stdio tools to Cursor, Claude Code, and Antigravity. | `memory_context`, `memory_search`, `memory_record`, `memory_feedback` |
| [`memrl/shared_memory/hook.py`](file:///Users/puneetgulia/.gemini/antigravity/scratch/MemRL/memrl/shared_memory/hook.py) | **IDE Lifecycle Hooks Engine**. Intercepts `sessionStart`, `postToolUse`, and `stop` events from editors and injects project context. | `output_for()`, `render_session_context()`, `deliver()` |
| [`memrl/shared_memory/documents.py`](file:///Users/puneetgulia/.gemini/antigravity/scratch/MemRL/memrl/shared_memory/documents.py) | **Documentation Ingestor & Gemini Blueprint**. Parses `README.md`, `ARCHITECTURE.md`, dependencies, and extracts structured facts. | `ingest_project_docs()`, `_extract_markdown_entities()` |
| [`memrl/shared_memory/graph.py`](file:///Users/puneetgulia/.gemini/antigravity/scratch/MemRL/memrl/shared_memory/graph.py) | **Semantic Dependency & Repository Graph**. Stores code entities (files, modules, symbols) and relation edges in SQLite. | `structure()`, `search_project()`, `_entities()` |
| [`memrl/shared_memory/semantic.py`](file:///Users/puneetgulia/.gemini/antigravity/scratch/MemRL/memrl/shared_memory/semantic.py) | **Semantic Linker & Entity Classifier**. Detects features, architectural decisions, and genuine bug reports. | `derive()`, `_is_actual_problem()`, `semantic_pages()` |
| [`memrl/shared_memory/answer.py`](file:///Users/puneetgulia/.gemini/antigravity/scratch/MemRL/memrl/shared_memory/answer.py) | **Ask MemRL Engine**. Classifies questions (purpose, features, next steps, why), gathers citations, and synthesizes answers. | `answer()`, `_synthesize()` |
| [`memrl/shared_memory/llm_gemini.py`](file:///Users/puneetgulia/.gemini/antigravity/scratch/MemRL/memrl/shared_memory/llm_gemini.py) | **Gemini LLM Provider Bridge**. Calls Gemini 3.5 Flash for blueprint extraction and grounded synthesis. | `extract_blueprint()`, `synthesize_answer()` |

---

### Next.js Frontend Dashboard (`web/`)

| File Path | Description & Responsibility | Key Components |
| :--- | :--- | :--- |
| [`web/app/p/[projectId]/page.tsx`](file:///Users/puneetgulia/.gemini/antigravity/scratch/MemRL/web/app/p/[projectId]/page.tsx) | **Project Mission Control Overview**. Renders KPI summary tiles, Review Center, Delivery Phases, and Architectural Pillars. | `HomePage` |
| [`web/components/pending-reviews.tsx`](file:///Users/puneetgulia/.gemini/antigravity/scratch/MemRL/web/components/pending-reviews.tsx) | **Developer Review Center Component**. Interactive queue for confirming/rejecting AI proposals and restoring decisions. | `PendingReviews` |
| [`web/components/continuity-panel.tsx`](file:///Users/puneetgulia/.gemini/antigravity/scratch/MemRL/web/components/continuity-panel.tsx) | **Continuity & Handover Interface**. Generates and edits Resume, Handover, and Onboard Markdown packages. | `ContinuityPanel` |
| [`web/components/ask-panel.tsx`](file:///Users/puneetgulia/.gemini/antigravity/scratch/MemRL/web/components/ask-panel.tsx) | **Ask MemRL Interactive Assistant**. Q&A interface displaying citations, policy audit info, and 1-click roadmap task creation. | `AskPanel` |
| [`web/components/interactive-roadmap.tsx`](file:///Users/puneetgulia/.gemini/antigravity/scratch/MemRL/web/components/interactive-roadmap.tsx) | **Milestone Delivery Board**. Tracks phase completion percentages, task statuses (`open`, `accepted`, `done`). | `InteractiveRoadmap` |
| [`web/components/interactive-features.tsx`](file:///Users/puneetgulia/.gemini/antigravity/scratch/MemRL/web/components/interactive-features.tsx) | **Feature Inventory Matrix**. Live progress bars tracking implemented vs. proposed capabilities. | `InteractiveFeatures` |
| [`web/components/graph-view.tsx`](file:///Users/puneetgulia/.gemini/antigravity/scratch/MemRL/web/components/graph-view.tsx) | **Visual Knowledge Graph**. Interactive ReactFlow graph showing relations between files, modules, and decisions. | `GraphView` |
| [`web/lib/api.ts`](file:///Users/puneetgulia/.gemini/antigravity/scratch/MemRL/web/lib/api.ts) | **Frontend API Client**. Typed fetch wrapper connecting Next.js server components to the MemRL daemon. | `memrl()`, `projects()` |

---

## 5. End-to-End Data & Execution Lifecycle

### Lifecycle 1: Recording Knowledge & The Two-Step Guardrail
```
1. Coding Agent implements a feature in Cursor / IDE
   └── Calls `memory_record(type='decision', body='Use SQLite WAL because...')`
2. MemRL Daemon inserts into `shared_memories` with status: "proposed"
   └── Prevents AI hallucination from silently polluting ground truth
3. Developer opens Mission Control (`localhost:3000`)
   └── Developer Review Center highlights the pending proposal
4. Developer clicks "✓ Confirm"
   └── Status updates to "accepted" (Weight elevates from 1 to 5)
   └── Future agent sessions receive this confirmed memory at highest priority!
```

### Lifecycle 2: Prompt Context Injection & Retrieval
```
1. Agent starts a new session or prompts `memory_context(task="playlist ordering")`
2. MemRL executes `store.context()`:
   a. Embeds task prompt
   b. Filters top candidates via cosine similarity (`research_rl.similarity_pool`)
   c. Scores candidates via Joint Score: 0.5 * Sim + 0.5 * Q-value
   d. Applies status weight: Accepted (+5) over Proposed (+1)
   e. Explores with probability ε
   f. Packs top memories into 800-1200 token budget (`_pack`)
3. Agent receives grounded, prompt-tailored architectural context
```

---

## 6. The 5 Core Product Experiences (Demo Walkthrough)

During a demo, walk the audience through these 5 primary tabs in the web interface:

### 1. Mission Control Overview (`/p/[projectId]`)
- **Headline & Status Indicator**: Shows project purpose and active status (*"Activity recorded"*).
- **Interactive KPI Tiles**: 
  - *Roadmap Delivery* (% verified)
  - *Capabilities* (implemented / total)
  - *Arch Decisions* (architectural choices)
  - *Active Knowledge* (compiled pages & memories)
- **Developer Review Center**: 
  - Shows proposals pending human confirmation.
  - Demonstrates **Two-Step Verification**: click **Confirm** or **Reject** with immediate state transition.
- **Delivery Phases & Architectural Pillars**: Shows active roadmap progress and core architectural principles.

### 2. Continuity & Handover (`/p/[projectId]/continuity`)
Three distinct, purpose-driven intelligence packages:
1. **Resume Project (`kind="resume"`)**:
   - For an engineer returning to work.
   - Highlights: *Most recent activity*, *Unfinished work & immediate tasks*, *Recent decisions*, *Blockers*.
2. **Hand Over Project (`kind="handover"`)**:
   - For transferring ownership to another engineer, agent, or team.
   - Highlights: *System architecture*, *Implemented capabilities*, *Key technical decisions & rationale*, *Outstanding handover tasks*, *Tech stack*.
3. **Onboard Contributor (`kind="onboard"`)**:
   - For a developer onboarding to the codebase.
   - Highlights: *Prerequisites & stack*, *Architecture & layout*, *Conventions*, *Where to start*.
- Features built-in **Markdown Export** and in-place correction saving.

### 3. Ask MemRL (`/p/[projectId]/ask`)
- Natural-language Q&A interface grounded strictly in stored project memories.
- Intent classification: `purpose`, `features`, `next_steps`, `architecture`, `debugging`.
- Inspectable supporting evidence with direct links to knowledge pages, decisions, and files.
- Includes a **1-click action** to add proposed tasks or decisions directly into the active Roadmap!

### 4. Interactive Roadmap (`/p/[projectId]/roadmap`)
- Visual multi-phase timeline (e.g. Phase 1 through Phase 5).
- Displays phase completion percentages and task checkoff states.
- Allows developers to mark tasks as Done, reopen completed work, or add new milestones.

### 5. Features Inventory & Semantic Knowledge Graph (`/p/[projectId]/features` & `/knowledge`)
- Progress bars breaking down capabilities by domain.
- Knowledge pages dynamically compiled from stored memories.
- Interactive graph visualizing file-to-module imports and memory-to-decision links.

---

## 7. Demo Script & Anticipated Q&A

### Step-by-Step Demo Script (5–7 Minutes)

1. **The Hook (1 min)**:
   > *"Every time you open an AI coding agent like Cursor or Claude Code, it starts with amnesia. It has no idea what decisions you made yesterday or what milestone you're working on today. MemRL solves this by acting as an intelligent, continuous Memory OS powered by Reinforcement Learning."*

2. **The Dashboard & Two-Step Verification (2 min)**:
   > *"Here is the MemRL Mission Control for our SoundSpace project. Look at the Developer Review Center. When agents make architectural choices or complete features, they don't silently overwrite ground truth. They appear here as proposals. Watch: when I click 'Confirm', MemRL transitions this decision into accepted ground truth. From this moment on, our RL retrieval policy prioritizes it across every connected agent session."*

3. **Continuity & Zero-Friction Handover (1.5 min)**:
   > *"Notice our Continuity engine. If I step away for the weekend and click 'Resume project', it gives me immediate next steps, recent activity, and active blockers. But if I want to hand over the repository to another developer or agent, I click 'Hand over project'—and MemRL compiles a complete architecture and feature delivery package. Try 'Onboard contributor', and it presents tech prerequisites and architectural conventions."*

4. **Ask MemRL & Grounded Synthesis (1.5 min)**:
   > *"Let's ask: 'Why did we choose SQLite and SQLAlchemy?'. MemRL classifies the question, applies semantic similarity and learned Q-values to retrieve the exact architectural decision record, and provides full evidence citations—without hallucinating fake explanations."*

---

### Anticipated Questions & Answers

**Q: Where is data stored? Do I need an external vector database?**  
**A:** No external vector database or cloud account is required. MemRL is 100% local-first. Everything is persisted in SQLite with Write-Ahead Logging (WAL) in `~/.local/share/memrl/shared_memory.sqlite3`. It provides fast ACID guarantees and zero external infrastructure dependencies.

**Q: How does MemRL decide what context to send to the agent?**  
**A:** MemRL uses a two-stage retrieval pipeline: Stage 1 uses cosine similarity over vector embeddings to select candidate memories. Stage 2 ranks candidates using a joint score: $0.5 \times \text{Similarity} + 0.5 \times Q\text{-value}$ plus human-confirmed status bonuses. An epsilon-greedy mechanism occasionally explores less-retrieved memories, and an adaptive context packer packs items strictly into the token budget (800–1200 tokens).

**Q: How do coding agents communicate with MemRL?**  
**A:** Through standard Model Context Protocol (MCP) tools (`memory_context`, `memory_search`, `memory_record`, `memory_feedback`) and IDE lifecycle hooks (`sessionStart`, `postToolUse`). MemRL integrates with Cursor, Claude Code, Antigravity, and OpenAI Codex.

**Q: What happens if an AI agent suggests incorrect information?**  
**A:** That is why MemRL enforces **Two-Step Verification**. Agent-generated memories start with status `proposed`. They cannot overwrite existing knowledge pages until a human confirms them in the Developer Review Center. If rejected, they are assigned negative reward and permanently excluded from agent context.
