# MemRL: Project Companion for Software Developers
### Understand your project, track its development, and navigate what comes next

[![Python 3.10+](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Tests: 101 Passed](https://img.shields.io/badge/tests-101%20passed-brightgreen.svg)](tests/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688.svg)](https://fastapi.tiangolo.com/)
[![Next.js](https://img.shields.io/badge/Next.js-14.2-black.svg)](https://nextjs.org/)

---

## What is MemRL?

MemRL is an intelligent **Project Companion for software developers**.

> **"Give MemRL a software project. It understands the project, tracks its development, and helps you understand what has happened and what needs to happen next."**

MemRL continuously monitors your codebase, documentation, and IDE development activity to answer five fundamental questions:

1. **What is this project, and what is it trying to achieve?**
2. **What features does it contain, and how are they structured?**
3. **How much progress has been made?**
4. **What has happened during development so far?**
5. **What should I work on next?**

MemRL is a human-facing software product designed to give developers immediate, grounded clarity on any codebase without exposing confusing internal scores or raw graph databases.

---

## Core Capabilities

### 1. Project Understanding & Blueprint Extraction
When a repository is opened, MemRL automatically inspects documentation (`README.md`, `ARCHITECTURE.md`, technical specifications, and package manifests) to construct a structured **Project Blueprint**:
- **Project Overview & Purpose**: Core objectives extracted directly from documentation.
- **Technology Stack**: Declared dependencies and observed framework components.
- **Feature Inventory**: Named features, their scope, and related modules.
- **Milestones & Tasks**: Open roadmap items, planned milestones, and documented constraints.
- **Grounded Provenance**: Information is strictly categorized as **documented**, **inferred**, or **unknown**. MemRL never invents missing rationale or unrecorded facts.

### 2. Development Intelligence from Cursor, Antigravity, Claude Code & Codex
Through native hooks (`.cursor/hooks.json`, `.agents/hooks.json`, `.claude/settings.json`, `.codex/hooks.json`) installed via `python3 -m memrl.shared_memory.cli setup --apply`, MemRL continuously captures development activity:
- File edits, additions, and deletions.
- Git commits and branch operations.
- Test suite executions and test outcomes.
- Architectural decisions made during pair-programming sessions.
- Automatically clusters raw events into coherent **Development Sessions** with grounded summaries.

### 3. Two-Step Verification
To guarantee documentation integrity, MemRL enforces a strict verification invariant:
* **Step 1 — AI Proposes**: Development activity or documentation changes generate proposed updates.
* **Step 2 — Developer Confirms**: Proposals appear under **Pending reviews** on the Overview dashboard and in the Page Editor. Only confirmed changes modify official project knowledge. Confirmed information is never silently overwritten.

### 4. Grounded Question Answering (Ask MemRL)
Ask natural language questions about the project's architecture, decisions, and history:
- Answers cite specific stored memory records, commits, and documentation excerpts.
- If an architectural decision lacks an explicit reason (e.g., no "because" clause was written), MemRL explicitly states that the reason was not recorded rather than hallucinating intent.

### 5. Outcome-Driven Reinforcement Learning Memory Manager
Under the hood, MemRL uses an outcome-driven **tabular Q-learning** memory manager (`memrl/shared_memory/research_rl.py`):
- Learns what facts to prioritize for context injection under strict token budgets.
- Updates memory utility based on downstream query hits and supersession signals.
- Includes a deterministic `hybrid-v1` lexical fallback for cold-start and threshold protection.

---

## The Dashboard Experience

The Next.js companion interface is organized into clean, modern views:

1. **Overview** (`/p/[projectId]`): Project purpose, status indicators, overall progress, tech stack, pending reviews, open tasks, recorded blockers, and resume state.
2. **Features** (`/p/[projectId]/features`): Complete feature inventory with implementation progress bars, status badges (`implemented`, `proposed`, `unknown`), and supporting evidence.
3. **Roadmap** (`/p/[projectId]/roadmap`): Visual milestone cards, task progress (`X% complete`), separated open vs. completed task lists, and architectural decisions.
4. **Activity** (`/p/[projectId]/activity`): Comprehensive development history with session cards, file change breakdowns, and chronological event timelines.
5. **Ask MemRL** (`/p/[projectId]/ask`): Evidence-backed natural language query interface with citations.
6. **Continuity** (`/p/[projectId]/continuity`): Project resume, handover, and contributor onboarding briefings with RL-selected coding agent context.
7. **Knowledge** (`/p/[projectId]/knowledge`): Compiled project knowledge pages with two-step verification and revision history.

---

## System Architecture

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

For detailed specifications, see [ARCHITECTURE.md](ARCHITECTURE.md), [DEMO_AND_ARCHITECTURE_GUIDE.md](docs/DEMO_AND_ARCHITECTURE_GUIDE.md), and the [Technical Architecture & Demo Guide (PDF)](docs/MemRL_Technical_Architecture_and_Demo_Guide.pdf).

---

## Quickstart

### 1. Prerequisites
- Python 3.10, 3.11, or 3.12
- Node.js 18+ & npm

### 2. Install Package & Dependencies
```bash
# Clone the repository
git clone https://github.com/Puneet-gulia/memrl.git
cd memrl

# Install Python package in editable mode
pip install -e ".[dev]"

# Install frontend dependencies
cd web && npm install && cd ..
```

### 3. Launch the MemRL Project Companion
Run both the FastAPI memory daemon and the Next.js dashboard with a single command:

```bash
python3 -m memrl.shared_memory.cli os
```

- **Dashboard**: `http://localhost:3000`
- **Memory Daemon API**: `http://127.0.0.1:8765`

### 4. Install Hooks in a Target Project (Optional)
```bash
python3 -m memrl.shared_memory.cli setup --repo-root /path/to/your/project --apply
```

### 5. Run the Test Suite
MemRL includes 101 unit and integration tests covering the complete pipeline:
```bash
pytest tests/ -v
```

---

## Empirical Benchmark Results (Historical Research Foundation)

> **Note:** The table below reports results from the **historical v1 synthetic stream simulation** (archived under [`archive/`](archive/)), which originally validated MemRL's outcome-driven tabular Q-learning formulation under strict capacity constraints. For evaluating the **current shared-memory Project Companion retrieval policy** (`memrl` vs `hybrid-v1`, `fifo`, `lru`) on real project memory and token budgets, run `python3 -m memrl.shared_memory.cli evaluate` (implemented in [`memrl/shared_memory/evaluate.py`](memrl/shared_memory/evaluate.py)).

*Historical v1 simulation benchmark across 20 holdout seeds ($C=10, \sigma=0.2$):*

| Strategy | Episode Reward (Mean $\pm$ Std) | Task Success Rate | Memory Utilisation | Retrieval Precision | Context Cost | Normalized Reward |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **No Memory** | $-315.20 \pm 36.17$ | $0.00\%$ | $0.00\%$ | $0.00\%$ | $0.00$ | $0.000$ |
| **Random** | $-244.03 \pm 64.73$ | $13.10\%$ | $73.94\%$ | $10.15\%$ | $4.94$ | $0.131$ |
| **Importance Threshold** | $-170.49 \pm 51.87$ | $24.08\%$ | $78.58\%$ | $8.27\%$ | $11.48$ | $0.266$ |
| **MemRL (Q-Learning)** | **$-146.15 \pm 77.24$** | **$27.25\%$** | **$77.32\%$** | **$12.01\%$** | **$8.99$** | **$0.311$** |
| **FIFO** | $-65.71 \pm 62.99$ | $39.45\%$ | $92.94\%$ | $13.15\%$ | $11.82$ | $0.459$ |
| **LRU** | $-36.91 \pm 60.61$ | $43.29\%$ | $92.94\%$ | $14.43\%$ | $11.82$ | $0.511$ |
| **LFU** | $-27.01 \pm 56.54$ | $44.83\%$ | $92.94\%$ | $14.94\%$ | $11.82$ | $0.530$ |
| **Store Everything (unlimited)** | $+85.10 \pm 82.54$ | $66.41\%$ | $30.64\%$ | $22.14\%$ | $11.82$ | $0.736$ |
| **Oracle Upper Bound (Bélády)** | **$+228.91 \pm 65.05$** | **$80.33\%$** | **$89.64\%$** | **$47.01\%$** | **$6.76$** | **$1.000$** |

For research details, see [`docs/REPORT.md`](docs/REPORT.md) and [`docs/RESEARCH_REDESIGN.md`](docs/RESEARCH_REDESIGN.md).

---

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
