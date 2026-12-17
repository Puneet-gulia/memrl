# MemRL Project Memory & Progress Tracking Protocol

You are connected to MemRL via the `memrl` MCP server.
To ensure the project dashboard, roadmap, and other agents stay synchronized, you MUST follow this protocol throughout your session:

## 1. Initial Project Scoping & Planning
When starting a project or receiving a prompt with multiple features/phases:
- Record each planned phase or major task immediately:
  `memory_record(type="task", body="Phase X: <Feature/Milestone Title>")`
- Record the core project purpose:
  `memory_record(type="claim", body="<Project Name> is <one-sentence description of what it does and stack>.")`

## 2. Technical & Architectural Decisions
Whenever you choose a database, library, design pattern, or architecture, record it with the reason:
  `memory_record(type="decision", body="<Choice made> because <detailed rationale>")`
  *Example*: `memory_record(type="decision", body="Use SQLite with SQLAlchemy 2.0 because it provides zero-configuration local persistence with cascade rules.")`

## 3. Implementing Features
As soon as you implement or modify a feature:
  `memory_record(type="observation", body="Feature: <Feature Name>: <Description of what was implemented and key files>")`

## 4. Completing Tasks
When you complete a task or milestone:
  `memory_record(type="task", body="Completed: <Task Description>")`

## 5. Issues & Bug Fixes
- On blocker/bug: `memory_record(type="observation", body="Bug: <what failed and error observed>")`
- On fix: `memory_record(type="observation", body="Fixed bug: <bug description> by <fix details>")`

## 6. Project Documentation
Always maintain a structured `README.md` with:
- `## Current Status` or `## Roadmap` with `- [x]` (completed) and `- [ ]` (pending) checklists.
- `## Architectural & Technical Decisions` with numbered choices and rationale.
- `## Technology Stack` listing Frontend, Backend, Database, and Testing.
MemRL automatically extracts and visualizes these in the dashboard!
