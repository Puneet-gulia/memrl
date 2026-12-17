"use client";

import { useState } from "react";

const OBJECTIVES = ["development", "resume", "handover", "onboarding", "debugging"];

const PROMPT_SUGGESTIONS = [
  "What is this project and what is it trying to achieve?",
  "What features does it contain, and how are they structured?",
  "What are the core architectural decisions?",
  "What has happened during development so far?",
  "What should I work on next?",
  "What are the unresolved issues or blockers?",
];

type Source = { kind: string; id: string; status: string; text: string; role?: string };
type Section = { heading?: string; text: string };
type Hit = { kind: string; id: string; title: string; why: string; current: boolean };
type Answer = { answer: string; sections?: Section[]; uncertainties?: string[]; uncertain: boolean; intent?: string; policy?: string; fallback?: string; mode?: string; sources: Source[] };

export function AskPanel({ projectId }: { projectId: string }) {
  const [question, setQuestion] = useState("Why did we choose SQLite?");
  const [objective, setObjective] = useState("development");
  const [result, setResult] = useState<Answer | null>(null);
  const [hits, setHits] = useState<Hit[]>([]);
  const [error, setError] = useState("");
  const [pending, setPending] = useState(false);

  // Quick action states
  const [actionTab, setActionTab] = useState<"task" | "decision">("task");
  const [taskInput, setTaskInput] = useState("");
  const [decisionInput, setDecisionInput] = useState("");
  const [rationaleInput, setRationaleInput] = useState("");
  const [actionMessage, setActionMessage] = useState("");
  const [savingAction, setSavingAction] = useState(false);

  async function submitQuery(q: string, obj: string = objective) {
    if (!q.trim() || q.trim().length < 3) {
      setError("Please enter a question with at least 3 characters.");
      return;
    }
    setError("");
    setPending(true);
    try {
      const response = await fetch(`/api/memrl/projects/${projectId}/ask`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: q, objective: obj }),
      });
      const data = await response.json();
      if (!response.ok) {
        setError(typeof data.detail === "string" ? data.detail : "Ask failed.");
        return;
      }
      setResult(data);
    } catch {
      setError("Ask could not reach the project memory.");
    } finally {
      setPending(false);
    }
  }

  async function handleAddTask() {
    if (!taskInput.trim()) return;
    setSavingAction(true);
    setActionMessage("");
    try {
      const response = await fetch(`/api/memrl/projects/${projectId}/tasks`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ body: taskInput.trim(), status: "accepted" }),
      });
      if (response.ok) {
        setActionMessage(`Added task to Roadmap: "${taskInput.trim()}"`);
        setTaskInput("");
      } else {
        setActionMessage(`Failed to add task: ${await response.text()}`);
      }
    } catch {
      setActionMessage("Could not contact server to add task.");
    } finally {
      setSavingAction(false);
    }
  }

  async function handleAddDecision() {
    if (!decisionInput.trim()) return;
    setSavingAction(true);
    setActionMessage("");
    try {
      const response = await fetch(`/api/memrl/projects/${projectId}/decisions`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ body: decisionInput.trim(), rationale: rationaleInput.trim() }),
      });
      if (response.ok) {
        setActionMessage(`Recorded decision: "${decisionInput.trim()}"`);
        setDecisionInput("");
        setRationaleInput("");
      } else {
        setActionMessage(`Failed to record decision: ${await response.text()}`);
      }
    } catch {
      setActionMessage("Could not contact server to record decision.");
    } finally {
      setSavingAction(false);
    }
  }

  return (
    <div className="mt-6">
      {/* Suggestion prompt pills */}
      <div className="mb-4">
        <p className="quiet text-xs uppercase tracking-wider mb-2 font-medium">Suggested questions</p>
        <div className="flex flex-wrap gap-2">
          {PROMPT_SUGGESTIONS.map((prompt) => (
            <button
              key={prompt}
              type="button"
              className="chip hover:border-[var(--accent)] hover:text-[var(--accent)] text-xs text-left cursor-pointer transition-colors"
              onClick={() => {
                setQuestion(prompt);
                submitQuery(prompt);
              }}
            >
              {prompt}
            </button>
          ))}
        </div>
      </div>

      <form
        onSubmit={(event) => {
          event.preventDefault();
          submitQuery(question);
        }}
      >
        <textarea
          className="min-h-28 w-full rounded-md border bg-transparent p-3 text-sm"
          style={{ borderColor: "var(--line)" }}
          value={question}
          onChange={(event) => setQuestion(event.target.value)}
          placeholder="Ask anything about architecture, features, history, or next steps..."
        />
        <div className="mt-3 flex flex-wrap items-center gap-3 text-sm">
          <label className="quiet">
            Objective
            <select
              className="ml-2 rounded-md border bg-transparent px-2 py-1"
              style={{ borderColor: "var(--line)" }}
              value={objective}
              onChange={(event) => setObjective(event.target.value)}
            >
              {OBJECTIVES.map((item) => (
                <option key={item}>{item}</option>
              ))}
            </select>
          </label>
          <button
            type="submit"
            className="rounded-md px-3 py-2 text-white disabled:opacity-60"
            style={{ background: "var(--accent)" }}
            disabled={pending}
          >
            {pending ? "Looking through the project…" : "Ask MemRL"}
          </button>
          <button
            type="button"
            className="rounded-md border px-3 py-2"
            style={{ borderColor: "var(--line)" }}
            onClick={async () => {
              const response = await fetch(`/api/memrl/projects/${projectId}/search?q=${encodeURIComponent(question)}`);
              const data = await response.json();
              setHits(response.ok ? data.hits || [] : []);
            }}
          >
            Search records
          </button>
        </div>
      </form>

      {error ? <p className="mt-4 text-sm" style={{ color: "var(--warn)" }}>{error}</p> : null}

      {result ? (
        <div className="mt-8 max-w-3xl">
          <div className="rounded-xl border p-6 panel" style={{ borderColor: "var(--line)" }}>
            <p className="quiet text-xs uppercase tracking-widest font-semibold">Answer</p>
            {result.sections?.length ? (
              result.sections.map((section) => (
                <section key={section.heading || section.text} className="mt-4">
                  {section.heading ? <h2 className="serif text-xl font-medium">{section.heading}</h2> : null}
                  <p className="mt-1 text-base leading-7">{section.text}</p>
                </section>
              ))
            ) : (
              <p className="mt-3 whitespace-pre-wrap text-base leading-7">{result.answer}</p>
            )}

            {result.uncertainties?.length ? (
              <div className="mt-4 rounded-md p-3 text-xs" style={{ background: "var(--warn-soft)", color: "var(--warn)" }}>
                <p className="font-semibold uppercase tracking-wider">Uncertainties / Gaps</p>
                <ul className="mt-1 list-disc pl-4 space-y-1">
                  {result.uncertainties.map((u, i) => (
                    <li key={i}>{u}</li>
                  ))}
                </ul>
              </div>
            ) : null}
          </div>

          {/* Quick action: Save follow-up to project knowledge */}
          <div className="mt-6 rounded-xl border p-4" style={{ borderColor: "var(--line)" }}>
            <div className="flex items-center gap-3">
              <button
                type="button"
                className={`text-xs uppercase tracking-wider font-semibold pb-1 border-b-2 transition-colors ${actionTab === "task" ? "border-[var(--accent)] text-[var(--accent)]" : "border-transparent quiet"}`}
                onClick={() => setActionTab("task")}
              >
                + Add Task to Roadmap
              </button>
              <button
                type="button"
                className={`text-xs uppercase tracking-wider font-semibold pb-1 border-b-2 transition-colors ${actionTab === "decision" ? "border-[var(--accent)] text-[var(--accent)]" : "border-transparent quiet"}`}
                onClick={() => setActionTab("decision")}
              >
                + Record Decision
              </button>
            </div>
            
            {actionTab === "task" ? (
              <div className="mt-3 flex gap-2">
                <input
                  type="text"
                  className="flex-1 rounded-md border bg-transparent px-3 py-1.5 text-xs"
                  style={{ borderColor: "var(--line)" }}
                  placeholder="e.g. Implement cache invalidation for blueprint"
                  value={taskInput}
                  onChange={(e) => setTaskInput(e.target.value)}
                />
                <button
                  type="button"
                  className="rounded-md px-3 py-1.5 text-xs text-white disabled:opacity-50"
                  style={{ background: "var(--accent)" }}
                  disabled={savingAction || !taskInput.trim()}
                  onClick={handleAddTask}
                >
                  {savingAction ? "Saving..." : "Add to Roadmap"}
                </button>
              </div>
            ) : (
              <div className="mt-3 space-y-2">
                <div className="flex gap-2">
                  <input
                    type="text"
                    className="flex-1 rounded-md border bg-transparent px-3 py-1.5 text-xs"
                    style={{ borderColor: "var(--line)" }}
                    placeholder="Decision text (e.g. Use SQLite WAL for local ACID persistence)"
                    value={decisionInput}
                    onChange={(e) => setDecisionInput(e.target.value)}
                  />
                  <input
                    type="text"
                    className="flex-1 rounded-md border bg-transparent px-3 py-1.5 text-xs"
                    style={{ borderColor: "var(--line)" }}
                    placeholder="Rationale / because... (optional)"
                    value={rationaleInput}
                    onChange={(e) => setRationaleInput(e.target.value)}
                  />
                  <button
                    type="button"
                    className="rounded-md px-3 py-1.5 text-xs text-white disabled:opacity-50"
                    style={{ background: "var(--accent)" }}
                    disabled={savingAction || !decisionInput.trim()}
                    onClick={handleAddDecision}
                  >
                    {savingAction ? "Saving..." : "Record Decision"}
                  </button>
                </div>
              </div>
            )}
            
            {actionMessage ? (
              <p className="mt-2 text-xs font-medium" style={{ color: "var(--accent)" }}>{actionMessage}</p>
            ) : null}
          </div>

          {result.sources.length ? <h3 className="serif mt-8 text-xl">Supporting evidence</h3> : null}
          <ul className="mt-3 space-y-2 text-sm">
            {result.sources.map((source) => (
              <li key={`${source.kind}-${source.id}-${source.text}`}>
                <details className="rounded-lg border p-3" style={{ borderColor: "var(--line)" }}>
                  <summary className="cursor-pointer font-medium">
                    <a href={sourceHref(projectId, source)} className="underline">{sourceLabel(source.kind)}</a>{" "}
                    <span className="quiet font-normal">({source.role || source.status})</span>
                  </summary>
                  <p className="mt-2 text-xs leading-6 quiet whitespace-pre-wrap">{source.text}</p>
                </details>
              </li>
            ))}
          </ul>

          <details className="quiet mt-6 text-xs">
            <summary className="cursor-pointer">How this answer was assembled</summary>
            <p className="mt-2 leading-5">
              Memories were retrieved using the project policy ({result.policy || "memrl"}
              {result.fallback ? `, then ${result.fallback}` : ""}). Question classified as &ldquo;{result.intent || "general"}&rdquo;. Synthesis mode: {result.mode}. Provider: {result.mode === "evidence-summary" ? "deterministic synthesis" : "Gemini model synthesis"}.
            </p>
          </details>
        </div>
      ) : null}

      {hits.length ? (
        <ul className="mt-6 space-y-2 text-sm">
          {hits.map((hit) => (
            <li key={`${hit.kind}-${hit.id}`} className="border-b pb-2" style={{ borderColor: "var(--line)" }}>
              {hit.kind} · {hit.title} <span className="quiet">· {hit.why} · {hit.current ? "current" : "historical"}</span>
            </li>
          ))}
        </ul>
      ) : null}
    </div>
  );
}

function sourceLabel(kind: string) {
  return (
    ({
      memory: "Memory",
      "memory-link": "Superseded record",
      relation: "Repository connection",
      page: "Knowledge page",
      decision: "Decision",
      feature: "Feature",
      problem: "Problem",
      file: "File",
    } as Record<string, string>)[kind] || "Record"
  );
}

function sourceHref(projectId: string, source: Source) {
  if (source.kind === "memory" || source.kind === "memory-link") return `/p/${projectId}/memory/${source.id}`;
  if (source.kind === "page") return `/p/${projectId}/knowledge/${source.id}`;
  if (source.kind === "file" || source.kind === "module" || source.kind === "symbol") return `/p/${projectId}/knowledge`;
  return `/p/${projectId}/timeline`;
}
