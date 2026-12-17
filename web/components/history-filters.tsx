"use client";

import { useRouter } from "next/navigation";
import { useState } from "react";

const CATEGORIES = [
  ["", "All activity"],
  ["file_edit", "File changes"],
  ["git", "Git"],
  ["test_result", "Tests"],
  ["error", "Problems"],
  ["decision", "Decisions"],
  ["task", "Tasks"],
  ["experiment_result", "Experiments"],
  ["session_start", "Session starts"],
  ["session_stop", "Session ends"],
  ["tool_use", "Tool activity"],
];

export function HistoryFilters({
  projectId,
  view,
  category,
  agent,
  query,
  since,
  until,
}: {
  projectId: string;
  view: string;
  category: string;
  agent: string;
  query: string;
  since: string;
  until: string;
}) {
  const router = useRouter();
  const [state, setState] = useState({ category, agent, query, since, until });
  function apply(event: React.FormEvent) {
    event.preventDefault();
    const params = new URLSearchParams();
    params.set("view", view || "sessions");
    if (state.category) params.set("category", state.category);
    if (state.agent) params.set("agent", state.agent);
    if (state.query) params.set("q", state.query);
    if (state.since) params.set("since", state.since);
    if (state.until) params.set("until", state.until);
    router.push(`/p/${projectId}/timeline?${params}`);
  }
  return (
    <form className="mt-6 grid gap-2 sm:grid-cols-2 lg:grid-cols-6" onSubmit={apply}>
      <select className="field" value={state.category} onChange={(event) => setState({ ...state, category: event.target.value })}>
        {CATEGORIES.map(([value, label]) => <option key={value || "all"} value={value}>{label}</option>)}
      </select>
      <input className="field" placeholder="Agent" value={state.agent} onChange={(event) => setState({ ...state, agent: event.target.value })} />
      <input className="field" placeholder="Search history" value={state.query} onChange={(event) => setState({ ...state, query: event.target.value })} />
      <input className="field" type="date" aria-label="From" value={state.since} onChange={(event) => setState({ ...state, since: event.target.value })} />
      <input className="field" type="date" aria-label="To" value={state.until} onChange={(event) => setState({ ...state, until: event.target.value })} />
      <button className="rounded-md px-3 py-2 text-sm text-white" style={{ background: "var(--accent)" }}>Apply</button>
    </form>
  );
}
