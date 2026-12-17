"use client";

import { useState } from "react";

const KINDS = [
  ["resume", "Resume project", "A briefing for returning to unfinished work."],
  ["handover", "Hand over project", "A package for another developer, agent, or team."],
  ["onboard", "Onboard contributor", "How the project is structured and where to start."],
] as const;

type Briefing = { id: string; title: string; body: string; agent_context?: { text?: string; items?: { id: string; body: string }[]; policy?: string } };

export function ContinuityPanel({ projectId }: { projectId: string }) {
  const [briefing, setBriefing] = useState<Briefing | null>(null);
  const [draft, setDraft] = useState("");
  const [message, setMessage] = useState("");
  async function generate(kind: string) {
    setMessage("");
    const response = await fetch(`/api/memrl/projects/${projectId}/briefings`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ kind }) });
    const data = await response.json();
    if (!response.ok) { setMessage(typeof data.detail === "string" ? data.detail : "Could not generate the briefing."); return; }
    setBriefing(data);
    setDraft(data.body);
  }
  return (
    <div>
      <div className="mt-8 grid gap-4 md:grid-cols-3">
        {KINDS.map(([kind, title, copy]) => (
          <button key={kind} className="panel rounded-xl p-4 text-left" onClick={() => generate(kind)}>
            <span className="serif text-xl">{title}</span>
            <span className="quiet mt-2 block text-sm leading-6">{copy}</span>
          </button>
        ))}
      </div>
      {message ? <p className="mt-4 text-sm" style={{ color: "var(--warn)" }}>{message}</p> : null}
      {briefing ? (
        <form className="mt-8" onSubmit={async (event) => {
          event.preventDefault();
          const response = await fetch(`/api/memrl/projects/${projectId}/briefings/${briefing.id}`, { method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ body: draft }) });
          setMessage(response.ok ? "Briefing saved." : "The briefing was not saved.");
        }}>
          <h2 className="serif text-3xl">{briefing.title}</h2>
          <textarea className="mt-4 min-h-80 w-full rounded-md border bg-transparent p-3 text-sm leading-6" style={{ borderColor: "var(--line)" }} value={draft} onChange={(event) => setDraft(event.target.value)} />
          <div className="mt-3 flex gap-3 text-sm">
            <button className="rounded-md px-3 py-2 text-white" style={{ background: "var(--accent)" }}>Save corrections</button>
            <button type="button" className="rounded-md border px-3 py-2" style={{ borderColor: "var(--line)" }} onClick={() => {
              const blob = new Blob([draft], { type: "text/markdown" });
              const url = URL.createObjectURL(blob);
              const link = document.createElement("a");
              link.href = url;
              link.download = `${briefing.title.toLowerCase().replace(/\s+/g, "-")}.md`;
              link.click();
              URL.revokeObjectURL(url);
            }}>Export Markdown</button>
          </div>
          {briefing.agent_context ? (
            <div className="mt-6">
              <h3 className="serif text-xl">Context for the coding agent</h3>
              <p className="quiet mt-1 text-xs">Selected by the MemRL retrieval policy ({briefing.agent_context.policy || "memrl"}) for this objective.</p>
              <ul className="mt-3 space-y-2 text-sm">
                {(briefing.agent_context.items || []).map((item) => <li key={item.id}>{item.body}</li>)}
              </ul>
              {(briefing.agent_context.items || []).length === 0 ? <p className="mt-2 text-sm">The retrieval policy returned no memory inside the context budget.</p> : null}
            </div>
          ) : null}
        </form>
      ) : null}
    </div>
  );
}
