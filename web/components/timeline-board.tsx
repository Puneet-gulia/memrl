"use client";

import { useRouter } from "next/navigation";
import { useState } from "react";

export function TimelineBoard({ projectId, entries }: { projectId: string; entries: { id: string; at: string; category: string; agent: string; title: string; detail: string; page: string | null }[] }) {
  const router = useRouter();
  const [category, setCategory] = useState("");
  const [agent, setAgent] = useState("");
  const [query, setQuery] = useState("");
  return (
    <div>
      <form className="mt-6 flex flex-wrap gap-2 text-sm" onSubmit={(event) => { event.preventDefault(); const params = new URLSearchParams(); if (category) params.set("category", category); if (agent) params.set("agent", agent); if (query) params.set("q", query); router.push(`/p/${projectId}/timeline?${params}`); }}>
        <input className="rounded-md border bg-transparent px-2 py-1" style={{ borderColor: "var(--line)" }} placeholder="Category" value={category} onChange={(event) => setCategory(event.target.value)} />
        <input className="rounded-md border bg-transparent px-2 py-1" style={{ borderColor: "var(--line)" }} placeholder="Agent" value={agent} onChange={(event) => setAgent(event.target.value)} />
        <input className="rounded-md border bg-transparent px-2 py-1" style={{ borderColor: "var(--line)" }} placeholder="Component or feature" value={query} onChange={(event) => setQuery(event.target.value)} />
        <button className="rounded-md border px-3 py-1" style={{ borderColor: "var(--line)" }}>Filter</button>
      </form>
      {entries.length === 0 ? <p className="mt-8 text-sm">No meaningful history matches this filter.</p> : (
        <ol className="mt-8 border-l pl-5" style={{ borderColor: "var(--line)" }}>
          {entries.map((entry) => (
            <li key={entry.id} className="mb-6">
              <p className="text-xs quiet">{entry.at} · {entry.category} · {entry.agent}</p>
              <p className="mt-1 leading-6">{entry.title}</p>
              {entry.detail ? <p className="quiet text-sm">{entry.detail}</p> : null}
              {entry.page ? <a className="text-sm underline" href={`/p/${projectId}/knowledge/${entry.page}`}>Open {entry.page}</a> : null}
            </li>
          ))}
        </ol>
      )}
    </div>
  );
}
