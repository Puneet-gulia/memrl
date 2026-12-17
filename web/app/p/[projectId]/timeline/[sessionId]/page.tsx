import Link from "next/link";
import type { ReactNode } from "react";
import { memrl } from "@/lib/api";

export const dynamic = "force-dynamic";

type Entry = {
  id: string; at: string; label: string; title: string; detail: string; agent: string; category: string;
  session_id: string; memory_id: string | null; event_id: string | null; page: string | null; paths: string[];
  commit_subject: string | null; failed: boolean;
};
type Memory = { id: string; type: string; status: string; body: string; agent: string; session_id: string; source_ref: string | null; created_at: string };
type FileChange = { path: string; count: number; operations: string[]; events: string[]; agents: string[]; observations: string[]; commit: { event_id: string; subject: string | null; at: string } | null; label: string };
type Detail = {
  session: {
    id: string; recorded_session: boolean; agents: string[]; started_at: string | null; ended_at: string | null;
    first_event_at: string | null; last_event_at: string | null; duration_label: string | null; objective: string | null;
    objective_basis: string | null; summary: string | null; event_count: number; memory_count: number;
  };
  events: Entry[];
  files: FileChange[];
  commits: Entry[];
  tests: Entry[];
  problems: Entry[];
  decisions: Memory[];
  memories: Memory[];
  pages: { slug: string; title: string; status: string }[];
  outstanding: Memory[];
  neighbors: { newer: string | null; older: string | null };
  repository?: { commits: { hash: string; message: string; origin: string }[]; related_sessions: string[]; modules: string[]; shared_work?: { session_id: string; topic: string; relation: string; origin: string }[] };
};

export default async function SessionPage({ params }: { params: { projectId: string; sessionId: string } }) {
  let detail: Detail | null = null;
  let error = "";
  try {
    detail = await memrl<Detail>(`projects/${params.projectId}/sessions/${encodeURIComponent(params.sessionId)}`);
  } catch (reason) {
    error = reason instanceof Error ? reason.message : "This session could not be loaded.";
  }
  if (!detail) return <p className="text-sm" style={{ color: "var(--warn)" }}>{error || "This session is not in the project memory."}</p>;
  const session = detail.session;
  return (
    <div className="mx-auto max-w-4xl">
      <Link href={`/p/${params.projectId}/activity`} className="text-sm underline">← Back to Activity</Link>
      <p className="mt-4 text-xs uppercase tracking-[0.16em] quiet">
        {session.recorded_session
          ? "Development Session"
          : session.agents.includes("project-documents")
          ? "Project Documentation Baseline"
          : "Development Activity"}
      </p>
      <h1 className="serif mt-2 text-4xl leading-tight">{session.objective || "Captured development activity"}</h1>
      {session.objective_basis ? <p className="quiet mt-2 text-xs">{session.objective_basis}.</p> : null}
      <p className="mt-4 max-w-2xl leading-7">{session.summary || "No summary could be made from the stored records."}</p>
      
      {session.recorded_session ? (
        <dl className="mt-6 grid gap-4 text-sm sm:grid-cols-2">
          <Fact label="Agent" value={session.agents.length ? session.agents.join(", ") : "Not recorded"} />
          <Fact label="Session id" value={session.id} />
          <Fact label="Started" value={session.started_at || "Time not recorded"} />
          <Fact label="Ended" value={session.ended_at || "Time not recorded"} />
          <Fact label="Duration" value={session.duration_label || "In progress or duration not recorded"} />
          <Fact label="First and last record" value={session.first_event_at ? `${session.first_event_at} → ${session.last_event_at || session.first_event_at}` : "Time not recorded"} />
        </dl>
      ) : (
        <dl className="mt-6 grid gap-4 text-sm sm:grid-cols-2">
          <Fact label="Source" value="Repository Documentation Baseline" />
          <Fact label="Captured by" value={session.agents.length ? session.agents.join(", ") : "MemRL Engine"} />
          <Fact label="Decisions recorded" value={`${detail.decisions.length} architectural decisions`} />
          <Fact label="Milestones & tasks" value={`${detail.outstanding.length} roadmap items`} />
          <Fact label="First record" value={session.first_event_at || "Time not recorded"} />
          <Fact label="Status" value="Stored in project memory" />
        </dl>
      )}
      <div className="mt-4 flex gap-4 text-sm">
        {detail.neighbors.newer ? <Link href={`/p/${params.projectId}/timeline/${encodeURIComponent(detail.neighbors.newer)}`}>Newer session</Link> : null}
        {detail.neighbors.older ? <Link href={`/p/${params.projectId}/timeline/${encodeURIComponent(detail.neighbors.older)}`}>Older session</Link> : null}
      </div>

      {detail.repository?.commits?.length ? (
        <section className="mt-10">
          <h2 className="serif text-2xl">Commits named by this session</h2>
          <ul className="mt-3 space-y-2 text-sm">{detail.repository.commits.map((item) => <li key={item.hash}>{item.hash.slice(0, 10)} · {item.message} <span className="quiet">· {item.origin}</span></li>)}</ul>
        </section>
      ) : null}
      {detail.repository?.modules?.length ? <p className="mt-6 text-sm">Current imports from files this session edited: {detail.repository.modules.join(", ")}. These are syntactic imports.</p> : null}
      {detail.repository?.shared_work?.length ? (
        <section className="mt-6">
          <h2 className="serif text-2xl">Same feature, decision, or problem</h2>
          <ul className="mt-3 space-y-2 text-sm">{detail.repository.shared_work.map((item) => <li key={`${item.session_id}-${item.relation}-${item.topic}`}><Link href={`/p/${params.projectId}/timeline/${encodeURIComponent(item.session_id)}`}>{item.session_id}</Link> · {item.topic} <span className="quiet">· {item.relation} · {item.origin}</span></li>)}</ul>
        </section>
      ) : null}
      {detail.repository?.related_sessions?.length ? (
        <p className="mt-3 text-sm">Earlier sessions that edited the same files: {detail.repository.related_sessions.map((id) => <Link key={id} className="mr-3" href={`/p/${params.projectId}/timeline/${encodeURIComponent(id)}`}>{id}</Link>)}</p>
      ) : null}
      <Section title="Files changed" empty={detail.files.length === 0}>
        <ul className="space-y-4">
          {detail.files.map((file) => (
            <li key={file.path || "missing-path"} className="panel rounded-xl p-4">
              <p className="text-xs uppercase tracking-[0.12em] quiet">{file.label}</p>
              <p className="mt-1">{file.path || "Path not recorded"}</p>
              <p className="quiet mt-1 text-xs">{file.agents.join(", ") || "Agent not recorded"} · {file.count} captured {file.count === 1 ? "change" : "changes"} · {file.operations.join(", ")}</p>
              {file.observations[0] ? <p className="mt-2 text-sm">{file.observations[0]}</p> : null}
              {file.commit ? <p className="mt-2 text-sm"><Link href={`#event-${file.commit.event_id}`}>Related commit{file.commit.subject ? `: ${file.commit.subject}` : ""}</Link></p> : <p className="quiet mt-2 text-xs">No commit in this session names this file.</p>}
              <p className="mt-2 text-xs">{file.events.map((id) => <Link key={id} className="mr-3 underline" href={`#event-${id}`}>Event {id.slice(0, 8)}</Link>)}</p>
            </li>
          ))}
        </ul>
      </Section>

      <RecordList title="Git activity" projectId={params.projectId} entries={detail.commits} />
      <RecordList title="Tests" projectId={params.projectId} entries={detail.tests} />
      <RecordList title="Problems recorded" projectId={params.projectId} entries={detail.problems} />
      <MemoryList title="Decisions" projectId={params.projectId} memories={detail.decisions} />
      <MemoryList title="Outstanding work" projectId={params.projectId} memories={detail.outstanding} />

      <Section title="Related knowledge" empty={detail.pages.length === 0}>
        <ul className="space-y-2 text-sm">
          {detail.pages.map((page) => <li key={page.slug}><Link href={`/p/${params.projectId}/knowledge/${page.slug}`}>{page.title}</Link> <span className="quiet">· {page.status}</span></li>)}
        </ul>
      </Section>

      <Section title="What happened" empty={detail.events.length === 0}>
        <ol className="timeline-rail">
          {detail.events.map((entry) => (
            <li key={entry.id} id={`event-${entry.id}`} className="timeline-item">
              <p className="text-xs quiet">{entry.label} · {entry.agent || "agent not recorded"} · {entry.at || "time not recorded"}</p>
              <p className="mt-1">{entry.title}</p>
              {entry.detail ? <p className="quiet text-sm">{entry.detail}</p> : null}
              <p className="mt-2 flex flex-wrap gap-3 text-sm">
                {entry.memory_id ? <Link href={`/p/${params.projectId}/memory/${entry.memory_id}`}>Memory</Link> : null}
                {entry.page ? <Link href={`/p/${params.projectId}/knowledge/${entry.page}`}>{entry.page}</Link> : null}
                <span className="quiet text-xs">Event {entry.id}</span>
              </p>
            </li>
          ))}
        </ol>
      </Section>

      <MemoryList title="Memories created" projectId={params.projectId} memories={detail.memories} />
    </div>
  );
}

function Fact({ label, value }: { label: string; value: string }) {
  return <div><dt className="quiet text-xs">{label}</dt><dd className="mt-1">{value}</dd></div>;
}

function Section({ title, empty, children }: { title: string; empty: boolean; children: ReactNode }) {
  if (empty) return null;
  return <section className="mt-10"><h2 className="serif text-2xl">{title}</h2><div className="mt-4">{children}</div></section>;
}

function RecordList({ title, projectId, entries }: { title: string; projectId: string; entries: Entry[] }) {
  if (entries.length === 0) return null;
  return (
    <section className="mt-10">
      <h2 className="serif text-2xl">{title}</h2>
      <ul className="mt-4 space-y-3">
        {entries.map((entry) => (
          <li key={entry.id} className="border-b pb-3" style={{ borderColor: "var(--line)" }}>
            <p>{entry.commit_subject || entry.title}</p>
            <p className="quiet text-xs">{entry.at || "time not recorded"} · {entry.agent}</p>
            <Link className="text-sm" href={`#event-${entry.id}`}>Original event</Link>
            {entry.memory_id ? <Link className="ml-3 text-sm" href={`/p/${projectId}/memory/${entry.memory_id}`}>Memory</Link> : null}
          </li>
        ))}
      </ul>
    </section>
  );
}

function MemoryList({ title, projectId, memories }: { title: string; projectId: string; memories: Memory[] }) {
  if (memories.length === 0) return null;
  return (
    <section className="mt-10">
      <h2 className="serif text-2xl">{title}</h2>
      <ul className="mt-4 space-y-3">
        {memories.map((memory) => (
          <li key={memory.id}>
            <Link href={`/p/${projectId}/memory/${memory.id}`}>{memory.body}</Link>
            <p className="quiet text-xs">{memory.type} · {memory.status} · {memory.agent} · {memory.created_at || "time not recorded"}</p>
          </li>
        ))}
      </ul>
    </section>
  );
}
