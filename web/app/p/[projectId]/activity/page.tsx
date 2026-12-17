import Link from "next/link";
import { HistoryFilters } from "@/components/history-filters";
import { memrl } from "@/lib/api";

export const dynamic = "force-dynamic";

type Entry = {
  id: string; at: string; category: string; label: string; title: string; detail: string; agent: string;
  session_id: string; memory_id: string | null; page: string | null; kind: string; paths: string[];
};
type SessionCard = {
  id: string; recorded_session: boolean; agents: string[]; agent: string; started_at: string | null; ended_at: string | null;
  first_event_at: string | null; last_event_at: string | null; duration_label: string | null; objective: string | null;
  objective_basis: string | null; summary: string | null; actions: string[]; files: string[]; file_count: number;
  commit_count: number; test_count: number; decision_count: number; memory_count: number; outstanding_count: number;
};
type History = {
  entries: Entry[];
  sessions: SessionCard[];
  next_before: string | null;
  has_more: boolean;
  session_next_before: string | null;
  session_has_more: boolean;
};

export default async function ActivityPage({
  params,
  searchParams,
}: {
  params: { projectId: string };
  searchParams: { view?: string; category?: string; agent?: string; q?: string; since?: string; until?: string; before?: string };
}) {
  const view = searchParams.view === "activity" ? "activity" : "sessions";
  const query = new URLSearchParams();
  if (searchParams.category) query.set("category", searchParams.category);
  if (searchParams.agent) query.set("agent", searchParams.agent);
  if (searchParams.q) query.set("q", searchParams.q);
  if (searchParams.since) query.set("since", searchParams.since);
  if (searchParams.until) query.set("until", searchParams.until);
  if (searchParams.before) query.set("before", searchParams.before);
  let data: History | null = null;
  let error = "";
  try {
    data = await memrl<History>(`projects/${params.projectId}/timeline${query.size ? `?${query}` : ""}`);
  } catch (reason) {
    error = reason instanceof Error ? reason.message : "The activity could not be loaded.";
  }
  const filters = new URLSearchParams(query);
  filters.delete("before");
  const sessionsHref = new URLSearchParams(filters);
  sessionsHref.set("view", "sessions");
  const activityHref = new URLSearchParams(filters);
  activityHref.set("view", "activity");
  const older = new URLSearchParams(query);
  const cursor = view === "sessions" ? data?.session_next_before : data?.next_before;
  if (cursor) older.set("before", cursor);
  older.set("view", view);
  return (
    <div className="mx-auto max-w-5xl">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <p className="text-xs uppercase tracking-[0.16em] quiet">Development history</p>
          <h1 className="serif mt-2 text-4xl">Activity</h1>
        </div>
        <div className="flex gap-2 text-sm">
          <Link className="view-tab" data-active={view === "sessions"} href={`/p/${params.projectId}/activity?${sessionsHref}`}>Sessions</Link>
          <Link className="view-tab" data-active={view === "activity"} href={`/p/${params.projectId}/activity?${activityHref}`}>Activity</Link>
        </div>
      </div>
      <p className="quiet mt-3 max-w-2xl text-sm leading-6">Development history. Implementations, decisions, bugs, and sessions.</p>
      <HistoryFilters projectId={params.projectId} view={view} category={searchParams.category || ""} agent={searchParams.agent || ""} query={searchParams.q || ""} since={searchParams.since || ""} until={searchParams.until || ""} />
      {error ? <p className="mt-8 text-sm" style={{ color: "var(--warn)" }}>{error}</p> : null}
      {!error && data && view === "sessions" ? <SessionList projectId={params.projectId} sessions={data.sessions} /> : null}
      {!error && data && view === "activity" ? <ActivityList projectId={params.projectId} entries={data.entries} /> : null}
      {data && cursor ? <Link className="mt-8 inline-block text-sm underline" href={`/p/${params.projectId}/activity?${older}`}>Older history</Link> : null}
      {data && !cursor && (view === "sessions" ? data.sessions.length > 0 : data.entries.length > 0) ? <p className="quiet mt-8 text-xs">This is the oldest stored history that matches the filter.</p> : null}
    </div>
  );
}

function SessionList({ projectId, sessions }: { projectId: string; sessions: SessionCard[] }) {
  if (sessions.length === 0) return <p className="mt-10 text-sm">No development sessions match this filter.</p>;
  return (
    <ol className="mt-8 space-y-4">
      {sessions.map((session) => (
        <li key={session.id}>
          <Link href={`/p/${projectId}/timeline/${encodeURIComponent(session.id)}`} className="session-card">
            <div className="flex flex-wrap items-baseline justify-between gap-2">
              <p className="text-xs uppercase tracking-[0.14em] quiet">
                {session.recorded_session
                  ? "Development Session"
                  : session.agents.includes("project-documents")
                  ? "Project Documentation Baseline"
                  : "Development Activity"}
              </p>
              <p className="quiet text-xs">{session.started_at || session.first_event_at || "Time not recorded"}{session.duration_label ? ` · ${session.duration_label}` : ""}</p>
            </div>
            <h2 className="serif mt-2 text-2xl leading-tight">{session.objective || session.summary || "Captured development activity"}</h2>
            {session.objective_basis ? <p className="quiet mt-1 text-xs">{session.objective_basis}.</p> : null}
            {!session.objective && session.recorded_session ? <p className="quiet mt-1 text-xs">No objective was recorded for this session.</p> : null}
            <p className="mt-3 text-sm leading-6">{session.summary}</p>
            {session.files?.length ? <p className="mt-2 text-sm">{session.files.slice(0, 4).join(", ")}</p> : null}
            <p className="quiet mt-3 text-xs">{session.agents.length ? session.agents.join(", ") : "Agent not recorded"}{session.recorded_session ? ` · ${session.id}` : ""}</p>
            <div className="mt-3 flex flex-wrap gap-2">
              {session.file_count ? <span className="chip">{session.file_count} files</span> : null}
              {session.commit_count ? <span className="chip">{session.commit_count} git</span> : null}
              {session.test_count ? <span className="chip">{session.test_count} tests</span> : null}
              {session.decision_count ? <span className="chip">{session.decision_count} decisions</span> : null}
              {session.outstanding_count ? <span className="chip">{session.outstanding_count} open tasks</span> : null}
            </div>
          </Link>
        </li>
      ))}
    </ol>
  );
}

function ActivityList({ projectId, entries }: { projectId: string; entries: Entry[] }) {
  if (entries.length === 0) return <p className="mt-10 text-sm">No activity matches this filter.</p>;
  return (
    <ol className="timeline-rail mt-8">
      {entries.map((entry) => (
        <li key={`${entry.kind}-${entry.id}`} className="timeline-item">
          <p className="text-xs quiet">{entry.label} · {entry.agent || "agent not recorded"} · {entry.at || "time not recorded"}</p>
          <p className="mt-1 leading-6">{entry.title}</p>
          {entry.detail ? <p className="quiet text-sm">{entry.detail}</p> : null}
          {entry.paths.length > 1 ? <p className="quiet text-xs">{entry.paths.join(", ")}</p> : null}
          <p className="mt-2 flex flex-wrap gap-3 text-sm">
            {entry.session_id || entry.kind === "event" ? <Link href={`/p/${projectId}/timeline/${encodeURIComponent(entry.session_id || "unassigned")}`}>Session</Link> : null}
            {entry.memory_id ? <Link href={`/p/${projectId}/memory/${entry.memory_id}`}>Memory</Link> : null}
            {entry.page ? <Link href={`/p/${projectId}/knowledge/${entry.page}`}>{entry.page}</Link> : null}
          </p>
        </li>
      ))}
    </ol>
  );
}
