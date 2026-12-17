import Link from "next/link";
import { MemoryFeedback } from "@/components/memory-feedback";
import { memrl } from "@/lib/api";

export const dynamic = "force-dynamic";

type Detail = {
  memory: {
    id: string; type: string; status: string; body: string; agent: string; confidence: number;
    session_id: string; source_ref: string | null; created_at: string; updated_at: string; project_id: string;
  };
  event: { id: string; at?: string; label?: string; title?: string; category?: string; session_id?: string; missing?: boolean } | null;
  pages: { slug: string; title: string; status: string }[];
  links: { id: string; source_id: string; target_id: string; relation: string; note: string; created_at: string }[];
  feedback: { id: string; signal: string; agent: string; note: string; created_at: string }[];
  retrievals: { id: string; query: string; policy: string; created_at: string }[];
  utility: { q_value: number; q_visits: number; reward_ma: number; last_reward: number | null; q_updated_at: string | null } | null;
};

export default async function MemoryPage({ params }: { params: { projectId: string; memoryId: string } }) {
  let detail: Detail | null = null;
  let error = "";
  try {
    detail = await memrl<Detail>(`projects/${params.projectId}/memories/${params.memoryId}`);
  } catch (reason) {
    error = reason instanceof Error ? reason.message : "This memory could not be loaded.";
  }
  if (!detail) return <p className="text-sm" style={{ color: "var(--warn)" }}>{error || "This memory is not in the project."}</p>;
  const memory = detail.memory;
  const sessionKey = memory.session_id || "unassigned";
  return (
    <article className="mx-auto max-w-3xl">
      <p className="text-xs uppercase tracking-[0.16em] quiet">{memory.type} · {memory.status}</p>
      <h1 className="serif mt-2 text-4xl leading-tight">{memory.body}</h1>
      <dl className="mt-6 grid gap-4 text-sm sm:grid-cols-2">
        <div><dt className="quiet text-xs">Recorded</dt><dd className="mt-1">{memory.created_at || "Time not recorded"}</dd></div>
        <div><dt className="quiet text-xs">Agent</dt><dd className="mt-1">{memory.agent || "Not recorded"}</dd></div>
        <div><dt className="quiet text-xs">Project</dt><dd className="mt-1">{memory.project_id}</dd></div>
        <div><dt className="quiet text-xs">Session</dt><dd className="mt-1">{memory.session_id ? <Link href={`/p/${params.projectId}/timeline/${encodeURIComponent(memory.session_id)}`}>{memory.session_id}</Link> : <Link href={`/p/${params.projectId}/timeline/${sessionKey}`}>Not tied to a session id</Link>}</dd></div>
      </dl>
      <MemoryFeedback projectId={params.projectId} memoryId={memory.id} />

      <section className="mt-10">
        <h2 className="serif text-2xl">Source event</h2>
        {detail.event && !detail.event.missing ? (
          <p className="mt-3 text-sm leading-6">
            {detail.event.label || detail.event.category} · {detail.event.at || "time not recorded"} · <Link href={`/p/${params.projectId}/timeline/${encodeURIComponent(detail.event.session_id || "unassigned")}#event-${detail.event.id}`}>Event {detail.event.id}</Link>
          </p>
        ) : <p className="quiet mt-3 text-sm">{memory.source_ref ? `Source ${memory.source_ref} is not an event in this project.` : "This memory has no source event. It was stored directly."}</p>}
      </section>

      <section className="mt-10">
        <h2 className="serif text-2xl">Knowledge pages</h2>
        {detail.pages.length === 0 ? <p className="quiet mt-3 text-sm">No compiled page cites this memory yet.</p> : (
          <ul className="mt-3 space-y-2 text-sm">{detail.pages.map((page) => <li key={page.slug}><Link href={`/p/${params.projectId}/knowledge/${page.slug}`}>{page.title}</Link> <span className="quiet">· {page.status}</span></li>)}</ul>
        )}
      </section>

      <section className="mt-10">
        <h2 className="serif text-2xl">Related memories</h2>
        {detail.links.length === 0 ? <p className="quiet mt-3 text-sm">No consolidation link names this memory.</p> : (
          <ul className="mt-3 space-y-2 text-sm">
            {detail.links.map((link) => {
              const other = link.source_id === memory.id ? link.target_id : link.source_id;
              return <li key={link.id}><Link href={`/p/${params.projectId}/memory/${other}`}>{link.relation}</Link> <span className="quiet">· {other}</span></li>;
            })}
          </ul>
        )}
      </section>

      <details className="mt-10 border-t pt-4 text-sm" style={{ borderColor: "var(--line)" }}>
        <summary className="cursor-pointer">Retrieval and feedback</summary>
        <div className="mt-4 space-y-3">
          {detail.utility ? <p>Q-value {Number(detail.utility.q_value).toFixed(3)} after {detail.utility.q_visits} updates. Last reward {detail.utility.last_reward ?? "none"}.</p> : <p className="quiet">No Q-value is stored for this memory.</p>}
          {detail.retrievals.length === 0 ? <p className="quiet">It does not appear in the latest 100 retrievals.</p> : detail.retrievals.map((item) => <p key={item.id}>{item.created_at} · {item.policy} · {item.query}</p>)}
          {detail.feedback.length === 0 ? <p className="quiet">No feedback has been recorded.</p> : detail.feedback.map((item) => <p key={item.id}>{item.created_at} · {item.signal} · {item.agent}{item.note ? ` · ${item.note}` : ""}</p>)}
        </div>
      </details>
    </article>
  );
}
