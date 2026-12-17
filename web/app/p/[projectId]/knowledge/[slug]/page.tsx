import Link from "next/link";
import ReactMarkdown from "react-markdown";
import { PageEditor } from "@/components/page-editor";
import { memrl } from "@/lib/api";

export const dynamic = "force-dynamic";

type Source = { id: string; type: string; status: string; body: string; agent: string; source_ref: string | null; session_id?: string | null; created_at?: string | null };
type KnowledgePage = {
  slug: string; title: string; category: string; status: string; body: string; proposed_body: string | null;
  confidence: number; revisions: { id: string; note: string; created_at: string }[];
  backlinks: { slug: string; title: string }[]; sources: Source[];
};

export default async function PageView({ params }: { params: { projectId: string; slug: string } }) {
  const page = await memrl<KnowledgePage>(`projects/${params.projectId}/pages/${params.slug}`);
  const markdown = page.body.replace(/\[\[([a-z0-9-]+)\]\]/g, (_match, slug) => `[${slug}](/p/${params.projectId}/knowledge/${slug})`);
  return (
    <article className="mx-auto grid max-w-5xl gap-10 lg:grid-cols-[minmax(0,1fr)_260px]">
      <div>
        <p className="text-xs uppercase tracking-[0.14em] quiet">{page.category} · {page.status}</p>
        <h1 className="serif mt-2 text-4xl">{page.title}</h1>
        <p className="quiet mt-2 text-xs">Average source confidence {page.confidence}. This is not a measure of project completion.</p>
        {page.proposed_body ? <p className="mt-4 rounded-md px-3 py-2 text-sm" style={{ background: "var(--warn-soft)", color: "var(--warn)" }}>A newer compilation is waiting. The confirmed text was left in place.</p> : null}
        <div className="prose-mem mt-6"><ReactMarkdown>{markdown}</ReactMarkdown></div>
        <PageEditor projectId={params.projectId} slug={page.slug} body={page.body} proposed={page.proposed_body} status={page.status} />
      </div>
      <aside className="text-sm">
        <h2 className="serif text-xl">Sources</h2>
        {page.sources.length === 0 ? <p className="quiet mt-2">No memory is linked.</p> : (
          <ul className="mt-3 space-y-3">
            {page.sources.map((source) => (
              <li key={source.id}>
                <Link href={`/p/${params.projectId}/memory/${source.id}`}>{source.body}</Link>
                <p className="quiet text-xs">{source.type} · {source.status} · {source.agent} · {source.created_at || "time not recorded"}</p>
                {source.session_id ? <Link className="text-xs" href={`/p/${params.projectId}/timeline/${encodeURIComponent(source.session_id)}`}>Session {source.session_id}</Link> : <p className="quiet text-xs">No session id was stored with this memory.</p>}
              </li>
            ))}
          </ul>
        )}
        <h2 className="serif mt-8 text-xl">Backlinks</h2>
        {page.backlinks.length === 0 ? <p className="quiet mt-2">No page links here yet.</p> : page.backlinks.map((link) => <p key={link.slug} className="mt-2"><Link href={`/p/${params.projectId}/knowledge/${link.slug}`}>{link.title}</Link></p>)}
        <h2 className="serif mt-8 text-xl">History</h2>
        <ul className="mt-3 space-y-2">
          {page.revisions.map((revision) => <li key={revision.id} className="text-xs quiet">{revision.created_at} · {revision.note}</li>)}
        </ul>
      </aside>
    </article>
  );
}
