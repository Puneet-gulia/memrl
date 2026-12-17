import Link from "next/link";
import { memrl } from "@/lib/api";
import { GraphView } from "@/components/graph-view";

export const dynamic = "force-dynamic";

type Page = { slug: string; title: string; category: string; status: string; updated_at: string; source_count: number; confidence: number };

export default async function KnowledgePage({
  params,
  searchParams,
}: {
  params: { projectId: string };
  searchParams: { view?: string; category?: string; q?: string; tier?: string; status?: string; all?: string };
}) {
  const view = searchParams.view || "pages";
  const tier = searchParams.tier || "primary";
  const statusFilter = searchParams.status || "all";
  const showAll = searchParams.all === "1";

  const query = new URLSearchParams();
  query.set("tier", tier);
  if (searchParams.category) query.set("category", searchParams.category);
  if (searchParams.q) query.set("q", searchParams.q);

  const data = await memrl<{ pages: Page[]; categories: string[] }>(`projects/${params.projectId}/pages${query.size ? `?${query}` : ""}`);
  const graph = view === "graph" ? await memrl<{ nodes: { id: string; label: string; category: string }[]; edges: { source: string; target: string; relation: string }[] }>(`projects/${params.projectId}/graph`) : null;

  const filteredPages = (data?.pages || []).filter((p) => {
    if (statusFilter === "confirmed") return p.status === "confirmed";
    if (statusFilter === "proposed") return p.status === "proposed";
    return true;
  });

  const displayPages = showAll ? filteredPages : filteredPages.slice(0, 10);
  const hiddenCount = showAll ? 0 : Math.max(0, filteredPages.length - 10);

  return (
    <div className="mx-auto max-w-5xl">
      <h1 className="serif text-4xl">Knowledge</h1>
      <p className="quiet mt-2 max-w-2xl text-sm leading-6">Your project&apos;s knowledge, organized from its development history. Two-step verification protects confirmed pages from being silently overwritten.</p>
      
      <nav className="mt-6 flex gap-4 text-sm">
        {["pages", "graph", "activity"].map((item) => (
          <Link key={item} href={`/p/${params.projectId}/knowledge?view=${item}`} data-active={view === item} className="nav-link capitalize">{item}</Link>
        ))}
      </nav>

      {view === "pages" ? (
        <PageLibrary
          projectId={params.projectId}
          pages={displayPages}
          hidden={hiddenCount}
          categories={data.categories}
          category={searchParams.category || ""}
          query={searchParams.q || ""}
          tier={tier}
          statusFilter={statusFilter}
        />
      ) : null}

      {view === "graph" && graph ? <div className="panel mt-6 h-[640px] overflow-hidden rounded-xl"><GraphView projectId={params.projectId} nodes={graph.nodes} edges={graph.edges} /></div> : null}
      {view === "activity" ? <Activity pages={data.pages} projectId={params.projectId} /> : null}
    </div>
  );
}

function PageLibrary({
  projectId,
  pages,
  hidden,
  categories,
  category,
  query,
  tier,
  statusFilter,
}: {
  projectId: string;
  pages: Page[];
  hidden: number;
  categories: string[];
  category: string;
  query: string;
  tier: string;
  statusFilter: string;
}) {
  return (
    <div className="mt-6 grid gap-8 md:grid-cols-[200px_minmax(0,1fr)]">
      <form className="text-sm space-y-5">
        <input type="hidden" name="view" value="pages" />
        <input type="hidden" name="tier" value={tier} />
        <input type="hidden" name="status" value={statusFilter} />
        
        <div>
          <p className="text-xs uppercase tracking-[0.12em] quiet font-semibold mb-2">Verification Status</p>
          <ul className="space-y-1 text-xs">
            {[["all", "All pages"], ["confirmed", "Confirmed only"], ["proposed", "Proposed only"]].map(([value, label]) => (
              <li key={value}>
                <Link
                  href={`/p/${projectId}/knowledge?view=pages&tier=${tier}&status=${value}${category ? `&category=${category}` : ""}`}
                  className={value === statusFilter ? "font-semibold underline" : "quiet hover:underline"}
                >
                  {label}
                </Link>
              </li>
            ))}
          </ul>
        </div>

        <div>
          <p className="text-xs uppercase tracking-[0.12em] quiet font-semibold mb-2">Content Tier</p>
          <ul className="space-y-1 text-xs">
            {[["primary", "Knowledge pages"], ["supporting", "Components & notes"], ["evidence", "Raw evidence"], ["all", "Everything"]].map(([value, label]) => (
              <li key={value}>
                <Link
                  href={`/p/${projectId}/knowledge?view=pages&tier=${value}&status=${statusFilter}${category ? `&category=${category}` : ""}`}
                  className={value === tier ? "font-semibold underline" : "quiet hover:underline"}
                >
                  {label}
                </Link>
              </li>
            ))}
          </ul>
        </div>

        <div>
          <label className="quiet text-xs block mb-1 font-semibold">Search
            <input name="q" defaultValue={query} className="mt-1 w-full rounded-md border bg-transparent px-2.5 py-1 text-xs" style={{ borderColor: "var(--line)" }} placeholder="Search pages..." />
          </label>
          <button type="submit" className="mt-1 text-xs underline">Search</button>
        </div>

        <div>
          <p className="text-xs uppercase tracking-[0.12em] quiet font-semibold mb-2">Category</p>
          <ul className="space-y-1 text-xs">
            <li>
              <Link href={`/p/${projectId}/knowledge?view=pages&tier=${tier}&status=${statusFilter}`} className={!category ? "font-semibold underline" : "quiet hover:underline"}>
                All categories
              </Link>
            </li>
            {categories.map((item) => (
              <li key={item}>
                <Link
                  href={`/p/${projectId}/knowledge?view=pages&tier=${tier}&status=${statusFilter}&category=${item}`}
                  className={item === category ? "font-semibold underline" : "quiet hover:underline"}
                >
                  {item}
                </Link>
              </li>
            ))}
          </ul>
        </div>
      </form>

      <div>
        {pages.length === 0 ? (
          <p className="text-sm quiet mt-4">No knowledge pages match this filter.</p>
        ) : (
          <ul className="divide-y" style={{ borderColor: "var(--line)" }}>
            {pages.map((page) => (
              <li key={page.slug} className="py-4">
                <div className="flex items-baseline justify-between gap-2">
                  <Link href={`/p/${projectId}/knowledge/${page.slug}`} className="serif text-2xl hover:underline">
                    {page.title}
                  </Link>
                  <span
                    className="chip text-[11px] shrink-0 uppercase tracking-wider font-semibold"
                    style={{
                      color: page.status === "confirmed" ? "var(--accent)" : "var(--warn)",
                      borderColor: page.status === "confirmed" ? "var(--accent)" : "var(--warn)",
                    }}
                  >
                    {page.status}
                  </span>
                </div>
                <p className="quiet mt-1 text-sm">{page.category} · {page.source_count} sources · updated {page.updated_at.slice(0, 10)}</p>
              </li>
            ))}
          </ul>
        )}
        {hidden > 0 ? (
          <p className="mt-6 text-sm">
            <Link href={`/p/${projectId}/knowledge?view=pages&tier=${tier}&status=${statusFilter}${category ? `&category=${category}` : ""}&all=1`} className="underline font-medium">
              View {hidden} more pages →
            </Link>
          </p>
        ) : null}
      </div>
    </div>
  );
}

function Activity({ pages, projectId }: { pages: Page[]; projectId: string }) {
  const ordered = [...pages].sort((left, right) => right.updated_at.localeCompare(left.updated_at));
  if (!ordered.length) return <p className="mt-6 text-sm">Knowledge has not been updated yet.</p>;
  return (
    <ol className="mt-6 space-y-4">
      {ordered.map((page) => (
        <li key={page.slug}>
          <Link href={`/p/${projectId}/knowledge/${page.slug}`} className="text-sm underline font-medium">{page.title}</Link>
          <p className="quiet text-xs mt-0.5">{page.status} · updated {page.updated_at}</p>
        </li>
      ))}
    </ol>
  );
}
