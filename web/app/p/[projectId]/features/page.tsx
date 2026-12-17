import Link from "next/link";
import { memrl } from "@/lib/api";
import { InteractiveFeatures, FeatureItem, FeaturesProgress } from "@/components/interactive-features";

export const dynamic = "force-dynamic";

type FeaturesData = {
  features: FeatureItem[];
  progress: FeaturesProgress;
  knowledge_pages?: {
    slug: string;
    title: string;
    status: string;
    source_count: number;
  }[];
};

export default async function FeaturesPage({
  params,
}: {
  params: { projectId: string };
}) {
  let data: FeaturesData | null = null;
  let error = "";
  try {
    data = await memrl<FeaturesData>(`projects/${params.projectId}/features`);
  } catch (reason) {
    error = reason instanceof Error ? reason.message : "Could not load features.";
  }

  const progress = data?.progress ?? {
    total: 0,
    implemented: 0,
    proposed: 0,
    unknown: 0,
    product_count: 0,
    foundation_count: 0,
  };

  const implementedPct =
    progress.total > 0 ? Math.round((progress.implemented / progress.total) * 100) : 0;
  const features = data?.features ?? [];

  return (
    <div className="mx-auto max-w-5xl">
      <p className="text-xs uppercase tracking-[0.16em] quiet">Project capabilities</p>
      <h1 className="serif mt-2 text-4xl">Features & Capabilities</h1>
      <p className="quiet mt-2 max-w-2xl text-sm leading-6">
        Curated product features, architectural components, and implementation status compiled from project memory.
      </p>

      {error ? (
        <div className="mt-6 rounded-xl border p-4 panel" style={{ borderColor: "var(--warn)" }}>
          <p className="text-sm font-medium" style={{ color: "var(--warn)" }}>
            {error}
          </p>
        </div>
      ) : null}

      {/* Progress & Stat Cards */}
      {data && progress.total > 0 ? (
        <div className="mt-6 rounded-xl border p-6 panel" style={{ borderColor: "var(--line)" }}>
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 text-sm">
            <div className="border-r pr-4" style={{ borderColor: "var(--line)" }}>
              <p className="serif text-3xl font-semibold" style={{ color: "#059669" }}>
                {progress.implemented}
              </p>
              <p className="quiet text-xs mt-1">Verified Implemented</p>
            </div>
            <div className="border-r pr-4" style={{ borderColor: "var(--line)" }}>
              <p className="serif text-3xl font-semibold" style={{ color: "#d97706" }}>
                {progress.proposed}
              </p>
              <p className="quiet text-xs mt-1">Planned / In Progress</p>
            </div>
            <div className="border-r pr-4" style={{ borderColor: "var(--line)" }}>
              <p className="serif text-3xl font-semibold text-[var(--accent)]">
                {progress.product_count ?? features.filter((f) => f.category === "product").length}
              </p>
              <p className="quiet text-xs mt-1">Core Product Features</p>
            </div>
            <div>
              <p className="serif text-3xl font-semibold text-[var(--text)]">
                {progress.total}
              </p>
              <p className="quiet text-xs mt-1">Total Capabilities</p>
            </div>
          </div>

          {/* Progress Bar */}
          <div className="mt-5 pt-4 border-t" style={{ borderColor: "var(--line)" }}>
            <div className="flex justify-between text-xs quiet mb-2 font-medium">
              <span>{implementedPct}% overall implementation verified</span>
              <span>
                {progress.implemented} of {progress.total} capabilities ready
              </span>
            </div>
            <div className="h-2.5 w-full rounded-full overflow-hidden" style={{ background: "var(--line)" }}>
              <div
                className="h-full rounded-full transition-all duration-700 ease-out"
                style={{
                  width: `${implementedPct}%`,
                  background: "linear-gradient(90deg, #10b981 0%, var(--accent) 100%)",
                }}
              />
            </div>
          </div>
        </div>
      ) : null}

      {/* Interactive Features List */}
      {features.length > 0 ? (
        <InteractiveFeatures
          projectId={params.projectId}
          features={features}
          progress={progress}
        />
      ) : (
        <div className="mt-10 rounded-xl border p-8 panel text-center" style={{ borderColor: "var(--line)" }}>
          <p className="text-sm quiet">
            No features have been recorded yet. As development continues, capabilities will automatically populate here.
          </p>
        </div>
      )}

      {/* Related Feature Knowledge Pages */}
      {data?.knowledge_pages && data.knowledge_pages.length > 0 ? (
        <section className="mt-12 pt-8 border-t" style={{ borderColor: "var(--line)" }}>
          <h2 className="serif text-2xl">Feature Knowledge Pages</h2>
          <p className="quiet mt-1 text-sm">Compiled documentation pages categorized under features.</p>
          <ul className="mt-4 grid grid-cols-1 sm:grid-cols-2 gap-3 text-sm">
            {data.knowledge_pages.map((page) => (
              <li
                key={page.slug}
                className="panel rounded-xl border p-3.5 flex items-center justify-between gap-3 hover:border-[var(--text)] transition-colors"
                style={{ borderColor: "var(--line)" }}
              >
                <div className="min-w-0">
                  <Link
                    href={`/p/${params.projectId}/knowledge/${page.slug}`}
                    className="font-medium underline hover:text-[var(--accent)] text-sm truncate block"
                  >
                    {page.title}
                  </Link>
                  {page.source_count > 0 ? (
                    <span className="quiet text-xs">{page.source_count} source records</span>
                  ) : null}
                </div>
                <span className="chip text-xs shrink-0">{page.status}</span>
              </li>
            ))}
          </ul>
        </section>
      ) : null}
    </div>
  );
}
