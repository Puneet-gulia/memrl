import Link from "next/link";
import { BackfillButton } from "@/components/backfill-button";
import { PendingReviews, type PendingItem } from "@/components/pending-reviews";
import { ConfirmTaskAction } from "@/components/confirm-task-action";
import { memrl } from "@/lib/api";

export const dynamic = "force-dynamic";

type Home = {
  project: {
    name: string;
    root: string;
    description: string | null;
    description_source: string | null;
    description_basis?: string | null;
    stack: { name: string; basis: string }[];
    stack_basis?: string | null;
    status: { label: string; basis: string };
  };
  snapshot: {
    purpose: string | null;
    state: string | null;
    completed: string[];
    outstanding: string[];
    blockers: string[];
  };
  highlights?: {
    features: { name: string; mentions: number }[];
    feature_count: number;
    decisions: string[];
    decision_count: number;
    imported: { name: string; mentions: number }[];
    problems: string[];
    problem_count: number;
  };
  resume: {
    last_activity: { title: string; at: string; category: string } | null;
    working_state: string | null;
    active_tasks: string[];
    unfinished: string[];
    recent_decisions: string[];
    next_action: string | null;
    next_action_basis: string | null;
    next_steps?: { title: string; type: string; priority: string; basis: string; slug?: string; id?: string }[];
  };
  indicators: {
    pages: number;
    decisions: number;
    active_tasks: number;
    unresolved_issues: number;
    recent_updates: number;
  };
  structure?: { git: boolean };
};

type RoadmapData = {
  tasks: { id: string; body: string; status: string; agent?: string; created_at: string }[];
  phases?: {
    id: string;
    name: string;
    title: string;
    status: "completed" | "in_progress" | "planned";
    total: number;
    done: number;
    tasks: { id: string; body: string; clean_body?: string; status: string }[];
  }[];
  progress: {
    total_tasks: number;
    done_tasks: number;
    percentage: number;
  };
};

type FeaturesData = {
  features: { name: string; status: string; category?: string }[];
  progress: { total: number; implemented: number; proposed: number };
};

const DONE_STATUSES = new Set(["done", "implemented", "verified", "completed", "closed"]);

export default async function HomePage({ params }: { params: { projectId: string } }) {
  const [home, roadmap, reviewsData, featuresData] = await Promise.all([
    memrl<Home>(`projects/${params.projectId}/home`).catch(() => null),
    memrl<RoadmapData>(`projects/${params.projectId}/roadmap`).catch(() => null),
    memrl<{
      pending_pages: { id: string; slug: string; title: string; proposed_body?: string | null; status: string; body?: string }[];
      pending_memories: { id: string; type: string; status: string; body: string }[];
      counts?: { pending: number; confirmed: number; rejected: number };
    }>(`projects/${params.projectId}/reviews`).catch(() => null),
    memrl<FeaturesData>(`projects/${params.projectId}/features`).catch(() => null),
  ]);

  if (!home) {
    return (
      <div className="mx-auto max-w-4xl p-6 panel rounded-xl border" style={{ borderColor: "var(--line)" }}>
        <h1 className="serif text-2xl font-medium">Could not load project</h1>
        <p className="quiet text-sm mt-2">Ensure the MemRL daemon is running on port 8765.</p>
      </div>
    );
  }

  const pendingItems: PendingItem[] = [
    ...(reviewsData?.pending_pages || []).map((p) => ({
      id: p.slug,
      slug: p.slug,
      title: (p.title || "").replace(/\s*[\(\[]pending approval[\)\]]/gi, "").trim(),
      proposed_body: p.proposed_body,
      body: p.body,
      status: p.status,
      type: "page" as const,
      target_id: p.slug,
    })),
    ...(reviewsData?.pending_memories || []).map((m) => ({
      id: m.id,
      title: (m.body || "").replace(/\s*[\(\[]pending approval[\)\]]/gi, "").trim(),
      body: m.body,
      category: m.type,
      status: m.status,
      type: "memory" as const,
      target_id: m.id,
    })),
  ];

  const phases = roadmap?.phases ?? [];
  const openTasks = (roadmap?.tasks ?? [])
    .filter((t) => !DONE_STATUSES.has(t.status.toLowerCase()))
    .map((t) => ({
      ...t,
      clean_title: t.body.replace(/\s*[\(\[]pending approval[\)\]]/gi, "").replace(/^\[.*?\]\s*/, "").trim(),
    }));

  const rawDecisions = home.highlights?.decisions?.length
    ? home.highlights.decisions
    : home.resume.recent_decisions || [];

  const cleanDecisions = rawDecisions.map((item) => {
    const colonIdx = item.indexOf(":");
    if (colonIdx !== -1 && colonIdx < 60) {
      return {
        title: item.slice(0, colonIdx).trim(),
        detail: item.slice(colonIdx + 1).trim(),
      };
    }
    const becauseIdx = item.toLowerCase().indexOf(" because ");
    if (becauseIdx !== -1) {
      return {
        title: item.slice(0, becauseIdx).trim(),
        detail: item.slice(becauseIdx + 9).trim(),
      };
    }
    return {
      title: item.trim(),
      detail: "",
    };
  });

  return (
    <div className="mx-auto max-w-6xl space-y-8">
      {/* 1. Mission Control Header & Quick Actions */}
      <div className="flex flex-col md:flex-row md:items-start justify-between gap-6 pb-6 border-b" style={{ borderColor: "var(--line)" }}>
        <div className="space-y-2 flex-1 min-w-0">
          <div className="flex items-center gap-2">
            <span className="h-2 w-2 rounded-full bg-emerald-500 animate-pulse" />
            <span className="text-[11px] uppercase tracking-wider font-semibold quiet font-mono">
              {home.project.status.label}
            </span>
          </div>
          <h1 className="serif text-4xl sm:text-5xl font-medium tracking-tight text-[var(--text)] truncate">
            {home.project.name}
          </h1>
          <p className="text-sm leading-6 text-[var(--text)] max-w-3xl">
            {home.snapshot.purpose || "Full-stack project managed with continuous durable memory."}
          </p>
        </div>

        {/* Action Dock */}
        <div className="flex flex-wrap items-center gap-2.5 shrink-0 self-start">
          <Link
            href={`/p/${params.projectId}/continuity`}
            className="rounded-xl px-4 py-2.5 text-xs font-semibold text-white shadow-sm flex items-center gap-2 transition-all hover:opacity-90"
            style={{ background: "var(--accent)", color: "#ffffff" }}
            title="Resume context and handover instructions"
          >
            <span>⚡</span> <span>Resume Handover</span>
          </Link>
          <Link
            href={`/p/${params.projectId}/ask`}
            className="rounded-xl border px-3.5 py-2.5 text-xs font-medium panel transition-colors hover:border-[var(--text)] flex items-center gap-1.5"
            style={{ borderColor: "var(--line)" }}
            title="Ask questions grounded in project memory"
          >
            <span>💬</span> Ask MemRL
          </Link>
          <Link
            href={`/p/${params.projectId}/roadmap`}
            className="rounded-xl border px-3.5 py-2.5 text-xs font-medium panel transition-colors hover:border-[var(--text)] flex items-center gap-1.5"
            style={{ borderColor: "var(--line)" }}
            title="View complete phase roadmap"
          >
            <span>🗺️</span> Roadmap
          </Link>
        </div>
      </div>

      {/* 2. Interactive KPI Tiles (Clickable Shortcuts) */}
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-4">
        <Link
          href={`/p/${params.projectId}/roadmap`}
          className="panel rounded-xl border p-4.5 transition-all hover:border-[var(--accent)] hover:shadow-sm group cursor-pointer"
          style={{ borderColor: "var(--line)" }}
        >
          <div className="flex items-center justify-between text-xs">
            <span className="quiet font-medium">Roadmap Delivery</span>
            <span className="text-xs quiet group-hover:text-[var(--accent)] transition-transform group-hover:translate-x-0.5">→</span>
          </div>
          <p className="serif text-3xl font-semibold mt-2" style={{ color: "#059669" }}>
            {roadmap?.progress?.percentage ?? 0}%
          </p>
          <p className="text-[11px] quiet mt-1">
            {roadmap?.progress?.done_tasks ?? 0} of {roadmap?.progress?.total_tasks ?? 0} tasks verified
          </p>
        </Link>

        <Link
          href={`/p/${params.projectId}/features`}
          className="panel rounded-xl border p-4.5 transition-all hover:border-[var(--accent)] hover:shadow-sm group cursor-pointer"
          style={{ borderColor: "var(--line)" }}
        >
          <div className="flex items-center justify-between text-xs">
            <span className="quiet font-medium">Capabilities</span>
            <span className="text-xs quiet group-hover:text-[var(--accent)] transition-transform group-hover:translate-x-0.5">→</span>
          </div>
          <p className="serif text-3xl font-semibold mt-2 text-[var(--accent)]">
            {featuresData?.progress?.implemented ?? 0}
            <span className="text-base font-normal quiet ml-1">/ {featuresData?.progress?.total ?? 0}</span>
          </p>
          <p className="text-[11px] quiet mt-1">
            {featuresData?.progress?.implemented ?? 0} verified capabilities ready
          </p>
        </Link>

        <Link
          href={`/p/${params.projectId}/roadmap`}
          className="panel rounded-xl border p-4.5 transition-all hover:border-[var(--accent)] hover:shadow-sm group cursor-pointer"
          style={{ borderColor: "var(--line)" }}
        >
          <div className="flex items-center justify-between text-xs">
            <span className="quiet font-medium">Arch Decisions</span>
            <span className="text-xs quiet group-hover:text-[var(--accent)] transition-transform group-hover:translate-x-0.5">→</span>
          </div>
          <p className="serif text-3xl font-semibold mt-2 text-[var(--text)]">
            {home.indicators.decisions}
          </p>
          <p className="text-[11px] quiet mt-1">
            Pillars & architectural choices
          </p>
        </Link>

        <Link
          href={`/p/${params.projectId}/knowledge`}
          className="panel rounded-xl border p-4.5 transition-all hover:border-[var(--accent)] hover:shadow-sm group cursor-pointer"
          style={{ borderColor: "var(--line)" }}
        >
          <div className="flex items-center justify-between text-xs">
            <span className="quiet font-medium">Active Knowledge</span>
            <span className="text-xs quiet group-hover:text-[var(--accent)] transition-transform group-hover:translate-x-0.5">→</span>
          </div>
          <p className="serif text-3xl font-semibold mt-2 text-[var(--text)]">
            {home.indicators.pages}
          </p>
          <p className="text-[11px] quiet mt-1">
            Compiled pages & memories
          </p>
        </Link>
      </div>

      {/* 3. Developer Review Center (Clean actionable approval card) */}
      <PendingReviews
        projectId={params.projectId}
        initialItems={pendingItems}
        initialCounts={reviewsData?.counts}
      />

      {/* 4. Core Work Area: Delivery Phases & Actionable Tasks + Architectural Pillars */}
      <div className="grid gap-8 lg:grid-cols-[1.5fr_1fr]">
        {/* Left Column: Implementation Roadmap & Actionable Tasks */}
        <div className="space-y-8">
          {/* Active Delivery Phases */}
          {phases.length > 0 ? (
            <section className="panel rounded-xl border p-5 space-y-4" style={{ borderColor: "var(--line)" }}>
              <div className="flex items-center justify-between border-b pb-3" style={{ borderColor: "var(--line)" }}>
                <div>
                  <h2 className="serif text-xl font-medium">Delivery Phases</h2>
                  <p className="quiet text-xs mt-0.5">Current milestone completion status</p>
                </div>
                <Link
                  href={`/p/${params.projectId}/roadmap`}
                  className="text-xs font-medium underline hover:text-[var(--accent)]"
                  style={{ color: "var(--accent)" }}
                >
                  Full Roadmap →
                </Link>
              </div>

              <div className="space-y-3">
                {phases.map((phase) => {
                  const pct = phase.total > 0 ? Math.round((phase.done / phase.total) * 100) : 0;
                  const isDone = phase.status === "completed";
                  const isInProg = phase.status === "in_progress";
                  const cleanPhaseTitle = phase.title.replace(/\s*[\(\[]pending approval[\)\]]/gi, "").trim();

                  return (
                    <Link
                      key={phase.id}
                      href={`/p/${params.projectId}/roadmap`}
                      className="block p-3.5 rounded-lg border panel hover:border-[var(--accent)] transition-all group"
                      style={{ borderColor: "var(--line)" }}
                    >
                      <div className="flex items-center justify-between gap-3 text-xs">
                        <div className="flex items-center gap-2 min-w-0">
                          <span
                            className="h-2 w-2 rounded-full shrink-0"
                            style={{
                              background: isDone ? "#059669" : isInProg ? "#d97706" : "var(--quiet)",
                            }}
                          />
                          <span className="font-medium truncate text-sm text-[var(--text)] group-hover:underline">
                            {cleanPhaseTitle}
                          </span>
                        </div>
                        <span
                          className="px-2 py-0.5 rounded-full text-[10px] font-semibold shrink-0"
                          style={{
                            background: isDone
                              ? "rgba(16, 185, 129, 0.15)"
                              : isInProg
                              ? "rgba(245, 158, 11, 0.15)"
                              : "var(--line)",
                            color: isDone ? "#059669" : isInProg ? "#d97706" : "var(--quiet)",
                          }}
                        >
                          {isDone ? "✓ Completed" : isInProg ? "● In Progress" : "Planned"} ({phase.done}/{phase.total})
                        </span>
                      </div>

                      {/* Progress Bar */}
                      <div className="mt-2.5 h-1.5 w-full rounded-full overflow-hidden" style={{ background: "var(--line)" }}>
                        <div
                          className="h-full rounded-full transition-all duration-500"
                          style={{
                            width: `${pct}%`,
                            background: isDone ? "#059669" : isInProg ? "#d97706" : "var(--line)",
                          }}
                        />
                      </div>
                    </Link>
                  );
                })}
              </div>
            </section>
          ) : null}

          {/* Actionable Tasks (Direct 1-click verification) */}
          <section className="panel rounded-xl border p-5 space-y-4" style={{ borderColor: "var(--line)" }}>
            <div className="flex items-center justify-between border-b pb-3" style={{ borderColor: "var(--line)" }}>
              <div>
                <h2 className="serif text-xl font-medium">Actionable Tasks</h2>
                <p className="quiet text-xs mt-0.5">Verified work queue with instant developer actions</p>
              </div>
              <Link
                href={`/p/${params.projectId}/roadmap`}
                className="text-xs quiet underline hover:text-[var(--text)]"
              >
                All tasks ({openTasks.length} open) →
              </Link>
            </div>

            {openTasks.length === 0 ? (
              <div className="py-6 text-center">
                <p className="text-xs quiet">✓ All tasks in current phases are verified!</p>
              </div>
            ) : (
              <ol className="space-y-2.5">
                {openTasks.slice(0, 5).map((task) => (
                  <li
                    key={task.id}
                    className="flex flex-wrap items-center justify-between gap-3 p-3 rounded-lg border panel text-xs"
                    style={{ borderColor: "var(--line)" }}
                  >
                    <div className="flex items-center gap-2.5 flex-1 min-w-0">
                      <span className="font-mono text-base" style={{ color: "var(--quiet)" }}>
                        ☐
                      </span>
                      <p className="text-xs leading-5 font-medium text-[var(--text)] truncate">
                        {task.clean_title}
                      </p>
                    </div>

                    <div className="flex items-center gap-2 shrink-0">
                      <span
                        className="px-2 py-0.5 rounded text-[10px] uppercase font-semibold tracking-wider"
                        style={{
                          background: task.status === "accepted" ? "rgba(16, 185, 129, 0.12)" : "var(--line)",
                          color: task.status === "accepted" ? "#059669" : "var(--quiet)",
                        }}
                      >
                        {task.status}
                      </span>
                      <ConfirmTaskAction
                        projectId={params.projectId}
                        taskId={task.id}
                        status={task.status}
                      />
                    </div>
                  </li>
                ))}
              </ol>
            )}
          </section>
        </div>

        {/* Right Column: Architectural Pillars & Tech Foundation */}
        <div className="space-y-6">
          {/* Architectural Decisions & Pillars */}
          <section className="panel rounded-xl border p-5 space-y-4" style={{ borderColor: "var(--line)" }}>
            <div className="flex items-center justify-between border-b pb-3" style={{ borderColor: "var(--line)" }}>
              <div>
                <h2 className="serif text-lg font-medium">Architectural Pillars</h2>
                <p className="quiet text-xs mt-0.5">Core decisions guiding the system</p>
              </div>
              <Link
                href={`/p/${params.projectId}/roadmap`}
                className="text-xs underline hover:text-[var(--accent)]"
                style={{ color: "var(--accent)" }}
              >
                View all →
              </Link>
            </div>

            {cleanDecisions.length === 0 ? (
              <p className="text-xs quiet py-3">No architectural decisions recorded yet.</p>
            ) : (
              <div className="space-y-3">
                {cleanDecisions.slice(0, 5).map((dec, idx) => (
                  <div
                    key={idx}
                    className="p-3 rounded-lg border panel text-xs space-y-1"
                    style={{ borderColor: "var(--line)" }}
                  >
                    <p className="font-semibold text-xs leading-snug text-[var(--text)]">
                      {dec.title}
                    </p>
                    {dec.detail ? (
                      <p className="quiet text-[11px] leading-relaxed line-clamp-2">
                        {dec.detail}
                      </p>
                    ) : null}
                  </div>
                ))}
              </div>
            )}
          </section>

          {/* Technology Foundation */}
          <section className="panel rounded-xl border p-5 space-y-4" style={{ borderColor: "var(--line)" }}>
            <h2 className="serif text-lg font-medium border-b pb-3" style={{ borderColor: "var(--line)" }}>
              Technology Stack
            </h2>

            <div className="flex flex-wrap gap-1.5">
              {home.project.stack.length ? (
                home.project.stack.map((item) => (
                  <span
                    key={item.name}
                    className="chip text-xs font-medium px-2.5 py-1"
                  >
                    {item.name}
                  </span>
                ))
              ) : (
                <span className="text-xs quiet">No stack recorded.</span>
              )}
            </div>

            <div className="pt-3 border-t flex flex-wrap items-center justify-between gap-2 text-xs" style={{ borderColor: "var(--line)" }}>
              <BackfillButton projectId={params.projectId} git={Boolean(home.structure?.git)} />
              <div className="flex items-center gap-2">
                <a
                  href={`/api/memrl/projects/${params.projectId}/blueprint`}
                  target="_blank"
                  rel="noreferrer"
                  className="quiet underline hover:text-[var(--accent)] text-[11px]"
                >
                  Blueprint JSON ↗
                </a>
                <span className="quiet text-[10px]">·</span>
                <a
                  href={`/api/memrl/projects/${params.projectId}/export`}
                  target="_blank"
                  rel="noreferrer"
                  download={`${home.project.name.toLowerCase()}-export.json`}
                  className="quiet underline hover:text-[var(--accent)] text-[11px]"
                >
                  Export ↗
                </a>
              </div>
            </div>
          </section>
        </div>
      </div>
    </div>
  );
}
