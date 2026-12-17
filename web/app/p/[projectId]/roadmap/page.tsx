import { memrl } from "@/lib/api";
import { AddRoadmapItem } from "@/components/add-roadmap-item";
import { ConfirmTaskAction } from "@/components/confirm-task-action";
import { InteractiveRoadmap, PhaseItem, TaskItem } from "@/components/interactive-roadmap";

export const dynamic = "force-dynamic";

type RoadmapData = {
  tasks: TaskItem[];
  milestones: {
    id: string;
    body: string;
    status: string;
    created_at: string;
  }[];
  phases?: PhaseItem[];
  standalone_tasks?: TaskItem[];
  decisions: {
    id: string;
    body: string;
    status: string;
    created_at: string;
  }[];
  progress: {
    total_tasks: number;
    done_tasks: number;
    percentage: number;
  };
};

const DONE_STATUSES = new Set(["done", "implemented", "verified", "completed", "closed"]);

function StatusBadge({ status }: { status: string }) {
  const done = DONE_STATUSES.has(status.toLowerCase());
  return (
    <span
      className="chip text-xs shrink-0"
      style={{
        color: done ? "var(--accent)" : "var(--quiet)",
        borderColor: done ? "var(--accent)" : "var(--line)",
      }}
    >
      {status}
    </span>
  );
}

function PhaseStatusBadge({ status, done, total }: { status: string; done: number; total: number }) {
  if (status === "completed") {
    return (
      <span className="chip text-xs shrink-0 font-medium" style={{ color: "var(--accent)", borderColor: "var(--accent)" }}>
        ✓ Completed ({done}/{total})
      </span>
    );
  }
  if (status === "in_progress") {
    return (
      <span className="chip text-xs shrink-0 font-medium" style={{ color: "var(--warn)", borderColor: "var(--warn)" }}>
        ● In Progress ({done}/{total})
      </span>
    );
  }
  return (
    <span className="chip text-xs shrink-0 quiet">
      ○ Planned ({done}/{total})
    </span>
  );
}

export default async function RoadmapPage({ params }: { params: { projectId: string } }) {
  let data: RoadmapData | null = null;
  let error = "";
  try {
    data = await memrl<RoadmapData>(`projects/${params.projectId}/roadmap`);
  } catch (reason) {
    error = reason instanceof Error ? reason.message : "Could not load roadmap.";
  }

  const phases = data?.phases ?? [];
  const standalone = data?.standalone_tasks ?? [];
  const hasPhases = phases.length > 0;
  const hasAnything =
    data && (data.tasks.length > 0 || data.milestones.length > 0 || data.decisions.length > 0);

  const openTasks = (data?.tasks ?? []).filter((t) => !DONE_STATUSES.has(t.status.toLowerCase()));
  const doneTasks = (data?.tasks ?? []).filter((t) => DONE_STATUSES.has(t.status.toLowerCase()));

  return (
    <div className="mx-auto max-w-5xl">
      <p className="text-xs uppercase tracking-[0.16em] quiet">Project plan</p>
      <h1 className="serif mt-2 text-4xl">Roadmap</h1>
      <p className="quiet mt-2 max-w-2xl text-sm leading-6">
        Phase-by-phase implementation progress, actionable tasks, and architectural decisions.
      </p>

      <AddRoadmapItem projectId={params.projectId} />

      {error ? (
        <p className="mt-8 text-sm" style={{ color: "var(--warn)" }}>
          {error}
        </p>
      ) : null}

      {data?.progress && data.progress.total_tasks > 0 ? (
        <div className="mt-6 rounded-xl border p-5 panel" style={{ borderColor: "var(--line)" }}>
          <div className="flex flex-wrap items-baseline justify-between gap-2">
            <p className="text-sm">
              <span className="serif text-3xl font-semibold">{data.progress.percentage}%</span>
              <span className="quiet ml-2">complete</span>
              <span className="quiet mx-2">·</span>
              <span className="serif text-2xl font-semibold">{data.progress.done_tasks}</span>
              <span className="quiet ml-1">of {data.progress.total_tasks} tasks verified</span>
            </p>
            {hasPhases ? (
              <span className="quiet text-xs">
                {phases.filter((p) => p.status === "completed").length} of {phases.length} phases completed
              </span>
            ) : null}
          </div>
          <div className="mt-3 h-2 w-full overflow-hidden rounded-full" style={{ background: "var(--line)" }}>
            <div
              className="h-full rounded-full transition-all duration-500"
              style={{ width: `${data.progress.percentage}%`, background: "var(--accent)" }}
            />
          </div>
        </div>
      ) : null}

      {!hasAnything && !error ? (
        <p className="mt-10 text-sm quiet">
          No tasks, milestones, or decisions have been stored yet. Development activity and documentation will populate this page.
        </p>
      ) : null}

      {/* Interactive Phase Roadmap with feature & progress drilldown */}
      {hasPhases ? (
        <section className="mt-10 space-y-4">
          <div className="flex items-baseline justify-between border-b pb-2" style={{ borderColor: "var(--line)" }}>
            <h2 className="serif text-2xl">Implementation Phases</h2>
            <span className="quiet text-xs">Click any phase to expand features & task checklist</span>
          </div>
          <InteractiveRoadmap phases={phases} projectId={params.projectId} />
        </section>
      ) : null}

      {/* Standalone or un-phased tasks */}
      {(!hasPhases && data && data.tasks.length > 0) || standalone.length > 0 ? (
        <section className="mt-10">
          <h2 className="serif text-2xl">{hasPhases ? "Additional Tasks" : "Tasks"}</h2>
          {(hasPhases ? standalone : openTasks).length > 0 ? (
            <>
              <h3 className="mt-4 text-xs quiet uppercase tracking-widest">Open</h3>
              <ol className="mt-2 space-y-2">
                {(hasPhases ? standalone.filter((t) => !DONE_STATUSES.has(t.status.toLowerCase())) : openTasks).map((task) => (
                  <li key={task.id} className="flex flex-wrap items-start gap-3 border-b py-3" style={{ borderColor: "var(--line)" }}>
                    <StatusBadge status={task.status} />
                    <p className="flex-1 text-sm leading-6">{task.body}</p>
                    <ConfirmTaskAction projectId={params.projectId} taskId={task.id} status={task.status} />
                    {task.agent ? <span className="quiet text-xs shrink-0">{task.agent}</span> : null}
                  </li>
                ))}
              </ol>
            </>
          ) : null}
          {(hasPhases ? [] : doneTasks).length > 0 ? (
            <>
              <h3 className="mt-6 text-xs quiet uppercase tracking-widest">Done</h3>
              <ol className="mt-2 space-y-2">
                {doneTasks.map((task) => (
                  <li key={task.id} className="flex flex-wrap items-start gap-3 border-b py-3" style={{ borderColor: "var(--line)" }}>
                    <StatusBadge status={task.status} />
                    <p className="flex-1 text-sm leading-6 quiet line-through">{task.body}</p>
                    <ConfirmTaskAction projectId={params.projectId} taskId={task.id} status={task.status} />
                  </li>
                ))}
              </ol>
            </>
          ) : null}
        </section>
      ) : null}

    </div>
  );
}
