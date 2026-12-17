"use client";

import { useState } from "react";
import { ConfirmTaskAction } from "@/components/confirm-task-action";

export type TaskItem = {
  id: string;
  body: string;
  clean_body?: string;
  status: string;
  created_at: string;
  agent: string;
};

export type PhaseItem = {
  id: string;
  name: string;
  title: string;
  status: "completed" | "in_progress" | "planned";
  total: number;
  done: number;
  tasks: TaskItem[];
  features?: string[];
  description?: string;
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

function PhaseBadge({ status, done, total }: { status: string; done: number; total: number }) {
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

export function InteractiveRoadmap({
  phases,
  projectId,
}: {
  phases: PhaseItem[];
  projectId: string;
}) {
  // Default expanded to the first phase or in-progress phase
  const [expandedId, setExpandedId] = useState<string | null>(() => {
    const inProg = phases.find((p) => p.status === "in_progress");
    if (inProg) return inProg.id;
    return phases[0]?.id || null;
  });

  return (
    <div className="space-y-4">
      {phases.map((phase) => {
        const isExpanded = expandedId === phase.id;
        const pct = phase.total > 0 ? Math.round((phase.done / phase.total) * 100) : 0;
        
        return (
          <div
            key={phase.id}
            className="panel rounded-xl border transition-all duration-200 overflow-hidden shadow-sm"
            style={{
              borderColor: isExpanded
                ? phase.status === "completed"
                  ? "var(--accent)"
                  : phase.status === "in_progress"
                  ? "var(--warn)"
                  : "var(--line)"
                : "var(--line)",
            }}
          >
            {/* Clickable Phase Header */}
            <button
              type="button"
              className="w-full text-left p-5 flex flex-wrap items-center justify-between gap-3 hover:bg-[var(--accent-soft)] transition-colors cursor-pointer"
              onClick={() => setExpandedId(isExpanded ? null : phase.id)}
            >
              <div className="flex items-center gap-3 min-w-0 flex-1">
                <span
                  className="text-sm font-mono shrink-0 transition-transform duration-200"
                  style={{
                    color: isExpanded ? "var(--accent)" : "var(--quiet)",
                    transform: isExpanded ? "rotate(90deg)" : "none",
                  }}
                >
                  ▶
                </span>
                <div className="min-w-0">
                  <h3 className="serif text-xl font-medium leading-snug">
                    {phase.title.replace(/\s*[\(\[]pending approval[\)\]]/gi, "").trim()}
                  </h3>
                  <p className="quiet text-xs mt-0.5">
                    {phase.done} of {phase.total} tasks verified ({pct}%) · Click to {isExpanded ? "collapse" : "view structured features and tasks"}
                  </p>
                </div>
              </div>
              <div className="shrink-0 flex items-center gap-2">
                <PhaseBadge status={phase.status} done={phase.done} total={phase.total} />
              </div>
            </button>

            {/* Expanded Detailed Section */}
            {isExpanded ? (
              <div className="border-t p-5 pt-4 space-y-5" style={{ borderColor: "var(--line)" }}>
                {/* Phase Progress Bar */}
                <div>
                  <div className="flex justify-between text-xs quiet mb-1">
                    <span>Phase Completion</span>
                    <span>{pct}%</span>
                  </div>
                  <div className="h-2 w-full rounded-full overflow-hidden" style={{ background: "var(--line)" }}>
                    <div
                      className="h-full rounded-full transition-all duration-500"
                      style={{
                        width: `${pct}%`,
                        background: phase.status === "completed" ? "var(--accent)" : "var(--warn)",
                      }}
                    />
                  </div>
                </div>

                {/* Tasks & Action Items */}
                <div>
                  <h4 className="text-xs uppercase tracking-widest quiet font-semibold mb-3">
                    Checklist & Action Items
                  </h4>
                  <ol className="space-y-2">
                    {phase.tasks.map((task) => {
                      const isDone = DONE_STATUSES.has(task.status.toLowerCase());
                      const rawLabel = task.clean_body || task.body;
                      const label = rawLabel.replace(/\s*[\(\[]pending approval[\)\]]/gi, "").trim();
                      return (
                        <li
                          key={task.id}
                          className="flex flex-wrap items-center gap-3 py-2 px-3 rounded-lg panel border text-sm"
                          style={{ borderColor: "var(--line)" }}
                        >
                          <span
                            className="shrink-0 text-base font-bold"
                            style={{ color: isDone ? "var(--accent)" : "var(--quiet)" }}
                          >
                            {isDone ? "☑" : "☐"}
                          </span>
                          <p className={`flex-1 leading-6 ${isDone ? "line-through quiet" : ""}`}>{label}</p>
                          <StatusBadge status={task.status} />
                          <ConfirmTaskAction
                            projectId={projectId}
                            taskId={task.id}
                            status={task.status}
                          />
                        </li>
                      );
                    })}
                  </ol>
                </div>
              </div>
            ) : null}
          </div>
        );
      })}
    </div>
  );
}
