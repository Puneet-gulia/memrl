"use client";

import { useState } from "react";
import { useRouter } from "next/navigation";

export function ConfirmTaskAction({
  projectId,
  taskId,
  status,
}: {
  projectId: string;
  taskId: string;
  status: string;
}) {
  const router = useRouter();
  const [loading, setLoading] = useState(false);
  const s = status.toLowerCase();

  const isProposed = s === "proposed" || s === "under_review";
  const isDone = s === "done" || s === "implemented" || s === "verified" || s === "completed" || s === "closed";

  async function handleConfirm() {
    setLoading(true);
    try {
      const response = await fetch(`/api/memrl/projects/${projectId}/reviews/confirm`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          target_type: "memory",
          target_id: taskId,
        }),
      });
      if (response.ok) {
        router.refresh();
      }
    } finally {
      setLoading(false);
    }
  }

  async function updateStatus(newStatus: string) {
    setLoading(true);
    try {
      const response = await fetch(`/api/memrl/projects/${projectId}/tasks/${taskId}/status`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ status: newStatus }),
      });
      if (response.ok) {
        router.refresh();
      }
    } finally {
      setLoading(false);
    }
  }

  if (isProposed) {
    return (
      <button
        type="button"
        onClick={handleConfirm}
        disabled={loading}
        className="chip text-[11px] font-medium transition-colors hover:border-[var(--accent)] hover:text-[var(--accent)] disabled:opacity-50"
        title="Confirm this proposed task into the active roadmap"
      >
        {loading ? "Confirming..." : "Confirm"}
      </button>
    );
  }

  if (isDone) {
    return (
      <button
        type="button"
        onClick={() => updateStatus("accepted")}
        disabled={loading}
        className="text-[11px] quiet hover:underline disabled:opacity-50"
        title="Reopen task"
      >
        {loading ? "Updating..." : "Reopen"}
      </button>
    );
  }

  return (
    <button
      type="button"
      onClick={() => updateStatus("done")}
      disabled={loading}
      className="chip text-[11px] font-medium transition-colors hover:border-[var(--accent)] hover:text-[var(--accent)] disabled:opacity-50"
      title="Mark task as completed"
    >
      {loading ? "Updating..." : "✓ Mark Done"}
    </button>
  );
}
