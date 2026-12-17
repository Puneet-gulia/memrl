"use client";

import { useState } from "react";
import { useRouter } from "next/navigation";

export function AddRoadmapItem({ projectId }: { projectId: string }) {
  const router = useRouter();
  const [isOpen, setIsOpen] = useState(false);
  const [body, setBody] = useState("");
  const [isMilestone, setIsMilestone] = useState(false);
  const [status, setStatus] = useState("accepted");
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState("");

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    if (!body.trim()) return;
    setSaving(true);
    setError("");

    const formattedBody = isMilestone && !body.toLowerCase().startsWith("milestone")
      ? `Milestone: ${body.trim()}`
      : body.trim();

    try {
      const response = await fetch(`/api/memrl/projects/${projectId}/tasks`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ body: formattedBody, status }),
      });
      if (response.ok) {
        setBody("");
        setIsOpen(false);
        router.refresh();
      } else {
        setError(`Failed to save: ${await response.text()}`);
      }
    } catch {
      setError("Could not reach backend.");
    } finally {
      setSaving(false);
    }
  }

  if (!isOpen) {
    return (
      <div className="mt-4">
        <button
          type="button"
          onClick={() => setIsOpen(true)}
          className="rounded-md border px-3 py-1.5 text-xs font-medium transition-colors hover:bg-[var(--sidebar)]"
          style={{ borderColor: "var(--line)" }}
        >
          + Add task or milestone
        </button>
      </div>
    );
  }

  return (
    <form
      onSubmit={handleSubmit}
      className="mt-6 rounded-xl border p-4 panel max-w-xl"
      style={{ borderColor: "var(--line)" }}
    >
      <div className="flex items-center justify-between">
        <h3 className="serif text-base font-semibold">New Roadmap Item</h3>
        <button
          type="button"
          onClick={() => setIsOpen(false)}
          className="text-xs quiet hover:underline"
        >
          Cancel
        </button>
      </div>

      <div className="mt-3 space-y-3">
        <div>
          <label className="block text-xs quiet mb-1">Description / Title</label>
          <input
            type="text"
            className="w-full rounded-md border bg-transparent px-3 py-1.5 text-sm"
            style={{ borderColor: "var(--line)" }}
            placeholder={isMilestone ? "e.g. v1.1 Public beta release" : "e.g. Implement webhook notification on proposal"}
            value={body}
            onChange={(e) => setBody(e.target.value)}
            required
            autoFocus
          />
        </div>

        <div className="flex flex-wrap items-center gap-4 text-xs">
          <label className="flex items-center gap-1.5 cursor-pointer">
            <input
              type="checkbox"
              checked={isMilestone}
              onChange={(e) => setIsMilestone(e.target.checked)}
            />
            <span>Mark as Milestone</span>
          </label>

          <label className="flex items-center gap-1.5 quiet">
            Status:
            <select
              className="rounded-md border bg-transparent px-2 py-1 text-xs"
              style={{ borderColor: "var(--line)" }}
              value={status}
              onChange={(e) => setStatus(e.target.value)}
            >
              <option value="accepted">Accepted (Active)</option>
              <option value="proposed">Proposed (AI / Review)</option>
              <option value="done">Done / Completed</option>
            </select>
          </label>
        </div>
      </div>

      {error ? <p className="mt-2 text-xs" style={{ color: "var(--warn)" }}>{error}</p> : null}

      <div className="mt-4 flex items-center gap-2">
        <button
          type="submit"
          disabled={saving || !body.trim()}
          className="rounded-md px-3 py-1.5 text-xs text-white disabled:opacity-50"
          style={{ background: "var(--accent)" }}
        >
          {saving ? "Saving..." : "Save to Roadmap"}
        </button>
        <button
          type="button"
          onClick={() => setIsOpen(false)}
          className="rounded-md border px-3 py-1.5 text-xs"
          style={{ borderColor: "var(--line)" }}
        >
          Close
        </button>
      </div>
    </form>
  );
}
