"use client";

import { useState } from "react";
import { useRouter } from "next/navigation";

export function PageEditor({
  projectId,
  slug,
  body,
  proposed,
  status,
}: {
  projectId: string;
  slug: string;
  body: string;
  proposed: string | null;
  status?: string;
}) {
  const router = useRouter();
  const [draft, setDraft] = useState(body);
  const [message, setMessage] = useState("");
  const [loading, setLoading] = useState(false);

  const isProposed = status === "proposed" || Boolean(proposed);

  async function send(path: string, init?: RequestInit) {
    setLoading(true);
    setMessage("");
    try {
      const response = await fetch(`/api/memrl/projects/${projectId}/pages/${slug}${path}`, {
        ...init,
        headers: { "Content-Type": "application/json", ...(init?.headers || {}) },
      });
      const data = await response.json();
      if (!response.ok) {
        setMessage(typeof data.detail === "string" ? data.detail : "The page was not saved.");
        return;
      }
      setMessage("Saved. The previous text remains in history.");
      router.refresh();
    } catch {
      setMessage("Could not connect to project memory.");
    } finally {
      setLoading(false);
    }
  }

  async function handleReviewAction(action: "confirm" | "reject") {
    setLoading(true);
    setMessage("");
    try {
      const response = await fetch(`/api/memrl/projects/${projectId}/reviews/${action}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ target_type: "page", target_id: slug }),
      });
      if (response.ok) {
        setMessage(action === "confirm" ? "Proposal confirmed into official project knowledge." : "Proposal rejected.");
        router.refresh();
      } else {
        setMessage(`Action failed: ${await response.text()}`);
      }
    } catch {
      setMessage("Failed to submit review action.");
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="mt-10 border-t pt-6" style={{ borderColor: "var(--line)" }}>
      {isProposed ? (
        <div
          className="mb-8 rounded-xl border p-4"
          style={{ borderColor: "var(--warn)", background: "var(--warn-soft)" }}
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="serif text-lg font-semibold" style={{ color: "var(--warn)" }}>
                Two-Step Verification Pending
              </h3>
              <p className="quiet mt-1 text-xs">
                {proposed
                  ? "AI generated an updated compilation based on newer project records. Confirm to accept it or edit below."
                  : "This page was newly proposed by AI. Confirm to add it to confirmed project knowledge, or edit/reject."}
              </p>
            </div>
            <div className="flex items-center gap-2">
              <button
                type="button"
                className="rounded-md px-3 py-1.5 text-xs text-white disabled:opacity-50 font-medium"
                style={{ background: "var(--accent)" }}
                disabled={loading}
                onClick={() => handleReviewAction("confirm")}
              >
                {loading ? "Confirming..." : "Confirm Proposal"}
              </button>
              <button
                type="button"
                className="rounded-md border px-3 py-1.5 text-xs disabled:opacity-50"
                style={{ borderColor: "var(--line)" }}
                disabled={loading}
                onClick={() => handleReviewAction("reject")}
              >
                Reject
              </button>
            </div>
          </div>
        </div>
      ) : null}

      <form
        onSubmit={(event) => {
          event.preventDefault();
          send("", { method: "PUT", body: JSON.stringify({ body: draft }) });
        }}
      >
        <h2 className="serif text-2xl">Edit</h2>
        <p className="quiet mt-1 text-sm">Saving confirms this text and keeps the previous version reversible.</p>
        <textarea
          className="mt-3 min-h-48 w-full rounded-md border bg-transparent p-3 text-sm leading-6"
          style={{ borderColor: "var(--line)" }}
          value={draft}
          onChange={(event) => setDraft(event.target.value)}
        />
        <div className="mt-3 flex flex-wrap gap-3 text-sm">
          <button
            type="submit"
            className="rounded-md px-3 py-2 text-white disabled:opacity-50"
            style={{ background: "var(--accent)" }}
            disabled={loading}
          >
            {loading ? "Saving..." : "Save as confirmed"}
          </button>
          <button
            type="button"
            className="rounded-md border px-3 py-2 disabled:opacity-50"
            style={{ borderColor: "var(--line)" }}
            disabled={loading}
            onClick={() => send("/revert", { method: "POST" })}
          >
            Revert previous
          </button>
          {proposed ? (
            <button
              type="button"
              className="rounded-md border px-3 py-2 disabled:opacity-50"
              style={{ borderColor: "var(--line)" }}
              disabled={loading}
              onClick={() => send("/accept", { method: "POST" })}
            >
              Accept proposed update
            </button>
          ) : null}
        </div>
        {message ? <p className="mt-3 text-sm font-medium">{message}</p> : null}
      </form>
    </div>
  );
}
