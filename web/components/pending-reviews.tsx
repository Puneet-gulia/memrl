"use client";

import { useState } from "react";
import { useRouter } from "next/navigation";
import Link from "next/link";

export type PendingItem = {
  id: string;
  slug?: string;
  title: string;
  category?: string;
  body?: string;
  proposed_body?: string | null;
  status: string;
  confidence?: number;
  type: "page" | "memory";
  target_id: string;
};

export function PendingReviews({
  projectId,
  initialPages,
  initialItems,
  initialCounts,
}: {
  projectId: string;
  initialPages?: { slug: string; title: string; proposed_body?: string | null; status: string; body?: string }[];
  initialItems?: PendingItem[];
  initialCounts?: { pending: number; confirmed: number; rejected: number };
}) {
  const router = useRouter();
  const [activeTab, setActiveTab] = useState<"pending" | "confirmed" | "rejected">("pending");
  const [counts, setCounts] = useState<{ pending: number; confirmed: number; rejected: number }>(() => ({
    pending: initialCounts?.pending ?? (initialItems?.length || 0),
    confirmed: initialCounts?.confirmed ?? 0,
    rejected: initialCounts?.rejected ?? 0,
  }));
  const [items, setItems] = useState<PendingItem[]>(() => {
    if (initialItems && initialItems.length > 0) return initialItems;
    if (initialPages) {
      return initialPages.map((p) => ({
        id: p.slug,
        slug: p.slug,
        title: p.title,
        proposed_body: p.proposed_body,
        body: p.body,
        status: p.status,
        type: "page",
        target_id: p.slug,
      }));
    }
    return [];
  });
  const [loading, setLoading] = useState(false);
  const [processing, setProcessing] = useState<string | null>(null);
  const [message, setMessage] = useState<string>("");
  const [expandedId, setExpandedId] = useState<string | null>(null);

  async function loadTab(tab: "pending" | "confirmed" | "rejected") {
    setActiveTab(tab);
    setLoading(true);
    setMessage("");
    try {
      const res = await fetch(`/api/memrl/projects/${projectId}/reviews?status=${tab}`);
      if (res.ok) {
        const data = await res.json();
        const nextItems: PendingItem[] = [
          ...(data.pending_pages || []).map((p: any) => ({
            id: p.slug,
            slug: p.slug,
            title: p.title,
            proposed_body: p.proposed_body,
            body: p.body,
            status: p.status,
            type: "page" as const,
            target_id: p.slug,
          })),
          ...(data.pending_memories || []).map((m: any) => ({
            id: m.id,
            title: m.body,
            body: m.body,
            category: m.type,
            status: m.status,
            type: "memory" as const,
            target_id: m.id,
          })),
        ];
        setItems(nextItems);
        if (data.counts) {
          setCounts(data.counts);
        }
      }
    } catch {
      setMessage("Could not load reviews.");
    } finally {
      setLoading(false);
    }
  }

  async function handleAction(item: PendingItem, action: "confirm" | "reject" | "restore") {
    setProcessing(item.id);
    setMessage("");
    try {
      const response = await fetch(`/api/memrl/projects/${projectId}/reviews/${action}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          target_type: item.type,
          target_id: item.target_id,
        }),
      });
      if (response.ok) {
        setItems((prev) => prev.filter((i) => i.id !== item.id));
        const cleanTitle = (item.title || "").replace(/\s*[\(\[]pending approval[\)\]]/gi, "").trim();
        if (action === "confirm") {
          setCounts((prev) => ({ ...prev, pending: Math.max(0, prev.pending - 1), confirmed: prev.confirmed + 1 }));
          setMessage(`✓ Confirmed '${cleanTitle.slice(0, 60)}'. Added to confirmed truth.`);
        } else if (action === "reject") {
          setCounts((prev) => ({ ...prev, pending: Math.max(0, prev.pending - 1), rejected: prev.rejected + 1 }));
          setMessage(`✕ Rejected '${cleanTitle.slice(0, 60)}'. Excluded from memory.`);
        } else {
          setCounts((prev) => ({
            ...prev,
            pending: prev.pending + 1,
            confirmed: activeTab === "confirmed" ? Math.max(0, prev.confirmed - 1) : prev.confirmed,
            rejected: activeTab === "rejected" ? Math.max(0, prev.rejected - 1) : prev.rejected,
          }));
          setMessage(`Restored '${cleanTitle.slice(0, 60)}' to Pending Reviews.`);
        }
        router.refresh();
      } else {
        setMessage(`Action failed: ${await response.text()}`);
      }
    } catch {
      setMessage("Could not deliver review action.");
    } finally {
      setProcessing(null);
    }
  }

  const hasAnyRecords = counts.pending > 0 || counts.confirmed > 0 || counts.rejected > 0 || items.length > 0;
  if (!hasAnyRecords) return null;

  return (
    <section
      className="mt-6 rounded-xl border p-5 panel transition-all shadow-sm"
      style={{
        borderColor: activeTab === "pending" && counts.pending > 0 ? "rgba(217, 119, 6, 0.4)" : "var(--line)",
      }}
    >
      <div className="flex flex-wrap items-center justify-between gap-3 border-b pb-3" style={{ borderColor: "var(--line)" }}>
        <div className="flex flex-wrap items-center gap-3">
          <div className="flex items-center gap-2">
            <span
              className="h-2.5 w-2.5 rounded-full"
              style={{
                background: counts.pending > 0 ? "#d97706" : "var(--quiet)",
              }}
            />
            <h2 className="serif text-xl font-medium tracking-tight">
              Developer Review Center
            </h2>
          </div>

          {/* Segmented Tab Filter */}
          <div className="flex items-center rounded-lg border p-0.5 text-xs font-medium panel" style={{ borderColor: "var(--line)" }}>
            <button
              type="button"
              className={`px-3 py-1 rounded-md transition-all ${
                activeTab === "pending"
                  ? "bg-[#d97706] text-white font-semibold shadow-sm"
                  : "quiet hover:text-[var(--text)]"
              }`}
              onClick={() => loadTab("pending")}
            >
              Pending ({counts.pending})
            </button>
            <button
              type="button"
              className={`px-3 py-1 rounded-md transition-all ${
                activeTab === "confirmed"
                  ? "bg-[var(--accent)] text-white font-semibold shadow-sm"
                  : "quiet hover:text-[var(--text)]"
              }`}
              onClick={() => loadTab("confirmed")}
            >
              Confirmed ({counts.confirmed})
            </button>
            <button
              type="button"
              className={`px-3 py-1 rounded-md transition-all ${
                activeTab === "rejected"
                  ? "bg-red-700 text-white font-semibold shadow-sm"
                  : "quiet hover:text-[var(--text)]"
              }`}
              onClick={() => loadTab("rejected")}
            >
              Rejected ({counts.rejected})
            </button>
          </div>
        </div>

        <span className="text-[11px] uppercase tracking-wider quiet font-mono">
          Two-Step Verification
        </span>
      </div>

      <p className="quiet mt-2.5 text-xs leading-5">
        {activeTab === "pending"
          ? "Proposals generated from agent sessions and project documents. Confirming establishes ground truth for future sessions."
          : activeTab === "confirmed"
          ? "Verified project truth. These confirmed records prime future coding agents with accurate context."
          : "Discarded proposals. Rejected items are excluded from agent prompts."}
      </p>

      {message ? (
        <div className="mt-3 p-2.5 rounded-lg text-xs font-medium panel border flex items-center justify-between" style={{ borderColor: "#10b981", color: "#047857" }}>
          <span>{message}</span>
          <button type="button" onClick={() => setMessage("")} className="quiet hover:text-[var(--text)]">✕</button>
        </div>
      ) : null}

      {loading ? (
        <p className="quiet mt-4 text-xs italic">Loading {activeTab} reviews...</p>
      ) : items.length === 0 ? (
        <div className="mt-4 py-4 text-center">
          <p className="quiet text-xs">
            {activeTab === "pending"
              ? "✓ No pending reviews. All project knowledge and tasks are verified."
              : activeTab === "confirmed"
              ? "No confirmed items recorded yet."
              : "No rejected proposals."}
          </p>
        </div>
      ) : (
        <ul className="mt-3 divide-y" style={{ borderColor: "var(--line)" }}>
          {items.map((item) => {
            const isExpanded = expandedId === item.id;
            const fullContent = (item.proposed_body || item.body || item.title || "")
              .replace(/\s*[\(\[]pending approval[\)\]]/gi, "")
              .trim();
            const cleanTitle = (item.title || "")
              .replace(/\s*[\(\[]pending approval[\)\]]/gi, "")
              .trim();

            let typeLabel = "Proposal";
            let typeColor = "var(--quiet)";
            if (item.type === "page") {
              typeLabel = item.proposed_body ? "Page Update" : "New Page";
              typeColor = "var(--accent)";
            } else if (/phase\s+\d+/i.test(cleanTitle) || /milestone/i.test(cleanTitle)) {
              typeLabel = "Roadmap Phase";
              typeColor = "#d97706";
            } else if (item.category === "decision") {
              typeLabel = "Decision";
              typeColor = "var(--accent)";
            } else if (item.category === "feature") {
              typeLabel = "Feature";
              typeColor = "#059669";
            } else {
              typeLabel = "Task";
              typeColor = "var(--quiet)";
            }

            return (
              <li key={item.id} className="py-3 transition-colors">
                <div
                  className="flex flex-wrap items-center justify-between gap-3 cursor-pointer group"
                  onClick={() => setExpandedId(isExpanded ? null : item.id)}
                >
                  <div className="flex-1 min-w-0">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="text-xs quiet group-hover:text-[var(--text)] font-mono">
                        {isExpanded ? "▼" : "▶"}
                      </span>

                      {/* Type Badge */}
                      <span
                        className="px-2 py-0.5 rounded-full text-[10px] font-semibold uppercase tracking-wider"
                        style={{
                          background: "var(--line)",
                          color: typeColor,
                        }}
                      >
                        {typeLabel}
                      </span>

                      <span className="font-medium text-sm group-hover:underline text-[var(--text)]">
                        {cleanTitle}
                      </span>

                      {activeTab === "confirmed" ? (
                        <span className="text-[10px] font-semibold px-2 py-0.5 rounded-full" style={{ background: "rgba(16, 185, 129, 0.15)", color: "#059669" }}>
                          ✓ Confirmed
                        </span>
                      ) : activeTab === "rejected" ? (
                        <span className="text-[10px] font-semibold px-2 py-0.5 rounded-full" style={{ background: "rgba(239, 68, 68, 0.15)", color: "#dc2626" }}>
                          ✕ Rejected
                        </span>
                      ) : null}
                    </div>

                    {!isExpanded && fullContent && fullContent !== cleanTitle ? (
                      <p className="quiet mt-1 text-xs line-clamp-1 leading-5 pl-4">
                        {fullContent.slice(0, 120)}... <span className="underline ml-1">inspect</span>
                      </p>
                    ) : null}
                  </div>

                  {/* Row quick actions */}
                  <div
                    className="flex items-center gap-2 shrink-0 text-xs"
                    onClick={(e) => e.stopPropagation()}
                  >
                    {activeTab === "pending" ? (
                      <>
                        <button
                          type="button"
                          className="rounded-lg px-3 py-1.5 text-white font-medium shadow-sm transition-all hover:opacity-90 disabled:opacity-50 flex items-center gap-1"
                          style={{ background: "#059669" }}
                          disabled={processing === item.id}
                          onClick={() => handleAction(item, "confirm")}
                        >
                          {processing === item.id ? "Saving..." : "✓ Confirm"}
                        </button>
                        <button
                          type="button"
                          className="rounded-lg border px-2.5 py-1.5 quiet hover:text-red-600 hover:border-red-300 disabled:opacity-50 transition-colors"
                          style={{ borderColor: "var(--line)" }}
                          disabled={processing === item.id}
                          onClick={() => handleAction(item, "reject")}
                        >
                          Reject
                        </button>
                      </>
                    ) : activeTab === "confirmed" ? (
                      <button
                        type="button"
                        className="rounded-lg border px-2.5 py-1.5 quiet hover:text-[var(--text)] disabled:opacity-50"
                        style={{ borderColor: "var(--line)" }}
                        disabled={processing === item.id}
                        onClick={() => handleAction(item, "restore")}
                      >
                        {processing === item.id ? "Updating..." : "Revert to Pending"}
                      </button>
                    ) : (
                      <button
                        type="button"
                        className="rounded-lg border px-2.5 py-1.5 text-[var(--accent)] font-medium disabled:opacity-50"
                        style={{ borderColor: "var(--line)" }}
                        disabled={processing === item.id}
                        onClick={() => handleAction(item, "restore")}
                      >
                        {processing === item.id ? "Restoring..." : "Restore"}
                      </button>
                    )}
                  </div>
                </div>

                {/* Expanded Inspection Drawer */}
                {isExpanded ? (
                  <div
                    className="mt-3 rounded-xl border p-4 panel text-sm leading-6"
                    style={{ borderColor: "var(--line)", background: "rgba(0,0,0,0.015)" }}
                  >
                    <div className="flex flex-wrap items-baseline justify-between gap-2 border-b pb-2" style={{ borderColor: "var(--line)" }}>
                      <span className="text-[10px] uppercase tracking-widest quiet font-semibold">Proposal Content & Specification</span>
                      {item.slug ? (
                        <Link
                          href={`/p/${projectId}/knowledge/${item.slug}`}
                          className="text-xs underline hover:text-[var(--accent)]"
                          style={{ color: "var(--accent)" }}
                        >
                          View knowledge page →
                        </Link>
                      ) : null}
                    </div>

                    <div className="mt-3 whitespace-pre-wrap font-sans text-xs text-[var(--text)] leading-5">
                      {fullContent}
                    </div>

                    <div className="mt-4 pt-3 border-t flex flex-wrap items-center justify-between gap-3 text-xs" style={{ borderColor: "var(--line)" }}>
                      <p className="quiet text-[11px]">
                        {activeTab === "pending"
                          ? "Confirming establishes this record as ground truth for all agent sessions."
                          : activeTab === "confirmed"
                          ? "This confirmed record is actively primed into connected agents."
                          : "This proposal was rejected and is excluded from agent context."}
                      </p>
                      <div className="flex gap-2">
                        {activeTab === "pending" ? (
                          <>
                            <button
                              type="button"
                              className="rounded-lg px-3 py-1.5 text-white font-medium shadow-sm disabled:opacity-50"
                              style={{ background: "#059669" }}
                              disabled={processing === item.id}
                              onClick={() => handleAction(item, "confirm")}
                            >
                              ✓ Confirm Proposal
                            </button>
                            <button
                              type="button"
                              className="rounded-lg border px-3 py-1.5 text-red-600 disabled:opacity-50 hover:bg-red-50 transition-colors"
                              style={{ borderColor: "rgba(239, 68, 68, 0.4)" }}
                              disabled={processing === item.id}
                              onClick={() => handleAction(item, "reject")}
                            >
                              ✕ Reject Proposal
                            </button>
                          </>
                        ) : (
                          <button
                            type="button"
                            className="rounded-lg border px-3 py-1.5 quiet hover:text-[var(--text)] disabled:opacity-50"
                            style={{ borderColor: "var(--line)" }}
                            disabled={processing === item.id}
                            onClick={() => handleAction(item, "restore")}
                          >
                            Revert back to Pending
                          </button>
                        )}
                      </div>
                    </div>
                  </div>
                ) : null}
              </li>
            );
          })}
        </ul>
      )}
    </section>
  );
}
