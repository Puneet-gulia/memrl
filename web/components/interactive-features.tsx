"use client";

import { useState, useMemo } from "react";
import { useRouter } from "next/navigation";
import Link from "next/link";

export type FeatureItem = {
  name: string;
  description?: string;
  status: string;
  evidence_count: number;
  page_slug?: string;
  category?: "product" | "foundation" | string;
  phase?: string | null;
  sub_features?: string[];
  decisions?: string[];
  sessions?: string[];
};

export type FeaturesProgress = {
  total: number;
  implemented: number;
  proposed: number;
  unknown: number;
  product_count?: number;
  foundation_count?: number;
};

interface InteractiveFeaturesProps {
  projectId: string;
  features: FeatureItem[];
  progress: FeaturesProgress;
}

export function InteractiveFeatures({ projectId, features: initialFeatures, progress: initialProgress }: InteractiveFeaturesProps) {
  const router = useRouter();
  const [features, setFeatures] = useState<FeatureItem[]>(initialFeatures);
  const [domainFilter, setDomainFilter] = useState<"all" | "product" | "foundation">("all");
  const [statusFilter, setStatusFilter] = useState<"all" | "implemented" | "proposed">("all");
  const [searchQuery, setSearchQuery] = useState("");
  const [expandedName, setExpandedName] = useState<string | null>(null);
  const [updatingName, setUpdatingName] = useState<string | null>(null);
  const [actionMessage, setActionMessage] = useState<string>("");

  const toggleExpand = (name: string) => {
    setExpandedName(expandedName === name ? null : name);
  };

  async function handleToggleStatus(name: string, nextStatus: "implemented" | "proposed") {
    setUpdatingName(name);
    setActionMessage("");
    try {
      const res = await fetch(`/api/memrl/projects/${projectId}/features/status`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name, status: nextStatus }),
      });
      if (res.ok) {
        setFeatures((prev) =>
          prev.map((f) => (f.name === name ? { ...f, status: nextStatus } : f))
        );
        setActionMessage(
          nextStatus === "implemented"
            ? `✓ Marked '${name}' as verified.`
            : `Reverted '${name}' to planned.`
        );
        router.refresh();
      } else {
        setActionMessage("Failed to update feature status.");
      }
    } catch {
      setActionMessage("Error updating feature status.");
    } finally {
      setUpdatingName(null);
    }
  }

  const productCount = features.filter((f) => f.category === "product").length;
  const foundationCount = features.filter((f) => f.category === "foundation").length;

  const filteredFeatures = useMemo(() => {
    return features.filter((f) => {
      // Domain filter
      if (domainFilter === "product" && f.category !== "product") return false;
      if (domainFilter === "foundation" && f.category !== "foundation") return false;

      // Status filter
      const isImpl = ["implemented", "verified", "accepted", "done"].includes(f.status.toLowerCase());
      if (statusFilter === "implemented" && !isImpl) return false;
      if (statusFilter === "proposed" && isImpl) return false;

      // Search query
      if (searchQuery.trim()) {
        const q = searchQuery.toLowerCase();
        const inName = f.name.toLowerCase().includes(q);
        const inDesc = (f.description || "").toLowerCase().includes(q);
        const inSubs = (f.sub_features || []).some((s) => s.toLowerCase().includes(q));
        const inPhase = (f.phase || "").toLowerCase().includes(q);
        if (!inName && !inDesc && !inSubs && !inPhase) return false;
      }

      return true;
    });
  }, [features, domainFilter, statusFilter, searchQuery]);

  return (
    <div className="mt-8 space-y-6">
      {actionMessage ? (
        <div className="p-3 rounded-lg text-xs font-medium panel border flex items-center justify-between" style={{ borderColor: "#10b981", color: "#047857" }}>
          <span>{actionMessage}</span>
          <button type="button" onClick={() => setActionMessage("")} className="quiet hover:text-[var(--text)]">✕</button>
        </div>
      ) : null}

      {/* Search & Domain Filter Bar */}
      <div className="flex flex-col sm:flex-row items-stretch sm:items-center justify-between gap-4 border-b pb-4" style={{ borderColor: "var(--line)" }}>
        {/* Domain Segmented Control */}
        <div className="flex flex-wrap gap-1.5 p-1 rounded-xl border panel" style={{ borderColor: "var(--line)" }}>
          <button
            type="button"
            onClick={() => setDomainFilter("all")}
            className={`px-3.5 py-1.5 rounded-lg text-xs font-medium transition-all ${
              domainFilter === "all"
                ? "bg-[var(--accent)] text-white shadow-sm"
                : "quiet hover:text-[var(--text)] hover:bg-[var(--line)]"
            }`}
          >
            All Capabilities ({features.length})
          </button>
          <button
            type="button"
            onClick={() => setDomainFilter("product")}
            className={`px-3.5 py-1.5 rounded-lg text-xs font-medium transition-all ${
              domainFilter === "product"
                ? "bg-[var(--accent)] text-white shadow-sm"
                : "quiet hover:text-[var(--text)] hover:bg-[var(--line)]"
            }`}
          >
            Core Product ({productCount})
          </button>
          <button
            type="button"
            onClick={() => setDomainFilter("foundation")}
            className={`px-3.5 py-1.5 rounded-lg text-xs font-medium transition-all ${
              domainFilter === "foundation"
                ? "bg-[var(--accent)] text-white shadow-sm"
                : "quiet hover:text-[var(--text)] hover:bg-[var(--line)]"
            }`}
          >
            Architecture & Foundation ({foundationCount})
          </button>
        </div>

        {/* Search Input */}
        <div className="relative min-w-[220px]">
          <input
            type="text"
            placeholder="Search features..."
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            className="w-full text-xs rounded-xl border px-3 py-2 panel focus:outline-none focus:ring-1 focus:ring-[var(--accent)]"
            style={{ borderColor: "var(--line)" }}
          />
          {searchQuery ? (
            <button
              type="button"
              onClick={() => setSearchQuery("")}
              className="absolute right-2.5 top-2.5 text-xs quiet hover:text-[var(--text)]"
            >
              ✕
            </button>
          ) : null}
        </div>
      </div>

      {/* Secondary Status Filters */}
      <div className="flex items-center justify-between text-xs">
        <div className="flex items-center gap-2">
          <span className="quiet font-medium">Status:</span>
          {(["all", "implemented", "proposed"] as const).map((st) => (
            <button
              key={st}
              type="button"
              onClick={() => setStatusFilter(st)}
              className={`px-2.5 py-1 rounded-md capitalize transition-colors ${
                statusFilter === st
                  ? "bg-[var(--line)] font-semibold text-[var(--text)]"
                  : "quiet hover:text-[var(--text)]"
              }`}
            >
              {st === "proposed" ? "Planned" : st}
            </button>
          ))}
        </div>
        <p className="quiet text-xs">
          Showing {filteredFeatures.length} of {features.length} capabilities
        </p>
      </div>

      {/* Feature Cards List */}
      {filteredFeatures.length === 0 ? (
        <div className="panel rounded-xl border p-8 text-center" style={{ borderColor: "var(--line)" }}>
          <p className="text-sm quiet">No features match the selected filters.</p>
          <button
            type="button"
            onClick={() => {
              setDomainFilter("all");
              setStatusFilter("all");
              setSearchQuery("");
            }}
            className="mt-3 text-xs underline font-medium"
            style={{ color: "var(--accent)" }}
          >
            Reset all filters
          </button>
        </div>
      ) : (
        <div className="space-y-3.5">
          {filteredFeatures.map((feature) => {
            const isExpanded = expandedName === feature.name;
            const isImplemented = ["implemented", "verified", "accepted", "done"].includes(
              feature.status.toLowerCase()
            );
            const cleanTitle = feature.name.replace(/\s*[\(\[]pending approval[\)\]]/gi, "").trim();

            return (
              <div
                key={feature.name}
                className={`panel rounded-xl border transition-all duration-200 overflow-hidden ${
                  isExpanded ? "ring-1 ring-[var(--accent)] shadow-sm" : "hover:border-[var(--text)]"
                }`}
                style={{ borderColor: isExpanded ? "var(--accent)" : "var(--line)" }}
              >
                {/* Header (Click to expand) */}
                <div
                  onClick={() => toggleExpand(feature.name)}
                  className="p-5 cursor-pointer flex flex-col sm:flex-row sm:items-center justify-between gap-3 select-none"
                >
                  <div className="flex-1 min-w-0">
                    <div className="flex flex-wrap items-center gap-2">
                      <h2 className="serif text-lg font-medium tracking-tight text-[var(--text)]">
                        {cleanTitle}
                      </h2>

                      {/* Phase Badge */}
                      {feature.phase ? (
                        <span
                          className="px-2 py-0.5 rounded-full text-[10px] font-semibold uppercase tracking-wider"
                          style={{
                            background: "rgba(100, 116, 139, 0.12)",
                            color: "var(--text)",
                          }}
                        >
                          {feature.phase}
                        </span>
                      ) : null}

                      {/* Domain Badge */}
                      <span
                        className="px-2 py-0.5 rounded-full text-[10px] font-medium"
                        style={{
                          background:
                            feature.category === "foundation"
                              ? "rgba(100, 116, 139, 0.08)"
                              : "rgba(168, 85, 247, 0.12)",
                          color:
                            feature.category === "foundation"
                              ? "var(--quiet)"
                              : "var(--accent)",
                        }}
                      >
                        {feature.category === "foundation" ? "Foundation" : "Core Product"}
                      </span>

                      {/* Status Badge */}
                      <span
                        className="px-2 py-0.5 rounded-full text-[10px] font-semibold flex items-center gap-1"
                        style={{
                          background: isImplemented
                            ? "rgba(16, 185, 129, 0.14)"
                            : "rgba(245, 158, 11, 0.14)",
                          color: isImplemented ? "#059669" : "#d97706",
                        }}
                      >
                        {isImplemented ? "✓ Implemented" : "Planned"}
                      </span>

                      {/* Evidence Badge */}
                      {feature.evidence_count > 0 ? (
                        <span className="text-[10px] quiet px-1.5 py-0.5 rounded border" style={{ borderColor: "var(--line)" }}>
                          {feature.evidence_count} evidence
                        </span>
                      ) : null}
                    </div>

                    {/* Brief Excerpt */}
                    {feature.description ? (
                      <p className="mt-1.5 text-xs leading-5 quiet line-clamp-1">
                        {feature.description.replace(/\s*[\(\[]pending approval[\)\]]/gi, "").trim()}
                      </p>
                    ) : null}
                  </div>

                  {/* Right side controls */}
                  <div className="flex items-center gap-2.5 shrink-0 self-end sm:self-center">
                    {/* Manual verification action button */}
                    <button
                      type="button"
                      disabled={updatingName === feature.name}
                      onClick={(e) => {
                        e.stopPropagation();
                        handleToggleStatus(feature.name, isImplemented ? "proposed" : "implemented");
                      }}
                      className={`text-xs px-2.5 py-1.5 rounded-lg font-medium transition-all shadow-sm flex items-center gap-1.5 ${
                        isImplemented
                          ? "border quiet hover:text-[var(--text)] bg-[var(--paper)]"
                          : "text-white bg-[#059669] hover:bg-[#047857]"
                      }`}
                      style={{ borderColor: isImplemented ? "var(--line)" : undefined }}
                      title={isImplemented ? "Click to revert to planned status" : "Mark verified after manual testing"}
                    >
                      {updatingName === feature.name ? (
                        "Saving..."
                      ) : isImplemented ? (
                        <>
                          <span style={{ color: "#059669" }}>✓</span> Verified
                        </>
                      ) : (
                        "✓ Mark Verified"
                      )}
                    </button>

                    {feature.sub_features && feature.sub_features.length > 0 ? (
                      <span className="text-[11px] font-medium px-2 py-0.5 rounded-md panel border" style={{ borderColor: "var(--line)" }}>
                        {feature.sub_features.length} sub-items
                      </span>
                    ) : null}

                    <button
                      type="button"
                      className="text-xs font-semibold px-2 py-1 rounded transition-colors quiet hover:text-[var(--text)]"
                    >
                      {isExpanded ? "Collapse ▲" : "Inspect ▼"}
                    </button>
                  </div>
                </div>

                {/* Expanded Drawer */}
                {isExpanded ? (
                  <div className="border-t p-5 pt-4 space-y-4 text-xs" style={{ borderColor: "var(--line)", background: "rgba(0,0,0,0.015)" }}>
                    {/* Full Description */}
                    <div>
                      <h3 className="font-semibold uppercase tracking-wider text-[10px] quiet mb-1">
                        Specification & Overview
                      </h3>
                      <p className="text-sm leading-6 text-[var(--text)]">
                        {(feature.description || "Feature definition stored in project memory.")
                          .replace(/\s*[\(\[]pending approval[\)\]]/gi, "")
                          .trim()}
                      </p>
                    </div>

                    {/* Sub-features / Capabilities Checklist */}
                    {feature.sub_features && feature.sub_features.length > 0 ? (
                      <div>
                        <h3 className="font-semibold uppercase tracking-wider text-[10px] quiet mb-2">
                          Capabilities & Components ({feature.sub_features.length})
                        </h3>
                        <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                          {feature.sub_features.map((sub, idx) => (
                            <div
                              key={idx}
                              className="panel rounded-lg p-2.5 border flex items-center gap-2.5"
                              style={{ borderColor: "var(--line)" }}
                            >
                              <span
                                className="h-4 w-4 rounded-full flex items-center justify-center text-[10px] shrink-0"
                                style={{
                                  background: isImplemented ? "rgba(16, 185, 129, 0.15)" : "var(--line)",
                                  color: isImplemented ? "#059669" : "var(--quiet)",
                                }}
                              >
                                {isImplemented ? "✓" : "○"}
                              </span>
                              <span className="text-xs font-medium text-[var(--text)] leading-snug">
                                {sub.replace(/\s*[\(\[]pending approval[\)\]]/gi, "").trim()}
                              </span>
                            </div>
                          ))}
                        </div>
                      </div>
                    ) : null}

                    {/* Decisions / Architectural Context */}
                    {feature.decisions && feature.decisions.length > 0 ? (
                      <div>
                        <h3 className="font-semibold uppercase tracking-wider text-[10px] quiet mb-1.5">
                          Architectural Decisions
                        </h3>
                        <ul className="space-y-1 quiet list-disc list-inside">
                          {feature.decisions.map((dec, idx) => (
                            <li key={idx} className="leading-5">
                              {dec}
                            </li>
                          ))}
                        </ul>
                      </div>
                    ) : null}

                    {/* Footer Actions & Links */}
                    <div className="flex flex-wrap items-center justify-between gap-3 pt-3 border-t" style={{ borderColor: "var(--line)" }}>
                      <div className="flex items-center gap-3">
                        <button
                          type="button"
                          disabled={updatingName === feature.name}
                          onClick={() => handleToggleStatus(feature.name, isImplemented ? "proposed" : "implemented")}
                          className={`text-xs px-3 py-1.5 rounded-lg font-medium transition-all shadow-sm ${
                            isImplemented
                              ? "border quiet hover:text-[var(--text)]"
                              : "text-white bg-[#059669] hover:bg-[#047857]"
                          }`}
                          style={{ borderColor: isImplemented ? "var(--line)" : undefined }}
                        >
                          {isImplemented ? "Revert to Planned" : "✓ Mark Verified after Manual Testing"}
                        </button>

                        {feature.page_slug ? (
                          <Link
                            href={`/p/${projectId}/knowledge/${feature.page_slug}`}
                            className="font-medium underline hover:text-[var(--accent)] ml-2"
                            style={{ color: "var(--accent)" }}
                          >
                            Read Knowledge Page →
                          </Link>
                        ) : null}
                        <Link
                          href={`/p/${projectId}/roadmap`}
                          className="quiet underline hover:text-[var(--text)]"
                        >
                          View in Project Roadmap →
                        </Link>
                      </div>

                      <span className="quiet text-[11px]">
                        Status: {isImplemented ? "Verified Implemented" : "Planned Capability"}
                      </span>
                    </div>
                  </div>
                ) : null}
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
