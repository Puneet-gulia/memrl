"use client";

import { Background, Controls, ReactFlow } from "@xyflow/react";
import "@xyflow/react/dist/style.css";
import { useMemo, useState } from "react";
import { useRouter } from "next/navigation";

const COLUMNS = ["overview", "architecture", "features", "decisions", "implementation", "issues", "concepts", "decision", "task", "evidence"];

export function GraphView({ projectId, nodes, edges }: { projectId: string; nodes: { id: string; label: string; category: string; tier?: string }[]; edges: { source: string; target: string; relation: string }[] }) {
  const router = useRouter();
  const [category, setCategory] = useState("all");
  const [showEvidence, setShowEvidence] = useState(false);
  const [selected, setSelected] = useState("");
  const visibleNodes = nodes.filter((node) => (category === "all" || node.category === category) && (selected === "" || node.id === selected || edges.some((edge) => (edge.source === selected && edge.target === node.id) || (edge.target === selected && edge.source === node.id))));
  const counts: Record<string, number> = {};
  const flowNodes = visibleNodes.map((node) => {
    const column = Math.max(0, COLUMNS.indexOf(node.category));
    const row = counts[node.category] || 0;
    counts[node.category] = row + 1;
    return {
      id: node.id,
      position: { x: column * 240, y: row * 84 },
      data: { label: node.label },
      style: { width: 200, fontSize: 13, border: node.id === selected ? "1px solid var(--accent)" : "1px solid var(--line)", background: "var(--paper)", color: "var(--ink)" },
    };
  });
  const known = new Set(visibleNodes.map((node) => node.id));
  const flowEdges = edges.filter((edge) => known.has(edge.source) && known.has(edge.target) && (showEvidence || edge.relation === "link")).map((edge, index) => ({
    id: `${edge.source}-${edge.target}-${index}`,
    source: edge.source,
    target: edge.target,
    label: edge.relation === "shared-evidence" ? "shared record" : edge.relation === "cites" ? "cites" : edge.relation,
  }));
  const categories = useMemo(() => ["all", ...Array.from(new Set(nodes.map((node) => node.category)))], [nodes]);
  const current = nodes.find((node) => node.id === selected);
  return (
    <div className="flex h-full min-h-[560px]">
      <div className="relative min-w-0 flex-1">
        <div className="flex flex-wrap gap-2 border-b px-3 py-2 text-xs" style={{ borderColor: "var(--line)" }}>
          {categories.map((item) => <button key={item} type="button" className="view-tab" data-active={category === item} onClick={() => setCategory(item)}>{item}</button>)}
          <button type="button" className="view-tab" data-active={showEvidence} onClick={() => setShowEvidence((value) => !value)}>{showEvidence ? "Hide evidence edges" : "Show evidence edges"}</button>
        </div>
        <ReactFlow nodes={flowNodes} edges={flowEdges} fitView onNodeClick={(_event, node) => setSelected(node.id)} proOptions={{ hideAttribution: true }}>
          <Background />
          <Controls />
        </ReactFlow>
      </div>
      <aside className="w-64 shrink-0 border-l p-4 text-sm" style={{ borderColor: "var(--line)" }}>
        {current ? (
          <>
            <p className="quiet text-xs">{current.category}{current.tier ? ` · ${current.tier}` : ""}</p>
            <h2 className="serif mt-2 text-2xl leading-tight">{current.label}</h2>
            {!current.id.startsWith("memory:") ? <button type="button" className="mt-4 text-sm underline" onClick={() => router.push(`/p/${projectId}/knowledge/${current.id}`)}>Open page</button> : null}
          </>
        ) : <p className="quiet">Select a node to see what it connects to.</p>}
      </aside>
    </div>
  );
}
