import { Shell } from "@/components/shell";
import { memrl, projects, type Project } from "@/lib/api";
import type { ReactNode } from "react";

export const dynamic = "force-dynamic";

export default async function ProjectLayout({ children, params }: { children: ReactNode; params: { projectId: string } }) {
  let list: Project[] = [];
  try {
    list = (await projects()).projects;
  } catch {
    list = [];
  }
  const project = list.find((item) => item.id === params.projectId) || {
    id: params.projectId,
    name: "Project",
    root: "",
    created_at: "",
    description: null,
  };

  let pendingCount = 0;
  try {
    const rev = await memrl<{ total: number }>(`projects/${params.projectId}/reviews`);
    pendingCount = rev.total || 0;
  } catch {
    pendingCount = 0;
  }

  return (
    <Shell project={project} projects={list.length ? list : [project]} pendingCount={pendingCount}>
      {children}
    </Shell>
  );
}
