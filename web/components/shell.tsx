"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, useState } from "react";
import type { Project } from "@/lib/api";

const NAV = [
  ["", "Overview"],
  ["/features", "Features"],
  ["/roadmap", "Roadmap"],
  ["/activity", "Activity"],
  ["/ask", "Ask MemRL"],
];

export function Shell({
  project,
  projects,
  pendingCount = 0,
  children,
}: {
  project: Project;
  projects: Project[];
  pendingCount?: number;
  children: React.ReactNode;
}) {
  const pathname = usePathname();
  const [dark, setDark] = useState(false);
  useEffect(() => {
    document.documentElement.classList.toggle("dark", dark);
  }, [dark]);
  return (
    <div className="shell-grid">
      <aside className="sidebar flex flex-col gap-6 border-r px-4 py-5" style={{ background: "var(--sidebar)", borderColor: "var(--line)" }}>
        <div>
          <Link href="/" className="serif text-2xl tracking-tight">MemRL</Link>
          <p className="quiet mt-1 text-xs leading-5">Your project&apos;s memory. Its history. Its next chapter.</p>
        </div>
        <label className="block text-xs quiet">
          Project
          <select
            className="mt-1 w-full rounded-md border bg-transparent px-2 py-2 text-sm"
            style={{ borderColor: "var(--line)" }}
            value={project.id}
            onChange={(event) => { window.location.href = `/p/${event.target.value}`; }}
          >
            {projects.map((item) => <option key={item.id} value={item.id}>{item.name}</option>)}
          </select>
        </label>
        <nav className="flex flex-col gap-1 text-sm">
          {NAV.map(([href, label]) => {
            const path = `/p/${project.id}${href}`;
            const active = href === "" ? pathname === path : pathname.startsWith(path);
            const isOverview = href === "";
            return (
              <Link key={label} href={path} className="nav-link flex items-center justify-between" data-active={active}>
                <span>{label}</span>
                {isOverview && pendingCount > 0 ? (
                  <span
                    className="chip text-[10px] font-semibold px-1.5 py-0.5 rounded-full"
                    style={{ borderColor: "var(--warn)", color: "var(--warn)", background: "var(--warn-soft)" }}
                    title={`${pendingCount} pending reviews`}
                  >
                    {pendingCount}
                  </span>
                ) : null}
              </Link>
            );
          })}
        </nav>
        <button className="mt-auto text-left text-xs quiet" onClick={() => setDark((value) => !value)}>{dark ? "Light theme" : "Dark theme"}</button>
      </aside>
      <main className="min-w-0 px-6 py-7 md:px-10">{children}</main>
    </div>
  );
}
