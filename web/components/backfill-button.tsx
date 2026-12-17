"use client";

import { useState } from "react";
import { useRouter } from "next/navigation";

export function BackfillButton({ projectId, git }: { projectId: string; git: boolean }) {
  const router = useRouter();
  const [message, setMessage] = useState("");
  if (!git) return <p className="quiet mt-3 text-xs">This project path is not a git repository, so commit history stays unknown.</p>;
  return (
    <div className="mt-3">
      <button type="button" className="rounded-md border px-3 py-1.5 text-sm" style={{ borderColor: "var(--line)" }} onClick={async () => {
        const response = await fetch(`/api/memrl/projects/${projectId}/backfill?limit=30`, { method: "POST" });
        const data = await response.json();
        if (!response.ok) { setMessage("Git history was not read."); return; }
        setMessage(`Read ${data.processed || 0} commit${data.processed === 1 ? "" : "s"}.${data.has_more ? " More remain." : ""}`);
        router.refresh();
      }}>Read new git history</button>
      {message ? <p className="quiet mt-2 text-xs">{message}</p> : null}
    </div>
  );
}
