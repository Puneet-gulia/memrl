"use client";

import { useState } from "react";
import { useRouter } from "next/navigation";

export function MemoryFeedback({ projectId, memoryId }: { projectId: string; memoryId: string }) {
  const router = useRouter();
  const [message, setMessage] = useState("");
  async function send(signal: "useful" | "not_useful") {
    const response = await fetch(`/api/memrl/projects/${projectId}/memories/${memoryId}/feedback`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ signal, agent: "user" }),
    });
    const data = await response.json();
    if (!response.ok) {
      setMessage(typeof data.detail === "string" ? data.detail : "Feedback was not saved.");
      return;
    }
    setMessage(signal === "useful" ? "Marked useful. Retrieval can prefer this memory later." : "Marked not useful.");
    router.refresh();
  }
  return (
    <div className="mt-4 flex flex-wrap items-center gap-2 text-sm">
      <button type="button" className="rounded-md border px-3 py-1.5" style={{ borderColor: "var(--line)" }} onClick={() => send("useful")}>Useful</button>
      <button type="button" className="rounded-md border px-3 py-1.5" style={{ borderColor: "var(--line)" }} onClick={() => send("not_useful")}>Not useful</button>
      {message ? <span className="quiet">{message}</span> : null}
    </div>
  );
}
