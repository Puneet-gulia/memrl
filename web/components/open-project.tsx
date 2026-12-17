"use client";

import { useState } from "react";
import { useRouter } from "next/navigation";

export function OpenProject() {
  const router = useRouter();
  const [root, setRoot] = useState("");
  const [error, setError] = useState("");
  const [pending, setPending] = useState(false);
  return (
    <form
      className="panel mt-8 max-w-xl rounded-xl p-5"
      onSubmit={async (event) => {
        event.preventDefault();
        setPending(true);
        setError("");
        try {
          const response = await fetch("/api/memrl/projects", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ project_root: root }) });
          const data = await response.json().catch(() => ({}));
          if (!response.ok) {
            setError(typeof data.detail === "string" ? data.detail : "Could not open that repository.");
            return;
          }
          router.push(`/p/${data.id}`);
          router.refresh();
        } catch {
          setError("Could not open that repository.");
        } finally {
          setPending(false);
        }
      }}
    >
      <h2 className="serif text-xl">Open a repository</h2>
      <p className="quiet mt-1 text-sm">MemRL reads the project already stored for this path. It does not invent a description.</p>
      <input
        className="mt-4 w-full rounded-md border bg-transparent px-3 py-2 text-sm"
        style={{ borderColor: "var(--line)" }}
        placeholder="/absolute/path/to/repo"
        value={root}
        onChange={(event) => setRoot(event.target.value)}
        required
      />
      {error ? <p className="mt-2 text-sm" style={{ color: "var(--warn)" }}>{error}</p> : null}
      <button className="mt-4 rounded-md px-3 py-2 text-sm text-white" style={{ background: "var(--accent)" }} disabled={pending}>
        {pending ? "Opening" : "Open project"}
      </button>
    </form>
  );
}
