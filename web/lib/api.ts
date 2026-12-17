export type Project = { id: string; root: string; name: string; created_at: string; description: string | null };

const base = () => process.env.MEMRL_URL || "http://127.0.0.1:8765";

export async function memrl<T>(path: string, init?: RequestInit): Promise<T> {
  const token = process.env.MEMRL_TOKEN || "";
  const response = await fetch(`${base()}/v1/os/${path}`, {
    ...init,
    cache: "no-store",
    headers: { "Content-Type": "application/json", "X-MemRL-Token": token, ...(init?.headers || {}) },
  });
  if (!response.ok) {
    throw new Error(await response.text());
  }
  return response.json() as Promise<T>;
}

export async function projects() {
  return memrl<{ projects: Project[] }>("projects");
}
