import Link from "next/link";
import { OpenProject } from "@/components/open-project";
import { projects } from "@/lib/api";

export const dynamic = "force-dynamic";

export default async function IndexPage() {
  let data: Awaited<ReturnType<typeof projects>> | null = null;
  let error = "";
  try {
    data = await projects();
  } catch (reason) {
    error = reason instanceof Error ? reason.message : "The MemRL daemon is not reachable.";
  }
  return (
    <div className="mx-auto max-w-3xl px-6 py-16">
      <p className="text-xs uppercase tracking-[0.18em] quiet">Project Memory OS</p>
      <h1 className="serif mt-3 text-5xl leading-tight">MemRL</h1>
      <p className="mt-4 max-w-xl text-lg leading-8">Your project&apos;s memory. Its history. Its next chapter.</p>
      {error ? <p className="panel mt-8 rounded-xl p-4 text-sm" style={{ color: "var(--warn)" }}>The memory daemon is not available. Start it with <code>memrl-shared serve</code>, then set MEMRL_TOKEN. {error}</p> : null}
      <section className="mt-10">
        <h2 className="serif text-2xl">Projects</h2>
        {data && data.projects.length === 0 ? <p className="quiet mt-3 text-sm">No project has been opened in this workspace yet.</p> : null}
        <ul className="mt-4 divide-y" style={{ borderColor: "var(--line)" }}>
          {data?.projects.map((project) => (
            <li key={project.id} className="py-4">
              <Link href={`/p/${project.id}`} className="serif text-2xl">{project.name}</Link>
              <p className="quiet mt-1 text-sm">{project.root}</p>
              <p className="mt-2 text-sm leading-6">{project.description || "No overview has been compiled from stored memories yet."}</p>
            </li>
          ))}
        </ul>
      </section>
      <OpenProject />
    </div>
  );
}
