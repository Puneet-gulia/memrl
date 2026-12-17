import { ContinuityPanel } from "@/components/continuity-panel";

export const dynamic = "force-dynamic";

export default function ContinuityPage({ params }: { params: { projectId: string } }) {
  return (
    <div className="mx-auto max-w-3xl">
      <h1 className="serif text-4xl">Continuity</h1>
      <p className="quiet mt-2 text-sm leading-6">Resume, hand over, or onboard from what MemRL has actually recorded. Gaps are collected once under “Not yet documented.” You can correct the briefing before anyone else uses it.</p>
      <ContinuityPanel projectId={params.projectId} />
    </div>
  );
}
