import { AskPanel } from "@/components/ask-panel";

export const dynamic = "force-dynamic";

export default function AskPage({ params }: { params: { projectId: string } }) {
  return (
    <div className="mx-auto max-w-4xl">
      <h1 className="serif text-4xl">Ask MemRL</h1>
      <p className="quiet mt-2 max-w-2xl text-sm leading-6">Ask what this project is, why a decision was made, what has changed, or what should happen next.</p>
      <AskPanel projectId={params.projectId} />
    </div>
  );
}
