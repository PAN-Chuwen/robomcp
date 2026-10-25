import { Sidebar } from "@/components/Sidebar";
import { peekExperiment } from "@/lib/api/queries";

export default async function ExperimentSidebar({ params }: PageProps<"/experiments/[experimentId]">) {
  const { experimentId } = await params;
  const e = await peekExperiment(experimentId);
  return <Sidebar projectId={e?.project_id} experimentId={e?.id} />;
}
