import { Sidebar } from "@/components/Sidebar";
import { peekEpisode, peekExperiment } from "@/lib/api/queries";

export default async function EpisodeSidebar({ params }: PageProps<"/episodes/[episodeId]">) {
  const { episodeId } = await params;
  const ep = await peekEpisode(episodeId);
  const e = ep ? await peekExperiment(ep.experiment_id) : null;
  return <Sidebar projectId={e?.project_id} experimentId={e?.id} />;
}
