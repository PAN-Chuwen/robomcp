import { Sidebar } from "@/components/Sidebar";
import { peekExperiment } from "@/lib/api/queries";

const first = (v: string | string[] | undefined) => (Array.isArray(v) ? v[0] : v);

export default async function CompareSidebar({ searchParams }: PageProps<"/compare">) {
  const baseline = first((await searchParams).baseline);
  const e = baseline ? await peekExperiment(baseline) : null;
  return <Sidebar projectId={e?.project_id} />;
}
