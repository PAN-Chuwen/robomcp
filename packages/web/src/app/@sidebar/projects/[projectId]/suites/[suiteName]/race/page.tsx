import { Sidebar } from "@/components/Sidebar";

export default async function RaceSidebar({ params }: PageProps<"/projects/[projectId]/suites/[suiteName]/race">) {
  const { projectId } = await params;
  return <Sidebar projectId={projectId} />;
}
