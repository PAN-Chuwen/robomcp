import { Sidebar } from "@/components/Sidebar";

export default async function SuiteSidebar({ params }: PageProps<"/projects/[projectId]/suites/[suiteName]">) {
  const { projectId } = await params;
  return <Sidebar projectId={projectId} />;
}
