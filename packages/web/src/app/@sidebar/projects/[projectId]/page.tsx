import { Sidebar } from "@/components/Sidebar";

export default async function ProjectSidebar({ params }: PageProps<"/projects/[projectId]">) {
  const { projectId } = await params;
  return <Sidebar projectId={projectId} />;
}
