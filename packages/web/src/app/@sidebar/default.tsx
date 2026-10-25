import { Sidebar } from "@/components/Sidebar";

// The sidebar slot mirrors the page routes, so every page knows its project server-side.
export default function DefaultSidebar() {
  return <Sidebar />;
}
