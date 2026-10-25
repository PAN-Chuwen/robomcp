import type { Metadata } from "next";
import { AutoRefresh } from "@/components/AutoRefresh";
import { PageBody, TopBar } from "@/components/Crumbs";
import { type ExperimentRow, ExperimentTable } from "@/components/ExperimentTable";
import { getProject, getProjectExperiments, getVersions } from "@/lib/api/queries";
import { formatDate } from "@/lib/format";
import { passAt, perturbationLabel, versionLabels } from "@/lib/labels";

export const metadata: Metadata = { title: "Project" };

export default async function ProjectPage({ params }: PageProps<"/projects/[projectId]">) {
  const { projectId } = await params;
  const [project, experiments, versions] = await Promise.all([
    getProject(projectId),
    getProjectExperiments(projectId),
    getVersions(projectId),
  ]);
  const label = versionLabels(versions.agents, versions.suites);
  const injection = new Map(versions.suites.map((s) => [s.id, perturbationLabel(s.tasks)]));
  const rows: ExperimentRow[] = experiments.map((e) => ({
    id: e.id,
    name: e.name ?? null,
    agent: label.agent(e.agent_version_id),
    suite: label.suite(e.suite_version_id),
    injection: injection.get(e.suite_version_id) ?? null,
    status: e.status,
    created_at: e.created_at,
    repeats: e.repeats,
    seeds: e.seeds.length,
    successes: e.results.successes,
    scored: e.results.scored,
    episodes: e.results.episodes,
    byStatus: e.results.by_status,
    rate: e.results.success_rate ?? null,
    wilson: e.results.wilson_95,
    pass1: passAt(e.results.pass_k, 1),
    passK: e.repeats > 1 ? passAt(e.results.pass_k, e.repeats) : null,
  }));
  const active = experiments.some((e) => e.status === "queued" || e.status === "running");
  const episodes = experiments.reduce((n, e) => n + e.results.episodes, 0);

  return (
    <>
      <TopBar crumbs={[{ href: "/", label: "Projects" }, { label: project.name }]}>
        <AutoRefresh active={active} />
      </TopBar>
      <PageBody>
        <header className="flex flex-col gap-3">
          <p className="eyebrow">Project</p>
          <h1 className="text-[24px] leading-tight font-semibold tracking-[-0.02em]">{project.name}</h1>
          <div className="flex flex-wrap items-center gap-1.5">
            <span className="chip">{experiments.length} experiment{experiments.length === 1 ? "" : "s"}</span>
            <span className="chip">{episodes} episodes</span>
            <span className="chip">{versions.agents.length} agent version{versions.agents.length === 1 ? "" : "s"}</span>
            <span className="chip">{versions.suites.length} suite version{versions.suites.length === 1 ? "" : "s"}</span>
            <span className="meta ml-1">created {formatDate(project.created_at)}</span>
          </div>
        </header>

        <section className="pane overflow-hidden">
          <h2 className="pane-title">
            <span>Experiments</span>
            <span className="pane-note">success rate with Wilson 95% interval, on one axis</span>
          </h2>
          {rows.length ? (
            <ExperimentTable rows={rows} />
          ) : (
            <div className="flex flex-col items-center gap-2 px-6 py-14 text-center">
              <p className="text-[15px] font-medium">No experiments yet</p>
              <p className="max-w-md text-sm text-muted">
                Start one with <code className="chip">POST /v1/experiments</code>: an agent version, a suite version,
                seeds and repeats. Episodes appear here as workers pick them up.
              </p>
            </div>
          )}
        </section>
      </PageBody>
    </>
  );
}
