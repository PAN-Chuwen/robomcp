import Link from "next/link";
import { PageBody, TopBar } from "@/components/Crumbs";
import { ForestMark } from "@/components/ForestPlot";
import { StatusDot } from "@/components/StatusBadge";
import { getProjectExperiments, getProjects } from "@/lib/api/queries";
import { formatDate, pct, shortId } from "@/lib/format";

export default async function Projects() {
  const projects = await getProjects();
  const experiments = await Promise.all(projects.map((p) => getProjectExperiments(p.id)));

  return (
    <>
      <TopBar crumbs={[{ label: "Projects" }]} />
      <PageBody>
        <header className="flex flex-col gap-2">
          <p className="eyebrow">Workspace</p>
          <h1 className="text-[24px] leading-tight font-semibold tracking-[-0.02em]">Projects</h1>
          <p className="max-w-2xl text-sm text-muted">
            Each project compares agent-harness designs for the SO-101 arm on the same task suite. Success is scored
            from the simulator&apos;s ground truth, never from what the agent claims.
          </p>
        </header>

        {projects.length === 0 ? (
          <div className="pane flex flex-col items-center gap-2 px-6 py-16 text-center">
            <p className="text-[15px] font-medium">No projects yet</p>
            <p className="max-w-md text-sm text-muted">
              Create one with <code className="chip">POST /v1/projects</code>, then register a suite and an agent version.
            </p>
          </div>
        ) : (
          <div className="grid gap-4 md:grid-cols-2">
            {projects.map((p, i) => {
              const exps = experiments[i];
              const episodes = exps.reduce((n, e) => n + e.results.episodes, 0);
              return (
                <Link key={p.id} href={`/projects/${p.id}`}
                  className="pane group flex flex-col gap-4 p-5 transition-colors hover:border-line-strong">
                  <div className="flex items-start justify-between gap-3">
                    <div className="flex items-center gap-3">
                      <span className="grid size-9 place-items-center rounded-lg bg-subtle text-sm font-semibold uppercase ring-1 ring-line">
                        {p.name.slice(0, 1)}
                      </span>
                      <div>
                        <p className="font-medium">{p.name}</p>
                        <p className="text-xs text-muted">
                          {exps.length} experiment{exps.length === 1 ? "" : "s"} · {episodes} episodes · created {formatDate(p.created_at).slice(0, 10)}
                        </p>
                      </div>
                    </div>
                    <span className="text-muted transition-transform group-hover:translate-x-0.5" aria-hidden>→</span>
                  </div>
                  {exps.length > 0 ? (
                    <ul className="flex flex-col gap-1.5">
                      {exps.slice(0, 5).map((e) => (
                        <li key={e.id} className="grid grid-cols-[minmax(0,9rem)_minmax(0,1fr)_3rem] items-center gap-3 text-xs">
                          <span className="flex min-w-0 items-center gap-1.5 text-fg-2">
                            <StatusDot status={e.status} />
                            <span className="truncate">{e.name ?? shortId(e.id)}</span>
                          </span>
                          <ForestMark rate={e.results.scored ? (e.results.success_rate ?? null) : null}
                            lo={e.results.wilson_95[0]} hi={e.results.wilson_95[1]} height={16} />
                          <span className="text-right font-mono text-muted tabular-nums">
                            {e.results.scored ? pct(e.results.success_rate) : "—"}
                          </span>
                        </li>
                      ))}
                      {exps.length > 5 && <li className="text-xs text-muted">+{exps.length - 5} more</li>}
                    </ul>
                  ) : (
                    <p className="text-xs text-muted">No experiments yet.</p>
                  )}
                </Link>
              );
            })}
          </div>
        )}
      </PageBody>
    </>
  );
}
