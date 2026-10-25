import type { Metadata } from "next";
import Link from "next/link";
import { AutoRefresh } from "@/components/AutoRefresh";
import { PageBody, TopBar } from "@/components/Crumbs";
import { type ExperimentRow, ExperimentTable } from "@/components/ExperimentTable";
import { getProject, getProjectExperiments, getVersions } from "@/lib/api/queries";
import { formatDate, pct } from "@/lib/format";
import { passAt, perturbationLabel, versionLabels } from "@/lib/labels";
import { groupBySuite, perturbationChips, type SuiteGroup, suiteSlug } from "@/lib/suites";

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
  const suites = groupBySuite(experiments, versions.suites);
  const groupOf = new Map(suites.flatMap((g) => g.experiments.map((e) => [e.id, g.name] as const)));
  const order = suites.flatMap((g) => g.experiments);
  const rows: ExperimentRow[] = order.map((e) => ({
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
    group: groupOf.get(e.id),
  }));
  const suiteHref = (g: SuiteGroup) => `/projects/${projectId}/suites/${suiteSlug(g.name)}`;
  const headers = Object.fromEntries(suites.map((g) => [g.name, <SuiteHeader key={g.name} group={g} href={suiteHref(g)} />]));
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
            <span className="chip">{suites.length} task suite{suites.length === 1 ? "" : "s"}</span>
            <span className="meta ml-1">created {formatDate(project.created_at)}</span>
          </div>
        </header>

        {suites.length > 0 && (
          <section className="flex flex-col gap-3" aria-labelledby="suites-title">
            <div className="flex flex-wrap items-baseline justify-between gap-2">
              <h2 id="suites-title" className="text-[15px] font-semibold">Task suites</h2>
              <p className="text-xs text-muted">one dot per experiment on 0–100% success · open a suite to compare its harnesses</p>
            </div>
            <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-3">
              {suites.map((g) => (
                <SuiteCard key={g.name} group={g} href={suiteHref(g)} agentName={label.agent} />
              ))}
            </div>
          </section>
        )}

        <section className="pane overflow-hidden">
          <h2 className="pane-title">
            <span>Experiments by suite</span>
            <span className="pane-note">success rate with Wilson 95% interval, on one axis</span>
          </h2>
          {rows.length ? (
            <ExperimentTable rows={rows} groups={headers} />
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

function SuiteHeader({ group, href }: { group: SuiteGroup; href: string }) {
  const chips = perturbationChips(group.taskSpecs);
  return (
    <div className="flex flex-wrap items-center gap-x-3 gap-y-1.5">
      <Link href={href} className="text-[14px] font-semibold hover:underline">{group.name}</Link>
      <span className="chip">{group.tasks.length} tasks</span>
      {chips.length ? chips.map((c) => <span key={c} className="chip">{c}</span>) : <span className="chip">no perturbation</span>}
      <span className="ml-auto flex items-center gap-3 text-xs">
        <Link href={href} className="link">Compare harnesses →</Link>
        <Link href={`${href}/race`} className="link">Race →</Link>
      </span>
    </div>
  );
}

/** A suite at a glance: where every experiment on it landed on the 0–100% axis. */
function SuiteCard({ group, href, agentName }: { group: SuiteGroup; href: string; agentName: (id: string) => string }) {
  const scored = group.experiments.filter((e) => e.results.scored > 0);
  const rates = scored.map((e) => e.results.success_rate ?? e.results.successes / e.results.scored);
  const best = rates.length ? Math.max(...rates) : null;
  const worst = rates.length ? Math.min(...rates) : null;
  const harnesses = new Set(group.experiments.map((e) => e.agent_version_id)).size;
  const chips = perturbationChips(group.taskSpecs);
  return (
    <Link href={href} className="pane group flex flex-col gap-3 p-4 transition-colors hover:border-line-strong hover:bg-hover">
      <div className="flex items-start justify-between gap-3">
        <div className="min-w-0">
          <p className="eyebrow">Suite{group.versions.length ? ` · v${group.versions.join(", v")}` : ""}</p>
          <h3 className="truncate text-[15px] font-semibold tracking-[-0.01em]">{group.name}</h3>
        </div>
        <span className="shrink-0 text-right font-mono text-[12px] text-muted tabular-nums">
          {best === null ? "—" : best === worst ? pct(best) : `${pct(worst)}–${pct(best)}`}
          <span className="block text-[10.5px]">success</span>
        </span>
      </div>
      <div className="flex flex-wrap gap-1">
        <span className="chip">{group.tasks.length} tasks</span>
        {chips.slice(0, 2).map((c) => <span key={c} className="chip max-w-full truncate">{c}</span>)}
        {chips.length > 2 && <span className="chip">+{chips.length - 2}</span>}
      </div>
      <div className="relative h-6" role="img" aria-label={`${scored.length} experiments, success ${pct(worst)} to ${pct(best)}`}>
        {[0, 0.25, 0.5, 0.75, 1].map((t) => (
          <span key={t} aria-hidden className={`absolute inset-y-0 w-px ${t === 0.5 ? "bg-line-strong/70" : "bg-line/70"}`} style={{ left: `${t * 100}%` }} />
        ))}
        {scored.map((e, i) => (
          <span key={e.id} title={`${e.name ?? agentName(e.agent_version_id)}: ${pct(rates[i])}`}
            className="absolute top-1/2 size-[9px] -translate-x-1/2 -translate-y-1/2 rounded-full bg-accent/70 ring-2 ring-panel"
            style={{ left: `${Math.min(Math.max(rates[i], 0), 1) * 100}%` }} />
        ))}
      </div>
      <div className="flex items-center justify-between text-xs text-muted">
        <span>
          {group.experiments.length} run{group.experiments.length === 1 ? "" : "s"} · {harnesses} harness{harnesses === 1 ? "" : "es"}
        </span>
        <span className="text-fg-2 transition-colors group-hover:text-fg">Compare →</span>
      </div>
    </Link>
  );
}
