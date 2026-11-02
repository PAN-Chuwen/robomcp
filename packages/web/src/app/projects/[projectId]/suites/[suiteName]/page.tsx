import type { Metadata } from "next";
import Link from "next/link";
import { notFound } from "next/navigation";
import { AutoRefresh } from "@/components/AutoRefresh";
import { CostChart, type CostChartPoint } from "@/components/CostChart";
import { PageBody, TopBar } from "@/components/Crumbs";
import { ForestAxis, ForestMark } from "@/components/ForestPlot";
import { StatusDot } from "@/components/StatusBadge";
import { getAllEpisodes, getProject, getProjectExperiments, getVersions } from "@/lib/api/queries";
import { formatDate, formatMetric, pct } from "@/lib/format";
import { taskTitle } from "@/lib/labels";
import { pickRaceExperiments, raceQuery } from "@/lib/race";
import {
  cellTone,
  dominatedBy,
  formatTokens,
  groupBySuite,
  type HarnessRow,
  harnessRow,
  interestingSeed,
  paretoFront,
  perturbationChips,
  runLabels,
  suiteFromSlug,
  suiteSlug,
  taskMatrix,
} from "@/lib/suites";

export const metadata: Metadata = { title: "Suite comparison" };

const first = (v: string | string[] | undefined) => (Array.isArray(v) ? v[0] : v);

/** Most reliable first; among equals, the cheaper one. */
function byValue(a: HarnessRow, b: HarnessRow) {
  return (b.rate ?? -1) - (a.rate ?? -1) || (a.meanTokens ?? Infinity) - (b.meanTokens ?? Infinity) || a.name.localeCompare(b.name);
}

export default async function SuitePage({ params, searchParams }: PageProps<"/projects/[projectId]/suites/[suiteName]">) {
  const { projectId, suiteName } = await params;
  const latestOnly = first((await searchParams).runs) === "latest";
  const name = suiteFromSlug(suiteName);
  const [project, experiments, versions] = await Promise.all([
    getProject(projectId),
    getProjectExperiments(projectId),
    getVersions(projectId),
  ]);
  const group = groupBySuite(experiments, versions.suites).find((g) => g.name === name);
  if (!group) notFound();

  const shown = latestOnly ? pickRaceExperiments(group.experiments, [], Infinity) : group.experiments;
  const agents = new Map(versions.agents.map((a) => [a.id, a]));
  const episodes = await Promise.all(shown.map((e) => getAllEpisodes(e.id)));
  const episodesOf = new Map(shown.map((e, i) => [e.id, episodes[i]]));
  const rows = shown.map((e, i) => harnessRow(e, agents.get(e.agent_version_id), episodes[i])).sort(byValue);
  const labels = runLabels(rows);
  const label = (id: string) => labels.get(id) ?? id.slice(0, 8);
  const expOf = new Map(shown.map((e) => [e.id, e]));
  const matrix = new Map(taskMatrix(shown, group.tasks).map((m) => [m.id, m.cells]));
  const active = shown.some((e) => e.status === "queued" || e.status === "running");
  const base = `/projects/${projectId}/suites/${suiteSlug(group.name)}`;
  const raceDefault = pickRaceExperiments(rows.map((r) => expOf.get(r.id)!), []).map((e) => e.id);
  const raceWith = (id: string) => [id, ...raceDefault.filter((x) => x !== id)].slice(0, 4);

  const points: CostChartPoint[] = rows
    .filter((r) => r.rate !== null && r.meanTokens !== null)
    .map((r) => ({
      id: r.id, x: r.meanTokens!, rate: r.rate!, lo: r.lo, hi: r.hi, label: label(r.id), baseline: r.baseline,
      title: `${label(r.id)}: ${pct(r.rate)} (95% CI ${pct(r.lo)}–${pct(r.hi)}) at ${formatTokens(r.meanTokens)} tokens per episode`,
    }));
  const front = paretoFront(points);
  const pointNo = new Map(points.map((p, i) => [p.id, i + 1])); // the chart's point numbers
  const frontRows = points.filter((p) => front.has(p.id)).sort((a, b) => b.rate - a.rate || a.x - b.x);
  const dominated = points.filter((p) => !front.has(p.id)).map((p) => ({ p, by: dominatedBy(points, p.id)! }));
  const maxTokens = Math.max(1, ...rows.map((r) => r.meanTokens ?? 0));
  const chips = perturbationChips(group.taskSpecs);
  const harnesses = new Set(group.experiments.map((e) => e.agent_version_id)).size;
  const [candidate, baseline] = [frontRows[0]?.id ?? rows[0]?.id, frontRows[1]?.id ?? rows[1]?.id];

  return (
    <>
      <TopBar crumbs={[{ href: "/", label: "Projects" }, { href: `/projects/${projectId}`, label: project.name }, { label: group.name }]}>
        <AutoRefresh active={active} />
        <Link className="btn text-xs" href={`${base}/race`}>
          <svg viewBox="0 0 16 16" className="size-3.5" aria-hidden><path d="M4.5 3.2v9.6L12.5 8z" fill="currentColor" /></svg>
          Race harnesses
        </Link>
      </TopBar>
      <PageBody>
        <header className="flex flex-col gap-3">
          <p className="eyebrow">Task suite · harness comparison</p>
          <h1 className="text-[24px] leading-tight font-semibold tracking-[-0.02em]">{group.name}</h1>
          <div className="flex flex-wrap items-center gap-1.5">
            <span className="chip">v{group.versions.join(", v")}</span>
            <span className="chip">{group.tasks.length} tasks</span>
            {chips.length ? chips.map((c) => <span key={c} className="chip">{c}</span>) : <span className="chip">no perturbation</span>}
            <span className="chip">{harnesses} harness{harnesses === 1 ? "" : "es"} · {group.experiments.length} runs</span>
            <span className="ml-1 flex items-center gap-1 text-xs">
              <RunsChip href={base} active={!latestOnly} label={`all runs (${group.experiments.length})`} />
              <RunsChip href={`${base}?runs=latest`} active={latestOnly} label={`newest per harness (${harnesses})`} />
            </span>
          </div>
        </header>

        <div className="grid gap-4 lg:grid-cols-[minmax(0,1.6fr)_minmax(0,1fr)]">
          <section className="pane">
            <h2 className="pane-title">
              <span>Reliability vs cost</span>
              <span className="flex items-center gap-3 text-xs font-normal text-muted">
                <span className="flex items-center gap-1.5"><span className="size-2.5 rounded-full bg-accent" />on the front</span>
                <span className="flex items-center gap-1.5"><span className="size-2.5 rounded-full border-2 border-fg-2" />dominated</span>
                <span className="flex items-center gap-1.5"><span className="h-3 w-[2px] rounded bg-fg-2/40" />Wilson 95%</span>
              </span>
            </h2>
            <CostChart points={points} />
          </section>

          <section className="pane flex flex-col">
            <h2 className="pane-title">
              <span>Which design is worth it</span>
              <span className="pane-note">by point estimate</span>
            </h2>
            <div className="flex flex-col gap-3 px-4 py-3 text-sm">
              {frontRows.length === 0 && <p className="text-muted">Nothing scored yet.</p>}
              {frontRows.map((p, i) => (
                <div key={p.id} className="flex gap-2.5">
                  <span className="mt-1.5 size-2.5 shrink-0 rounded-full bg-accent" />
                  <p className="text-fg-2">
                    <span className="font-medium text-fg">{p.label}</span>{" "}
                    {i === 0 ? "is the cheapest harness at the top rate" : "is cheaper still"}:{" "}
                    <span className="font-mono text-fg">{pct(p.rate)}</span> for{" "}
                    <span className="font-mono text-fg">{formatTokens(p.x)}</span> tokens per episode
                    {i > 0 && (
                      <>
                        , {((frontRows[0].rate - p.rate) * 100).toFixed(0)} pp less reliable at{" "}
                        {(p.x / frontRows[0].x).toFixed(2)}× the cost
                      </>
                    )}
                    .
                  </p>
                </div>
              ))}
              {dominated.length > 0 && (
                <div className="flex flex-col gap-1.5 border-t border-line pt-3">
                  <p className="eyebrow">Dominated</p>
                  {dominated.map(({ p, by }) => (
                    <p key={p.id} className="flex gap-2.5 text-[13px] text-muted">
                      <span className="mt-1.5 size-2.5 shrink-0 rounded-full border-2 border-fg-2" />
                      <span>
                        <span className="text-fg-2">{p.label}</span>: {by.label} is{" "}
                        {by.rate > p.rate ? `${((by.rate - p.rate) * 100).toFixed(0)} pp more reliable` : "as reliable"}
                        {by.x < p.x ? ` for ${(by.x / p.x).toFixed(2)}× the tokens` : " for the same tokens"}.
                      </span>
                    </p>
                  ))}
                </div>
              )}
              <p className="mt-auto border-t border-line pt-3 text-xs text-muted">
                A harness is on the front when no other one is at least as reliable for fewer tokens. Overlapping
                whiskers mean the runs are too small to tell the rates apart; check a pair with the paired test below.
              </p>
            </div>
          </section>
        </div>

        <section className="pane overflow-hidden">
          <h2 className="pane-title">
            <span>Harnesses</span>
            <span className="pane-note">most reliable first · cost is the mean over scored episodes</span>
          </h2>
          <div className="overflow-x-auto">
            <div className="grid min-w-[980px] grid-cols-[minmax(13rem,1.2fr)_minmax(11rem,1fr)_9rem_minmax(8rem,0.7fr)_5rem_minmax(10rem,1fr)_4.5rem] items-center">
              {["Harness", "", "Success · CI", "Tokens / episode", "Tool calls", "Tool failure codes", ""].map((h, i) => (
                <span key={i} className={`border-b border-line bg-subtle/60 px-3 py-2 ${i === 2 || i === 4 ? "text-right" : ""}`}>
                  {i === 1 ? <ForestAxis /> : <span className="eyebrow">{h}</span>}
                </span>
              ))}
              {rows.map((r) => {
                const cell = "flex min-h-14 flex-col justify-center border-b border-line px-3 py-2";
                return (
                  <div key={r.id} className="contents">
                    <div className={`${cell} min-w-0`}>
                      <span className="flex items-center gap-2">
                        <StatusDot status={r.status} />
                        <Link href={`/experiments/${r.id}`} className="truncate font-medium hover:underline" title={r.name}>{label(r.id)}</Link>
                        {front.has(r.id) && <span className="rounded bg-accent-soft px-1 text-[10.5px] font-medium text-accent">front</span>}
                        {r.baseline && <span className="rounded border border-dashed border-line-strong px-1 text-[10.5px] text-muted" title="a plain bare / verify preset: what other harnesses must beat">baseline</span>}
                        {pointNo.has(r.id) && (
                          <span className="ml-auto shrink-0 font-mono text-[10.5px] text-faint" title="point number in the reliability vs cost chart">#{pointNo.get(r.id)}</span>
                        )}
                      </span>
                      <span className="mt-0.5 truncate pl-4 font-mono text-[11px] text-muted" title={`${r.harness} v${r.version ?? "?"} · ${r.config}`}>
                        {r.harness} v{r.version ?? "?"}{r.config ? ` · ${r.config}` : ""}
                      </span>
                    </div>
                    <div className={cell}>
                      <ForestMark rate={r.rate} lo={r.lo} hi={r.hi} tone={front.has(r.id) ? "accent" : "muted"} />
                    </div>
                    <span className={`${cell} text-right font-mono text-[12.5px] tabular-nums`}>
                      {r.rate === null ? <span className="text-muted">—</span> : (
                        <>
                          <span className="text-[14px] font-semibold">{pct(r.rate)}</span>
                          <span className="text-[11px] text-muted">{pct(r.lo)}–{pct(r.hi)} · {r.successes}/{r.scored}</span>
                        </>
                      )}
                    </span>
                    <div className={cell}>
                      <span className="font-mono text-[12.5px] tabular-nums">{formatTokens(r.meanTokens)}</span>
                      <span className="mt-1 h-1.5 w-full overflow-hidden rounded-full bg-subtle">
                        <span className="block h-full rounded-full bg-fg-2/45" style={{ width: `${((r.meanTokens ?? 0) / maxTokens) * 100}%` }} />
                      </span>
                    </div>
                    <span className={`${cell} text-right font-mono text-[12.5px] tabular-nums`}>{formatMetric(r.meanToolCalls === null ? null : Number(r.meanToolCalls.toFixed(1)))}</span>
                    <div className={`${cell} flex-row flex-wrap content-center items-center gap-1`}>
                      {r.failures.length === 0 ? <span className="text-xs text-faint">none</span> : r.failures.slice(0, 4).map((f) => (
                        <span key={f.code} className="chip" title={`${f.count} tool result${f.count === 1 ? "" : "s"} in ${f.episodes} episode${f.episodes === 1 ? "" : "s"}`}>
                          {f.code} <span className="text-muted">×{f.count}</span>
                        </span>
                      ))}
                      {r.failures.length > 4 && <span className="chip">+{r.failures.length - 4}</span>}
                    </div>
                    <span className={`${cell} items-end`}>
                      <Link href={`${base}/race${raceQuery({ experiments: raceWith(r.id) })}`} className="link text-xs">race →</Link>
                    </span>
                  </div>
                );
              })}
            </div>
          </div>
          <p className="px-4 py-2.5 text-xs text-muted">
            Failure codes are what the tools returned (a skill result with <code className="chip">ok: false</code>), not
            the eval verdict: a harness can recover from them, or fail with none.
          </p>
        </section>

        <section className="pane overflow-hidden">
          <h2 className="pane-title">
            <span>Task × harness</span>
            <span className="pane-note">successes / scored per task · the redder, the more it fails · click a cell to race that task</span>
          </h2>
          <div className="overflow-x-auto px-4 py-3">
            <div className="grid min-w-max gap-[3px]" style={{ gridTemplateColumns: `minmax(11rem,15rem) repeat(${group.tasks.length}, minmax(5.5rem,1fr)) 5.5rem` }}>
              <span />
              {group.tasks.map((t) => (
                <Link key={t} href={`${base}/race${raceQuery({ task: t })}`} className="flex min-w-0 flex-col justify-end px-1 pb-1 text-center text-muted hover:text-fg" title={`${taskTitle(t)} · race ${t}`}>
                  <span className="line-clamp-2 text-[11.5px] leading-tight text-fg-2">{taskTitle(t)}</span>
                  <span className="truncate font-mono text-[10.5px] text-faint">{t}</span>
                </Link>
              ))}
              <span className="px-1 pb-1 text-center text-[11.5px] text-muted">all tasks</span>
              {rows.map((r) => (
                <div key={r.id} className="contents">
                  <span className="flex min-w-0 items-center truncate pr-2 text-[12.5px]" title={r.name}>{label(r.id)}</span>
                  {matrix.get(r.id)!.map((c) => {
                    const { tone, alpha } = cellTone(c.rate);
                    const seed = interestingSeed(episodesOf.get(r.id) ?? [], c.task, expOf.get(r.id)!.seeds);
                    const bg = tone === "none" ? undefined : `color-mix(in srgb, var(--${tone}) ${Math.round(alpha * 100)}%, transparent)`;
                    return (
                      <Link key={c.task} href={`${base}/race${raceQuery({ task: c.task, seed, experiments: raceWith(r.id) })}`}
                        title={`${label(r.id)} · ${taskTitle(c.task)}: ${c.successes}/${c.scored} succeeded — race seed ${seed}`}
                        className={`grid h-10 place-items-center rounded-md font-mono text-[12.5px] tabular-nums transition-transform hover:scale-[1.04] hover:outline-2 hover:outline-fg/40 ${
                          tone === "none" ? "border border-dashed border-line text-faint" : alpha > 0.5 ? "text-white" : "text-fg"}`}
                        style={{ background: bg }}>
                        {c.scored ? <span>{c.successes}<span className="opacity-60">/{c.scored}</span></span> : "—"}
                      </Link>
                    );
                  })}
                  <span className="grid h-10 place-items-center font-mono text-[12.5px] text-fg-2 tabular-nums">
                    {r.scored ? `${r.successes}/${r.scored}` : "—"}
                  </span>
                </div>
              ))}
            </div>
          </div>
        </section>

        {rows.length >= 2 && (
          <section className="pane">
            <h2 className="pane-title">
              <span>Paired comparison</span>
              <span className="pane-note">same (task, seed, repeat) on both sides · exact McNemar test</span>
            </h2>
            <form action="/compare" className="flex flex-wrap items-end gap-3 px-4 py-3">
              <label className="flex min-w-56 flex-1 flex-col gap-1 text-xs text-muted">
                Baseline
                <select name="baseline" defaultValue={baseline} className="rounded-lg border border-line bg-panel px-2 py-1.5 text-[13px] text-fg">
                  {rows.map((r) => <option key={r.id} value={r.id}>{label(r.id)} — {pct(r.rate)}</option>)}
                </select>
              </label>
              <label className="flex min-w-56 flex-1 flex-col gap-1 text-xs text-muted">
                Candidate
                <select name="candidate" defaultValue={candidate} className="rounded-lg border border-line bg-panel px-2 py-1.5 text-[13px] text-fg">
                  {rows.map((r) => <option key={r.id} value={r.id}>{label(r.id)} — {pct(r.rate)}</option>)}
                </select>
              </label>
              <button type="submit" className="btn">Compare →</button>
            </form>
          </section>
        )}

        <footer className="meta border-t border-line pt-4">
          newest run {formatDate(group.latest)} · {rows.reduce((n, r) => n + r.episodes, 0)} episodes shown
        </footer>
      </PageBody>
    </>
  );
}

function RunsChip({ href, active, label }: { href: string; active: boolean; label: string }) {
  return (
    <Link href={href} scroll={false} className={`rounded-md px-2 py-0.5 transition-colors ${active ? "bg-fg text-panel" : "text-fg-2 hover:bg-hover"}`}>
      {label}
    </Link>
  );
}
