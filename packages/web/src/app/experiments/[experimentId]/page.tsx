import type { Metadata } from "next";
import Link from "next/link";
import { AutoRefresh } from "@/components/AutoRefresh";
import { PageBody, TopBar } from "@/components/Crumbs";
import { ForestAxis, ForestMark, ForestPlot } from "@/components/ForestPlot";
import { type GridEpisode, OutcomeGrid } from "@/components/OutcomeGrid";
import { PassKCurve } from "@/components/PassKCurve";
import { StatusBadge, StatusDot } from "@/components/StatusBadge";
import { StatusBar } from "@/components/StatusBar";
import { getAllEpisodes, getExperiment, getProject, getVersions } from "@/lib/api/queries";
import { finishedCount, passKSeries } from "@/lib/chart";
import { formatDate, formatMetric, pct, shortId } from "@/lib/format";
import { perturbationLabel, taskTitle, versionLabels } from "@/lib/labels";
import { metric, summarise } from "@/lib/metrics";
import { outcomeGrid } from "@/lib/outcomes";
import { suiteSlug } from "@/lib/suites";

export const metadata: Metadata = { title: "Experiment" };

const PAGE = 50;
const FILTERS = ["succeeded", "failed", "error", "running", "queued"] as const;
type Filter = (typeof FILTERS)[number];
const METRICS: [string, string][] = [
  ["tool_calls", "tool calls"],
  ["prompt_tokens", "prompt tokens"],
  ["blocked_actions", "blocked"],
  ["seconds", "seconds"],
];

const first = (v: string | string[] | undefined) => (Array.isArray(v) ? v[0] : v);

export default async function ExperimentPage({ params, searchParams }: PageProps<"/experiments/[experimentId]">) {
  const { experimentId } = await params;
  const sp = await searchParams;
  const status = FILTERS.find((f) => f === first(sp.status)) as Filter | undefined;
  const offset = Math.max(0, Number.parseInt(first(sp.offset) ?? "0", 10) || 0);

  const e = await getExperiment(experimentId);
  const [project, versions, episodes] = await Promise.all([
    getProject(e.project_id),
    getVersions(e.project_id),
    getAllEpisodes(experimentId),
  ]);
  const label = versionLabels(versions.agents, versions.suites);
  const suite = versions.suites.find((s) => s.id === e.suite_version_id);
  const injection = suite ? perturbationLabel(suite.tasks) : null;
  const r = e.results;
  const active = e.status === "queued" || e.status === "running";
  const { finished, total } = finishedCount(r.by_status);
  const passK = passKSeries(r.pass_k);
  const top = passK[passK.length - 1];

  const grid = outcomeGrid(
    episodes.map((ep): GridEpisode => ({
      id: ep.id, task_key: ep.task_key, seed: ep.seed, repeat_index: ep.repeat_index, status: ep.status,
      success: ep.success, tool_calls: metric(ep, "tool_calls"), seconds: metric(ep, "seconds"), error: ep.error,
    })),
    e.seeds,
    e.repeats,
    r.per_task.map((t) => t.task_key),
  );
  const done = episodes.filter((ep) => ep.status === "succeeded" || ep.status === "failed");
  const toolCalls = summarise(done, "tool_calls");
  const seconds = summarise(done, "seconds");
  const tokens = summarise(done, "prompt_tokens");

  const filtered = status ? episodes.filter((ep) => ep.status === status) : episodes;
  const rows = filtered.slice(offset, offset + PAGE);
  const href = (q: { status?: string; offset?: number }) => {
    const u = new URLSearchParams();
    if (q.status) u.set("status", q.status);
    if (q.offset) u.set("offset", String(q.offset));
    const s = u.toString();
    return `/experiments/${experimentId}${s ? `?${s}` : ""}#episodes`;
  };
  const name = e.name ?? shortId(e.id);

  return (
    <>
      <TopBar crumbs={[{ href: `/projects/${project.id}`, label: project.name }, { label: name }]}>
        <AutoRefresh active={active} />
        <StatusBadge status={e.status} />
      </TopBar>
      <PageBody>
        <header className="flex flex-col gap-3">
          <p className="eyebrow">Experiment</p>
          <h1 className="text-[24px] leading-tight font-semibold tracking-[-0.02em]">{name}</h1>
          <div className="flex flex-wrap items-center gap-1.5">
            <span className="chip">agent {label.agent(e.agent_version_id)}</span>
            {suite ? (
              <Link href={`/projects/${project.id}/suites/${suiteSlug(suite.suite_name)}`} className="chip hover:text-fg" title="compare every harness on this suite">
                suite {label.suite(e.suite_version_id)} →
              </Link>
            ) : (
              <span className="chip">suite {label.suite(e.suite_version_id)}</span>
            )}
            {injection && <span className="chip">{injection}</span>}
            <span className="chip">
              {r.per_task.length} tasks × {e.seeds.length} seeds × {e.repeats} repeats
            </span>
            <span className="meta ml-1">
              created {formatDate(e.created_at)}
              {e.finished_at ? ` · finished ${formatDate(e.finished_at)}` : ""}
            </span>
          </div>
        </header>

        <section className="grid gap-px overflow-hidden rounded-xl border border-line bg-line shadow-[var(--shadow)] md:grid-cols-2 xl:grid-cols-[1.5fr_1fr_1fr_1fr]">
          <div className="flex flex-col gap-3 bg-panel p-5">
            <p className="eyebrow">Success rate</p>
            <div className="flex items-baseline gap-3">
              <span className="text-[44px] leading-none font-semibold tracking-[-0.03em] tabular-nums">
                {r.scored ? pct(r.success_rate, 1) : "—"}
              </span>
              <span className="text-sm text-muted">
                {r.scored ? (
                  <>
                    <span className="font-mono text-fg">{r.successes}</span> of <span className="font-mono text-fg">{r.scored}</span> scored
                  </>
                ) : (
                  "nothing scored yet"
                )}
              </span>
            </div>
            <div className="flex flex-col gap-1">
              <ForestMark rate={r.scored ? (r.success_rate ?? null) : null} lo={r.wilson_95[0]} hi={r.wilson_95[1]} height={22} />
              <ForestAxis />
            </div>
            <p className="text-xs text-muted">
              {r.scored ? (
                <>
                  Wilson 95% interval <span className="font-mono text-fg-2">{pct(r.wilson_95[0])}–{pct(r.wilson_95[1])}</span>
                  {" "}· error episodes are not scored
                </>
              ) : (
                "The interval appears once episodes finish."
              )}
            </p>
          </div>

          <div className="flex flex-col gap-2 bg-panel p-5">
            <p className="eyebrow">pass^{top?.k ?? e.repeats}</p>
            <span className="text-[30px] leading-none font-semibold tracking-[-0.02em] tabular-nums">
              {top ? pct(top.value) : "—"}
            </span>
            <p className="text-xs text-muted">
              {top && top.k > 1 ? (
                <>
                  all {top.k} repeats of a (task, seed) succeed · <span className="font-mono">{pct(top.independent)}</span> if
                  trials were independent
                </>
              ) : e.repeats > 1 ? (
                "needs a (task, seed) group with every repeat finished"
              ) : (
                "single repeat: pass^1 equals the success rate"
              )}
            </p>
          </div>

          <div className="flex flex-col gap-2 bg-panel p-5">
            <p className="eyebrow">Progress</p>
            <span className="text-[30px] leading-none font-semibold tracking-[-0.02em] tabular-nums">
              {finished}
              <span className="text-lg font-normal text-muted">/{total}</span>
            </span>
            <StatusBar byStatus={r.by_status} />
          </div>

          <div className="flex flex-col gap-2 bg-panel p-5">
            <p className="eyebrow">Cost per episode</p>
            <dl className="grid grid-cols-[auto_1fr] items-baseline gap-x-3 gap-y-1 text-sm">
              <dt className="text-muted">tool calls</dt>
              <dd className="text-right font-mono tabular-nums">{formatMetric(toolCalls.median)}<span className="text-xs text-muted"> median</span></dd>
              <dt className="text-muted">seconds</dt>
              <dd className="text-right font-mono tabular-nums">{formatMetric(seconds.median)}<span className="text-xs text-muted"> median</span></dd>
              <dt className="text-muted">tokens</dt>
              <dd className="text-right font-mono tabular-nums">{formatMetric(tokens.total)}<span className="text-xs text-muted"> total</span></dd>
            </dl>
          </div>
        </section>

        <div className="grid gap-4 lg:grid-cols-[minmax(0,1.35fr)_minmax(0,1fr)]">
          <section className="pane">
            <h2 className="pane-title">
              <span>Outcomes</span>
              <span className="pane-note">one cell per episode · click to replay</span>
            </h2>
            {episodes.length ? (
              <OutcomeGrid grid={grid} />
            ) : (
              <p className="px-4 py-10 text-center text-sm text-muted">No episodes were expanded for this experiment.</p>
            )}
          </section>

          <section className="pane">
            <h2 className="pane-title">
              <span>Reliability · pass^k</span>
              <span className="pane-note">all k repeats succeed</span>
            </h2>
            {e.repeats > 1 && passK.length > 0 ? (
              <div className="flex flex-col gap-2 px-4 py-3">
                <PassKCurve passK={r.pass_k} />
                <div className="flex flex-wrap gap-x-4 gap-y-1 text-xs text-muted">
                  <span className="flex items-center gap-1.5"><span className="h-0.5 w-4 rounded bg-accent" />measured</span>
                  <span className="flex items-center gap-1.5"><span className="w-4 border-t-[1.5px] border-dashed border-faint" />p^k, independent trials</span>
                </div>
                <p className="text-xs text-muted">
                  Above the dashed line, failures stick to the same (task, seed): retrying the same scene does not help.
                </p>
              </div>
            ) : (
              <EmptyChart text={e.repeats > 1 ? "pass^k appears when a (task, seed) group has finished all its repeats." : "Run more than one repeat per seed to measure pass^k."} />
            )}
          </section>
        </div>

        <section className="pane">
          <h2 className="pane-title">
            <span>Per task</span>
            <span className="pane-note">success rate with Wilson 95% interval · grey row is all tasks</span>
          </h2>
          <ForestPlot
            overall={{ key: "__overall", label: "all tasks", rate: r.scored ? (r.success_rate ?? null) : null, lo: r.wilson_95[0], hi: r.wilson_95[1],
              successes: r.successes, scored: r.scored, episodes: r.episodes }}
            rows={r.per_task.map((t) => ({
              key: t.task_key, label: (
                <span className="flex min-w-0 flex-col leading-tight" title={`${taskTitle(t.task_key)} · ${t.task_key}`}>
                  <span className="truncate text-[12.5px]">{taskTitle(t.task_key)}</span>
                  <span className="truncate font-mono text-[10.5px] text-faint">{t.task_key}</span>
                </span>
              ),
              rate: t.scored ? (t.success_rate ?? null) : null, lo: t.wilson_95[0], hi: t.wilson_95[1],
              successes: t.successes, scored: t.scored, episodes: t.episodes,
            }))}
          />
        </section>

        <section className="pane" id="episodes">
          <h2 className="pane-title">
            <span>Episodes</span>
            <span className="flex flex-wrap gap-1">
              <FilterChip href={href({})} active={!status} label="all" count={r.episodes} />
              {FILTERS.map((f) => (
                <FilterChip key={f} href={href({ status: f })} active={status === f} label={f} count={r.by_status[f] ?? 0} status={f} />
              ))}
            </span>
          </h2>
          <div className="overflow-x-auto">
            <table className="tbl">
              <thead>
                <tr>
                  <th>Status</th>
                  <th>Task</th>
                  <th className="num">Seed</th>
                  <th className="num">Repeat</th>
                  {METRICS.map(([k, l]) => (
                    <th key={k} className="num">{l}</th>
                  ))}
                  <th className="num">Attempts</th>
                  <th>Episode</th>
                </tr>
              </thead>
              <tbody>
                {rows.map((ep) => (
                  <tr key={ep.id}>
                    <td>
                      <span className="flex items-center gap-2 text-[12.5px]"><StatusDot status={ep.status} />{ep.status}</span>
                    </td>
                    <td className="max-w-64 text-[12.5px]" title={`${taskTitle(ep.task_key)} · ${ep.task_key}`}>
                      <span className="block truncate">{taskTitle(ep.task_key)}</span>
                      <span className="block truncate font-mono text-[10.5px] text-faint">{ep.task_key}</span>
                    </td>
                    <td className="num">{ep.seed}</td>
                    <td className="num">{ep.repeat_index}</td>
                    {METRICS.map(([k]) => (
                      <td key={k} className={`num ${k === "blocked_actions" && Number(ep.metrics?.[k]) > 0 ? "text-bad" : ""}`}>
                        {formatMetric(ep.metrics?.[k])}
                      </td>
                    ))}
                    <td className="num">{ep.attempts}</td>
                    <td>
                      {ep.status === "queued" ? (
                        <span className="font-mono text-xs text-faint">{shortId(ep.id)}</span>
                      ) : (
                        <Link href={`/episodes/${ep.id}`} data-status={ep.status} className="link font-mono text-xs">
                          {shortId(ep.id)} · replay →
                        </Link>
                      )}
                      {ep.error && <span className="ml-2 text-xs text-bad" title={ep.error}>{ep.error.slice(0, 48)}</span>}
                    </td>
                  </tr>
                ))}
                {rows.length === 0 && (
                  <tr>
                    <td colSpan={6 + METRICS.length} className="py-8 text-center text-muted">
                      No {status ?? ""} episodes.
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
          {filtered.length > PAGE && (
            <div className="flex flex-wrap items-center gap-3 border-t border-line px-4 py-2 text-xs text-muted">
              <span className="font-mono">
                {offset + 1}–{Math.min(offset + rows.length, filtered.length)} of {filtered.length}
              </span>
              {offset > 0 && <Link className="btn" href={href({ status, offset: Math.max(0, offset - PAGE) })}>← Previous</Link>}
              {offset + PAGE < filtered.length && <Link className="btn" href={href({ status, offset: offset + PAGE })}>Next →</Link>}
            </div>
          )}
        </section>
      </PageBody>
    </>
  );
}

function FilterChip({ href, active, label, count, status }: { href: string; active: boolean; label: string; count: number; status?: string }) {
  return (
    <Link href={href} scroll={false}
      className={`inline-flex items-center gap-1.5 rounded-md px-2 py-0.5 text-xs font-normal transition-colors ${
        active ? "bg-fg text-panel" : "text-fg-2 hover:bg-hover"} ${count === 0 && !active ? "opacity-50" : ""}`}>
      {status && <StatusDot status={status} />}
      {label}
      <span className={`font-mono ${active ? "" : "text-muted"}`}>{count}</span>
    </Link>
  );
}

function EmptyChart({ text }: { text: string }) {
  return (
    <div className="grid h-full min-h-48 place-items-center px-6 py-10">
      <div className="flex flex-col items-center gap-3 text-center">
        <svg viewBox="0 0 120 48" className="w-28 text-line-strong" aria-hidden>
          <path d="M4 10 C 40 12, 70 30, 116 40" fill="none" stroke="currentColor" strokeWidth="1.5" strokeDasharray="4 4" />
          <line x1="4" y1="44" x2="116" y2="44" stroke="currentColor" strokeWidth="1" />
        </svg>
        <p className="max-w-64 text-xs text-muted">{text}</p>
      </div>
    </div>
  );
}
