import type { Metadata } from "next";
import Link from "next/link";
import { PageBody, TopBar } from "@/components/Crumbs";
import { ForestAxis, ForestMark } from "@/components/ForestPlot";
import { StatusDot } from "@/components/StatusBadge";
import { getExperiment, getProject, getVersions } from "@/lib/api/queries";
import { api, unwrap } from "@/lib/api/server";
import { verdictText } from "@/lib/compare";
import { formatP, pct, shortId } from "@/lib/format";
import { taskTitle, versionLabels } from "@/lib/labels";
import { mosaic, type PairCell, pairedDelta } from "@/lib/mosaic";

export const metadata: Metadata = { title: "Comparison" };

const first = (v: string | string[] | undefined) => (Array.isArray(v) ? v[0] : v);

const CELL: Record<PairCell, { label: string; fill: string; text: string }> = {
  both: { label: "both succeeded", fill: "bg-fg-2/15", text: "text-fg" },
  neither: { label: "both failed", fill: "bg-fg-2/8", text: "text-fg-2" },
  only_candidate: { label: "only candidate", fill: "bg-good", text: "text-white" },
  only_baseline: { label: "only baseline", fill: "bg-bad", text: "text-white" },
};

const VERDICT_TONE = {
  good: { ring: "border-good/45", bar: "bg-good", dot: "bg-good" },
  bad: { ring: "border-bad/45", bar: "bg-bad", dot: "bg-bad" },
  muted: { ring: "border-line-strong", bar: "bg-fg-2", dot: "bg-fg-2" },
};

export default async function ComparePage({ searchParams }: PageProps<"/compare">) {
  const sp = await searchParams;
  const baseline = first(sp.baseline);
  const candidate = first(sp.candidate);
  if (!baseline || !candidate) {
    return (
      <>
        <TopBar crumbs={[{ href: "/", label: "Projects" }, { label: "Compare" }]} />
        <PageBody>
          <div className="pane flex flex-col items-center gap-2 px-6 py-16 text-center">
            <p className="text-[15px] font-medium">Pick two experiments</p>
            <p className="max-w-md text-sm text-muted">
              Tick two experiments on a project page, or open <code className="chip">/compare?baseline=…&amp;candidate=…</code>.
            </p>
          </div>
        </PageBody>
      </>
    );
  }

  const client = await api();
  const [a, b] = await Promise.all([getExperiment(baseline), getExperiment(candidate)]);
  const res = await client.GET("/v1/experiments/compare", { params: { query: { baseline, candidate } } });
  const project = await getProject(a.project_id);
  const name = (e: typeof a) => e.name ?? shortId(e.id);
  if (res.response.status === 422) {
    return (
      <>
        <TopBar crumbs={[{ href: `/projects/${project.id}`, label: project.name }, { label: "Compare" }]} />
        <PageBody>
          <p role="alert" className="rounded-xl border border-bad/45 bg-panel px-5 py-4 text-sm">
            {name(a)} and {name(b)} cannot be compared: {String((res.error as { detail?: unknown })?.detail ?? "invalid pair")}.
          </p>
        </PageBody>
      </>
    );
  }
  const c = unwrap(res);
  const versions = await getVersions(a.project_id);
  const label = versionLabels(versions.agents, versions.suites);
  const v = verdictText(c);
  const tone = VERDICT_TONE[v.tone];
  const m = mosaic(c);
  const delta = pairedDelta(c);
  const discordant = c.only_baseline + c.only_candidate;
  const tasks = c.per_task.map((t) => {
    const ta = a.results.per_task.find((x) => x.task_key === t.task_key);
    const tb = b.results.per_task.find((x) => x.task_key === t.task_key);
    return { ...t, a: ta?.scored ? (ta.success_rate ?? null) : null, b: tb?.scored ? (tb.success_rate ?? null) : null };
  });

  return (
    <>
      <TopBar crumbs={[{ href: `/projects/${project.id}`, label: project.name }, { label: `${name(a)} → ${name(b)}` }]}>
        <Link className="btn text-xs" href={`/compare?baseline=${b.id}&candidate=${a.id}`}>
          <svg viewBox="0 0 16 16" className="size-3.5" aria-hidden>
            <path d="M3 5h9.5M10 2.5 12.5 5 10 7.5M13 11H3.5M6 8.5 3.5 11 6 13.5" fill="none" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round" strokeLinejoin="round" />
          </svg>
          Swap
        </Link>
      </TopBar>
      <PageBody>
        <header className="flex flex-col gap-3">
          <p className="eyebrow">Paired comparison</p>
          <h1 className="flex flex-wrap items-baseline gap-x-3 text-[24px] leading-tight font-semibold tracking-[-0.02em]">
            <span className="text-muted">{name(a)}</span>
            <span aria-hidden className="text-faint">→</span>
            <span>{name(b)}</span>
          </h1>
        </header>

        <section className={`relative overflow-hidden rounded-xl border bg-panel shadow-[var(--shadow)] ${tone.ring}`}>
          <span aria-hidden className={`absolute inset-y-0 left-0 w-1 ${tone.bar}`} />
          <div className="grid gap-6 px-6 py-5 md:grid-cols-[minmax(0,1.3fr)_repeat(3,minmax(0,1fr))]">
            <div className="flex flex-col gap-1.5">
              <p className="eyebrow">Verdict</p>
              <p className="flex items-center gap-2 text-[22px] leading-tight font-semibold tracking-[-0.015em]">
                <span className={`size-2.5 rounded-full ${tone.dot}`} />
                {v.title}
              </p>
              <p className="text-xs text-muted">exact McNemar test on discordant pairs · α = 0.05</p>
            </div>
            <Stat label="p-value" value={formatP(c.p_value)} note={c.p_value < 0.05 ? "below 0.05" : "not below 0.05"} />
            <Stat label="Paired Δ success" value={delta === null ? "—" : `${delta > 0 ? "+" : ""}${(delta * 100).toFixed(1)} pp`}
              note={`${pct(a.results.success_rate)} → ${pct(b.results.success_rate)}`} />
            <Stat label="Discordant pairs" value={`${discordant}`} note={`of ${c.pairs} pairs · ${c.only_candidate} for, ${c.only_baseline} against`} />
          </div>
        </section>

        {!c.same_suite_version && (
          <p role="alert" className="rounded-xl border border-warn/45 bg-panel px-5 py-3 text-sm text-warn">
            The two experiments ran different suite versions ({label.suite(a.suite_version_id)} vs{" "}
            {label.suite(b.suite_version_id)}): tasks with the same key may differ, so pairs are not like-for-like.
          </p>
        )}

        <div className="grid gap-4 lg:grid-cols-[minmax(0,26rem)_minmax(0,1fr)]">
          <section className="pane">
            <h2 className="pane-title">
              <span>Paired outcomes</span>
              <span className="pane-note">area ∝ pairs</span>
            </h2>
            <div className="flex flex-col gap-3 p-4">
              {m.n === 0 ? (
                <div className="grid aspect-square place-items-center rounded-lg border border-dashed border-line-strong text-sm text-muted">
                  No paired episodes yet
                </div>
              ) : (
                <div className="grid grid-cols-[1.25rem_minmax(0,1fr)] grid-rows-[minmax(0,1fr)_1.25rem] gap-1.5">
                  <span className="flex items-center justify-center text-[11px] text-muted [writing-mode:vertical-rl] rotate-180">
                    candidate ✓ top · ✗ bottom
                  </span>
                  <div className="relative aspect-square overflow-hidden rounded-lg bg-panel">
                    {m.rects.map((r) => {
                      const s = CELL[r.key];
                      const big = r.w * r.h > 0.04 && r.w > 0.16 && r.h > 0.12;
                      return (
                        <div key={r.key} title={`${s.label}: ${r.count} pair${r.count === 1 ? "" : "s"}`}
                          className="absolute p-[1px]"
                          style={{ left: `${r.x * 100}%`, top: `${r.y * 100}%`, width: `${r.w * 100}%`, height: `${r.h * 100}%` }}>
                          <div className={`flex size-full flex-col justify-end rounded-[5px] p-2.5 ${s.fill} ${s.text}`}>
                            {big && (
                              <>
                                <span className="font-mono text-[22px] leading-none font-semibold tabular-nums">{r.count}</span>
                                <span className="mt-1 text-[11px] opacity-80">{s.label}</span>
                              </>
                            )}
                          </div>
                        </div>
                      );
                    })}
                  </div>
                  <span />
                  <div className="relative text-[11px] text-muted">
                    <span className="absolute top-0 left-0">baseline ✓ ({c.both + c.only_baseline})</span>
                    <span className="absolute top-0 right-0">baseline ✗ ({c.only_candidate + c.neither})</span>
                  </div>
                </div>
              )}
              <ul className="grid grid-cols-2 gap-x-4 gap-y-1.5 text-xs">
                {(["only_candidate", "only_baseline", "both", "neither"] as const).map((k) => (
                  <li key={k} className="flex items-center gap-2">
                    <span className={`size-3 rounded-[3px] ${CELL[k].fill}`} />
                    <span className="text-fg-2">{CELL[k].label}</span>
                    <span className="ml-auto font-mono tabular-nums">{c[k]}</span>
                  </li>
                ))}
              </ul>
              <p className="text-xs text-muted">
                Pairs share (task, seed, repeat), so the scene and its injected failures are the same on both sides. Only
                the coloured cells, where exactly one side succeeded, are evidence of a difference.
                {c.unpaired > 0 && ` ${c.unpaired} episodes scored on one side only are left out.`}
              </p>
            </div>
          </section>

          <div className="flex min-w-0 flex-col gap-4">
            <section className="pane">
              <h2 className="pane-title">
                <span>Experiments</span>
                <span className="pane-note">success rate · Wilson 95%</span>
              </h2>
              <div className="grid grid-cols-[minmax(0,1fr)_minmax(6rem,1.4fr)_4rem] items-center gap-x-3 px-4 py-3 sm:grid-cols-[minmax(8rem,1fr)_minmax(10rem,1.6fr)_6.5rem] sm:gap-x-4">
                <span className="eyebrow">Role</span>
                <ForestAxis />
                <span className="eyebrow text-right">Rate</span>
                {([["baseline", a], ["candidate", b]] as const).map(([role, x]) => (
                  <div key={role} className="contents">
                    <div className="min-w-0 py-1.5">
                      <span className="eyebrow">{role}</span>
                      <Link href={`/experiments/${x.id}`} className="flex items-center gap-1.5 truncate font-medium hover:underline">
                        <StatusDot status={x.status} />
                        {name(x)}
                      </Link>
                      <span className="block truncate text-xs text-muted">{label.agent(x.agent_version_id)}</span>
                    </div>
                    <ForestMark rate={x.results.scored ? (x.results.success_rate ?? null) : null} lo={x.results.wilson_95[0]}
                      hi={x.results.wilson_95[1]} tone={role === "baseline" ? "muted" : "accent"} />
                    <span className="text-right font-mono text-[12.5px] tabular-nums">
                      <span className="text-[14px] font-semibold">{pct(x.results.success_rate)}</span>
                      <span className="block text-[11px] text-muted">{x.results.successes}/{x.results.scored}</span>
                    </span>
                  </div>
                ))}
              </div>
            </section>

            <section className="pane">
              <h2 className="pane-title">
                <span>Per task</span>
                <span className="flex items-center gap-3 text-xs font-normal text-muted">
                  <span className="flex items-center gap-1.5"><span className="size-2 rounded-full bg-fg-2" />baseline</span>
                  <span className="flex items-center gap-1.5"><span className="size-2 rounded-full bg-accent" />candidate</span>
                </span>
              </h2>
              {tasks.length === 0 ? (
                <p className="px-4 py-8 text-center text-sm text-muted">No paired episodes yet.</p>
              ) : (
                <div className="overflow-x-auto">
                  <div className="grid min-w-[540px] grid-cols-[minmax(7rem,10rem)_minmax(10rem,1fr)_7rem_4.5rem] items-center gap-x-4 px-4 py-3">
                    <span className="eyebrow">Task</span>
                    <ForestAxis />
                    <span className="eyebrow text-right">Rate</span>
                    <span className="eyebrow text-right" title="pairs only the candidate / only the baseline solved">+ / −</span>
                    {tasks.map((t) => (
                      <div key={t.task_key} className="contents">
                        <span className="flex min-w-0 flex-col py-1.5 leading-tight" title={`${taskTitle(t.task_key)} · ${t.task_key}`}>
                          <span className="truncate text-[12.5px]">{taskTitle(t.task_key)}</span>
                          <span className="truncate font-mono text-[10.5px] text-faint">{t.task_key}</span>
                        </span>
                        <Dumbbell a={t.a} b={t.b} />
                        <span className="text-right font-mono text-[12px] whitespace-nowrap tabular-nums">
                          <span className="text-muted">{pct(t.a)}</span> → {pct(t.b)}
                        </span>
                        <span className="text-right font-mono text-[12px] tabular-nums">
                          <span className={t.only_candidate ? "text-fg" : "text-faint"}>+{t.only_candidate}</span>{" "}
                          <span className={t.only_baseline ? "text-bad" : "text-faint"}>−{t.only_baseline}</span>
                        </span>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </section>
          </div>
        </div>
      </PageBody>
    </>
  );
}

function Stat({ label, value, note }: { label: string; value: string; note: string }) {
  return (
    <div className="flex flex-col gap-1.5">
      <p className="eyebrow">{label}</p>
      <p className="font-mono text-[22px] leading-tight font-semibold tracking-[-0.01em] tabular-nums">{value}</p>
      <p className="text-xs text-muted">{note}</p>
    </div>
  );
}

/** Baseline dot → candidate dot on the shared 0–100% axis; the bar between them shows the direction. */
function Dumbbell({ a, b }: { a: number | null; b: number | null }) {
  const x = (v: number) => `${Math.min(Math.max(v, 0), 1) * 100}%`;
  const up = a !== null && b !== null && b > a;
  const down = a !== null && b !== null && b < a;
  return (
    <div className="relative h-7" role="img" aria-label={`baseline ${pct(a)}, candidate ${pct(b)}`}>
      {[0, 0.25, 0.5, 0.75, 1].map((t) => (
        <span key={t} aria-hidden className="absolute inset-y-0 w-px bg-line/70" style={{ left: `${t * 100}%` }} />
      ))}
      {a !== null && b !== null && a !== b && (
        <span className={`absolute top-1/2 h-[3px] -translate-y-1/2 rounded-full ${up ? "bg-accent/45" : down ? "bg-bad/50" : ""}`}
          style={{ left: x(Math.min(a, b)), width: `${Math.abs(b - a) * 100}%` }} />
      )}
      {a !== null && <span className="absolute top-1/2 size-[9px] -translate-x-1/2 -translate-y-1/2 rounded-full bg-fg-2 ring-2 ring-panel" style={{ left: x(a) }} />}
      {b !== null && <span className="absolute top-1/2 size-[11px] -translate-x-1/2 -translate-y-1/2 rounded-full bg-accent ring-2 ring-panel" style={{ left: x(b) }} />}
    </div>
  );
}
