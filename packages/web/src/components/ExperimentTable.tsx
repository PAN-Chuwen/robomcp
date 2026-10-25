"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { Fragment, type ReactNode, useState } from "react";
import { ForestAxis, ForestMark } from "@/components/ForestPlot";
import { StatusDot } from "@/components/StatusBadge";
import { StatusBar } from "@/components/StatusBar";
import { compareHref } from "@/lib/compare";
import { formatDate, pct, shortId } from "@/lib/format";

export interface ExperimentRow {
  id: string;
  name: string | null;
  agent: string;
  suite: string;
  injection: string | null;
  status: string;
  created_at: string;
  repeats: number;
  seeds: number;
  successes: number;
  scored: number;
  episodes: number;
  byStatus: Record<string, number>;
  rate: number | null;
  wilson: number[];
  pass1: number | null;
  passK: number | null; // pass^repeats, when repeats > 1
  group?: string; // rows of one group are contiguous; a header row starts each group
}

const COLS = "grid-cols-[2.75rem_minmax(11rem,1.1fr)_minmax(14rem,1.6fr)_8.5rem_5.5rem_8.5rem]";

/**
 * Experiments of a project as a forest plot on one shared axis (success rate + Wilson 95% interval), so
 * harness designs can be compared at a glance; ticking two opens their paired comparison (older = baseline).
 * With `groups`, a header row (e.g. the task suite) starts each run of rows with the same `group`; selection works
 * across groups.
 */
export function ExperimentTable({ rows, groups }: { rows: ExperimentRow[]; groups?: Record<string, ReactNode> }) {
  const router = useRouter();
  const [selected, setSelected] = useState<string[]>([]);

  function toggle(id: string) {
    const next = selected.includes(id) ? selected.filter((s) => s !== id) : [...selected, id];
    setSelected(next);
    const href = compareHref(rows.filter((r) => next.includes(r.id)));
    if (href) router.push(href);
  }

  return (
    <div>
      <div className="overflow-x-auto">
        <div className={`grid min-w-[760px] ${COLS} items-stretch`}>
          <div className="contents">
            <span className="border-b border-line bg-subtle/60 px-2 py-2" />
            <span className="eyebrow border-b border-line bg-subtle/60 px-2 py-2">Experiment</span>
            <div className="border-b border-line bg-subtle/60 px-2 py-2"><ForestAxis /></div>
            <span className="eyebrow border-b border-line bg-subtle/60 px-2 py-2 text-right">Rate · 95% CI</span>
            <span className="eyebrow border-b border-line bg-subtle/60 px-2 py-2 text-right" title="all repeats of a (task, seed) succeed">pass^k</span>
            <span className="eyebrow border-b border-line bg-subtle/60 px-2 py-2 pr-4">Progress</span>
          </div>
          {rows.map((r, i) => {
            const header = groups && r.group !== undefined && r.group !== rows[i - 1]?.group ? groups[r.group] : null;
            const on = selected.includes(r.id);
            const finished = (r.byStatus.succeeded ?? 0) + (r.byStatus.failed ?? 0) + (r.byStatus.error ?? 0);
            const cell = `flex flex-col justify-center border-b border-line px-2 py-3 transition-colors group-hover:bg-hover ${on ? "bg-accent-soft" : ""}`;
            return (
              <Fragment key={r.id}>
                {header && <div className="col-span-full border-b border-line bg-subtle/35 px-4 pt-4 pb-2.5">{header}</div>}
                <div className="group contents">
                  <label className={`${cell} items-end`}>
                    <input
                      type="checkbox"
                      aria-label={`Compare ${r.name ?? r.id}`}
                      checked={on}
                      disabled={!on && selected.length >= 2}
                      onChange={() => toggle(r.id)}
                      className="size-3.5 cursor-pointer accent-[var(--accent)] disabled:cursor-default"
                    />
                  </label>
                  <div className={`${cell} min-w-0`}>
                    <span className="flex items-center gap-2">
                      <StatusDot status={r.status} />
                      <Link href={`/experiments/${r.id}`} className="truncate font-medium hover:underline">
                        {r.name ?? shortId(r.id)}
                      </Link>
                    </span>
                    <span className="mt-0.5 block truncate pl-4 text-xs text-muted">
                      {r.agent} · {r.suite}
                      {r.injection ? ` · ${r.injection}` : ""}
                    </span>
                  </div>
                  <div className={cell}>
                    <ForestMark rate={r.scored ? r.rate : null} lo={r.wilson[0]} hi={r.wilson[1]} />
                  </div>
                  <span className={`${cell} text-right font-mono text-[12.5px] tabular-nums`}>
                    {r.scored ? (
                      <>
                        <span className="text-[14px] font-semibold">{pct(r.rate)}</span>{" "}
                        <span className="block text-[11px] text-muted">{pct(r.wilson[0])}–{pct(r.wilson[1])} · {r.successes}/{r.scored}</span>
                      </>
                    ) : (
                      <span className="text-muted">—</span>
                    )}
                  </span>
                  <span className={`${cell} text-right font-mono text-[12.5px] tabular-nums`} title={r.repeats > 1 ? `k = ${r.repeats} repeats` : "single repeat"}>
                    {r.repeats > 1 && r.passK !== null ? (
                      <>
                        {pct(r.passK)}
                        <span className="block text-[11px] text-muted">k={r.repeats}</span>
                      </>
                    ) : (
                      <span className="text-muted">—</span>
                    )}
                  </span>
                  <div className={`${cell} pr-4`}>
                    <div className="flex flex-col gap-1">
                      <StatusBar byStatus={r.byStatus} legend={false} />
                      <span className="font-mono text-[11px] text-muted tabular-nums" title={`created ${formatDate(r.created_at)}`}>
                        {finished}/{r.episodes} finished
                      </span>
                    </div>
                  </div>
                </div>
              </Fragment>
            );
          })}
        </div>
      </div>
      <p className="flex items-center gap-2 px-4 py-2.5 text-xs text-muted">
        <svg viewBox="0 0 16 16" className="size-3.5 shrink-0" aria-hidden>
          <rect x="2" y="2" width="12" height="12" rx="3" fill="none" stroke="currentColor" strokeWidth="1.3" />
          <path d="M5 8.2 7 10.2 11 5.8" fill="none" stroke="currentColor" strokeWidth="1.3" strokeLinecap="round" />
        </svg>
        {selected.length === 1
          ? "Tick one more to compare on paired (task, seed, repeat) episodes."
          : "Tick two experiments to compare them on paired (task, seed, repeat) episodes; the older one is the baseline."}
      </p>
    </div>
  );
}
