import Link from "next/link";
import type { ReactNode } from "react";
import { ticks01 } from "@/lib/chart";
import { pct } from "@/lib/format";
import { intervalGeometry } from "@/lib/interval";

// A forest plot drawn in HTML: every row shares one 0–100% axis, the Wilson 95% interval is a whisker and the
// success rate a dot. Percent positioning keeps it crisp at any width without a resize observer.

const TICKS = ticks01(0.25);

/** Gridlines of the shared axis, behind a row's mark. */
function Grid() {
  return (
    <>
      {TICKS.map((t) => (
        <span key={t} aria-hidden className={`absolute inset-y-0 w-px ${t === 0.5 ? "bg-line-strong/70" : "bg-line/70"}`}
          style={{ left: `${t * 100}%` }} />
      ))}
    </>
  );
}

/** Tick labels for the axis, aligned with the plot column. */
export function ForestAxis({ className = "" }: { className?: string }) {
  return (
    <div className={`relative h-4 font-mono text-[10.5px] text-muted tabular-nums ${className}`} aria-hidden>
      {TICKS.map((t) => (
        <span key={t} className={`absolute top-0 ${t === 0 ? "" : t === 1 ? "-translate-x-full" : "-translate-x-1/2"}`}
          style={{ left: `${t * 100}%` }}>
          {t * 100}%
        </span>
      ))}
    </div>
  );
}

/** One row's mark: whisker for [lo, hi], dot for the rate; an empty track when nothing is scored yet. */
export function ForestMark({ rate, lo, hi, tone = "accent", height = 28 }: {
  rate: number | null;
  lo: number;
  hi: number;
  tone?: "accent" | "muted";
  height?: number;
}) {
  const colour = tone === "accent" ? "bg-accent" : "bg-fg-2";
  const g = intervalGeometry(lo, hi, rate, 100, 0.4); // in percent of the track
  const label = rate === null ? "nothing scored yet" : `${pct(rate)}, Wilson 95% CI ${pct(lo)}–${pct(hi)}`;
  return (
    <div className="relative w-full" style={{ height }} role="img" aria-label={label} title={label}>
      <Grid />
      {rate === null ? (
        <span className="absolute inset-x-0 top-1/2 h-px -translate-y-1/2 border-t border-dashed border-line-strong" />
      ) : (
        <>
          <span className={`absolute top-1/2 h-[2px] -translate-y-1/2 rounded-full ${colour} opacity-45`}
            style={{ left: `${g.bandX}%`, width: `${g.bandWidth}%` }} />
          <span className={`absolute top-1/2 h-2.5 w-[2px] -translate-y-1/2 rounded-full ${colour} opacity-45`}
            style={{ left: `calc(${g.bandX}% - 1px)` }} />
          <span className={`absolute top-1/2 h-2.5 w-[2px] -translate-y-1/2 rounded-full ${colour} opacity-45`}
            style={{ left: `calc(${g.bandX + g.bandWidth}% - 1px)` }} />
          <span className={`absolute top-1/2 size-[11px] -translate-x-1/2 -translate-y-1/2 rounded-full ${colour} ring-2 ring-panel`}
            style={{ left: `${g.pointX}%` }} />
        </>
      )}
    </div>
  );
}

export interface ForestRow {
  key: string;
  label: ReactNode;
  href?: string;
  sublabel?: ReactNode;
  rate: number | null;
  lo: number;
  hi: number;
  successes: number;
  scored: number;
  episodes: number;
}

/** A complete forest plot: label | mark | rate and interval | successes / scored. */
export function ForestPlot({ rows, overall }: { rows: ForestRow[]; overall?: ForestRow }) {
  const all = overall ? [overall, ...rows] : rows;
  return (
    <div className="overflow-x-auto">
      <div className="grid min-w-[560px] grid-cols-[minmax(8rem,12rem)_minmax(12rem,1fr)_8.5rem_4.5rem] items-center gap-x-4 px-4 py-3">
        <span className="eyebrow">Task</span>
        <ForestAxis />
        <span className="eyebrow text-right">Rate · 95% CI</span>
        <span className="eyebrow text-right">n</span>
        {all.map((r, i) => {
          const isOverall = overall && i === 0;
          return (
            <div key={r.key} className={`contents ${isOverall ? "font-medium" : ""}`}>
              <div className={`min-w-0 py-1 ${isOverall ? "" : ""}`}>
                {r.href ? (
                  <Link href={r.href} className="link block truncate">{r.label}</Link>
                ) : (
                  <span className="block truncate">{r.label}</span>
                )}
                {r.sublabel && <span className="block truncate text-xs font-normal text-muted">{r.sublabel}</span>}
              </div>
              <ForestMark rate={r.rate} lo={r.lo} hi={r.hi} tone={isOverall ? "muted" : "accent"} />
              <span className="text-right font-mono text-[12.5px] tabular-nums">
                {r.rate === null ? <span className="text-muted">—</span> : (
                  <>
                    {pct(r.rate)} <span className="text-muted">{pct(r.lo)}–{pct(r.hi)}</span>
                  </>
                )}
              </span>
              <span className="text-right font-mono text-[12.5px] text-muted tabular-nums">
                <span className="text-fg">{r.successes}</span>/{r.scored}
                {r.scored < r.episodes && <span className="block text-[10.5px]">of {r.episodes}</span>}
              </span>
              {isOverall && <span className="col-span-4 h-px bg-line" />}
            </div>
          );
        })}
      </div>
    </div>
  );
}
