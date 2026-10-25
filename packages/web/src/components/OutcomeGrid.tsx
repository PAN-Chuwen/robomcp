"use client";

import Link from "next/link";
import { useState } from "react";
import { StatusDot } from "@/components/StatusBadge";
import { formatMetric } from "@/lib/format";
import { taskTitle } from "@/lib/labels";
import { failuresBySeed, type EpisodeLike, type OutcomeGrid as Grid } from "@/lib/outcomes";

export interface GridEpisode extends EpisodeLike {
  tool_calls: number | null;
  seconds: number | null;
  error: string | null;
}

const CELL: Record<string, string> = {
  succeeded: "bg-good text-white",
  failed: "bg-bad text-white",
  error: "bg-error text-white",
  running: "bg-accent-soft text-accent ring-1 ring-inset ring-accent",
  queued: "bg-transparent text-faint ring-1 ring-inset ring-line-strong [background-image:repeating-linear-gradient(135deg,transparent_0_3px,var(--line)_3px_4px)]",
};

function Glyph({ status }: { status: string }) {
  const common = { fill: "none", stroke: "currentColor", strokeWidth: 2, strokeLinecap: "round" as const, strokeLinejoin: "round" as const };
  switch (status) {
    case "succeeded":
      return <svg viewBox="0 0 16 16" className="size-3" aria-hidden><path d="M3.5 8.5 6.5 11.5 12.5 4.5" {...common} /></svg>;
    case "failed":
      return <svg viewBox="0 0 16 16" className="size-3" aria-hidden><path d="M4.5 4.5 11.5 11.5M11.5 4.5 4.5 11.5" {...common} /></svg>;
    case "error":
      return <svg viewBox="0 0 16 16" className="size-3" aria-hidden><path d="M8 3.5v5.5M8 12.2v.3" {...common} /></svg>;
    case "running":
      return <span aria-hidden className="live-dot size-1.5 rounded-full bg-accent" />;
    default:
      return null;
  }
}

/** One cell per episode (task × seed × repeat), coloured and marked by outcome; click opens the replay. */
export function OutcomeGrid({ grid }: { grid: Grid<GridEpisode> }) {
  const [hover, setHover] = useState<GridEpisode | null>(null);
  const dense = grid.columns.length > 24;
  const size = dense ? "size-4 rounded-[3px]" : "size-[26px] rounded-md";
  const seeds = failuresBySeed(grid);
  const groups = seeds.map((s) => ({ ...s, span: grid.columns.filter((c) => c.seed === s.seed).length }));

  return (
    <div className="flex flex-col">
      <div className="overflow-x-auto px-4 pt-3 pb-2">
        <table className="border-separate border-spacing-0">
          <thead>
            <tr>
              <th className="pr-3" />
              {groups.map((g, i) => (
                <th key={g.seed} colSpan={g.span} className={`pb-1.5 text-center font-mono text-[10.5px] font-normal text-muted ${i ? "pl-2.5" : ""}`}>
                  seed {g.seed}
                </th>
              ))}
              <th className="pl-4 text-right text-[10.5px] font-normal text-muted">pass</th>
            </tr>
          </thead>
          <tbody>
            {grid.rows.map((row) => (
              <tr key={row.task}>
                <th scope="row" className="max-w-40 truncate py-[2px] pr-3 text-left font-mono text-[12px] font-normal text-fg-2">
                  {row.task}
                </th>
                {row.cells.map((cell, i) => {
                  const col = grid.columns[i];
                  const pad = `py-[2px] ${col.firstOfSeed ? "pl-2.5" : "pl-[3px]"} ${i === 0 ? "pl-0" : ""}`;
                  if (!cell) {
                    return (
                      <td key={i} className={pad}>
                        <span className={`block ${size} border border-dashed border-line`} title="no episode" />
                      </td>
                    );
                  }
                  const label = `${row.task} · seed ${col.seed} · repeat ${col.repeat} · ${cell.status}`;
                  return (
                    <td key={i} className={pad}>
                      <Link
                        href={`/episodes/${cell.id}`}
                        data-status={cell.status}
                        aria-label={`${label} — open replay`}
                        title={label}
                        onMouseEnter={() => setHover(cell)}
                        onFocus={() => setHover(cell)}
                        onMouseLeave={() => setHover(null)}
                        onBlur={() => setHover(null)}
                        className={`grid ${size} place-items-center transition-transform hover:scale-110 focus-visible:scale-110 ${
                          CELL[cell.status] ?? CELL.queued
                        } ${hover?.id === cell.id ? "outline-2 outline-offset-1 outline-fg" : ""}`}
                      >
                        {!dense && <Glyph status={cell.status} />}
                      </Link>
                    </td>
                  );
                })}
                <td className="pl-4 text-right font-mono text-[12px] text-muted tabular-nums">
                  {row.scored ? (
                    <>
                      <span className="text-fg">{row.successes}</span>/{row.scored}
                    </>
                  ) : (
                    "—"
                  )}
                </td>
              </tr>
            ))}
          </tbody>
          <tfoot>
            <tr>
              <td className="pt-1.5 pr-3 text-[10.5px] text-muted">failed</td>
              {groups.map((g, i) => (
                <td key={g.seed} colSpan={g.span} className={`pt-1.5 text-center font-mono text-[10.5px] text-muted tabular-nums ${i ? "pl-2.5" : ""}`}>
                  {g.scored ? (
                    <>
                      <span className={g.failed ? "text-fg" : ""}>{g.failed}</span>/{g.scored}
                    </>
                  ) : (
                    "—"
                  )}
                </td>
              ))}
              <td />
            </tr>
          </tfoot>
        </table>
      </div>
      <div className="flex min-h-10 flex-wrap items-center gap-x-4 gap-y-1 border-t border-line px-4 py-2 text-xs text-muted">
        {hover ? (
          <>
            <span className="flex items-center gap-1.5 text-fg">
              <StatusDot status={hover.status} />
              <span>{taskTitle(hover.task_key)}</span>
              <span className="font-mono text-faint">{hover.task_key}</span>
            </span>
            <span className="font-mono">seed {hover.seed} · repeat {hover.repeat_index}</span>
            <span>{hover.status}</span>
            {hover.tool_calls !== null && <span className="font-mono">{formatMetric(hover.tool_calls)} tool calls</span>}
            {hover.seconds !== null && <span className="font-mono">{formatMetric(hover.seconds)} s</span>}
            {hover.error && <span className="truncate text-bad">{hover.error}</span>}
            <span className="ml-auto text-fg-2">Click to replay →</span>
          </>
        ) : (
          <>
            {(["succeeded", "failed", "error", "running", "queued"] as const).map((s) => (
              <span key={s} className="flex items-center gap-1.5">
                <span className={`grid size-3.5 place-items-center rounded-[3px] ${CELL[s]}`} />
                {s}
              </span>
            ))}
            <span className="ml-auto max-sm:hidden">Repeats of a seed share its scene and slip RNG.</span>
          </>
        )}
      </div>
    </div>
  );
}
