import { costChart, type CostPoint, formatTokens, layoutLabels, rateFloor } from "@/lib/suites";
import { pct } from "@/lib/format";

// Reliability vs cost: one point per harness at (mean prompt tokens per episode, success rate), Wilson 95% whiskers,
// and the Pareto front as a step line. Drawn in percent units (HTML marks over a stretched SVG line), so it stays
// crisp at any width without measuring. Every point carries its number (the order given, which is the harness
// table's); only the front gets a name on the plot, so many runs near 100% cannot pile their labels on each
// other, and the legend under the plot names them all.

export interface CostChartPoint extends CostPoint {
  label: string;
  title: string;
  /** A baseline harness: drawn hollow and dashed, and the best of them as a reference line across the plot. */
  baseline?: boolean;
}

export function CostChart({ points }: { points: CostChartPoint[] }) {
  if (!points.length) {
    return <p className="grid min-h-56 place-items-center px-6 text-center text-sm text-muted">No scored episodes with token counts yet.</p>;
  }
  const c = costChart(points, 100, 100, { l: 0, r: 0, t: 0, b: 0 }, rateFloor(points));
  const front = c.points.filter((p) => p.front);
  const labels = new Map(layoutLabels(front, 100, {
    gap: 7, width: 48, obstacles: c.points.filter((p) => !p.front), mark: [2.5, 3.5],
  }).map((l, i) => [front[i].id, l]));
  const meta = new Map(points.map((p, i) => [p.id, { ...p, n: i + 1 }]));
  const bar = c.points.filter((p) => meta.get(p.id)?.baseline).sort((a, b) => b.rate - a.rate)[0];
  return (
    <div>
    <div className="grid grid-cols-[2.5rem_minmax(0,1fr)] grid-rows-[minmax(0,1fr)_2.25rem] px-3 pt-4 pb-1 sm:pr-6">
      {/* y axis */}
      <div className="relative" aria-hidden>
        {c.yTicks.map((t) => (
          <span key={t.v} className="absolute right-2 -translate-y-1/2 font-mono text-[10.5px] text-muted tabular-nums" style={{ top: `${t.y}%` }}>
            {t.v * 100}%
          </span>
        ))}
      </div>
      <div className="@container relative h-[clamp(220px,30vw,320px)] border-b border-l border-line-strong">
        {c.yTicks.map((t) => (
          <span key={t.v} aria-hidden className="absolute inset-x-0 h-px bg-line/70" style={{ top: `${t.y}%` }} />
        ))}
        {c.xTicks.map((t) => (
          <span key={t.v} aria-hidden className="absolute inset-y-0 w-px bg-line/50" style={{ left: `${t.x}%` }} />
        ))}
        {bar && (
          <>
            <span aria-hidden className="absolute inset-x-0 border-t border-dashed border-fg-2/45" style={{ top: `${bar.cy}%` }} />
            <span className="pointer-events-none absolute right-1 -translate-y-full pb-0.5 text-[10.5px] text-muted" style={{ top: `${bar.cy}%` }}>
              best baseline · {meta.get(bar.id)!.label} {pct(bar.rate)}
            </span>
          </>
        )}
        <svg aria-hidden viewBox="0 0 100 100" preserveAspectRatio="none" className="absolute inset-0 size-full overflow-visible">
          <path d={c.frontPath} fill="none" stroke="var(--accent)" strokeWidth={1.5} strokeDasharray="5 4" vectorEffect="non-scaling-stroke" opacity={0.7} />
        </svg>
        {c.points.map((p, i) => {
          const m = meta.get(p.id)!;
          const l = labels.get(p.id);
          return (
            <div key={p.id} className="contents">
              <span aria-hidden className={`absolute w-[2px] -translate-x-1/2 rounded-full ${p.front ? "bg-accent/50" : "bg-fg-2/35"}`}
                style={{ left: `${p.cx}%`, top: `${p.y1}%`, height: `${Math.max(p.y0 - p.y1, 0.5)}%` }} />
              <span role="img" aria-label={`${m.n}: ${m.title}`} title={`${m.n} · ${m.title}`}
                className={`absolute grid size-[17px] -translate-x-1/2 -translate-y-1/2 place-items-center rounded-full font-mono text-[9.5px] leading-none font-semibold ring-2 ring-panel ${
                  m.baseline ? "border-[1.5px] border-dashed border-fg-2/70 bg-panel text-muted"
                    : p.front ? "bg-accent text-panel" : "border-[1.5px] border-fg-2 bg-panel text-fg-2"}`}
                style={{ left: `${p.cx}%`, top: `${p.cy}%`, zIndex: p.front ? 2 : 1 + i / 100 }}>
                {m.n}
              </span>
              {l && (
                // right of the point on the left half, left of it on the right half; never wider than half the plot
                <span className={`pointer-events-none absolute z-[3] max-w-[48cqw] -translate-y-1/2 truncate rounded bg-panel/80 px-1 text-[11px] leading-[1.35] font-medium whitespace-nowrap text-fg ${
                  l.anchor === "end" ? "-ml-3 -translate-x-full" : "ml-3"}`}
                  style={{ left: `${p.cx}%`, top: `${l.y - 4}%` }}>
                  {m.label} <span className="font-mono text-faint">{pct(p.rate)}</span>
                </span>
              )}
            </div>
          );
        })}
      </div>
      <span />
      <div className="relative" aria-hidden>
        {c.xTicks.map((t, i) => (
          <span key={t.v} className={`absolute top-1 font-mono text-[10.5px] text-muted tabular-nums ${
            i === 0 ? "" : i === c.xTicks.length - 1 ? "-translate-x-full" : "-translate-x-1/2"}`}
            style={{ left: `${t.x}%` }}>
            {formatTokens(t.v)}
          </span>
        ))}
        <span className="absolute right-0 bottom-0 text-[11px] text-muted">mean prompt tokens per episode →</span>
      </div>
    </div>
    <ol className="flex flex-wrap gap-x-4 gap-y-1.5 border-t border-line px-4 py-2.5 text-xs">
      {points.map((p, i) => {
        const onFront = c.points[i].front;
        return (
          <li key={p.id} className="flex min-w-0 items-center gap-1.5" title={p.title}>
            <span className={`grid size-4 shrink-0 place-items-center rounded-full font-mono text-[9px] font-semibold ${
              onFront ? "bg-accent text-panel" : "border border-fg-2 text-fg-2"}`}>{i + 1}</span>
            <span className={`truncate ${onFront ? "font-medium text-fg" : "text-fg-2"}`}>{p.label}</span>
            {p.baseline && <span className="text-[10.5px] text-faint">baseline</span>}
            <span className="font-mono text-[11px] text-muted tabular-nums">{pct(p.rate)} · {formatTokens(p.x)}</span>
          </li>
        );
      })}
      <li className="ml-auto text-[11px] text-faint">
        {c.yFloor > 0 && <>rate axis starts at {Math.round(c.yFloor * 100)}% · </>}↖ more reliable, cheaper
      </li>
    </ol>
    </div>
  );
}
