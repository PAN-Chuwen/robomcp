import { costChart, type CostPoint, formatTokens, layoutLabels } from "@/lib/suites";
import { pct } from "@/lib/format";

// Reliability vs cost: one point per harness at (mean prompt tokens per episode, success rate), Wilson 95% whiskers,
// and the Pareto front as a step line. Drawn in percent units (HTML marks over a stretched SVG line), so it stays
// crisp at any width without measuring.

export interface CostChartPoint extends CostPoint {
  label: string;
  title: string;
}

export function CostChart({ points }: { points: CostChartPoint[] }) {
  if (!points.length) {
    return <p className="grid min-h-56 place-items-center px-6 text-center text-sm text-muted">No scored episodes with token counts yet.</p>;
  }
  const c = costChart(points, 100, 100, { l: 0, r: 0, t: 0, b: 0 });
  const labels = layoutLabels(c.points, 100, { gap: 5.5, width: 24 });
  const meta = new Map(points.map((p) => [p.id, p]));
  return (
    <div className="grid grid-cols-[2.5rem_minmax(0,1fr)] grid-rows-[minmax(0,1fr)_2.25rem] px-3 pt-4 pb-1 sm:pr-6">
      {/* y axis */}
      <div className="relative" aria-hidden>
        {c.yTicks.map((t) => (
          <span key={t.v} className="absolute right-2 -translate-y-1/2 font-mono text-[10.5px] text-muted tabular-nums" style={{ top: `${t.y}%` }}>
            {t.v * 100}%
          </span>
        ))}
      </div>
      <div className="relative h-[clamp(240px,34vw,340px)] border-b border-l border-line-strong">
        {c.yTicks.map((t) => (
          <span key={t.v} aria-hidden className="absolute inset-x-0 h-px bg-line/70" style={{ top: `${t.y}%` }} />
        ))}
        {c.xTicks.map((t) => (
          <span key={t.v} aria-hidden className="absolute inset-y-0 w-px bg-line/50" style={{ left: `${t.x}%` }} />
        ))}
        <span className="pointer-events-none absolute top-2 left-3 text-[11px] text-faint">↖ more reliable, cheaper</span>
        <svg aria-hidden viewBox="0 0 100 100" preserveAspectRatio="none" className="absolute inset-0 size-full overflow-visible">
          <path d={c.frontPath} fill="none" stroke="var(--accent)" strokeWidth={1.5} strokeDasharray="5 4" vectorEffect="non-scaling-stroke" opacity={0.7} />
        </svg>
        {c.points.map((p, i) => {
          const m = meta.get(p.id)!;
          const l = labels[i];
          return (
            <div key={p.id} className="contents">
              <span aria-hidden className={`absolute w-[2px] -translate-x-1/2 rounded-full ${p.front ? "bg-accent/50" : "bg-fg-2/35"}`}
                style={{ left: `${p.cx}%`, top: `${p.y1}%`, height: `${Math.max(p.y0 - p.y1, 0.5)}%` }} />
              <span role="img" aria-label={m.title} title={m.title}
                className={`absolute size-3 -translate-x-1/2 -translate-y-1/2 rounded-full ring-2 ring-panel ${
                  p.front ? "bg-accent" : "border-2 border-fg-2 bg-panel"}`}
                style={{ left: `${p.cx}%`, top: `${p.cy}%` }} />
              <span className={`pointer-events-none absolute -translate-y-1/2 text-[11px] leading-none whitespace-nowrap ${
                p.front ? "font-medium text-fg" : "text-muted"} ${l.anchor === "end" ? "-translate-x-full" : ""}`}
                style={{ left: `${l.x}%`, top: `${l.y - 4}%` }}>
                {m.label} <span className="font-mono text-faint">{pct(p.rate)}</span>
              </span>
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
  );
}
