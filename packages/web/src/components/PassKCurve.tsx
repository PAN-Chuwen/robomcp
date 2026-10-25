import { linear, passKSeries } from "@/lib/chart";
import { pct } from "@/lib/format";

const W = 440, H = 200;
const M = { top: 22, right: 48, bottom: 26, left: 38 };

/**
 * pass^k for k = 1..repeats: the probability that all k repeats of a (task, seed) succeed. The dashed line is
 * p^k, what independent trials at the same overall rate would give; the gap shows how strongly failures stick
 * to particular (task, seed) groups.
 */
export function PassKCurve({ passK }: { passK: { k: number; value: number; groups: number }[] }) {
  const pts = passKSeries(passK);
  const maxK = Math.max(2, ...pts.map((p) => p.k));
  const x = linear([1, maxK], [M.left, W - M.right]);
  const y = linear([0, 1], [H - M.bottom, M.top]);
  const path = (get: (p: (typeof pts)[number]) => number) =>
    pts.filter((p) => Number.isFinite(get(p))).map((p, i) => `${i ? "L" : "M"}${x(p.k)},${y(get(p))}`).join(" ");
  const last = pts[pts.length - 1];
  const ks = Array.from({ length: maxK }, (_, i) => i + 1);

  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="block h-auto w-full" role="img"
      aria-label={pts.map((p) => `pass^${p.k} ${pct(p.value)}`).join(", ")}>
      {[0, 0.5, 1].map((t) => (
        <g key={t}>
          <line x1={M.left} x2={W - M.right} y1={y(t)} y2={y(t)} stroke="var(--line)" strokeWidth={1} />
          <text x={M.left - 8} y={y(t) + 3.5} textAnchor="end" fontSize={10} fill="var(--muted)" fontFamily="var(--mono)">
            {t * 100}%
          </text>
        </g>
      ))}
      {ks.map((k) => (
        <text key={k} x={x(k)} y={H - 8} textAnchor="middle" fontSize={10} fill="var(--muted)" fontFamily="var(--mono)">
          k={k}
        </text>
      ))}
      {pts.length > 1 && (
        <path d={`${path((p) => p.value)} L${x(last.k)},${y(0)} L${x(pts[0].k)},${y(0)} Z`} fill="var(--accent)" opacity={0.08} />
      )}
      <path d={path((p) => p.independent)} fill="none" stroke="var(--faint)" strokeWidth={1.5} strokeDasharray="4 3" />
      <path d={path((p) => p.value)} fill="none" stroke="var(--accent)" strokeWidth={2} strokeLinejoin="round" strokeLinecap="round" />
      {pts.map((p) => (
        <g key={p.k}>
          <circle cx={x(p.k)} cy={y(p.value)} r={4.5} fill="var(--accent)" stroke="var(--panel)" strokeWidth={2}>
            <title>{`pass^${p.k} = ${pct(p.value, 1)} over ${p.groups} (task, seed) groups; independent trials would give ${pct(p.independent, 1)}`}</title>
          </circle>
          {/* k = 1 sits on the y axis: its label goes right of the point, clear of the tick labels */}
          <text x={x(p.k) + (p.k === maxK || p.k === 1 ? 8 : 0)} y={y(p.value) - 9} textAnchor={p.k === maxK || p.k === 1 ? "start" : "middle"}
            fontSize={11} fontWeight={600} fill="var(--fg)" fontFamily="var(--mono)">
            {pct(p.value)}
          </text>
        </g>
      ))}
      {last && Number.isFinite(last.independent) && last.k > 1 && (
        <text x={x(last.k) + 8} y={y(last.independent) + 4} fontSize={10} fill="var(--muted)" fontFamily="var(--mono)">
          {pct(last.independent)}
        </text>
      )}
    </svg>
  );
}
