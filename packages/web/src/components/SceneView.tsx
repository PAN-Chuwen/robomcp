import type { BeliefStep } from "@/lib/belief";
import type { Scene, StepDiff } from "@/lib/diff";
import { CUBE_SIZE_M, gridLines, objectColour, type Trail, toView, type ViewBox } from "@/lib/scene-geometry";

const FONT = 0.0068; // 6.8 mm in scene units

/**
 * Top-down view of the true scene at one step: robot base at the origin, forward (+x) up, left (+y) left.
 * Trails show where each object has been so far. Where the agent's carried-forward belief about an object
 * disagrees with the truth, a dashed ghost marks where the agent thinks it is; where this call's own observation
 * is off (noisy perception), a dotted outline marks what it reported.
 */
export function SceneView({ truth, diff, box, belief, trails = [], className = "" }: {
  truth: Scene;
  diff: StepDiff;
  box: ViewBox;
  belief?: BeliefStep;
  trails?: Trail[];
  className?: string;
}) {
  const half = CUBE_SIZE_M / 2;
  const tray = toView(truth.tray.position);
  const traySize = truth.tray.size_m;
  const grip = toView(truth.gripper.position);
  const holding = truth.gripper.holding;
  const us = gridLines(box.minU, box.minU + box.width);
  const vs = gridLines(box.minV, box.minV + box.height);
  const stroke = { vectorEffect: "non-scaling-stroke" as const };
  const ghosts = belief?.objects.filter((o) => o.diverged && o.believed) ?? [];

  return (
    <svg
      viewBox={`${box.minU} ${box.minV} ${box.width} ${box.height}`}
      className={`block h-auto w-full ${className}`}
      role="img"
      aria-label="Top-down view of the true scene"
    >
      {/* 5 cm grid; labels give world coordinates (x forward, y left) */}
      {us.map((u) => (
        <line key={`u${u}`} x1={u} x2={u} y1={box.minV} y2={box.minV + box.height} stroke="var(--line)"
          strokeWidth={u === 0 ? 1.25 : 0.6} {...stroke} />
      ))}
      {vs.map((v) => (
        <line key={`v${v}`} x1={box.minU} x2={box.minU + box.width} y1={v} y2={v} stroke="var(--line)"
          strokeWidth={v === 0 ? 1.25 : 0.6} {...stroke} />
      ))}
      {vs.filter((v) => v < 0 && v > box.minV + FONT).map((v) => (
        <text key={`vl${v}`} x={box.minU + 0.004} y={v - 0.003} fontSize={FONT} fill="var(--faint)" fontFamily="var(--mono)">
          x {(-v).toFixed(2)}
        </text>
      ))}
      {us.filter((u) => u !== 0 && u < box.minU + box.width - 0.035).map((u) => (
        <text key={`ul${u}`} x={u + 0.003} y={box.minV + box.height - 0.004} fontSize={FONT} fill="var(--faint)"
          fontFamily="var(--mono)">
          y {(-u).toFixed(2)}
        </text>
      ))}

      {/* robot base */}
      <circle cx={0} cy={0} r={0.028} fill="var(--panel)" stroke="var(--line-strong)" strokeWidth={1.25} {...stroke} />
      <path d="M 0 -0.028 L 0 -0.045" stroke="var(--line-strong)" strokeWidth={1.25} {...stroke} />
      <text x={0} y={0.0025} fontSize={FONT} fill="var(--muted)" textAnchor="middle" fontFamily="var(--mono)">
        base
      </text>

      {/* tray */}
      <rect x={tray.u - traySize / 2} y={tray.v - traySize / 2} width={traySize} height={traySize} rx={0.004}
        fill="var(--subtle)" stroke="var(--line-strong)" strokeWidth={1.25} {...stroke} />
      <text x={tray.u - traySize / 2 + 0.004} y={tray.v - traySize / 2 + FONT + 0.002} fontSize={FONT}
        fill="var(--muted)" fontFamily="var(--mono)">
        tray
      </text>

      {/* where each object has been */}
      {trails.filter((t) => t.points.length > 1).map((t) => (
        <g key={`trail-${t.name}`} opacity={0.6}>
          <polyline points={t.points.map((p) => `${p.u},${p.v}`).join(" ")} fill="none" stroke={objectColour(t.name)}
            strokeWidth={1.5} strokeLinejoin="round" strokeLinecap="round" {...stroke} />
          {t.points.slice(0, -1).map((p, i) => (
            <circle key={i} cx={p.u} cy={p.v} r={0.0018} fill={objectColour(t.name)} />
          ))}
        </g>
      ))}

      {/* this call's observation, where it disagrees with the truth at the same moment */}
      {diff.objects
        .filter((o) => o.positionDiffers && o.observed && o.truth)
        .map((o) => {
          const seen = toView(o.observed!.position);
          return (
            <rect key={`obs-${o.name}`} x={seen.u - half} y={seen.v - half} width={CUBE_SIZE_M} height={CUBE_SIZE_M}
              fill="none" stroke="var(--warn)" strokeWidth={1.25} strokeDasharray="1 2" {...stroke} />
          );
        })}

      {/* the agent's carried-forward belief, where it disagrees with the truth */}
      {ghosts.map((o) => {
        const seen = toView(o.believed!.position);
        const real = o.truth ? toView(o.truth.position) : null;
        return (
          <g key={`belief-${o.name}`}>
            {real && (
              <line x1={seen.u} y1={seen.v} x2={real.u} y2={real.v} stroke="var(--bad)" strokeWidth={1.25}
                strokeDasharray="3 2.5" {...stroke} />
            )}
            <rect x={seen.u - half} y={seen.v - half} width={CUBE_SIZE_M} height={CUBE_SIZE_M} rx={0.002}
              fill={objectColour(o.name)} fillOpacity={0.16} stroke="var(--bad)" strokeWidth={1.5} strokeDasharray="3 2"
              {...stroke} />
            <text x={seen.u} y={seen.v - half - 0.0035} fontSize={FONT} textAnchor="middle" fill="var(--bad)"
              fontFamily="var(--mono)">
              belief · step {o.seenAt}
            </text>
          </g>
        );
      })}

      {/* true object positions */}
      {truth.objects.map((o) => {
        const p = toView(o.position);
        const flagged = ghosts.some((g) => g.name === o.name);
        return (
          <g key={o.name}>
            {flagged && (
              <circle cx={p.u} cy={p.v} r={CUBE_SIZE_M * 0.95} fill="none" stroke="var(--bad)" strokeWidth={1.5} {...stroke} />
            )}
            <rect x={p.u - half} y={p.v - half} width={CUBE_SIZE_M} height={CUBE_SIZE_M} rx={0.0025}
              fill={objectColour(o.name)} fillOpacity={o.lifted ? 0.6 : 1}
              stroke={o.lifted ? "var(--fg)" : "var(--panel)"} strokeWidth={1.25}
              strokeDasharray={o.lifted ? "2 2" : undefined} {...stroke}>
              <title>
                {`${o.name} (${o.position.map((v) => v.toFixed(3)).join(", ")})${o.in_tray ? " in tray" : ""}${o.lifted ? " lifted" : ""}`}
              </title>
            </rect>
            <text x={p.u} y={p.v + half + FONT + 0.0015} fontSize={FONT} textAnchor="middle" fill="var(--fg-2)"
              fontFamily="var(--mono)">
              {o.name.replace(/_cube$/, "")}
              {o.lifted ? ` ↑${(o.position[2] * 100).toFixed(1)}cm` : ""}
            </text>
          </g>
        );
      })}

      {/* gripper */}
      <g>
        <circle cx={grip.u} cy={grip.v} r={0.009} fill={holding ? "var(--accent)" : "none"} fillOpacity={0.3}
          stroke="var(--accent)" strokeWidth={1.5} {...stroke} />
        <path d={`M ${grip.u - 0.015} ${grip.v} H ${grip.u + 0.015} M ${grip.u} ${grip.v - 0.015} V ${grip.v + 0.015}`}
          stroke="var(--accent)" strokeWidth={1} {...stroke} />
        <title>{`gripper (${truth.gripper.position.map((v) => v.toFixed(3)).join(", ")}) opening ${truth.gripper.opening}${holding ? ` holding ${holding}` : ""}`}</title>
      </g>
    </svg>
  );
}
