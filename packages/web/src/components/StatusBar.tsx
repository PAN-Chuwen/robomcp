import { type EpisodeStatus, statusSegments } from "@/lib/chart";
import { StatusDot } from "./StatusBadge";

const FILL: Record<EpisodeStatus, string> = {
  succeeded: "bg-good",
  failed: "bg-bad",
  error: "bg-error",
  running: "bg-accent/70",
  queued: "bg-line-strong/60",
};

/** Episodes by status as one stacked bar (2px surface gaps between segments), with a counted legend. */
export function StatusBar({ byStatus, legend = true }: { byStatus: Record<string, number>; legend?: boolean }) {
  const segs = statusSegments(byStatus);
  return (
    <div className="flex flex-col gap-2">
      <div className="flex h-2 w-full gap-[2px] overflow-hidden rounded-full bg-subtle" role="img"
        aria-label={segs.map((s) => `${s.count} ${s.status}`).join(", ") || "no episodes"}>
        {segs.map((s) => (
          <span key={s.status} className={`h-full first:rounded-l-full last:rounded-r-full ${FILL[s.status]}`}
            style={{ flexGrow: s.count, flexBasis: 0 }} title={`${s.count} ${s.status}`} />
        ))}
      </div>
      {legend && (
        <ul className="flex flex-wrap gap-x-3 gap-y-1 text-xs text-muted">
          {segs.map((s) => (
            <li key={s.status} className="flex items-center gap-1.5">
              <StatusDot status={s.status} />
              <span className="font-mono text-fg tabular-nums">{s.count}</span> {s.status}
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
