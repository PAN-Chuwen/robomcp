"use client";

import dynamic from "next/dynamic";
import Link from "next/link";
import { memo, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { hasWebGL, useDark } from "@/components/browser";
import type { CameraView, PlaybackClock } from "@/components/replay3d/Scene3D";
import { SceneView } from "@/components/SceneView";
import type { PoseTrack } from "@/lib/poses";
import { type Lane, laneAt, raceDuration } from "@/lib/race";
import { formatTokens } from "@/lib/suites";

const Scene3D = dynamic(() => import("@/components/replay3d/Scene3D"), {
  ssr: false,
  loading: () => (
    <div className="grid size-full place-items-center text-xs text-muted">
      <span className="flex items-center gap-2"><span className="live-dot size-1.5 rounded-full bg-accent" /> Starting 3D view…</span>
    </div>
  ),
});

export interface RacePanel {
  id: string; // experiment
  label: string;
  harness: string;
  config: string;
  episodeId: string | null;
  status: string | null; // the episode's status
  tokens: number | null;
  toolCalls: number | null;
  seconds: number | null;
  failures: string[];
  /** Why there is nothing to replay, when lane is null. */
  note: string | null;
  lane: Lane | null;
  poses: PoseTrack | null;
  tcp: [number, number, number] | null; // fingertip offset in the gripper frame (poses.tcpOffset)
}

const LETTERS = ["A", "B", "C", "D"];
const SPEEDS = [0.5, 1, 2, 4] as const;
const VIEWS: { key: CameraView; label: string }[] = [
  { key: "overview", label: "Overview" },
  { key: "top", label: "Top" },
  { key: "follow", label: "Follow" },
];

type At = { index: number; finished: boolean } | null;
const sameAt = (a: At[], b: At[]) => a.length === b.length && a.every((x, i) => x?.index === b[i]?.index && x?.finished === b[i]?.finished);

/**
 * Up to four replays of the same (task, seed, repeat), one per harness, on one playback clock: play, scrub and
 * speed drive every lane; a lane whose episode is over holds its last frame and shows the outcome.
 */
export function Race({ panels }: { panels: RacePanel[] }) {
  const duration = raceDuration(panels.map((p) => p.lane));
  const clock = useRef<PlaybackClock>({ t: 0, playing: false, speed: 1 });
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState<number>(1);
  const [view, setView] = useState<CameraView>("overview");
  const [webgl, setWebgl] = useState(true);
  const [at, setAt] = useState<At[]>(() => panels.map((p) => (p.lane ? laneAt(p.lane, 0) : null)));
  const atRef = useRef(at);
  const playhead = useRef<HTMLDivElement>(null);
  const readout = useRef<HTMLSpanElement>(null);
  const scrub = useRef<HTMLDivElement>(null);
  const dragging = useRef(false);
  const dark = useDark();
  // every lane frames the union of all lanes' swept bounds, so the cameras match side by side
  const tracks = useMemo(() => panels.flatMap((p) => (p.poses ? [p.poses] : [])), [panels]);

  useEffect(() => {
    // eslint-disable-next-line react-hooks/set-state-in-effect
    if (!hasWebGL()) setWebgl(false);
  }, []);

  // One rAF loop for every lane: advance the shared clock, move the playhead, update a lane only when its step changes.
  useEffect(() => {
    let raf = 0;
    let last = performance.now();
    let lastText = "";
    const tick = (now: number) => {
      const c = clock.current;
      const dt = Math.min((now - last) / 1000, 0.25);
      last = now;
      if (c.playing) {
        c.t = Math.min(c.t + dt * c.speed, duration);
        if (c.t >= duration) {
          c.playing = false;
          setPlaying(false);
        }
      }
      if (playhead.current) playhead.current.style.left = `${duration ? (c.t / duration) * 100 : 0}%`;
      const text = `${c.t.toFixed(1)} / ${duration.toFixed(1)} s`;
      if (readout.current && text !== lastText) readout.current.textContent = lastText = text;
      const next = panels.map((p) => (p.lane ? laneAt(p.lane, c.t) : null));
      if (!sameAt(next, atRef.current)) {
        atRef.current = next;
        setAt(next);
      }
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [panels, duration]);

  const toggle = useCallback(() => {
    const c = clock.current;
    if (!c.playing && c.t >= duration - 1e-6) c.t = 0;
    c.playing = !c.playing;
    setPlaying(c.playing);
  }, [duration]);

  const seek = (clientX: number) => {
    const r = scrub.current?.getBoundingClientRect();
    if (!r || r.width === 0) return;
    clock.current.t = Math.min(Math.max((clientX - r.left) / r.width, 0), 1) * duration;
  };

  useEffect(() => {
    const onKey = (ev: KeyboardEvent) => {
      const t = ev.target as HTMLElement | null;
      if (t && (t.tagName === "INPUT" || t.tagName === "TEXTAREA" || t.tagName === "SELECT" || t.isContentEditable)) return;
      if (ev.metaKey || ev.ctrlKey || ev.altKey) return;
      const c = clock.current;
      if (ev.key === " ") toggle();
      else if (ev.key === "Home") c.t = 0;
      else if (ev.key === "End") c.t = duration;
      else if (ev.key === "ArrowRight") c.t = Math.min(c.t + 1, duration);
      else if (ev.key === "ArrowLeft") c.t = Math.max(c.t - 1, 0);
      else return;
      ev.preventDefault();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [toggle, duration]);

  // finishing order on the playback clock (simulated robot time plus a fixed pause per call)
  const order = panels
    .map((p, i) => ({ i, end: p.lane?.end ?? Infinity }))
    .filter((x) => Number.isFinite(x.end))
    .sort((a, b) => a.end - b.end)
    .map((x) => x.i);

  return (
    <div className="flex flex-col gap-3">
      <div className="sticky top-11 z-10 -mx-1 rounded-xl border border-line bg-panel/90 px-3 py-2.5 shadow-[var(--shadow)] backdrop-blur max-lg:top-[93px]">
        <div className="flex flex-wrap items-center gap-2">
          <button onClick={toggle} aria-label={playing ? "Pause" : "Play"} title="Play / pause (space)"
            className="grid size-8 cursor-pointer place-items-center rounded-full bg-fg text-panel transition-transform hover:scale-105">
            {playing ? (
              <svg viewBox="0 0 16 16" className="size-3.5" aria-hidden><path d="M5 3.5v9M11 3.5v9" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" /></svg>
            ) : (
              <svg viewBox="0 0 16 16" className="ml-0.5 size-3.5" aria-hidden><path d="M4.5 3.2v9.6L12.5 8z" fill="currentColor" /></svg>
            )}
          </button>
          <button className="btn px-2 text-xs" onClick={() => (clock.current.t = 0)} title="Back to the start (Home)">Restart</button>
          <div role="radiogroup" aria-label="Speed" className="flex rounded-lg border border-line p-0.5">
            {SPEEDS.map((s) => (
              <button key={s} role="radio" aria-checked={speed === s}
                onClick={() => { clock.current.speed = s; setSpeed(s); }}
                className={`cursor-pointer rounded-md px-1.5 py-0.5 font-mono text-[11px] ${speed === s ? "bg-subtle text-fg" : "text-muted hover:text-fg"}`}>
                {s}×
              </button>
            ))}
          </div>
          {webgl && (
            <div role="radiogroup" aria-label="Camera" className="flex rounded-lg border border-line p-0.5">
              {VIEWS.map((v) => (
                <button key={v.key} role="radio" aria-checked={view === v.key} onClick={() => setView(v.key)}
                  className={`cursor-pointer rounded-md px-2 py-0.5 text-xs ${view === v.key ? "bg-fg text-panel" : "text-fg-2 hover:text-fg"}`}>
                  {v.label}
                </button>
              ))}
            </div>
          )}
          <span ref={readout} className="font-mono text-xs text-muted tabular-nums" />
          <span className="ml-auto hidden items-center gap-1 text-[11px] text-muted md:flex">
            <span className="kbd">space</span> play <span className="kbd ml-1.5">←</span><span className="kbd">→</span> 1 s
            <span className="kbd ml-1.5">End</span> all done
          </span>
        </div>
        <div ref={scrub} className="relative mt-2 h-7 cursor-pointer touch-none select-none" aria-label="Shared timeline: drag to scrub"
          onPointerDown={(e) => { dragging.current = true; (e.target as HTMLElement).setPointerCapture?.(e.pointerId); seek(e.clientX); }}
          onPointerMove={(e) => dragging.current && seek(e.clientX)}
          onPointerUp={() => (dragging.current = false)}>
          <div className="absolute inset-x-0 top-2 h-1.5 rounded-full bg-subtle" />
          {panels.map((p, i) =>
            p.lane && duration ? (
              <span key={p.id} title={`${LETTERS[i]} · ${p.label} done at ${p.lane.end.toFixed(1)} s`}
                className="pointer-events-none absolute top-0 flex -translate-x-1/2 flex-col items-center"
                style={{ left: `${(p.lane.end / duration) * 100}%` }}>
                <span className="h-5 w-px bg-line-strong" />
                <span className="font-mono text-[9.5px] leading-none text-muted">{LETTERS[i]}</span>
              </span>
            ) : null,
          )}
          <div ref={playhead} className="pointer-events-none absolute top-0.5 h-4.5 w-0.5 -translate-x-1/2 rounded-full bg-accent shadow-[0_0_0_2px_var(--panel)]" />
        </div>
      </div>

      <div className="grid gap-3 md:grid-cols-2">
        {panels.map((p, i) => (
          <Panel key={p.id} panel={p} letter={LETTERS[i]} at={at[i]} rank={order.indexOf(i)} lanes={order.length}
            clock={clock} view={view} dark={dark} webgl={webgl} playing={playing} tracks={tracks} />
        ))}
      </div>
    </div>
  );
}

const Panel = memo(function Panel({ panel: p, letter, at, rank, lanes, clock, view, dark, webgl, playing, tracks }: {
  panel: RacePanel;
  letter: string;
  at: At;
  rank: number;
  lanes: number;
  clock: React.RefObject<PlaybackClock>;
  view: CameraView;
  dark: boolean;
  webgl: boolean;
  playing: boolean;
  tracks: PoseTrack[];
}) {
  const [problem, setProblem] = useState<string | null>(null);
  const step = p.lane && at && at.index >= 0 ? p.lane.steps[at.index] : null;
  const finished = at?.finished ?? false;
  const show3d = webgl && p.poses !== null && problem === null;
  const success = p.status === "succeeded";

  return (
    <section className={`pane flex flex-col overflow-hidden transition-colors ${
      finished && p.status ? (success ? "border-good/45" : "border-bad/50") : ""}`}>
      <header className="flex items-center gap-2.5 border-b border-line px-3 py-2">
        <span className="grid size-6 shrink-0 place-items-center rounded-md bg-subtle font-mono text-[11px] font-semibold text-fg-2 ring-1 ring-line">{letter}</span>
        <div className="min-w-0 flex-1 leading-tight">
          <p className="truncate text-[13px] font-medium" title={p.label}>{p.label}</p>
          <p className="truncate font-mono text-[11px] text-muted" title={p.config}>{p.harness}{p.config ? ` · ${p.config}` : ""}</p>
        </div>
        {p.episodeId && <Link href={`/episodes/${p.episodeId}`} className="link shrink-0 text-xs">replay →</Link>}
      </header>

      <div className={`viewer-bg relative ${show3d ? "aspect-[16/10] max-h-[max(240px,calc(50dvh-150px))] w-full" : "min-h-[220px]"}`}>
        {!p.lane ? (
          <div className="grid size-full min-h-[220px] place-items-center px-6 text-center text-sm text-muted">{p.note ?? "Nothing to replay."}</div>
        ) : show3d ? (
          <Scene3D track={p.poses!} clock={clock} ghosts={step?.ghosts ?? []} tcp={p.tcp} view={view} dark={dark} onError={setProblem} lite
            dpr={playing ? 1 : [1, 1.5]} frameWith={tracks} />
        ) : step && p.lane.box ? (
          <div className="px-2 pt-10 pb-12">
            <SceneView truth={step.truth} diff={step.diff} box={p.lane.box} belief={step.belief} className="max-h-[300px]" />
          </div>
        ) : null}

        {finished && p.status && (
          <div className={`pointer-events-none absolute top-2 left-2 flex items-center gap-2 rounded-lg border bg-panel/95 px-2.5 py-1 shadow-[var(--shadow)] backdrop-blur max-sm:gap-1.5 max-sm:px-2 max-sm:py-0.5 ${
            success ? "border-good/50" : "border-bad/55"}`}>
            <span className={`grid size-4 place-items-center rounded-full text-white ${success ? "bg-good" : p.status === "error" ? "bg-error" : "bg-bad"}`}>
              <svg viewBox="0 0 16 16" className="size-2.5" aria-hidden>
                {success
                  ? <path d="M3.5 8.5 6.5 11.5 12.5 4.5" fill="none" stroke="currentColor" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round" />
                  : <path d="M4.5 4.5 11.5 11.5M11.5 4.5 4.5 11.5" fill="none" stroke="currentColor" strokeWidth="2.4" strokeLinecap="round" />}
              </svg>
            </span>
            <span className="text-[12.5px] font-semibold max-sm:text-xs">{success ? "Succeeded" : p.status === "error" ? "Errored" : "Failed"}</span>
            {lanes > 1 && rank >= 0 && <span className="font-mono text-[11px] text-muted">done {ordinal(rank + 1)}</span>}
          </div>
        )}
        {problem && <p className="absolute top-10 left-2 text-[11px] text-warn">3D unavailable ({problem}); top-down.</p>}
      </div>

      {/* the current call, under the viewer so it never covers the arm or the tote */}
      {p.lane && (
        <div className="flex min-h-9 items-center gap-1.5 border-t border-line px-3 py-1.5">
          {step ? (
            <>
              <span className="shrink-0 font-mono text-[11px] text-muted tabular-nums">step {step.step}</span>
              <span className="min-w-0 truncate font-mono text-[12px] font-medium text-fg" title={`${step.tool}(${step.args})`}>
                {step.tool}<span className="font-normal text-muted">({step.args})</span>
              </span>
              {step.ok !== null && (
                <span className={`chip shrink-0 ${step.code ? "text-bad" : ""}`}>
                  <span className={`size-1.5 rounded-full ${step.code ? "bg-bad" : "bg-good"}`} />
                  {step.code ?? "ok"}
                </span>
              )}
              {step.by === "harness" && <span className="chip shrink-0 max-sm:hidden">harness</span>}
              {step.ghosts.some((g) => g.kind === "diverged") && <span className="chip shrink-0 text-bad">belief ≠ truth</span>}
              <span className="ml-auto shrink-0 pl-1 font-mono text-[11px] text-muted tabular-nums">
                {step.toolCalls}<span className="max-sm:hidden"> tool</span> call{step.toolCalls === 1 ? "" : "s"}
              </span>
            </>
          ) : (
            <span className="text-[11px] text-muted">not started</span>
          )}
        </div>
      )}

      <dl className="grid grid-cols-4 gap-px border-t border-line bg-line text-center">
        <Metric label="outcome" value={finished && p.status ? (success ? "✓" : "✗") : "…"} tone={finished && p.status ? (success ? "good" : "bad") : undefined} />
        <Metric label="tool calls" value={finished ? (p.toolCalls === null ? "—" : String(p.toolCalls)) : "…"} />
        <Metric label="prompt tokens" value={finished ? formatTokens(p.tokens) : "…"} />
        <Metric label="failure codes" value={finished ? (p.failures.length ? p.failures.join(", ") : "none") : "…"} />
      </dl>
    </section>
  );
});

/** Episode totals, revealed when the lane finishes (the trace has no per-call token counts to run up). */
function Metric({ label, value, tone }: { label: string; value: string; tone?: "good" | "bad" }) {
  return (
    <div className="min-w-0 bg-panel px-2 py-1.5">
      <dt className="text-[10.5px] text-muted">{label}</dt>
      <dd className={`truncate font-mono text-[12.5px] tabular-nums ${tone === "good" ? "text-good" : tone === "bad" ? "text-bad" : ""}`}
        title={value}>{value}</dd>
    </div>
  );
}

const ordinal = (n: number) => `${n}${n === 1 ? "st" : n === 2 ? "nd" : n === 3 ? "rd" : "th"}`;
