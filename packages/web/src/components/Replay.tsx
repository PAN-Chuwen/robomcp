"use client";

import dynamic from "next/dynamic";
import { type RefObject, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { hasWebGL, useDark } from "@/components/browser";
import type { CameraView, Ghost, PlaybackClock } from "@/components/replay3d/Scene3D";
import { SceneView } from "@/components/SceneView";
import { type BeliefStep, beliefTrack, ghostsAt } from "@/lib/belief";
import { formatVec } from "@/lib/format";
import { type PoseTrack, tcpOffset } from "@/lib/poses";
import { describeEvent, type SubtaskSpan, subtaskSpans, type Tone } from "@/lib/events";
import { moveStep, type Run, type RunStep, type TimelineItem } from "@/lib/run";
import { objectColour, objectTrails, sceneViewBox } from "@/lib/scene-geometry";
import { clockToFraction, fractionToClock, labelledMarkers, type Span, stepAtTime, stepEnds, stepSpans } from "@/lib/timeline";

const Scene3D = dynamic(() => import("@/components/replay3d/Scene3D"), {
  ssr: false,
  loading: () => (
    <div className="grid size-full place-items-center text-xs text-muted">
      <span className="flex items-center gap-2"><span className="live-dot size-1.5 rounded-full bg-accent" /> Starting 3D view…</span>
    </div>
  ),
});

const json = (v: unknown) => JSON.stringify(v);
const SPEEDS = [0.5, 1, 2] as const;
const VIEWS: { key: CameraView; label: string; hint: string }[] = [
  { key: "overview", label: "Overview", hint: "1" },
  { key: "top", label: "Top", hint: "2" },
  { key: "follow", label: "Follow", hint: "3" },
];

function stepFromHash(): number | null {
  const m = /^#step-(\d+)$/.exec(window.location.hash);
  return m ? Number(m[1]) : null;
}

/**
 * Step-by-step replay. With poses the hero is a 3D scene (SO-101, trails, belief ghosts); without, the top-down
 * view. One playback clock drives both, the scrubber and the step list.
 */
export function Replay({ run, poses }: { run: Run; poses: PoseTrack | null }) {
  const { steps } = run;
  const belief = useMemo(() => beliefTrack(run), [run]);
  const ends = useMemo(() => stepEnds(poses, steps.length), [poses, steps.length]);
  const spans = useMemo(() => stepSpans(ends, poses?.clock[0] ?? 0), [ends, poses]);
  const box = useMemo(() => sceneViewBox(steps.map((s) => s.truth)), [steps]);
  // fingertip offset in the gripper frame, from the scene's reported gripper point at each step end
  const tcp = useMemo(
    () => (poses ? tcpOffset(poses, "gripper", steps.map((s) => s.truth.gripper.position)) : null),
    [poses, steps],
  );

  const initial = belief.onsets[0]?.stepIndex ?? Math.max(steps.length - 1, 0);
  const [current, setCurrent] = useState(initial);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState<number>(1);
  const [view, setView] = useState<CameraView>("overview");
  const [mode, setMode] = useState<"3d" | "2d">(poses ? "3d" : "2d");
  const [problem, setProblem] = useState<string | null>(null);
  const [showHarness, setShowHarness] = useState(true);
  const dark = useDark();

  const clock = useRef<PlaybackClock>({ t: ends[initial] ?? 0, playing: false, speed: 1 });
  const lastAuto = useRef(initial);
  const playhead = useRef<HTMLDivElement>(null);
  const readout = useRef<HTMLSpanElement>(null);
  const timelineRef = useRef<HTMLDivElement>(null);
  const scrubRef = useRef<HTMLDivElement>(null);
  const end = ends[ends.length - 1] ?? 0;

  // One rAF loop: advance the clock while playing, move the playhead, follow the step.
  useEffect(() => {
    let raf = 0;
    let last = performance.now();
    let lastText = "";
    const tick = (now: number) => {
      const c = clock.current;
      const dt = Math.min((now - last) / 1000, 0.25); // cap: a background tab must not jump ahead
      last = now;
      if (c.playing) {
        c.t = Math.min(c.t + dt * c.speed, end);
        if (c.t >= end) {
          c.playing = false;
          setPlaying(false);
        }
      }
      if (playhead.current) playhead.current.style.left = `${clockToFraction(spans, c.t) * 100}%`;
      const text = `${c.t.toFixed(1)}s`;
      if (readout.current && text !== lastText) readout.current.textContent = lastText = text;
      const s = stepAtTime(ends, c.t);
      if (s !== lastAuto.current) {
        lastAuto.current = s;
        setCurrent(s);
        if (steps[s]) window.history.replaceState(null, "", `#step-${steps[s].step}`);
      }
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [ends, spans, end, steps]);

  const select = useCallback(
    (i: number) => {
      if (i < 0 || i >= steps.length) return;
      clock.current.t = ends[i];
      lastAuto.current = stepAtTime(ends, ends[i]);
      setCurrent(i);
      window.history.replaceState(null, "", `#step-${steps[i].step}`);
    },
    [steps, ends],
  );

  const togglePlay = useCallback(() => {
    const c = clock.current;
    if (!c.playing && c.t >= end - 1e-6) c.t = spans[0]?.t0 ?? 0;
    c.playing = !c.playing;
    setPlaying(c.playing);
  }, [end, spans]);

  const changeSpeed = (s: number) => {
    clock.current.speed = s;
    setSpeed(s);
  };

  useEffect(() => {
    // Deep link (#step-N) on load and when an in-page link changes the hash; only readable in the browser.
    const fromHash = () => {
      const n = stepFromHash();
      const i = n === null ? -1 : steps.findIndex((s) => s.step === n);
      if (i < 0) return;
      clock.current.t = ends[i];
      lastAuto.current = stepAtTime(ends, ends[i]);
      setCurrent(i);
    };
    fromHash();
    window.addEventListener("hashchange", fromHash);
    // eslint-disable-next-line react-hooks/set-state-in-effect
    if (poses && !hasWebGL()) setMode("2d");
    return () => window.removeEventListener("hashchange", fromHash);
  }, [steps, ends, poses]);

  useEffect(() => {
    const onKey = (ev: KeyboardEvent) => {
      const t = ev.target as HTMLElement | null;
      if (t && (t.tagName === "INPUT" || t.tagName === "TEXTAREA" || t.tagName === "SELECT" || t.isContentEditable)) return;
      if (ev.metaKey || ev.ctrlKey || ev.altKey) return;
      const k = ev.key;
      if (k === "ArrowRight" || k === "j") select(moveStep(current, 1, steps.length));
      else if (k === "ArrowLeft" || k === "k") select(moveStep(current, -1, steps.length));
      else if (k === " ") togglePlay();
      else if (k === "Home") select(0);
      else if (k === "End") select(steps.length - 1);
      else if (mode === "3d" && (k === "1" || k === "2" || k === "3")) setView(VIEWS[Number(k) - 1].key);
      else return;
      ev.preventDefault();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [current, select, steps.length, togglePlay, mode]);

  useEffect(() => {
    // Scroll only the timeline's own box (when it has one), never the page: the viewer must not jump away.
    const box = timelineRef.current;
    const node = box?.querySelector<HTMLElement>(`[data-step-index="${current}"]`);
    if (!box || !node || box.scrollHeight <= box.clientHeight) return;
    const top = node.offsetTop; // the list is positioned at the top of the box
    if (top < box.scrollTop || top + node.offsetHeight > box.scrollTop + box.clientHeight) {
      box.scrollTo({ top: top - box.clientHeight / 3, behavior: "smooth" });
    }
  }, [current]);

  const seekAt = (clientX: number) => {
    const r = scrubRef.current?.getBoundingClientRect();
    if (!r || r.width === 0) return;
    clock.current.t = fractionToClock(spans, (clientX - r.left) / r.width);
  };

  if (steps.length === 0) {
    return (
      <div className="grid gap-4">
        <p className="pane p-6 text-center text-muted">No episode log for this episode, so there is nothing to scrub through.</p>
        <section className="pane">
          <h2 className="pane-title">Agent timeline</h2>
          <Timeline run={run} current={-1} onSelect={() => {}} showHarness={showHarness} />
        </section>
      </div>
    );
  }

  const step = steps[current];
  const bstep = belief.steps[current];
  const ghosts: Ghost[] = ghostsAt(belief, run, current, objectColour);
  const trails = objectTrails(steps.map((s) => s.truth), current);
  const show3d = mode === "3d" && poses !== null && problem === null;
  const onsetSteps = new Set(belief.onsets.map((d) => d.stepIndex));
  const revealedSteps = new Set(belief.revealed.map((d) => d.stepIndex));

  const topDown = (
    <SceneView truth={step.truth} diff={step.diff} box={box} belief={bstep} trails={trails}
      className={show3d ? "" : "max-h-[62vh]"} />
  );

  return (
    <div className="grid gap-4 xl:grid-cols-[minmax(0,1fr)_400px]">
      <div className="flex min-w-0 flex-col gap-4">
        <section className="pane overflow-hidden">
          <div className={`relative ${show3d ? "aspect-[16/10] max-h-[70vh] min-h-[320px] w-full" : ""} viewer-bg`}>
            {show3d ? (
              <Scene3D track={poses!} clock={clock} ghosts={ghosts} tcp={tcp} view={view} dark={dark}
                onError={setProblem} />
            ) : (
              <div className="px-2 pt-12 pb-2 sm:px-6">{topDown}</div>
            )}
            <div className="max-sm:hidden">
              <StepLabel step={step} index={current} count={steps.length} belief={bstep} scored={run.scored} />
            </div>
            <div className="absolute top-3 right-3 flex flex-col items-end gap-2 max-sm:top-2 max-sm:right-2 max-sm:flex-row max-sm:gap-1.5">
              {poses && problem === null && (
                <Segmented
                  label="View"
                  value={mode}
                  options={[
                    { key: "3d", label: "3D" },
                    { key: "2d", label: "Top-down", short: "2D" },
                  ]}
                  onChange={(m) => setMode(m as "3d" | "2d")}
                />
              )}
              {show3d && (
                <Segmented label="Camera" value={view} options={VIEWS.map((v) => ({ key: v.key, label: v.label, title: `${v.label} (${v.hint})` }))}
                  onChange={(v) => setView(v as CameraView)} />
              )}
            </div>
            {show3d && (
              <div className="pointer-events-none absolute bottom-3 left-3 flex flex-wrap gap-x-3 gap-y-1 rounded-lg bg-panel/80 px-2.5 py-1.5 text-[11px] text-muted backdrop-blur max-sm:hidden">
                <span className="flex items-center gap-1.5"><span className="h-0.5 w-4 rounded bg-accent" />fingertip</span>
                <span className="flex items-center gap-1.5"><span className="h-0 w-4 border-t-2 border-dashed border-fg-2" />cube path</span>
                <span className="flex items-center gap-1.5"><span className="size-2.5 rounded-[2px] border border-bad bg-bad/20" />agent&apos;s belief</span>
                <span className="text-faint">drag to orbit · scroll to zoom</span>
              </div>
            )}
            {!poses && (
              <p className="absolute bottom-2 left-3 text-[11px] text-muted">
                Recorded before body poses were logged: top-down replay only.
              </p>
            )}
            {problem && <p className="absolute bottom-2 left-3 text-[11px] text-warn">3D view unavailable ({problem}); showing top-down.</p>}
          </div>
          {/* phones: the step label sits under the viewer instead of covering it */}
          <div className="border-t border-line sm:hidden">
            <StepLabel step={step} index={current} count={steps.length} belief={bstep} scored={run.scored} inline />
          </div>

          <Transport
            steps={steps}
            spans={spans}
            current={current}
            onsetSteps={onsetSteps}
            revealedSteps={revealedSteps}
            belief={belief.steps}
            scored={run.scored}
            playing={playing}
            speed={speed}
            onToggle={togglePlay}
            onSpeed={changeSpeed}
            onSelect={select}
            onSeek={seekAt}
            playhead={playhead}
            readout={readout}
            scrubRef={scrubRef}
          />
        </section>

        <BeliefPanel step={step} belief={bstep} />
      </div>

      <div className="flex min-w-0 flex-col gap-4">
        {show3d && (
          <section className="pane overflow-hidden">
            <h2 className="pane-title">
              <span>Top-down</span>
              <span className="pane-note">truth, trails and belief at step {step.step}</span>
            </h2>
            <div className="px-2 py-2">{topDown}</div>
          </section>
        )}
        <section className="pane flex min-h-0 flex-col">
          <h2 className="pane-title">
            <span>Agent timeline</span>
            <label className="flex cursor-pointer items-center gap-1.5 text-xs font-normal text-muted">
              <input type="checkbox" checked={showHarness} onChange={(e) => setShowHarness(e.target.checked)}
                className="accent-[var(--accent)]" />
              harness calls
            </label>
          </h2>
          <div ref={timelineRef} className="relative xl:max-h-[calc(100dvh-160px)] xl:overflow-y-auto">
            <Timeline run={run} current={current} onSelect={select} showHarness={showHarness} />
          </div>
        </section>
      </div>
    </div>
  );
}

function Segmented({ label, value, options, onChange }: {
  label: string;
  value: string;
  options: { key: string; label: string; short?: string; title?: string }[];
  onChange: (key: string) => void;
}) {
  return (
    <div role="radiogroup" aria-label={label} className="flex rounded-lg border border-line bg-panel/85 p-0.5 shadow-[var(--shadow)] backdrop-blur">
      {options.map((o) => (
        <button key={o.key} role="radio" aria-checked={value === o.key} title={o.title ?? o.label} onClick={() => onChange(o.key)}
          className={`cursor-pointer rounded-md px-2 py-0.5 text-xs transition-colors max-sm:px-1.5 max-sm:text-[11px] ${
            value === o.key ? "bg-fg text-panel" : "text-fg-2 hover:text-fg"
          }`}>
          {o.short ? <><span className="max-sm:hidden">{o.label}</span><span className="sm:hidden">{o.short}</span></> : o.label}
        </button>
      ))}
    </div>
  );
}

function StepLabel({ step, index, count, belief, scored, inline = false }: {
  step: RunStep;
  index: number;
  count: number;
  belief: BeliefStep;
  scored: Run["scored"];
  /** Under the viewer (phones) rather than floating over it. */
  inline?: boolean;
}) {
  const d = step.diff;
  return (
    <div className={inline
      ? "flex flex-col gap-1.5 px-3 py-2"
      : "pointer-events-none absolute top-3 left-3 flex max-w-[calc(100%-13rem)] flex-col gap-1.5"}>
      <div className={`flex flex-wrap items-center gap-1.5 ${inline ? "" : "rounded-lg border border-line bg-panel/90 px-2.5 py-1.5 shadow-[var(--shadow)] backdrop-blur"}`}>
        <span className="font-mono text-[11px] text-muted tabular-nums">
          step {step.step} <span className="text-faint">/ {count - 1}</span>
        </span>
        <span className="min-w-0 font-mono text-[12.5px] font-medium break-all text-fg">
          {step.tool}
          <span className="font-normal text-muted">({Object.keys(step.args).length ? json(step.args) : ""})</span>
        </span>
        {d.ok !== null && (
          <span className={`chip ${d.ok ? "" : "text-bad"}`}>
            <span className={`size-1.5 rounded-full ${d.ok ? "bg-good" : "bg-bad"}`} />
            {d.ok ? "ok" : "failed"}
          </span>
        )}
        {d.blocked && <span className="chip text-bad">blocked by gate</span>}
        <span className="chip">{step.by ?? "?"}{belief.seen && belief.seen !== "executor" ? ` → ${belief.seen}` : ""}</span>
        {scored?.after === step.step && <span className="chip">scored here</span>}
      </div>
      {belief.diverged > 0 && (
        <div className={`flex items-center gap-1.5 self-start text-xs text-fg ${inline ? "" : "rounded-lg border border-bad/50 bg-panel/90 px-2.5 py-1 shadow-[var(--shadow)] backdrop-blur"}`}>
          <span className="size-1.5 rounded-full bg-bad" />
          Belief ≠ truth: {belief.objects.filter((o) => o.diverged).map((o) => o.name).join(", ")}
          {belief.holding.differs && " · gripper"}
        </div>
      )}
      <span className="sr-only">step {index + 1} of {count}</span>
    </div>
  );
}

function Transport({ steps, spans, current, onsetSteps, revealedSteps, belief, scored, playing, speed, onToggle, onSpeed, onSelect, onSeek,
  playhead, readout, scrubRef }: {
  steps: RunStep[];
  spans: Span[];
  current: number;
  onsetSteps: Set<number>;
  revealedSteps: Set<number>;
  belief: BeliefStep[];
  scored: Run["scored"];
  playing: boolean;
  speed: number;
  onToggle: () => void;
  onSpeed: (s: number) => void;
  onSelect: (i: number) => void;
  onSeek: (clientX: number) => void;
  playhead: RefObject<HTMLDivElement | null>;
  readout: RefObject<HTMLSpanElement | null>;
  scrubRef: RefObject<HTMLDivElement | null>;
}) {
  const dragging = useRef(false);
  // marker glyphs under the scrubber; text only where it fits (the first divergence, a catch and the scored step first)
  const firstOnset = steps.findIndex((_, i) => onsetSteps.has(i));
  const markers = steps.flatMap((s, i) =>
    onsetSteps.has(i) || revealedSteps.has(i) || scored?.after === s.step
      ? [{ i, at: spans[i].start + spans[i].width / 2, priority: i === firstOnset ? 3 : revealedSteps.has(i) ? 2 : scored?.after === s.step ? 1 : 0 }]
      : [],
  );
  const withText = labelledMarkers(markers, 0.13);
  return (
    <div className="flex flex-col gap-2.5 border-t border-line px-4 py-3">
      <div className="flex flex-wrap items-center gap-2">
        <button onClick={onToggle} aria-label={playing ? "Pause" : "Play"} title="Play / pause (space)"
          className="grid size-8 cursor-pointer place-items-center rounded-full bg-fg text-panel transition-transform hover:scale-105">
          {playing ? (
            <svg viewBox="0 0 16 16" className="size-3.5" aria-hidden><path d="M5 3.5v9M11 3.5v9" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" /></svg>
          ) : (
            <svg viewBox="0 0 16 16" className="ml-0.5 size-3.5" aria-hidden><path d="M4.5 3.2v9.6L12.5 8z" fill="currentColor" /></svg>
          )}
        </button>
        <button className="btn px-2" onClick={() => onSelect(current - 1)} disabled={current === 0} aria-label="Previous step" title="Previous step (← or k)">
          <svg viewBox="0 0 16 16" className="size-3.5" aria-hidden><path d="M10 3.5 5.5 8 10 12.5" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" /></svg>
        </button>
        <button className="btn px-2" onClick={() => onSelect(current + 1)} disabled={current === steps.length - 1} aria-label="Next step" title="Next step (→ or j)">
          <svg viewBox="0 0 16 16" className="size-3.5" aria-hidden><path d="M6 3.5 10.5 8 6 12.5" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" /></svg>
        </button>
        <div role="radiogroup" aria-label="Speed" className="flex rounded-lg border border-line p-0.5">
          {SPEEDS.map((s) => (
            <button key={s} role="radio" aria-checked={speed === s} onClick={() => onSpeed(s)}
              className={`cursor-pointer rounded-md px-1.5 py-0.5 font-mono text-[11px] ${speed === s ? "bg-subtle text-fg" : "text-muted hover:text-fg"}`}>
              {s}×
            </button>
          ))}
        </div>
        <span ref={readout} className="w-12 font-mono text-xs text-muted tabular-nums" />
        <span className="ml-auto hidden items-center gap-1 text-[11px] text-muted md:flex">
          <span className="kbd">space</span> play <span className="kbd ml-1.5">←</span><span className="kbd">→</span> step
          <span className="kbd ml-1.5">1</span><span className="kbd">2</span><span className="kbd">3</span> camera
        </span>
      </div>

      {/* one span per call, sized by its duration: executor calls solid, harness calls muted; a red tick where the
          belief starts to diverge, a dot on the scored step */}
      <div
        ref={scrubRef}
        className="relative h-9 cursor-pointer touch-none select-none"
        onPointerDown={(e) => {
          dragging.current = true;
          (e.target as HTMLElement).setPointerCapture?.(e.pointerId);
          onSeek(e.clientX);
        }}
        onPointerMove={(e) => dragging.current && onSeek(e.clientX)}
        onPointerUp={() => (dragging.current = false)}
        aria-label="Timeline: drag to scrub"
      >
        <div className="absolute inset-x-0 top-1.5 flex h-5 gap-[2px]">
          {steps.map((s, i) => {
            const sp = spans[i];
            const alert = s.diff.blocked || s.diff.ok === false;
            const diverged = belief[i]?.diverged > 0;
            const tone = alert || diverged ? "bg-bad/80" : s.by === "executor" ? "bg-fg-2/70" : "bg-line-strong";
            return (
              <button
                key={s.step}
                title={`step ${s.step} · ${s.tool}${diverged ? " · belief ≠ truth" : ""}`}
                onPointerDown={(e) => e.stopPropagation()}
                onClick={() => onSelect(i)}
                style={{ width: `${sp.width * 100}%` }}
                className={`relative h-full min-w-[3px] cursor-pointer rounded-[3px] transition-opacity ${tone} ${
                  i === current ? "opacity-100 ring-2 ring-accent ring-offset-1 ring-offset-panel" : "opacity-75 hover:opacity-100"
                }`}
              >
                {sp.width > 0.07 && (
                  <span className="pointer-events-none absolute inset-0 grid place-items-center truncate px-1 font-mono text-[10px] text-panel">
                    {s.tool}
                  </span>
                )}
              </button>
            );
          })}
        </div>
        {markers.map(({ i, at }, k) => {
          const text = withText[k];
          return (
            <span key={`m${i}`} className="pointer-events-none absolute bottom-0 -translate-x-1/2 font-mono text-[9.5px] leading-none whitespace-nowrap"
              style={{ left: `${at * 100}%` }}>
              {onsetSteps.has(i) ? <span className="text-bad">▲{text && " diverges"}</span>
                : revealedSteps.has(i) ? <span className="text-accent">◆{text && " caught"}</span>
                : <span className="text-muted">●{text && " scored"}</span>}
            </span>
          );
        })}
        <div ref={playhead} className="pointer-events-none absolute top-0 h-7 w-0.5 -translate-x-1/2 rounded-full bg-accent shadow-[0_0_0_2px_var(--panel)]" />
      </div>
    </div>
  );
}

function BeliefPanel({ step, belief }: { step: RunStep; belief: BeliefStep }) {
  const d = step.diff;
  return (
    <section className="pane">
      <h2 className="pane-title">
        <span>Belief vs truth · step {step.step}</span>
        <span className="pane-note">
          belief = the agent&apos;s last observation of each object, carried forward until a model looks again
        </span>
      </h2>
      <div className="overflow-x-auto">
        <table className="tbl">
          <thead>
            <tr>
              <th>Object</th>
              <th>Agent believes</th>
              <th>Truth</th>
              <th className="num">Δ mm</th>
              <th>State</th>
            </tr>
          </thead>
          <tbody>
            {belief.objects.map((o) => (
              <tr key={o.name} className={o.diverged ? "bg-bad/[0.07]" : undefined}>
                <td>
                  <span className="flex items-center gap-2">
                    <span className="size-2.5 rounded-[3px]" style={{ background: objectColour(o.name) }} />
                    <span className="font-mono text-[12.5px]">{o.name}</span>
                  </span>
                </td>
                <td>
                  {o.believed ? (
                    <span className="flex flex-col leading-tight">
                      <span className="text-[12.5px]">
                        {o.believed.in_tray ? "in tray" : "on table"} <span className="text-[11px] text-faint">· seen at step {o.seenAt}</span>
                      </span>
                      <span className="font-mono text-[11px] text-muted">{formatVec(o.believed.position, 3)}</span>
                    </span>
                  ) : (
                    <span className="text-xs text-muted">not seen yet</span>
                  )}
                </td>
                <td>
                  {o.truth ? (
                    <span className="flex flex-col leading-tight">
                      <span className="text-[12.5px]">{o.truth.in_tray ? "in tray" : o.truth.lifted ? "lifted" : "on table"}</span>
                      <span className="font-mono text-[11px] text-muted">{formatVec(o.truth.position, 3)}</span>
                    </span>
                  ) : (
                    <span className="text-bad">does not exist</span>
                  )}
                </td>
                <td className={`num ${o.diverged ? "text-bad" : "text-muted"}`}>{o.deltaMm === null ? "—" : o.deltaMm.toFixed(1)}</td>
                <td>
                  {o.diverged ? (
                    <span className="badge border-bad/50"><span className="size-1.5 rounded-full bg-bad" />diverged</span>
                  ) : o.believed ? (
                    <span className="text-xs text-muted">{o.stale ? "agrees (carried)" : "agrees"}</span>
                  ) : (
                    <span className="text-xs text-faint">—</span>
                  )}
                </td>
              </tr>
            ))}
            <tr className={belief.holding.differs ? "bg-bad/[0.07]" : undefined}>
              <td className="text-fg-2">gripper holding</td>
              <td className="font-mono text-[12px]">
                {belief.holding.believed === null ? <span className="text-muted">not seen yet</span> : String(belief.holding.believed)}
              </td>
              <td className="font-mono text-[12px]">{belief.holding.truth ?? "nothing"}</td>
              <td className="num text-muted">—</td>
              <td>{belief.holding.differs ? <span className="badge border-bad/50"><span className="size-1.5 rounded-full bg-bad" />diverged</span> : null}</td>
            </tr>
          </tbody>
        </table>
      </div>
      <p className="border-t border-line px-4 py-2 text-xs text-muted">
        {d.hasScene
          ? d.flagged
            ? <span className="text-warn">This call&apos;s own observation differs from the truth in {d.flagged} place{d.flagged === 1 ? "" : "s"}.</span>
            : <>This call&apos;s observation matches the truth at this moment{belief.seen ? "" : ", but no model read it"}.</>
          : <>This call returned no scene{typeof step.observation === "string" ? `: ${step.observation}` : ""}.</>}
        {d.message && <span className="ml-2 font-mono text-fg-2">{d.message}</span>}
      </p>
    </section>
  );
}

const DOT: Record<Tone, string> = {
  model: "bg-model",
  think: "bg-model",
  tool: "bg-fg-2",
  harness: "bg-line-strong",
  say: "bg-accent",
  pass: "bg-good",
  fail: "bg-bad",
  muted: "bg-line-strong",
};

function Timeline({ run, current, onSelect, showHarness }: {
  run: Run;
  current: number;
  onSelect: (i: number) => void;
  showHarness: boolean;
}) {
  const spans = useMemo(() => subtaskSpans(run.timeline), [run.timeline]);
  return (
    <ol className="relative flex flex-col py-2">
      <span aria-hidden className="absolute top-4 bottom-4 left-[22px] w-px bg-line" />
      {run.timeline.map((item, i) => {
        if (item.event.kind === "start") return null;
        if (item.event.kind === "harness_call" && !showHarness) return null;
        return <Event key={i} item={item} span={spans[i]} run={run} current={current} onSelect={onSelect} />;
      })}
    </ol>
  );
}

function Event({ item, span, run, current, onSelect }: {
  item: TimelineItem;
  span: SubtaskSpan | null;
  run: Run;
  current: number;
  onSelect: (i: number) => void;
}) {
  const e = item.event;
  const v = describeEvent(e);
  const target = item.stepIndex ?? item.atStep;
  const isCurrent = item.stepIndex !== null && item.stepIndex === current;
  const step = item.stepIndex !== null ? run.steps[item.stepIndex] : null;
  // red only for calls that failed or were blocked: with a noisy camera nearly every observation is a few mm off
  const alert = step && (step.diff.blocked || step.diff.ok === false);
  const header = e.kind === "subtask" && span;
  const heading = e.kind === "check" && span ? null : v.heading; // inside its subtask the goal is already above

  return (
    <li
      data-step-index={item.stepIndex ?? undefined}
      onClick={target >= 0 ? () => onSelect(target) : undefined}
      className={`relative flex gap-3 py-1.5 pr-3 pl-4 ${target >= 0 ? "cursor-pointer hover:bg-hover" : ""} ${isCurrent ? "bg-accent-soft" : ""} ${
        header ? "mt-1.5" : ""}`}
    >
      {/* inside a subtask attempt: a bracket down the left of the event column */}
      {span && <span aria-hidden className={`absolute left-[34px] w-[2px] rounded-full ${header ? "top-3 bottom-0" : "inset-y-0"} ${
        span.passed === true ? "bg-good/35" : span.passed === false ? "bg-bad/35" : "bg-line-strong/60"}`} />}
      {header ? (
        <span className={`relative z-10 mt-0.5 grid size-[15px] shrink-0 -translate-x-[3px] place-items-center rounded-full font-mono text-[8.5px] font-bold text-panel ring-[3px] ring-panel ${
          span.passed === true ? "bg-good" : span.passed === false ? "bg-bad" : "bg-model"}`}>{span.n}</span>
      ) : (
        <span className={`relative z-10 mt-[5px] size-[9px] shrink-0 rounded-full ring-[3px] ring-panel ${alert ? "bg-bad" : DOT[v.tone]}`} />
      )}
      <div className={`min-w-0 flex-1 ${span && !header ? "pl-3" : ""} ${v.dim ? "opacity-60" : ""}`}>
        <div className="flex justify-between gap-2 text-[11px] text-muted">
          <span className="font-medium">
            {header ? <>subtask {span.n}{span.attempt > 1 ? ` · attempt ${span.attempt}` : ""}</> : v.label}
          </span>
          <span className="flex shrink-0 gap-2 font-mono">
            {header && span.passed !== null && (
              <span className={span.passed ? "text-good" : "text-bad"}>{span.passed ? "✓ check passed" : "✗ check failed"}</span>
            )}
            {step?.diff.blocked && <span className="text-bad">blocked</span>}
            {step && <span>step {step.step}</span>}
          </span>
        </div>
        {heading && (
          <p className={`mt-0.5 text-[12.5px] break-words ${header ? "font-semibold text-fg" : "font-medium text-fg"}`}>
            {v.headingBy && <span className="mr-1.5 align-[1px] font-mono text-[9.5px] font-normal tracking-wide text-faint uppercase">{v.headingBy}</span>}
            {heading}
          </p>
        )}
        {v.chips.length > 0 && (
          <div className="mt-1 flex flex-wrap gap-1">
            {v.chips.map((c) => <span key={c} className="chip text-[11px]">{c}</span>)}
          </div>
        )}
        {v.items.length > 0 && (
          <ul className={`mt-1 flex flex-col gap-0.5 text-[12px] ${v.tone === "fail" ? "text-bad" : "text-fg-2"}`}>
            {v.items.map((it, k) => <li key={k} className="font-mono break-words">{v.tone === "fail" ? "✗ " : ""}{it}</li>)}
          </ul>
        )}
        {v.body && (
          <pre className={`mt-0.5 font-mono break-words whitespace-pre-wrap text-fg-2 ${v.dim ? "text-[11px]" : "text-[12px]"}`}>{v.body}</pre>
        )}
        {v.model && (
          <p className="mt-1 border-l-2 border-model/40 pl-2 text-[12.5px] leading-snug break-words whitespace-pre-wrap text-fg-2">
            <span className="mr-1.5 align-[1px] font-mono text-[9.5px] tracking-wide text-faint uppercase">model output</span>
            {v.model}
          </p>
        )}
      </div>
    </li>
  );
}
