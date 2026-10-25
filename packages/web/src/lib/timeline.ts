// The replay's playback clock and scrubber geometry. Each step owns a span of the scrubber; with poses its share
// follows the call's duration on the playback clock (pick and place are long, get_scene is a blip), with a floor
// so instant calls stay clickable. Without poses every step gets an equal span and a fixed duration.

import type { PoseTrack } from "./poses";

/** Playback time per step when the episode has no poses (2D replay). */
export const STEP_S_WITHOUT_POSES = 0.8;

export interface Span {
  start: number; // fraction of the scrubber
  width: number;
  t0: number; // playback clock where the step begins (the previous step's end)
  t1: number; // playback clock where the call ends
}

/** End time of every step on the playback clock. */
export function stepEnds(track: PoseTrack | null, count: number): number[] {
  if (!track) return Array.from({ length: count }, (_, s) => (s + 1) * STEP_S_WITHOUT_POSES);
  return Array.from({ length: count }, (_, s) => {
    const e = track.stepEnd[s];
    return e === undefined || e < 0 ? 0 : track.clock[e];
  });
}

export function stepSpans(ends: number[], start = 0, minShare = 0.04): Span[] {
  const n = ends.length;
  if (n === 0) return [];
  const t0 = (s: number) => (s === 0 ? start : ends[s - 1]);
  const total = ends[n - 1] - start;
  const raw = ends.map((e, s) => (total > 0 ? Math.max((e - t0(s)) / total, minShare) : 1 / n));
  const sum = raw.reduce((a, b) => a + b, 0);
  let at = 0;
  return raw.map((r, s) => {
    const span = { start: at, width: r / sum, t0: t0(s), t1: ends[s] };
    at += r / sum;
    return span;
  });
}

/** The step shown at playback time t: the first whose call ends at or after t. */
export function stepAtTime(ends: number[], t: number): number {
  for (let s = 0; s < ends.length; s++) if (ends[s] >= t - 1e-9) return s;
  return ends.length - 1;
}

/** Playback time → scrubber fraction (piecewise linear over the spans). */
export function clockToFraction(spans: Span[], t: number): number {
  if (!spans.length) return 0;
  for (const sp of spans) {
    if (t <= sp.t1 + 1e-9) {
      const d = sp.t1 - sp.t0;
      const u = d > 0 ? Math.min(Math.max((t - sp.t0) / d, 0), 1) : 1;
      return sp.start + u * sp.width;
    }
  }
  return 1;
}

/** Scrubber fraction → playback time (inverse of clockToFraction). */
export function fractionToClock(spans: Span[], f: number): number {
  if (!spans.length) return 0;
  const x = Math.min(Math.max(f, 0), 1);
  for (const sp of spans) {
    if (x <= sp.start + sp.width + 1e-9) {
      const u = sp.width > 0 ? (x - sp.start) / sp.width : 1;
      return sp.t0 + u * (sp.t1 - sp.t0);
    }
  }
  return spans[spans.length - 1].t1;
}

/**
 * Which scrubber markers keep their text label: greedily left to right, a marker is labelled only when it is at
 * least `gap` (a fraction of the scrubber) from the last labelled one, by priority first (the first labelled at a
 * given spot wins). The rest keep only their glyph, so a run with many divergences does not print a pile of text.
 */
export function labelledMarkers(markers: { at: number; priority?: number }[], gap: number): boolean[] {
  const order = markers.map((m, i) => ({ ...m, i })).sort((a, b) => (b.priority ?? 0) - (a.priority ?? 0) || a.at - b.at);
  const kept: number[] = [];
  const out = markers.map(() => false);
  for (const m of order) {
    if (kept.every((x) => Math.abs(x - m.at) >= gap)) {
      kept.push(m.at);
      out[m.i] = true;
    }
  }
  return out;
}
