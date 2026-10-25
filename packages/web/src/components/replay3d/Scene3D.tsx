"use client";

// The 3D replay: the SO-101, cubes and tray posed from the episode log, the fingertip and carried-cube trails,
// and the agent's carried-forward belief as ghost cubes. All per-frame work happens in one useFrame on
// preallocated objects; React only re-renders when the step (or the ghosts) change.

import { ContactShadows, Edges, Environment, Grid, Lightformer, Line, OrbitControls } from "@react-three/drei";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { type RefObject, useCallback, useEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";
import { fitView, type Sphere, sweptSpheres } from "@/lib/camera";
import { frameAt, POSE_STRIDE, type PoseTrack, rotate, samplePose, stepEndMask } from "@/lib/poses";
import { type BuiltBody, loadModel } from "./buildModel";

export type CameraView = "overview" | "top" | "follow";

export interface PlaybackClock {
  t: number; // playback-clock seconds (see poses.ts)
  playing: boolean;
  speed: number;
}

export interface Ghost {
  name: string;
  believed: [number, number, number];
  truth: [number, number, number] | null;
  colour: string;
  seenAt: number | null;
  inTray: boolean;
  /** diverged: the agent still believes this; revealed: it believed this until the read at this step. */
  kind: "diverged" | "revealed";
}

interface Props {
  track: PoseTrack;
  /** Shared playback clock, advanced by the replay; the scene only reads it. */
  clock: RefObject<PlaybackClock>;
  ghosts: Ghost[];
  tcp: [number, number, number] | null;
  view: CameraView;
  dark: boolean;
  onError?: (message: string) => void;
  /**
   * For pages with several canvases (the race): render only when the clock moves, the camera moves or a view
   * change settles, at a capped pixel ratio, with a lighter stage. Default: render every frame at up to 2×.
   */
  lite?: boolean;
  /** Pixel ratio override, e.g. 1 while several canvases play at once. */
  dpr?: number | [number, number];
  /** Tracks whose swept bounds the overview and top cameras frame (default: this track); the race passes every lane's. */
  frameWith?: PoseTrack[];
}

/** MuJoCo world (z up) → three.js world (y up): the root group is rotated by −90° about x. */
const toThree = (p: readonly number[]) => new THREE.Vector3(p[0], p[2], -p[1]);
const TARGET = [0.15, 0.07, 0.06];
type Preset = { pos: number[]; target: number[] };
type Presets = Record<Exclude<CameraView, "follow">, Preset>;
/** Fallback framing (before the model loads); the fitted presets replace it. */
const PRESETS: Presets = {
  overview: { pos: [0.7, -0.44, 0.44], target: TARGET },
  top: { pos: [0.1395, 0.07, 0.95], target: [0.14, 0.07, 0] },
};
const FOV = 30;
// Directions from the target to the camera, and the screen-up hint, of the two fitted presets (MuJoCo frame).
const OVERVIEW_DIR = [0.55, -0.51, 0.38];
const TOP_DIR = [-0.0005, 0, 1]; // a hair off vertical keeps the orbit controls out of their singularity
const TOP_UP = [1, 0, 0]; // the workspace (+x, away from the base) at the top of the screen

/** Each body's bounding sphere in its own frame, from its merged geometry (one sphere around all its parts). */
function bodySpheres(bodies: BuiltBody[]): Map<string, Sphere> {
  const out = new Map<string, Sphere>();
  for (const b of bodies) {
    if (b.name === "world" || b.parts.length === 0) continue;
    const parts = b.parts.map((p) => {
      p.geometry.computeBoundingSphere();
      return p.geometry.boundingSphere!;
    });
    const all = parts.reduce((acc, sp) => acc.union(sp), parts[0].clone());
    out.set(b.name, { center: [all.center.x, all.center.y, all.center.z], radius: all.radius });
  }
  return out;
}
const FOLLOW = toThree([0.26, -0.24, 0.16]);
const CUBE = 0.024;

function cssColour(rgba: number[]) {
  return new THREE.Color().setRGB(rgba[0], rgba[1], rgba[2], THREE.SRGBColorSpace);
}

function materialFor(key: string, rgba: number[]): THREE.Material {
  if (key === "plastic") {
    return new THREE.MeshPhysicalMaterial({ color: "#f2c11d", roughness: 0.52, metalness: 0, clearcoat: 0.25, clearcoatRoughness: 0.55 });
  }
  if (key === "motor") return new THREE.MeshStandardMaterial({ color: "#1c1e21", roughness: 0.42, metalness: 0.25 });
  const isCube = rgba[0] + rgba[1] + rgba[2] > 1.05 && Math.max(...rgba.slice(0, 3)) > 0.6;
  return isCube
    ? new THREE.MeshPhysicalMaterial({ color: cssColour(rgba), roughness: 0.38, clearcoat: 0.45, clearcoatRoughness: 0.35 })
    : new THREE.MeshStandardMaterial({ color: "#5d6369", roughness: 0.78, metalness: 0.05 });
}

interface Scratch {
  pose: Float64Array;
  q: number[];
  w: number[];
  tip: THREE.Vector3;
  lastTip: THREE.Vector3;
  delta: THREE.Vector3;
  view: CameraView | null; // the view the camera last settled on
  presets: Presets | null; // the framing it settled with (refit when the canvas resizes)
  anim: null | { t: number; fromPos: THREE.Vector3; fromTarget: THREE.Vector3; toPos: THREE.Vector3; toTarget: THREE.Vector3 };
}

type Controls = { target: THREE.Vector3; update: () => void };

function Rig({ bodies, track, clock, ghosts, tcp, view, dark, placeLabel, frameWith }: Props & {
  bodies: BuiltBody[];
  placeLabel: (k: number, x: number, y: number, visible: boolean) => void;
}) {
  const groups = useRef<(THREE.Group | null)[]>([]);
  const tipLine = useRef<{ geometry: { instanceCount: number } } | null>(null);
  const cubeLines = useRef<({ geometry: { instanceCount: number } } | null)[]>([]);
  const ring = useRef<THREE.Mesh>(null);
  const scratch = useRef<Scratch>({
    pose: new Float64Array(POSE_STRIDE), q: [1, 0, 0, 0], w: [0, 0, 0], tip: new THREE.Vector3(),
    lastTip: new THREE.Vector3(), delta: new THREE.Vector3(), view: null, presets: null, anim: null,
  });

  // Fit the overview and top cameras to everything the episode sweeps through, at this canvas's aspect, so the
  // arm at the top of its look pose and the far side of the tote stay in frame in small lanes and on phones.
  const spheres = useMemo(() => bodySpheres(bodies), [bodies]);
  const swept = useMemo(() => sweptSpheres(frameWith ?? [track], spheres), [frameWith, track, spheres]);
  const aspect = useThree((s) => (s.size.height > 0 ? s.size.width / s.size.height : 1.6));
  const presets = useMemo((): Presets => {
    if (!swept) return PRESETS;
    const o = fitView(swept, OVERVIEW_DIR, [0, 0, 1], FOV, aspect);
    const t = fitView(swept, TOP_DIR, TOP_UP, FOV, aspect);
    return { overview: { pos: o.pos, target: o.target }, top: { pos: t.pos, target: t.target } };
  }, [swept, aspect]);

  const hold = useMemo(() => stepEndMask(track), [track]);
  // label anchors (three.js world, 3.5 cm above each ghost), projected to the screen every frame
  const anchors = useMemo(() => ghosts.map((g) => toThree([g.believed[0], g.believed[1], g.believed[2] + 0.035])), [ghosts]);
  const projected = useRef(new THREE.Vector3());
  const bodyIndex = useMemo(() => bodies.map((b) => track.bodies.indexOf(b.name)), [bodies, track]);
  const materials = useMemo(() => bodies.map((b) => b.parts.map((p) => materialFor(p.material, p.rgba))), [bodies]);
  useEffect(() => () => materials.flat().forEach((m) => m.dispose()), [materials]);

  // Trails: every frame's fingertip and cube positions, revealed up to the current frame via instanceCount.
  const trails = useMemo(() => {
    const n = track.times.length;
    const g = track.bodies.indexOf("gripper");
    const pose = new Float64Array(POSE_STRIDE);
    const w = [0, 0, 0];
    const tip: [number, number, number][] = [];
    for (let i = 0; i < n && g >= 0; i++) {
      samplePose(track, i, 0, g, pose);
      if (tcp) rotate([pose[3], pose[4], pose[5], pose[6]], tcp, w);
      tip.push([pose[0] + (tcp ? w[0] : 0), pose[1] + (tcp ? w[1] : 0), pose[2] + (tcp ? w[2] : 0)]);
    }
    const cubes = track.bodies
      .map((name, b) => ({ name, b }))
      .filter(({ name }) => name.endsWith("_cube"))
      .map(({ name, b }) => {
        const pts: [number, number, number][] = [];
        for (let i = 0; i < n; i++) {
          const o = (i * track.bodies.length + b) * POSE_STRIDE;
          pts.push([track.data[o], track.data[o + 1], track.data[o + 2]]);
        }
        const moved = pts.some((p) => Math.hypot(p[0] - pts[0][0], p[1] - pts[0][1], p[2] - pts[0][2]) > 0.01);
        const body = bodies.find((x) => x.name === name);
        return { name, pts, moved, colour: body ? `#${cssColour(body.parts[0].rgba).getHexString()}` : "#888" };
      })
      .filter((c) => c.moved);
    return { tip, cubes };
  }, [track, tcp, bodies]);

  useFrame((state, dt) => {
    const c = clock.current;
    const sc = scratch.current;
    if (!c) return;
    const { i, alpha } = frameAt(track.clock, c.t, hold);
    if (i < 0) return;
    const { pose, q, w } = sc;
    for (let k = 0; k < bodies.length; k++) {
      const grp = groups.current[k];
      const b = bodyIndex[k];
      if (!grp || b < 0) continue;
      samplePose(track, i, alpha, b, pose);
      grp.position.set(pose[0], pose[1], pose[2]);
      grp.quaternion.set(pose[4], pose[5], pose[6], pose[3]);
      if (track.bodies[b] === "gripper") {
        q[0] = pose[3]; q[1] = pose[4]; q[2] = pose[5]; q[3] = pose[6];
        if (tcp) rotate(q, tcp, w);
        else w.fill(0);
        sc.tip.set(pose[0] + w[0], pose[2] + w[2], -(pose[1] + w[1]));
      }
    }
    const shown = Math.max(0, i + (alpha > 0 ? 1 : 0));
    if (tipLine.current) tipLine.current.geometry.instanceCount = shown;
    for (const l of cubeLines.current) if (l) l.geometry.instanceCount = shown;
    if (ring.current) {
      const s = 1 + 0.18 * Math.sin(state.clock.elapsedTime * 4);
      ring.current.scale.set(s, s, 1);
    }

    for (let k = 0; k < anchors.length; k++) {
      const v = projected.current.copy(anchors[k]).project(state.camera);
      placeLabel(k, ((v.x + 1) / 2) * state.size.width, ((1 - v.y) / 2) * state.size.height, v.z < 1);
    }

    // camera: animated preset transitions; "follow" then keeps the user's orbit offset while the fingertip moves
    const controls = state.controls as unknown as Controls | null;
    if (!controls) return;
    const cam = state.camera;
    if (sc.view !== view || (view !== "follow" && sc.presets !== presets)) {
      const first = sc.view === null;
      sc.view = view;
      sc.presets = presets;
      const toPos = new THREE.Vector3(), toTarget = new THREE.Vector3();
      if (view !== "follow") {
        toPos.copy(toThree(presets[view].pos));
        toTarget.copy(toThree(presets[view].target));
      }
      // the first framing snaps (no fly-in from the fallback); later changes animate
      sc.anim = { t: first ? 1 : 0, fromPos: cam.position.clone(), fromTarget: controls.target.clone(), toPos, toTarget };
    }
    const a = sc.anim;
    if (a) {
      a.t = Math.min(a.t + dt / 0.7, 1);
      const e = 1 - (1 - a.t) ** 3;
      if (view === "follow") {
        a.toTarget.copy(sc.tip);
        a.toPos.copy(sc.tip).add(FOLLOW);
      }
      cam.position.lerpVectors(a.fromPos, a.toPos, e);
      controls.target.lerpVectors(a.fromTarget, a.toTarget, e);
      if (a.t >= 1) sc.anim = null;
      else state.invalidate(); // keep a demand-driven canvas rendering until the move settles
    } else if (view === "follow") {
      sc.delta.subVectors(sc.tip, sc.lastTip);
      cam.position.add(sc.delta);
      controls.target.add(sc.delta);
    }
    sc.lastTip.copy(sc.tip);
    controls.update();
  });

  const bad = dark ? "#f0644d" : "#e5533d";
  const accent = dark ? "#3cc3cf" : "#0b8794";
  const diverged = ghosts.filter((g) => g.truth && g.kind === "diverged");

  return (
    <group rotation={[-Math.PI / 2, 0, 0]}>
      {bodies.map((b, k) =>
        b.name === "world" ? null : (
          <group key={b.name} ref={(el) => { groups.current[k] = el; }}>
            {b.parts.map((p, j) => (
              <mesh key={j} geometry={p.geometry} material={materials[k][j]} castShadow />
            ))}
          </group>
        ),
      )}

      {trails.tip.length > 1 && (
        <Line ref={tipLine as never} points={trails.tip} color={accent} lineWidth={2.2} transparent opacity={0.9} />
      )}
      {trails.cubes.map((c, k) => (
        <Line key={c.name} ref={((el: unknown) => { cubeLines.current[k] = el as never; }) as never} points={c.pts}
          color={c.colour} lineWidth={1.6} transparent opacity={0.65} dashed dashSize={0.006} gapSize={0.004} />
      ))}

      {ghosts.map((g) => (
        <group key={g.name}>
          <mesh position={g.believed}>
            <boxGeometry args={[CUBE, CUBE, CUBE]} />
            <meshBasicMaterial color={g.colour} transparent opacity={0.22} depthWrite={false} />
            <Edges color={g.kind === "diverged" ? bad : accent} />
          </mesh>
          {g.truth && (
            <Line points={[g.believed, g.truth]} color={g.kind === "diverged" ? bad : accent} lineWidth={1.4} dashed
              dashSize={0.005} gapSize={0.004} />
          )}
        </group>
      ))}
      {diverged[0]?.truth && (
        <mesh ref={ring} position={[diverged[0].truth[0], diverged[0].truth[1], 0.0008]}>
          <ringGeometry args={[0.022, 0.025, 48]} />
          <meshBasicMaterial color={bad} transparent opacity={0.9} />
        </mesh>
      )}
    </group>
  );
}

/** frameloop="demand" driver: invalidate while the shared clock plays or jumps, and while a camera move settles. */
function DemandDriver({ clock, view }: { clock: RefObject<PlaybackClock>; view: CameraView }) {
  const invalidate = useThree((s) => s.invalidate);
  const settleUntil = useRef(0);
  useEffect(() => {
    settleUntil.current = performance.now() + 1200; // the preset transition takes 0.7 s
  }, [view]);
  useEffect(() => {
    let raf = 0;
    let lastT = Number.NaN;
    const tick = (now: number) => {
      const c = clock.current;
      if (c && (c.playing || c.t !== lastT || now < settleUntil.current || view === "follow")) {
        lastT = c.t;
        invalidate();
      }
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [clock, invalidate, view]);
  return null;
}

function Stage({ dark, lite = false }: { dark: boolean; lite?: boolean }) {
  return (
    <>
      <ambientLight intensity={dark ? 0.35 : 0.5} />
      <directionalLight position={[0.8, 1.4, 0.6]} intensity={dark ? 1.4 : 1.7} />
      <Environment resolution={lite ? 128 : 256} frames={1}>
        <Lightformer form="rect" intensity={2.2} position={[0, 2, 0]} rotation-x={Math.PI / 2} scale={[3, 3, 1]} />
        <Lightformer form="rect" intensity={1.4} position={[2, 0.8, 1]} rotation-y={-Math.PI / 2.5} scale={[2, 1, 1]} />
        <Lightformer form="rect" intensity={0.9} position={[-2, 0.6, -1]} rotation-y={Math.PI / 2.5} scale={[2, 1, 1]} />
        <Lightformer form="ring" intensity={0.6} position={[0, 0.5, -2]} scale={1.2} color={dark ? "#3cc3cf" : "#bfeff3"} />
      </Environment>
      <Grid position={[0.12, 0, -0.06]} args={[2.4, 2.4]} cellSize={0.05} sectionSize={0.25} cellThickness={0.6}
        sectionThickness={1} cellColor={dark ? "#1f2624" : "#d9dedc"} sectionColor={dark ? "#2c3634" : "#c6cdca"}
        fadeDistance={1.6} fadeStrength={2.5} infiniteGrid />
      <ContactShadows position={[0.12, 0.0004, -0.06]} scale={1.1} resolution={lite ? 512 : 1024} far={0.45} blur={2.4}
        opacity={dark ? 0.7 : 0.42} color={dark ? "#000000" : "#1a2220"} />
    </>
  );
}

/** Long text on canvases at least 28rem wide, the short form (or nothing) below. */
function wide(long: string, short: string | null) {
  return (
    <>
      <span className="@max-md:hidden">{long}</span>
      {short && <span className="@md:hidden">{short}</span>}
    </>
  );
}

/** The canvas, loaded with next/dynamic (ssr: false) by the replay. */
export default function Scene3D(props: Props) {
  const [bodies, setBodies] = useState<BuiltBody[] | null>(null);
  const labels = useRef<(HTMLDivElement | null)[]>([]);
  const { onError, ghosts } = props;
  const placeLabel = useCallback((k: number, x: number, y: number, visible: boolean) => {
    const el = labels.current[k];
    if (!el) return;
    el.style.transform = `translate(${x.toFixed(1)}px, ${y.toFixed(1)}px) translate(-50%, -100%)`;
    el.style.opacity = visible ? "1" : "0";
  }, []);
  useEffect(() => {
    let live = true;
    loadModel(props.track.scene)
      .then((b) => live && setBodies(b))
      .catch((e: Error) => live && onError?.(e.message));
    return () => {
      live = false;
    };
  }, [onError, props.track.scene]);

  return (
    <div className="@container relative size-full">
      <Canvas
        dpr={props.dpr ?? (props.lite ? [1, 1.5] : [1, 2])}
        frameloop={props.lite ? "demand" : "always"}
        gl={{ antialias: true, alpha: true, powerPreference: "high-performance" }}
        camera={{ fov: 30, near: 0.01, far: 20, position: toThree(PRESETS.overview.pos).toArray() }}
        onCreated={({ gl }) => {
          gl.toneMapping = THREE.ACESFilmicToneMapping;
          gl.toneMappingExposure = props.dark ? 1.05 : 1.0;
        }}
      >
        <OrbitControls makeDefault target={toThree(TARGET).toArray()} enableDamping dampingFactor={0.12}
          minDistance={0.12} maxDistance={3} maxPolarAngle={Math.PI / 2 - 0.04} />
        <Stage dark={props.dark} lite={props.lite} />
        {props.lite && <DemandDriver clock={props.clock} view={props.view} />}
        {bodies && <Rig {...props} bodies={bodies} placeLabel={placeLabel} />}
      </Canvas>
      {bodies && ghosts.map((g, k) => (
        <div key={g.name} ref={(el) => { labels.current[k] = el; }} style={{ transform: "translate(-9999px, 0)" }}
          className={`pointer-events-none absolute top-0 left-0 rounded-md border bg-panel/95 px-1.5 py-0.5 font-mono text-[10.5px] whitespace-nowrap text-fg shadow-sm backdrop-blur @max-md:text-[9.5px] ${
            g.kind === "diverged" ? "border-bad/50" : "border-accent/50"}`}>
          {/* small canvases (race lanes, phones) get the short form */}
          {g.kind === "diverged" ? (
            <><span className="text-bad">{wide("agent believes", "believed")}</span>{wide(` · ${g.inTray ? "in tray" : "here"}`, null)} · {wide("seen step", "step")} {g.seenAt ?? "—"}</>
          ) : (
            <><span className="text-accent">{wide("believed until this read", "was believed")}</span> · {wide("seen step", "step")} {g.seenAt ?? "—"}</>
          )}
        </div>
      ))}
      {!bodies && (
        <div className="pointer-events-none absolute inset-0 grid place-items-center">
          <span className="flex items-center gap-2 text-xs text-muted">
            <span className="live-dot size-1.5 rounded-full bg-accent" /> Loading robot model…
          </span>
        </div>
      )}
    </div>
  );
}
