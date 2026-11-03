# Multi-arm plan: two SO-101 arms, collaboration scenarios, coordination harnesses

The single-arm scenes are too easy to tell the strong harnesses apart: verify, hierarchical and world_model all
reach 85–95% on kitting-hard and clutter. A second arm makes coordination the problem: reach splits the work,
the shared zone has to be taken in turns, some tasks need both arms at once. Every number below comes from a
probe; scenarios that the probes ruled out are listed at the end.

## The cell (measured 2026-11-03)

```
        y
        ▲            A only            shared lens         B only
   0.35 ┤  ·  ·  ·  ·  ·  ·  ·  ·  ·  ·  ·  ·  ·  ·  ·  ·  ·  ·  ·  ·  ·
        │       ┌──────┐                ╭───╮                ┌──────┐
        │       │items │              ╭─┤ 13├─╮              │ tote │
     0  ┤  [A]──┤  A   │              │ │spots│ │            │  B   ├──[B]
        │       └──────┘              ╰─┤     ├─╯            └──────┘
        │                                ╰───╯
  −0.35 ┤
        └──┬──────────┬──────────┬──────────┬──────────┬──────────┬──▶ x
           0        0.11       0.22       0.33       0.44       0.55
```

- Arm A at (0, 0) facing +x; arm B at (0.55, 0) facing −x (yaw π). Both from `so101.xml` via MJCF `<attach>`
  with prefixes `a_` / `b_`; `<attach>` drops the child's `<option>`, so the scene restates it.
- One arm reaches a ring 0.12–0.35 m, ±102° (IK residual ≤ 4 mm at z 0.014 and 0.084). Each arm alone:
  ~1230 cm². Shared lens: 428 cm², widest at x 0.27–0.28 (|y| ≤ 0.19), |y| ≤ 0.08 at x 0.21 and 0.34.
  Highest top-down tip: 0.142 m.
- Staging spots: 13 cube spots in the lens at 6 cm spacing: 13 / 13 delivered, neighbours moved 0 mm
  (5 cm spacing: neighbours touched at 8 / 18; 4 cm: 5 / 28 picks blocked, neighbours pushed up to 58 mm).
- Camera: one top camera at (0.275, 0, 0.9), fovy 60, 640 × 480: covers both rings at z 0 and 0.12; colour
  detection 20 / 20, mean error 0.3–0.8 mm (true positions; noise and calibration error not yet probed).
- Timing: pick 4.7 sim s, place 4.6, park 1.5. Two arms with the contact monitor: 15 ms wall per sim second.

### Rules the probes forced

| Rule | Evidence |
|---|---|
| An idle arm parks upright (`LOOK_Q`), not at `HOME_Q` | handover with the partner at home: A's place 15 / 20 (5 blocked), arm–arm contact 8 / 20 up to 27 N; parked at `LOOK_Q`: 20 / 20 every stage, no contact |
| Two arms in the lens at once keep ≥ 8 cm apart and never cross the midline | facing: 4–5 cm both stall 10 / 10, 6 cm 10 / 10 grasped but contact in every run; ≥ 8 cm clean. Crossing: fails at every separation, 55–336 N |
| Don't swing both arms down from `LOOK_Q` into the lens together | facing, both from `LOOK_Q`: contact 10 / 10 even at 14 cm (up to 207 N): both sweep the air over the middle |
| A contact monitor between the arms, in truth | collisions up to 207 N with no stall: the tracking check only sees a joint still behind at the end of a move |
| Stacking hover = min(stack top + 0.094, 0.138) | fixed 0.082 hover: level 4 fails 10 / 10 (the carried cube sweeps the stack); adaptive: 2–5 cubes 10 / 10, lean ≤ 1.1° |

### Time: a lockstep clock

A skill takes ~5 sim seconds and a few milliseconds of wall time; an LLM call takes seconds. If physics simply ran
whenever a call arrived, the two arms would never move at the same time and "parallel" would mean nothing. So:

- Skills become step generators; a scheduler steps physics once per tick and advances every running skill.
- The clock advances only while no agent is deciding: an agent is deciding from the moment all its calls have
  returned until its next call (or an explicit `wait`). Thinking costs no sim time; two skills issued at the same
  sim time move together.
- The episode log records each call's start step, so replay stays exact; makespan (sim seconds to done) becomes a
  metric next to success and tokens.
- Single-arm scenes are the degenerate case and must replay their old logs unchanged.

## Scenarios

Shared: items as in clutter (24 mm cubes, can, soap that cannot be lifted, tall box, cup), the camera above, the
existing disturbances (co-worker, delayed slip, an item hidden under the cup, an infeasible item) can be layered on.

### 1. Relay (`relay`, `relay_slip`)

- Scene: red, green, blue cubes in A's region (x 0.12–0.20, |y| 0.10–0.28); the 14 cm tote in B's region
  (centre (0.44, ±0.18)); nothing in the lens.
- Order: "pack the red, green and blue cubes into the tote".
- Why both arms: no arm reaches both the items and the tote (handover via the table: 20 / 20 per stage).
- What separates harnesses: pipelining (A stages the next while B packs), not filling staging spots that B still
  needs, makespan. `relay_slip`: the staged cube slides 4 cm after A reports success (delayed slip) — B must look
  before it picks (partner-failure recovery, PARTNR's weak point).

### 2. Tower (`tower`)

- Scene: red and green cubes on A's side, blue and yellow on B's side.
- Order: "build a tower at the centre: red at the bottom, then blue, green, yellow".
- Why both arms: the colours alternate between arms; strict turn-taking.
- What separates harnesses: ordering, waiting, checking the stack before adding (2–5 cubes stack 10 / 10 with the
  adaptive hover), recovering a toppled stack. Scoring: z order of the four cubes, all within 1.5 cm of the centre
  line.

### 3. Drawer (`drawer`, `drawer_hidden`)

- Scene: a spring drawer in the lens (cabinet at (0.28, 0.03), slide 0–8 cm, k 60–120 N/m) opening toward +y,
  B parked at `LOOK_Q` at the start; a blue cube inside, 3.5–5 cm behind the front wall; the tote in B's region. The cabinet top hides the cube from the
  camera until the drawer is open (`drawer_hidden`; in `drawer` the order says where the cube is).
- Order: "the blue cube is in the drawer; pack it" (or, hidden: "pack the blue cube").
- Why both arms: one arm alone always fails — released, the drawer is shut within 0.5 s, so one arm must hold the
  post while the other picks. Probe: two arms 2 / 2 layouts × both spring rates; A releasing before B has closed its jaw traps the
  cube in 3 of 4 timings.
- What separates harnesses: holding across turns, releasing at the right time, searching the drawer when the cube
  is nowhere on the table.
- New skills: `grip_handle(arm, name)` (aim 7.5 mm past the post, relax onto the stopped pose), `pull(arm, dx, dy)`
  (straight-line waypoints), `release(arm)` (open and lift above the post).

### 4. Two orders, one table (`two_orders`, `two_orders_split_view`)

- Scene: two totes, one in each private region; eight items spread over A's region, the lens and B's region, plus
  distractors (box, cup).
- Order: tote A gets red, blue and the can; tote B gets green, yellow and the soap (the soap is infeasible: report
  it).
- Why both arms: some items lie in the other arm's region (cross-deliveries via the lens), both arms work at once.
- What separates harnesses: allocation, keeping both arms busy (makespan), avoiding each other in the lens,
  reporting the infeasible item once. `_split_view`: each arm's agent sees only its half of the camera image; the
  lens is visible to both — tests whether agents tell each other what they see (decentralised harnesses only).

### 5. Contested tray (`contested`)

- Scene: the 8 cm tray in the middle of the lens; three items in each private region.
- Order: "put all six items in the tray".
- Why both arms: each arm only reaches its own items; both must reach into the lens to place.
- What separates harnesses: mutual exclusion over the lens (two places at once: arms 6 cm apart or less → contact
  or stall in every probe run), tray slots shared between arms.

## Coordination harnesses

From the research (RoCo 2307.04738, HMAS-2 2309.15943, RoboFactory 2503.16408, DAG-Plan 2406.09953,
LLM+MAP 2503.17309, CoELA 2307.02485, PARTNR 2411.00081):

| Harness | Loop | Published evidence |
|---|---|---|
| `central` | one LLM with tools for both arms; parallel tool calls in one turn run concurrently | cheapest in tokens (HMAS); RoCo's central oracle won dense packing |
| `central_critique` | central plan; each arm's LLM checks its share (reach, holding state) before execution; state–action history, not transcripts | HMAS-2: best success in every task (Warehouse 62.5% vs 15% central vs 0% decentralised) |
| `dialog` | one LLM per arm, a message board, a plan only after both have spoken (RoCo) | can match central (RoCo Sort Cubes 0.93), loses on packing; loops and costs most (HMAS); messages add little (CoELA) |
| `dag` | the LLM writes a dependency graph (nodes say which arm, or both); code dispatches ready nodes to free arms, checks reach and the lens | DAG-Plan 74% vs 26% linear at ~2k tokens; LLM+MAP 96–100% vs 0–13%; the two-arm form of `world_model` |

Expectations to test, not assume: `dag` best on relay, tower and contested; `dialog` worst on contested;
`dialog` the only one that can use split view.

## Build order

1. Multi-arm sim: arms as objects (prefix, base pose, IK in the arm frame), skills as step generators, lockstep
   scheduler, arm–arm contact monitor, `LOOK_Q` parking. Gate: all existing tests pass and old episode logs replay.
2. In parallel after 1:
   - `cell.xml` (+ drawer), scenarios 1–5 and their checks, makespan metric;
   - MCP tools with an `arm` argument, call start steps in the episode log, replay;
   - web: two arms in the 3D replay, one timeline lane per arm.
3. Harnesses `central`, `central_critique`, `dialog`, `dag`, with scripted-model tests.
4. Eval: 5 scenarios × 4 harnesses × fresh seeds, paired against `central`.

## Ruled out by the probes

- **Bimanual carry of a heavy bar.** Two arms carry a 24 cm bar at 0.05–2.2 kg (jaw angle fixed square to the
  bar), but one arm gripping the centre lifts up to 1.1 kg, so the task only needs two arms at 1.2–2.2 kg — far
  beyond a real SO-101. A late start of 0.1–0.5 s still succeeds, so timing would not separate harnesses.
- **Mirror-image drawer (opening toward −y).** The wrist camera mounts collide; B's descent is blocked.

Probe scripts (to move into `scripts/` with the build): two-arm model and lockstep loop, handover, staging,
stacking, simultaneous work, clearance, camera, timing, drawer, bar.
