# Scenario plan: obstacles, cloth, and what an arm needs beyond pick-and-place

Random slip made blind retry the optimal strategy (`platform-plan.md`, measured mechanisms), so the eval
cannot reward a harness for reasoning about *why* something failed. Obstacles and cloth supply failures
with a cause the agent can observe and act on. Every step below starts with a probe; the numbers decide
what gets built.

## Measured (2026-10-25)

Probes: `scripts/probe_obstacle.py`, `scripts/probe_cloth.py`; IK residual from a 15 × 15 grid over the
safety-gate box (outside the 10 cm base keep-out).

| Mechanism | Measurement | Consequence |
|---|---|---|
| Unchecked paths | skills interpolate joints between IK endpoints; in the plain scene the moving jaw rubs the tray wall for 153 sim steps during `place_in_tray` | contacts exist today and nobody sees them: not the agent, not the eval |
| Wall 3 cm between cube and tray | no contact | low obstacles are free |
| Wall 6 cm | wrist camera mount scrapes the wall for 201 steps; task still succeeds | a collision that leaves no trace in the outcome; needs a metric |
| Wall ≥ 9 cm | arm blocked on the way to the cube; skill reports `grasp missed` | wrong cause in the error: retrying repeats it exactly; attribution would blame perception |
| IK acceptance | iteration stops at 2 mm but only > 10 mm raises; residual p95 5.0 mm at grasp height, 8.3 mm at hover; 7 / 177 grasp-height and 21 / 119 hover targets exceed the 6 mm grasp budget | silent misses that look like slip or perception error; tighten or report the residual |
| Gate box vs reachable set | 38 / 215 grid points unreachable at 14 mm, 96 / 215 at 80 mm | the hand-set `WORKSPACE` box is not the workspace; derive it from a reachability map |
| Cloth cost | MuJoCo flex cloth (12 cm, 2D, shell elasticity): no cloth 530× real time; 9 × 9 33×; 15 × 15 18×; 21 × 21 11× | 15 × 15 is affordable (a 60 s episode ≈ 3 s compute); log keypoints per step, full mesh at skill boundaries |
| Flat cloth pinch | top-down pinch of a flat corner at tip heights 10 / 6 / 3 / 1 mm: corner lifts ≤ 2 mm, 0 / 4 grasps | the SO-101 jaws cannot pick cloth off a table top-down; choose tasks and grasps that real systems use |
| Cloth grasp signal | not measurable yet (no grasp succeeded); the holding threshold sits 0.1 rad above fully closed, set for a 24 mm cube, and 1 mm of cloth would not stall the jaw that far | expect proprioceptive grasp detection not to transfer; plan fingertip contact |

## Phase A: contacts and causes as facts (prerequisite for both)

1. **Contact monitor** in `TabletopSim`: per skill, arm ↔ non-target contacts (table, tray, obstacles,
   other objects) with step count and peak normal force. Truth gets which body hit what; the observation
   gets what a real arm senses: joint tracking error and stall (`blocked at shoulder_lift, 0.31 rad behind`).
2. **Failure codes** on skill results: `grasp_missed`, `blocked`, `unreachable`, `ik_residual`, `dropped`,
   `gate_blocked`, alongside the message. A stalled approach is `blocked`, not `grasp_missed`.
3. **IK**: refuse above a residual that fits the grasp budget (≤ 4 mm), or return the residual so the
   skill can re-seed from another posture; rerun `probe_grasp.py` afterwards.
4. **Reachability map** (x, y, z grid → reachable, residual) computed once per model hash; the safety gate
   and the scene generator use it instead of the box.
5. **Episode metrics** beyond success: collision steps, peak force, path length, sim time, tokens. Platform
   already stores `metrics` JSON; results and web show them.

Rerun the eval (ideal and delayed slip) after A and report the numbers as they are; contacts in the plain
scene mean some current successes may count as collisions.

## Phase B: obstacles

- **Scene**: fixed walls / boxes and movable obstacles (a cup) added through `MjSpec` (no file edits per
  scene); the scene generator draws layouts from a seed and keeps only feasible ones (reachability map +
  a collision-free path exists, or the task is labelled infeasible on purpose).
- **Motion**: `mink.CollisionAvoidanceLimit` at IK endpoints (in the installed mink); dense collision check
  of the joint path on a scratch `MjData`; when blocked, first a lift-over waypoint, then seeded
  RRT-Connect in the 5-D joint space. Deterministic for replay.
- **Gate**: inflated obstacle volumes and a swept-path check, not only endpoint coordinates.
- **Harness question the eval answers**: skills that plan around fixed obstacles themselves (geometry in
  code) vs an agent that sees obstacles and sequences `move_to` waypoints. Expected: skill-side planning
  wins on walls; the agent earns its place on movable obstacles ("move the cup, then the cube") and on
  infeasible tasks, where the right answer is to stop and say why (new metric: correct refusal).
- **Tasks**: wall between cube and tray (planner must route), cup blocking the only grasp approach
  (must be moved first), wall too tall to pass (infeasible).

## Phase C: cloth

- **Grasp first, by probe**: flat top-down pinch fails, so measure the grasps real systems use before
  writing tasks: (a) press-and-drag (friction under the closed jaw: flatten, slide to target), (b) grasp a
  standing fold (cloth draped over a block), (c) pinch against the table edge. If none work with the
  SO-101 jaws, a contact-activated weld between jaw pads and nearby vertices, documented as a simulation
  aid and fingerprinted.
- **Grasp signal**: touch sensors on the jaw pads; truth from jaw ↔ flex-vertex contacts.
- **State**: truth = all vertices; observation = keypoints (4 corners + centre) through the perception
  seam, with occlusion (corners folded under are not visible), so belief carry-forward matters again.
- **Success is continuous**: coverage (rasterised triangle area on a grid), corner-to-target distance,
  fold quality (paired-corner distance). Platform needs per-task metric declarations, mean + bootstrap CI,
  and a paired test for continuous scores (Wilcoxon signed-rank) next to McNemar.
- **Tasks**: flatten a crumpled cloth (coverage ≥ 90%), cover the red cube, fold in half.
- **Cost and replay**: 15 × 15 mesh; check flex determinism across runs before trusting replay (a
  divergence there is an environment bug, not an agent one).

## Other arm concerns

Each lands in a phase above or becomes its own probe.

| Concern | What to measure | Where it lands |
|---|---|---|
| 5-DOF orientation | top-down only, yaw tied to base pan (`place` compensates); which yaws are reachable per position | elongated objects and cloth folds need wrist roll; generator avoids impossible yaws |
| Causal slip | slip probability vs move speed / acceleration, mass, friction | replace random slip with physics-driven slip so "move slower" or "regrasp" is a learnable fix |
| Perception error | random noise vs systematic bias (camera extrinsic offset); occlusion while hovering (already measured) | perception modes in M4; bias is what a verifier must catch |
| Payload and actuators | position-servo gains vs tracking error under load | placement error budget, stall detection threshold in A |
| Interruption | skills are blocking; no stop mid-motion | cancel / e-stop path through the gate when contact force exceeds a limit |
| Sim-to-real | which perturbations move success most (friction, mass, actuator gain, camera pose) | experiment `Perturbations`; the MCP tool surface stays, so a real SO-101 (LeRobot) backend can sit behind it |
| Reproducibility | same seed + actions → same truth, with flex and multithreading | fingerprint already pins model, code and MuJoCo version; add a determinism check to CI |

## Order

1. Phase A (contacts, failure codes, IK residual, reachability, metrics); eval rerun.
2. Phase B fixed obstacles with skill-side planning; then movable-obstacle and infeasible tasks.
3. Causal slip next to random slip.
4. Phase C probes (drag, fold grasp, edge pinch) → grasp choice → cloth tasks with continuous metrics.

Each step: probe → row in the table above → environment change → tasks → eval with numbers →
`engineering-notes.md` entry.
