# Roadmap: a real use case, perception from cameras, a harness worth comparing

Decided 2026-10-25 after reviewing recent work and measuring the sim. Details for obstacles, cloth and the
contact / IK fixes are in `scenarios-plan.md`; the SaaS platform is in `platform-plan.md`.

## What is wrong today

1. **The failure is fake.** Delayed slip teleports the cube 7 cm off the tray after a successful
   placement (`sim._bounce_out`). Real pick-and-place failures have physical causes: slip during transport
   from acceleration or low friction, off-centre grasps that drag or rotate the object, misaligned placement
   in a narrow destination, collisions, and other people or robots moving things.
2. **The harness comparison is trivial.** bare / verify / plan differ by one extra model call. With a single
   scripted failure, any harness that re-reads the scene wins (verify 100%, bare 53%); nothing rewards
   understanding *why* something failed.
3. **Perception is an oracle.** Skills and the agent read exact coordinates from the simulator.

## What the field does

- **Planner orchestrating skills as tools.** Gemini Robotics-ER 1.5 plans, points at objects, estimates
  success and progress, and calls a VLA or user-defined functions for each step. RoboMCP's MCP skills are
  the same split.
- **Closed loop with diagnosis, not just re-checking.** LERa: describe the scene, explain the error,
  replan (+67% on PyBullet tabletop tasks with injected failures). MALLVi: a Reflector judges each subtask
  and re-runs only the failed one, with a visual memory of the initial scene. ViReSkill: replan from the
  current scene after a failure and store successful plans as skills. SHAPER (VLABench): evolve skills and
  harness around a frozen model.
- **Failure detection as its own capability.** AHA (ICLR 2025): a VLM that detects and explains
  manipulation failures, trained on procedurally perturbed sim demos. RoboFAC: 9,440 failed trajectories,
  failure taxonomy, correction instructions.
- **Benchmarks.** EmbodiedBench: MLLMs do well on high-level tasks, the best scores 28.9% on low-level
  manipulation. VLABench: 100 long-horizon task categories with implicit language. LoHoRavens: closed-loop
  feedback for long-horizon tabletop tasks.
- **Perception.** Open-vocabulary detection / segmentation or VLM pointing in 2D, then depth
  back-projection to 3D.
- **Cloth.** SoftGym, GarmentLab, DaXBench (fold / unfold), RGBench; the sim-to-real gap is largest here.

## Measured: can a camera replace the oracle? (`scripts/probe_depth.py`)

Top camera RGB-D from MuJoCo, mask → back-project → top-face centre, 9 cube placements; grasp budget 6 mm.

| Pipeline | xy error mean / max | Note |
|---|---|---|
| perfect segmentation mask, ideal depth | 1.0 / 4.1 mm | geometry is good enough |
| colour threshold, ideal depth | 2.8 / 14.1 mm | worst case: the green cube sits partly under the arm at its home pose (369 px visible vs 437 moved clear); the colour mask amplifies it (4.1 mm with the perfect mask) |
| colour, 2 mm depth noise | 4.0 / 15.0 mm | |
| colour, noise, extrinsic error 3 mm + 0.5° | 6.5 / 10.9 mm | calibration error alone uses the whole budget |
| colour, gripper hovering over the target | 4.0 / 25.1 mm, 2 / 9 lost | the target is occluded during the approach |

Consequences: perception from cameras works, and its errors are the realistic kind (occlusion,
calibration bias, noise). Observe from a look pose with the arm out of view, and re-detect with a wrist
camera before closing the gripper, as real cells do.

## Decisions

### D1. Use case: tabletop kitting (packing an order into a tote)

A real job at SO-101 scale (e-commerce and parts kitting). Every failure cause above happens naturally,
and orders in plain language give the model real decisions: which items, in what order, what to do when
an item is hidden, missing or unreachable.

- Scene: a tote with walls instead of the open tray; mixed items (cubes, cylinders that roll, a
  low-friction item, a heavy item) in clutter; later a divider (obstacle) and a cloth covering items.
- Orders: "pack two red and one blue", "everything except the cylinder", "the item under the cloth", and
  infeasible orders (item absent or out of reach), where the right answer is to stop and say why.
- Failures come from physics and perception only. Delayed failure becomes physical: a cylinder released
  off-centre rolls, a cube placed on the tote wall tips out, a slippery item slides out during a fast move.
  A co-worker moving an item between agent calls is allowed as an explicit, visible perturbation (a pusher
  body, not a teleport), labelled as such.
- Teleport slip leaves the new suites; the code stays only so the existing experiments can be rerun.

### D2. Perception from cameras; the oracle becomes an upper bound

- Sensors: fixed top RGB-D and a wrist camera (the SO-101 model has a camera mount).
- Perception modes behind the existing `Perception` seam: `oracle` (upper bound), `seg-depth` (perfect
  segmenter: isolates geometric error), `colour-depth` (classical), `vlm-point-depth` (the model points at
  "the small blue cylinder" in the image, depth lifts it to 3D). Sensor model as experiment perturbations:
  depth noise, calibration offset, image resolution.
- Observations become detections: label, position, uncertainty, the step it was seen at, visible
  fraction. Unseen objects are absent, not reported with stale coordinates. Ground truth stays in the
  episode log for scoring, replay and attribution.

### D3. Harness: a design space, not three modes

An agent version becomes a configuration; the platform compares configurations with paired statistics.

| Axis | Options | From |
|---|---|---|
| Perception interface | structured detections · image + pointing · both | Gemini Robotics-ER |
| Verification | none · after each skill · at the end; geometric check · VLM success detector | AHA, ER progress estimation |
| World memory | none · belief with timestamps and confidence + re-observe stale beliefs | belief carry-forward (engineering note 18), MALLVi |
| Recovery | blind retry · diagnose from failure codes + observation, then replan | LERa, MALLVi |
| Planning | none · upfront · upfront with replanning | LoHoRavens, CoPAL |
| Skill memory | off · reuse plans that succeeded | ViReSkill, SHAPER (later) |
| Executor form | tool calls · a program over the skills (`code`) · goal rounds with todo and delegation (`dsh`) | CodeAct, Code-as-Monitor, DeepSeek Harness |
| Model split | one model · strong planner with a cheap executor (`executor_model`) | Plan-and-Act |

With failures that have causes, each axis has something to win: retry fixes random slip, diagnosis fixes
occlusion and misplacement, memory with re-observation catches delayed changes, refusal handles
infeasible orders. The result is an ablation table: reliability gained per component, and its token cost.

## Order

Each step: probe → environment change → tasks → eval with numbers → engineering note.

1. **Facts** (`scenarios-plan.md`, phase A): contact monitor, failure codes, IK residual ≤ 4 mm,
   reachability map, episode metrics.
2. **Perception**: cameras, the four modes, sensor perturbations, detections as observations; default off
   the oracle; rerun the eval to measure what perception alone costs.
3. **Kitting scene and order suite**: tote, mixed items with physical properties, orders; measure failure
   rates per cause with no injection.
4. **Harness axes** and the ablation experiments.
5. **Obstacles** (divider, movable obstacle), then **cloth** as an occluder over items (probe press-drag
   and fold grasps first, `scenarios-plan.md` phase C). Started 2026-11-02 with the `clutter` scene: a movable
   box that blocks the jaw and a rigid cup that hides an item (an occluder before cloth); a scripted blind
   retry scores 0/10 on both, clearing the way first 10/10 (`scripts/probe_clutter.py`).

## Later: more scenarios

After kitting works end to end, scenarios become plug-ins (scene, items, tasks with checks, perturbations,
sensors), so new ones reuse the platform, perception, harness axes and replay. Candidates:

- **Makeup arm**: applying makeup to a face. Contact-rich and safety-critical next to a person: force
  limits, keep-out zones around the eyes, face tracking while the head moves, coverage measured on a
  deformable surface. Not started; noted 2026-10-25.

## References

Gemini Robotics 1.5 (arXiv 2510.03342); LERa (arXiv 2507.05135); MALLVi (arXiv 2602.16898); ViReSkill
(arXiv 2509.24219); SHAPER (arXiv 2608.11350); AHA (ICLR 2025, arXiv 2410.00371); RoboFAC (arXiv 2505.12224);
EmbodiedBench (arXiv 2502.09560); VLABench (ICCV 2025); LoHoRavens (NeurIPS 2023 D&B); CoPAL (arXiv
2310.07263); DaXBench (arXiv 2210.13066); RGBench (arXiv 2511.06434); Reactive Correction of Object
Placement Errors (arXiv 2302.07795).
