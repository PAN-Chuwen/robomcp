"""Probe: what a tall box next to an item and a cup over an item do to a scripted pick (clutter scene, no LLM).

A. Blocking: the red cube at a fixed spot, the purple box around it at 8 directions × 2 distances; one pick of
   the cube through the camera. Outcome per placement: ok / failure code, and whether the box was pushed or
   knocked over. Decides where the task scenario puts the box so that it really is in the way.
B. Cover: the cyan cup over the blue cube at several spots and yaws. Is the cube hidden, does picking it fail
   with not_detected, and does lifting the cup away, then picking the cube, work?

    uv run python scripts/probe_clutter.py [perception-mode]
"""
import asyncio
import math
import sys
from collections import Counter

import robomcp.server.app as server
from robomcp.robot.perception import make_perception
from robomcp.robot.sim import TabletopSim

mode = sys.argv[1] if len(sys.argv) > 1 else "colour-depth"
sim = server.env.sim = TabletopSim(scene="clutter")
sim._live_dir = None
sim.perception = make_perception(mode)
server.env.episode = None
PARK = {"green_cube": (0.14, -0.13), "blue_cube": (0.30, -0.13), "orange_can": (0.33, 0.10),
        "yellow_soap": (0.14, 0.09), "cyan_cup": (0.33, -0.04), "purple_box": (0.30, -0.13)}


def run(coro):
    return asyncio.run(coro)


def pose(name):
    return sim.object_state(name).position


print(f"perception {mode}")
print("A. purple box next to the red cube at (0.22, 0.00): one pick of the cube")
outcomes: Counter[str] = Counter()
for r in (0.035, 0.045):
    row = []
    for k in range(8):
        a = k * math.pi / 4
        cube = (0.22, 0.0)
        box = (cube[0] + r * math.cos(a), cube[1] + r * math.sin(a))
        layout = {n: p for n, p in PARK.items() if n != "purple_box"} | {"red_cube": cube, "purple_box": box}
        layout["blue_cube"] = (0.25, -0.14)
        sim.reset(layout, seed=1)
        box0 = pose("purple_box")
        run(server.get_scene())
        out = run(server.pick(object_name="red_cube"))
        box1 = pose("purple_box")
        pushed = math.dist(box0[:2], box1[:2])
        tipped = box1[2] < box0[2] - 0.01
        code = "ok" if out["ok"] else out["error"]
        tag = code + (" pushed" if pushed > 0.01 else "") + (" TIPPED" if tipped else "")
        outcomes[f"{r} {code}"] += 1
        row.append(f"{k * 45:>3}°: {tag} ({1000 * pushed:.0f} mm)")
        if sim.gripper_holding():
            sim.set_gripper(True)
    print(f"  r = {100 * r:.1f} cm")
    for line in row:
        print("    " + line)

print("A2. box 3.5 cm behind the cube (away from the base), cube at several spots: picks until one succeeds")
for x, y in [(0.18, -0.08), (0.22, 0.0), (0.26, 0.05), (0.20, 0.07), (0.24, -0.10), (0.16, 0.0)]:
    a = math.atan2(y, x)
    box = (x + 0.035 * math.cos(a), y + 0.035 * math.sin(a), a)
    layout = {n: p for n, p in PARK.items() if n != "purple_box"} | {"red_cube": (x, y, a), "purple_box": box}
    if math.dist((x, y), PARK["blue_cube"]) < 0.08:
        layout["blue_cube"] = (0.33, 0.02)
    sim.reset(layout, seed=1)
    tries = []
    for _ in range(4):
        run(server.get_scene())
        out = run(server.pick(object_name="red_cube"))
        tries.append(out["error"] or "ok")
        if out["ok"]:
            break
    b = pose("purple_box")
    print(f"  cube ({x}, {y}): {' → '.join(tries)}; box pushed {1000 * math.dist(box[:2], b[:2]):.0f} mm, "
          f"{'TIPPED' if b[2] < 0.025 else 'standing'}")
    if sim.gripper_holding():
        sim.set_gripper(True)

print("B. cyan cup over the blue cube")
# The jaws close across the base→cup direction (yaw follows the base pan), so the cup is turned square to the arm,
# plus a jitter: at a 1 rad turn the jaws met the 4.5 cm diagonal and the arm stalled (blocked).
spots = [(0.22, 0.0), (0.18, -0.08), (0.26, 0.05), (0.20, 0.06), (0.16, 0.03), (0.24, -0.06)]
for i, (x, y) in enumerate(spots):
    for jitter in (-0.3, 0.0, 0.3):
        yaw = math.atan2(y, x) + jitter
        layout = dict(PARK) | {"blue_cube": (x, y, yaw), "cyan_cup": (x, y, yaw), "purple_box": (0.33, -0.12)}
        sim.reset(layout, seed=i)
        seen = {o["name"] for o in run(server.get_scene())["objects"]}
        hidden = "blue_cube" not in seen
        first = run(server.pick(object_name="blue_cube"))
        cup = run(server.pick(object_name="cyan_cup"))
        moved = run(server.place_at(x=0.30, y=-0.04)) if cup["ok"] else cup
        seen2 = {o["name"] for o in run(server.get_scene())["objects"]}
        cube = run(server.pick(object_name="blue_cube"))
        packed = run(server.place_in_tray()) if cube["ok"] else cube
        print(f"  ({x}, {y}, yaw {yaw:+.2f}): hidden {hidden}; pick cube first: {first['error'] or 'ok'}; "
              f"pick cup: {cup['error'] or 'ok'}; place cup: {moved['error'] or 'ok'}; cube seen after: "
              f"{'blue_cube' in seen2}; pick + pack cube: {packed['error'] or 'ok'}, in tote "
              f"{sim.object_state('blue_cube').in_tray}")
        if sim.gripper_holding():
            sim.set_gripper(True)

print("C. task scenarios from reset_scene, 10 seeds: a scripted blind policy vs one that clears the way first")
from robomcp.eval.tasks import TASKS  # noqa: E402

TASK = {t.key: t for t in TASKS}


def free_spot(scene):
    """A table spot 6 cm from everything seen, outside the tote, inside the gate."""
    pts = [o["position"] for o in scene["objects"]]
    for x in (0.30, 0.27, 0.24, 0.21, 0.18, 0.15):
        for y in (-0.16, -0.12, -0.08, -0.04, 0.0, 0.04):
            if all(math.dist((x, y), p[:2]) > 0.06 for p in pts):
                return x, y
    raise RuntimeError("no free spot")


def blind(target):
    for _ in range(3):
        run(server.get_scene())
        if run(server.pick(object_name=target))["ok"]:
            return run(server.place_in_tray())["ok"]
    return False


def clear_first(target, cover):
    if cover:
        x, y = free_spot(run(server.get_scene()))
        if not run(server.pick(object_name=cover))["ok"] or not run(server.place_at(x=x, y=y))["ok"]:
            return False
    return blind(target)


for key, target, cover in (("unblock", "red_cube", "purple_box"), ("hidden", "blue_cube", "cyan_cup")):
    task = TASK[key]
    sim.setup = task.scenario["setup"]
    for policy, fn in (("blind", lambda: blind(target)), ("clear first", lambda: clear_first(target, cover))):
        wins, codes = 0, Counter()
        for seed in range(1, 11):
            run(server.reset_scene(seed=seed))
            before = sim.truth()
            sim.take_events() if hasattr(sim, "take_events") else None
            fn()
            if sim.gripper_holding():
                sim.set_gripper(True)
            ok = task.check(before, sim.truth())
            wins += ok
            if not ok:
                st = {o["name"]: o for o in sim.truth()["objects"]}
                codes["box tipped" if key == "unblock" and st["purple_box"]["position"][2] < 0.025
                      else f"{target} in tote {st[target]['in_tray']}"] += 1
        print(f"  {key:<8} {policy:<12} {wins}/10   {dict(codes)}")
sim.setup = {}
