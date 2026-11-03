"""Probe: natural failure rates in the kitting scene, with no LLM and no injected failures.

A fixed script packs every item through the camera (look → pick → place_in_tray), on seeded cluttered
layouts. Whatever fails here fails from physics and perception alone; counts by failure code.

    uv run python scripts/probe_kitting.py [perception-mode]
"""
import asyncio
import sys
from collections import Counter

import robomcp.server.app as server
from robomcp.robot.perception import make_perception
from robomcp.robot.sim import TabletopSim

mode = sys.argv[1] if len(sys.argv) > 1 else "colour-depth"
sim = server.env.sim = TabletopSim(scene="kitting")
sim._live_dir = None
sim.perception = make_perception(mode)
server.env.episode = None
codes: Counter[str] = Counter()
packed: Counter[str] = Counter()
SEEDS = range(1, 9)
for seed in SEEDS:
    asyncio.run(server.reset_scene(seed=seed))
    for item in ("red_cube", "green_cube", "blue_cube", "orange_can", "yellow_soap"):
        asyncio.run(server.get_scene())
        out = asyncio.run(server.pick(object_name=item))
        if out["ok"]:
            out = asyncio.run(server.place_in_tray())
        codes[f"{item}: {out['error'] or 'ok'}"] += 1
        if sim.gripper_holding():
            sim.set_gripper(True)
    for item in sim.objects:
        packed[item] += sim.object_state(item).in_tray
print(f"perception {mode}, {len(SEEDS)} seeds")
for item in sim.objects:
    print(f"  {item:<12} in tote {packed[item]}/{len(SEEDS)}   " +
          "  ".join(f"{k.split(': ')[1]} {v}" for k, v in sorted(codes.items()) if k.startswith(item)))
