"""Reading what the agent gets back: model replies and tool results as JSON, the scene inside a tool result, and
facts code computes from observations (never from ground truth).

These were private helpers that the harness, the architectures, the two-arm coordination and memory imported from
each other (`from robomcp.agent.harness import _json` inside functions, to dodge a circular import).
"""

from __future__ import annotations

import json


def parse_json_strict(text: str) -> dict:
    """The first JSON object in a model reply (models sometimes wrap it in ``` fences); {} if there is none.
    Raises json.JSONDecodeError on a malformed one."""
    start, end = text.find("{"), text.rfind("}")
    return json.loads(text[start : end + 1]) if start >= 0 < end else {}


def parse_json(text: object) -> dict:
    """The first JSON object in a model reply or a tool result; {} for anything that does not parse."""
    if not isinstance(text, str):
        return {}
    try:
        out = parse_json_strict(text)
    except json.JSONDecodeError:
        return {}
    return out if isinstance(out, dict) else {}


def scene_of(out: str) -> dict | None:
    """The scene in a tool result (get_scene returns it bare, motion tools under "scene"); None if there is none."""
    d = parse_json(out)
    scene = d.get("scene", d)
    return scene if isinstance(scene, dict) and "objects" in scene else None


def brief(scene: dict) -> str:
    """One line per object: what an executor needs, without the full JSON."""
    rows = [f"{o['name']}: {'箱中' if o['in_tray'] else '被夹着' if o.get('lifted') else '桌上'} "
            f"({o['position'][0]:.3f}, {o['position'][1]:.3f})" for o in scene["objects"]]
    held = scene.get("gripper", {}).get("holding")
    return "；".join(rows) + f"；夹爪{'夹着东西' if held else '空'}"


def trays_in(scene: dict) -> dict[str, dict]:
    """Trays and totes by name: several are `trays`, a single one is `tray`."""
    return scene.get("trays") or ({"tray": scene["tray"]} if scene.get("tray") else {})


UPRIGHT_DROP_M = 0.01  # observed centre this much below where it was first seen: knocked over (a 7 cm box: 4 cm)


def unmet(expect: dict, scene: dict | None, first: dict | None = None) -> list[str]:
    """Postconditions the observation does not satisfy. `upright` compares each object's observed height with the
    first observation (`first`): perception does not report orientation, but a box on its side sits lower."""
    if scene is None:
        return ["scene read failed"]
    in_tray = {o["name"] for o in scene["objects"] if o["in_tray"]}
    visible = {o["name"] for o in scene["objects"]}
    out = [f"{n} not in the tray" + (" (not visible to the camera)" if n not in visible else "")
           for n in expect.get("in_tray", []) if n not in in_tray]
    out += [f"{n} still in the tray" for n in expect.get("not_in_tray", []) if n in in_tray]
    z0 = {o["name"]: o["position"][2] for o in (first or {}).get("objects", [])}
    z = {o["name"]: o["position"][2] for o in scene["objects"]}
    # Not for packed items: the tote's walls hide part of a can, and its estimated height drops 12 mm in there.
    out += [f"{n} knocked over" for n in expect.get("upright", [])
            if n in z and n in z0 and n not in in_tray and z[n] < z0[n] - UPRIGHT_DROP_M]
    return out
