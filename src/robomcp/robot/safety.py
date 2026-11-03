"""Deterministic safety gate between an agent's command and its execution.

Only commands that carry free coordinates are checked (move_to, place_at, pull); named motions compute their own
targets (place_on, weigh, grip_handle, release, rake aim at objects and fixtures, not at numbers the agent gives). The rules are geometric and need no perception, so the gate cannot be fooled by a wrong scene
estimate. A blocked command is not executed and is reported with `blocked: true`, so evals can count it.

Coordinates are world coordinates; the rules hold in the frame of the arm that would move (its base position and
heading). A single-arm scene's arm sits at the origin facing +x, so there world and arm frame coincide.
"""

from __future__ import annotations

import math

# Box the gripper tip may be sent to (metres, the arm's base frame); the table surface is z = 0.
WORKSPACE = {"x": (0.05, 0.33), "y": (-0.25, 0.28), "z": (0.005, 0.25)}
GATED_TOOLS = frozenset({"move_to", "place_at", "pull"})  # the commands that carry free coordinates
BASE_KEEPOUT_M = 0.10  # horizontal radius around the arm's base: targets inside it fold the arm into itself
# pull(dx, dy) is a displacement of a gripped drawer handle, not a point: the same in every arm's frame. The cell's
# drawers travel 8 cm; a longer pull drags the arm against the end stop or the cabinet (or, mistyped as a
# position, sends it across the table while it grips a fixed handle).
PULL_MAX_M = 0.10


def check(tool: str, args: dict, base: tuple[float, float] = (0.0, 0.0), yaw: float = 0.0,
          arm: str | None = None) -> str | None:
    """Reason the command is unsafe for the arm whose base is at `base` (world x, y) heading `yaw` (rad), or None
    if it may run. `arm` names it in the reason."""
    if tool not in GATED_TOOLS:
        return None
    if tool == "pull":
        return _check_pull(args)
    moved = base[0] != 0.0 or base[1] != 0.0 or yaw != 0.0
    for axis, (lo, hi) in WORKSPACE.items():
        if axis not in args:
            continue
        v = args[axis]
        if not isinstance(v, (int, float)) or not math.isfinite(v):
            return f"{axis}={v!r} is not a finite number"
        if not moved and not lo <= v <= hi:
            return f"{axis}={v} m is outside the workspace [{lo}, {hi}] m"
    local = dict(args)
    if moved and "x" in args and "y" in args:
        dx, dy = args["x"] - base[0], args["y"] - base[1]
        c, s = math.cos(yaw), math.sin(yaw)
        local["x"], local["y"] = round(c * dx + s * dy, 4), round(-s * dx + c * dy, 4)
    frame = f" in arm {arm}'s frame" if moved and arm else ""
    for axis, (lo, hi) in WORKSPACE.items():
        if axis in local and not lo <= local[axis] <= hi:
            return f"{axis}={local[axis]} m{frame} is outside the workspace [{lo}, {hi}] m"
    if math.hypot(local.get("x", 1.0), local.get("y", 1.0)) < BASE_KEEPOUT_M:
        return f"target is within {BASE_KEEPOUT_M} m of {f'arm {arm}' if moved and arm else 'the arm'}'s base"
    return None


def _check_pull(args: dict) -> str | None:
    d = []
    for axis in ("dx", "dy"):
        v = args.get(axis)
        if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v):
            return f"{axis}={v!r} is not a finite number"
        d.append(float(v))
    if math.hypot(*d) > PULL_MAX_M:
        return f"pull of {math.hypot(*d):.3f} m is longer than {PULL_MAX_M} m (a drawer travels 0.08 m)"
    return None
