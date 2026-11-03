"""The 3D replay draws what the export says, at the poses the episode log records."""

from __future__ import annotations

import numpy as np
import pytest

from robomcp.eval.scene_export import export
from robomcp.robot.sim import TabletopSim


@pytest.mark.parametrize("scene", ["tabletop", "kitting"])
def test_export_covers_every_logged_body_and_the_mesh_blob_is_consistent(tmp_path, scene):
    manifest = export(tmp_path, scene)
    names = [b["name"] for b in manifest["bodies"]]
    assert names[0] == "world" and names[1:] == TabletopSim(scene=scene).pose_bodies
    blob = (tmp_path / "meshes.bin").read_bytes()
    assert len(blob) == sum(12 * m["vertices"] + 12 * m["faces"] for m in manifest["meshes"])
    for m in manifest["meshes"]:
        faces = np.frombuffer(blob, "<u4", 3 * m["faces"], m["offset"] + 12 * m["vertices"])
        assert faces.max() < m["vertices"]  # face indices are local to their mesh
    drawn = {b["name"] for b in manifest["bodies"] if b["geoms"]}
    assert {"red_cube", "tray", "gripper", "moving_jaw_so101_v1"} <= drawn
