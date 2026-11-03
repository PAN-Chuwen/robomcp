"""Export the scene's visual geometry for the browser's 3D replay.

The episode log records world poses of bodies (`pose_bodies`); this writes what to draw for each body:
`scene.json` (bodies → geoms with type, size, local pose, colour, mesh) and `meshes.bin` (float32 vertices
then uint32 faces per mesh). Meshes come from the compiled model, which MuJoCo has already scaled and
re-centred, so geom poses here line up with the logged body poses exactly.

    uv run python -m robomcp.eval.scene_export packages/web/public/model    # one folder per scene: model/<scene>/
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

from robomcp.robot.sim import MODEL_DIR, SCENES

COLLISION_GROUPS = (3, 4)  # so101.xml puts collision-only geoms in groups 3 and 4
GEOM_TYPES = {int(t): name for t, name in (
    (mujoco.mjtGeom.mjGEOM_PLANE, "plane"), (mujoco.mjtGeom.mjGEOM_SPHERE, "sphere"),
    (mujoco.mjtGeom.mjGEOM_CAPSULE, "capsule"), (mujoco.mjtGeom.mjGEOM_CYLINDER, "cylinder"),
    (mujoco.mjtGeom.mjGEOM_BOX, "box"), (mujoco.mjtGeom.mjGEOM_MESH, "mesh"))}


def _r(a) -> list[float]:
    return [round(float(v), 6) for v in a]


def export(out_dir: Path, scene: str = "tabletop") -> dict:
    model = mujoco.MjModel.from_xml_path(str(MODEL_DIR / SCENES[scene]))
    blob, meshes = bytearray(), {}

    def mesh_ref(mesh_id: int) -> int:
        if mesh_id not in meshes:
            va, vn = model.mesh_vertadr[mesh_id], model.mesh_vertnum[mesh_id]
            fa, fn = model.mesh_faceadr[mesh_id], model.mesh_facenum[mesh_id]
            verts = model.mesh_vert[va : va + vn].astype("<f4")
            faces = model.mesh_face[fa : fa + fn].astype("<u4")  # indices are local to the mesh
            meshes[mesh_id] = {"name": model.mesh(mesh_id).name, "offset": len(blob), "vertices": int(vn),
                               "faces": int(fn)}
            blob.extend(verts.tobytes() + faces.tobytes())
        return list(meshes).index(mesh_id)

    bodies = []
    for b in range(model.nbody):
        geoms = []
        for g in np.flatnonzero(model.geom_bodyid == b):
            kind = GEOM_TYPES.get(int(model.geom_type[g]))
            if kind is None or model.geom_group[g] in COLLISION_GROUPS or model.geom_rgba[g][3] == 0:
                continue
            mat = model.geom_matid[g]
            rgba = model.mat_rgba[mat] if mat >= 0 else model.geom_rgba[g]
            geom = {"type": kind, "size": _r(model.geom_size[g]), "pos": _r(model.geom_pos[g]),
                    "quat": _r(model.geom_quat[g]), "rgba": _r(rgba)}
            if kind == "mesh":
                geom["mesh"] = mesh_ref(int(model.geom_dataid[g]))
            geoms.append(geom)
        bodies.append({"name": model.body(b).name, "geoms": geoms,
                       "pos": _r(model.body_pos[b]), "quat": _r(model.body_quat[b])})

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "meshes.bin").write_bytes(bytes(blob))
    manifest = {"bodies": bodies, "meshes": list(meshes.values()),
                "meshes_sha256": hashlib.sha256(blob).hexdigest()[:16], "mujoco": mujoco.__version__}
    (out_dir / "scene.json").write_text(json.dumps(manifest, separators=(",", ":")))
    return manifest


if __name__ == "__main__":
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "out/scene")
    for name in SCENES:
        out = root / name
        m = export(out, name)
        tris = sum(x["faces"] for x in m["meshes"])
        print(f"{out}: {len(m['bodies'])} bodies, {len(m['meshes'])} meshes, {tris} triangles, "
              f"{(out / 'meshes.bin').stat().st_size / 1e6:.1f} MB")
