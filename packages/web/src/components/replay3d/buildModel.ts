// Turn the exported scene model into merged three.js geometry: one BufferGeometry per (body, material), each geom
// baked at its body-local pose, with creased normals (smooth on curved print surfaces, sharp on edges). Built once
// per page load and cached; bodies are then moved as a whole from the pose track.
import * as THREE from "three";
import { mergeGeometries, toCreasedNormals } from "three/examples/jsm/utils/BufferGeometryUtils.js";
import { type Geom, groupGeoms, type MeshData, meshViews, type SceneModel } from "@/lib/model";

export interface BuiltPart {
  material: string; // materialKey
  rgba: number[];
  geometry: THREE.BufferGeometry;
}

export interface BuiltBody {
  name: string;
  parts: BuiltPart[];
}

function primitive(g: Geom, meshes: MeshData[]): THREE.BufferGeometry | null {
  const [a = 0, b = 0, c = 0] = g.size;
  switch (g.type) {
    case "mesh": {
      const m = g.mesh === undefined ? null : meshes[g.mesh];
      if (!m) return null;
      const geo = new THREE.BufferGeometry();
      geo.setAttribute("position", new THREE.BufferAttribute(m.positions.slice(), 3));
      geo.setIndex(new THREE.BufferAttribute(m.indices.slice(), 1));
      return geo;
    }
    case "box":
      return new THREE.BoxGeometry(2 * a, 2 * b, 2 * c);
    case "sphere":
      return new THREE.SphereGeometry(a, 24, 16);
    case "cylinder": // MuJoCo: radius, half-height along z; three: along y
      return new THREE.CylinderGeometry(a, a, 2 * b, 32).rotateX(Math.PI / 2);
    case "capsule":
      return new THREE.CapsuleGeometry(a, 2 * b, 8, 24).rotateX(Math.PI / 2);
    default:
      return null;
  }
}

const tmpM = new THREE.Matrix4();
const tmpQ = new THREE.Quaternion();
const tmpP = new THREE.Vector3();
const ONE = new THREE.Vector3(1, 1, 1);

export function buildBodies(model: SceneModel, buffer: ArrayBuffer): BuiltBody[] {
  const meshes = meshViews(buffer, model.meshes);
  return model.bodies.map((body) => {
    const parts: BuiltPart[] = [];
    for (const [material, geoms] of groupGeoms(body)) {
      const pieces: THREE.BufferGeometry[] = [];
      for (const g of geoms) {
        const geo = primitive(g, meshes);
        if (!geo) continue;
        // only positions + index, so every piece has the same attributes for merging
        for (const name of Object.keys(geo.attributes)) if (name !== "position") geo.deleteAttribute(name);
        if (!geo.index) geo.setIndex([...Array(geo.attributes.position.count).keys()]);
        tmpQ.set(g.quat[1], g.quat[2], g.quat[3], g.quat[0]);
        tmpP.set(g.pos[0], g.pos[1], g.pos[2]);
        geo.applyMatrix4(tmpM.compose(tmpP, tmpQ, ONE));
        pieces.push(geo);
      }
      if (!pieces.length) continue;
      const merged = pieces.length === 1 ? pieces[0] : mergeGeometries(pieces, false);
      pieces.forEach((p) => p !== merged && p.dispose());
      if (!merged) continue;
      const creased = toCreasedNormals(merged, (35 * Math.PI) / 180);
      merged.dispose();
      creased.computeBoundingSphere();
      parts.push({ material, rgba: geoms[0].rgba, geometry: creased });
    }
    return { name: body.name, parts };
  });
}

const cache = new Map<string, Promise<BuiltBody[]>>();

/** Fetch a scene's scene.json + meshes.bin (static files under /model/<scene>) and build it, once per page load. */
export function loadModel(scene = "tabletop"): Promise<BuiltBody[]> {
  let built = cache.get(scene);
  if (!built) {
    const base = `/model/${scene}`;
    built = (async () => {
      const [json, bin] = await Promise.all([fetch(`${base}/scene.json`), fetch(`${base}/meshes.bin`)]);
      if (!json.ok || !bin.ok) throw new Error(`model files for ${scene} missing: run \`npm run gen:model\``);
      return buildBodies((await json.json()) as SceneModel, await bin.arrayBuffer());
    })();
    built.catch(() => cache.delete(scene));
    cache.set(scene, built);
  }
  return built;
}
