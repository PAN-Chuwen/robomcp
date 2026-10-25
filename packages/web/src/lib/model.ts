// The 3D model of the scene, as exported by `robomcp.scene_export` (npm run gen:model): scene.json lists bodies
// in MuJoCo order with their visual geoms; meshes.bin holds every mesh as float32 xyz vertices followed by uint32
// triangle indices, at a byte offset per mesh. These are MuJoCo's compiled meshes, already in the geom frame.

export type GeomType = "plane" | "sphere" | "capsule" | "cylinder" | "box" | "mesh";

export interface Geom {
  type: GeomType;
  size: number[]; // MuJoCo half-sizes
  pos: number[]; // local to the body
  quat: number[]; // w first, local to the body
  rgba: number[];
  mesh?: number;
}

export interface ModelBody {
  name: string;
  geoms: Geom[];
}

export interface MeshRef {
  name: string;
  offset: number; // bytes into meshes.bin
  vertices: number;
  faces: number;
}

export interface SceneModel {
  bodies: ModelBody[];
  meshes: MeshRef[];
}

export interface MeshData {
  positions: Float32Array;
  indices: Uint32Array;
}

/** Views onto meshes.bin, one per mesh (no copy); throws when a mesh runs past the end of the buffer. */
export function meshViews(buffer: ArrayBuffer, meshes: MeshRef[]): MeshData[] {
  return meshes.map((m) => {
    const posBytes = m.vertices * 3 * 4;
    const end = m.offset + posBytes + m.faces * 3 * 4;
    if (end > buffer.byteLength || m.offset % 4 !== 0) throw new Error(`mesh ${m.name} is outside meshes.bin`);
    return {
      positions: new Float32Array(buffer, m.offset, m.vertices * 3),
      indices: new Uint32Array(buffer, m.offset + posBytes, m.faces * 3),
    };
  });
}

/** Material family of a geom from its MJCF colour: the SO-101's printed parts are yellow, motors black. */
export function materialKey(rgba: readonly number[]): string {
  const [r, g, b] = rgba;
  if (r > 0.8 && g > 0.6 && b < 0.3) return "plastic";
  if (r < 0.2 && g < 0.2 && b < 0.2) return "motor";
  return `rgba(${rgba.map((v) => v.toFixed(2)).join(",")})`;
}

/** Geoms of a body grouped by material, so each group can be merged into one draw call. */
export function groupGeoms(body: ModelBody): Map<string, Geom[]> {
  const out = new Map<string, Geom[]>();
  for (const g of body.geoms) {
    if (g.type === "plane") continue; // the table: drawn as our own floor
    const k = materialKey(g.rgba);
    out.set(k, [...(out.get(k) ?? []), g]);
  }
  return out;
}
