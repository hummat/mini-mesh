import { float, sRGBTransferEOTF, texture, vec3, vec4 } from "three/tsl";
import * as THREE from "three/webgpu";

/** Texture channels show stored values unlit; clay views show geometry only. Keys 1 to 8. */
export const CHANNELS = [
  { key: "lit", label: "lit", title: "Lit with the mesh's own materials" },
  { key: "base", label: "base", title: "Base colour, unlit" },
  { key: "metal", label: "metal", title: "Metalness as stored: black 0, white 1" },
  { key: "rough", label: "rough", title: "Roughness as stored: black 0, white 1" },
  { key: "nmap", label: "normal map", title: "Tangent-space normal map as stored" },
  { key: "clay", label: "clay", title: "Grey clay: geometry only" },
  { key: "claynm", label: "clay + nmap", title: "Grey clay with the normal map" },
  { key: "normals", label: "normals", title: "View-space normals" },
] as const;
export type Channel = (typeof CHANNELS)[number]["key"];

/** Channels whose colours respond to light and exposure; the others show stored values. */
export const isLit = (channel: Channel): boolean =>
  channel === "lit" || channel === "clay" || channel === "claynm";

/** Unlit display of a texture component times a factor: the grey on screen equals the stored value. */
function raw(map: THREE.Texture | null, pick: "bbb" | "ggg" | "rgb", factor: number, fallback: number[]) {
  const material = new THREE.MeshBasicNodeMaterial();
  const value: THREE.Node<"vec3"> = map
    ? (texture(map)[pick] as THREE.Node<"vec3">)
    : vec3(fallback[0], fallback[1], fallback[2]);
  // The renderer encodes its output as sRGB; decoding first cancels that.
  const decoded = sRGBTransferEOTF(value.mul(float(factor))) as THREE.Node<"vec3">;
  material.colorNode = vec4(decoded, 1);
  return material;
}

function channelMaterial(lit: THREE.MeshStandardMaterial, channel: Channel): THREE.Material {
  const normal = {
    normalMap: lit.normalMap ?? null,
    normalScale: lit.normalScale ?? new THREE.Vector2(1, 1),
  };
  const clay = { color: 0xb4b4b4, roughness: 0.65, metalness: 0 };
  switch (channel) {
    case "lit":
      return lit;
    case "base":
      return new THREE.MeshBasicMaterial({
        map: lit.map ?? null,
        color: lit.color,
        vertexColors: lit.vertexColors,
      });
    case "metal":
      return raw(lit.metalnessMap ?? null, "bbb", lit.metalness ?? 0, [1, 1, 1]);
    case "rough":
      return raw(lit.roughnessMap ?? null, "ggg", lit.roughness ?? 1, [1, 1, 1]);
    case "nmap":
      return raw(lit.normalMap ?? null, "rgb", 1, [0.5, 0.5, 1]);
    case "clay":
      return new THREE.MeshStandardMaterial(clay);
    case "claynm":
      return new THREE.MeshStandardMaterial({ ...clay, ...normal });
    case "normals":
      return new THREE.MeshNormalMaterial(normal);
  }
}

type Materials = Partial<Record<Channel, THREE.Material>> & { lit: THREE.Material };
const cache = new WeakMap<THREE.Mesh, Materials>();

/** Show CHANNEL on every mesh below ROOT; materials are made once per mesh and keep its sidedness. */
export function applyChannel(root: THREE.Object3D, channel: Channel): void {
  root.traverse((object) => {
    if (!(object instanceof THREE.Mesh)) return;
    const materials: Materials = cache.get(object) ?? { lit: object.material };
    cache.set(object, materials);
    let material = materials[channel];
    if (!material) {
      material = channelMaterial(materials.lit as THREE.MeshStandardMaterial, channel);
      material.side = materials.lit.side;
      materials[channel] = material;
    }
    object.material = material;
  });
}

/** Free the geometry, textures and materials of every mesh, line and sprite below ROOT. */
export function disposeTree(root: THREE.Object3D): void {
  root.traverse((object) => {
    const { geometry, material } = object as Partial<THREE.Mesh>;
    if (!(object instanceof THREE.Sprite)) geometry?.dispose(); // sprites share one geometry
    if (!material) return;
    const materials = cache.get(object as THREE.Mesh) ?? { own: material };
    for (const m of Object.values(materials).flat()) {
      for (const value of Object.values(m)) if (value instanceof THREE.Texture) value.dispose();
      m.dispose();
    }
    cache.delete(object as THREE.Mesh);
  });
}
