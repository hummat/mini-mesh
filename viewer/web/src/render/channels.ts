import { attribute, float, sRGBTransferEOTF, texture, uniform, vec2, vec3, vec4 } from "three/tsl";
import * as THREE from "three/webgpu";

/** Texture channels show stored values unlit; clay views show geometry only. Keys 1 to 9. */
export const CHANNELS = [
  { key: "lit", label: "Lit", title: "Lit with the mesh's own materials" },
  { key: "base", label: "Colour", title: "Base colour, unlit" },
  { key: "metal", label: "Metalness", title: "Metalness as stored: black 0, white 1" },
  { key: "rough", label: "Roughness", title: "Roughness as stored: black 0, white 1" },
  { key: "nmap", label: "Normal map", title: "Tangent-space normal map as stored" },
  { key: "clay", label: "Solid", title: "Grey clay: geometry only" },
  { key: "claynm", label: "Solid with normal map", title: "Grey clay with the normal map" },
  { key: "normals", label: "Normals", title: "View-space normals" },
  { key: "error", label: "Error", title: "Distance of each vertex to the ground truth" },
] as const;
export type Channel = (typeof CHANNELS)[number]["key"];

/** Channels whose colours respond to light and exposure; the others show stored values. */
export const isLit = (channel: Channel): boolean =>
  channel === "lit" || channel === "clay" || channel === "claynm";

/** The colours of the GT error channel from no distance to the full scale: viridis, which reads as
 * dark to bright without colour vision too. */
export const ERROR_COLOURS = [
  "#440154",
  "#472d7b",
  "#3b528b",
  "#2c728e",
  "#21918c",
  "#28ae80",
  "#5ec962",
  "#addc30",
  "#fde725",
];
const ERROR = "gtError";
/** The distance that gets the last colour. */
export const errorScale = uniform(1);

/** Give MESHES, in the order of their file, the distance of each vertex. */
export function setErrors(meshes: THREE.Mesh[], values: Float32Array): void {
  const total = meshes.reduce((sum, mesh) => sum + mesh.geometry.attributes.position.count, 0);
  if (total !== values.length) throw new Error("its distances do not fit its vertices");
  let start = 0;
  for (const mesh of meshes) {
    // Nodes that show the same mesh share its geometry, but not the distances.
    const { index, attributes, groups } = mesh.geometry;
    const geometry = new THREE.BufferGeometry();
    geometry.setIndex(index);
    geometry.groups = groups;
    for (const [name, value] of Object.entries(attributes)) geometry.setAttribute(name, value);
    const end = start + attributes.position.count;
    geometry.setAttribute(ERROR, new THREE.BufferAttribute(values.subarray(start, end), 1));
    mesh.geometry = geometry;
    start = end;
  }
}

export const errorRamp = new THREE.DataTexture(
  new Uint8Array(
    ERROR_COLOURS.flatMap((c) => [...[1, 3, 5].map((i) => Number.parseInt(c.slice(i, i + 2), 16)), 255]),
  ),
  ERROR_COLOURS.length,
  1,
);
errorRamp.magFilter = errorRamp.minFilter = THREE.LinearFilter;
errorRamp.needsUpdate = true;

function errorMaterial(): THREE.Material {
  const material = new THREE.MeshBasicNodeMaterial();
  const share = attribute<"float">(ERROR, "float").div(errorScale).clamp(0, 1);
  // From the centre of the first texel to that of the last.
  const at = share
    .mul(ERROR_COLOURS.length - 1)
    .add(0.5)
    .div(ERROR_COLOURS.length);
  const colour = texture(errorRamp, vec2(at, 0.5)).rgb;
  material.colorNode = vec4(sRGBTransferEOTF(colour) as THREE.Node<"vec3">, 1); // the output encodes it again
  return material;
}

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
    case "error":
      return errorMaterial();
  }
}

type Materials = Partial<Record<Channel, THREE.Material>> & { lit: THREE.Material };
const cache = new WeakMap<THREE.Mesh, Materials>();

/** Show CHANNEL on every mesh below ROOT but the studio's ground; materials are made once per mesh and keep its sidedness. */
export function applyChannel(root: THREE.Object3D, channel: Channel): void {
  root.traverse((object) => {
    if (!(object instanceof THREE.Mesh) || object.userData.staging) return;
    const materials: Materials = cache.get(object) ?? { lit: object.material };
    cache.set(object, materials);
    // The ground truth itself, and a mesh without distances, stay clay.
    const shown = channel === "error" && !object.geometry.hasAttribute(ERROR) ? "clay" : channel;
    let material = materials[shown];
    if (!material) {
      material = channelMaterial(materials.lit as THREE.MeshStandardMaterial, shown);
      material.side = materials.lit.side;
      materials[shown] = material;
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
