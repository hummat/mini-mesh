import { MeshoptDecoder } from "three/addons/libs/meshopt_decoder.module.js";
import type { DRACOLoader } from "three/addons/loaders/DRACOLoader.js";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { MTLLoader } from "three/addons/loaders/MTLLoader.js";
import { OBJLoader } from "three/addons/loaders/OBJLoader.js";
import { PLYLoader } from "three/addons/loaders/PLYLoader.js";
import * as THREE from "three/webgpu";
import type { Files } from "../net/files";
import type { Artifact } from "../protocol.gen";
import { spritePoints } from "./shapes";

export interface TextureInfo {
  map: string;
  width: number;
  height: number;
}

/** What a mesh or point cloud file holds. */
export interface Loaded {
  object: THREE.Object3D;
  /** Its meshes in the order the file lists them; for a glTF by node, then by primitive. */
  meshes: THREE.Mesh[];
  kind: "mesh" | "points";
  vertices: number;
  triangles: number;
  textures: TextureInfo[];
  /** Colour source, for the details panel. */
  colour: "texture" | "vertex colours" | "one colour" | "none";
  /** Lighting changes nothing: the file asks for unlit display. */
  unlit: boolean;
  /** A point cloud's positions, for its extent. */
  positions?: Float32Array;
}

export type FileKind = "gltf" | "obj" | "ply mesh" | "ply points" | "splat";

const MAPS: [keyof THREE.MeshStandardMaterial, string][] = [
  ["map", "base colour"],
  ["roughnessMap", "roughness and metalness"],
  ["normalMap", "normal"],
  ["aoMap", "occlusion"],
  ["emissiveMap", "emission"],
];

const extension = (name: string) => name.slice(name.lastIndexOf(".") + 1).toLowerCase();

/** What NAME holds, judged by its first BYTES where the suffix leaves it open. */
export function kindOf(name: string, bytes: ArrayBuffer): FileKind {
  const suffix = extension(name);
  if (suffix === "glb" || suffix === "gltf") return "gltf";
  if (suffix === "obj") return "obj";
  if (["sog", "spz", "splat", "ksplat"].includes(suffix)) return "splat";
  if (suffix !== "ply") throw new Error(`The app cannot open .${suffix} files.`);
  const start = new TextDecoder("latin1").decode(bytes.slice(0, 16384));
  const end = start.indexOf("end_header");
  if (!start.startsWith("ply") || end < 0) throw new Error("This file has no valid PLY header.");
  const header = start.slice(0, end);
  if (/property \w+ (f_dc_0|packed_position)\b/.test(header)) return "splat";
  return Number(/element face (\d+)/.exec(header)?.[1] ?? 0) > 0 ? "ply mesh" : "ply points";
}

/** Resolves the files a glTF or an OBJ refers to through the artifact that lists them, and refuses
 * any other address. */
class ArtifactManager extends THREE.LoadingManager {
  /** Why a file was refused; some loaders go on without the file instead of failing. */
  refused: Error | null = null;

  constructor(files: Files, artifact: Artifact, primary: string) {
    super();
    const folder = primary.slice(0, primary.lastIndexOf("/") + 1);
    this.setURLModifier((url) => {
      if (/^(blob|data):/.test(url)) return url;
      const name =
        folder +
        decodeURIComponent(url)
          .replaceAll("\\", "/")
          .replace(/^(\.\/)+/, "");
      if (artifact.resources.some((r) => r.name === name)) return files.url(artifact, name);
      this.refused = new Error(`The file refers to ${url}, which is not part of this result.`);
      throw this.refused;
    });
  }
}

export async function loadFile(
  files: Files,
  artifact: Artifact,
  name: string,
  bytes: ArrayBuffer,
  kind: Exclude<FileKind, "splat">,
): Promise<Loaded> {
  switch (kind) {
    case "gltf":
      return loadGltf(bytes, new ArtifactManager(files, artifact, name));
    case "obj":
      return loadObj(files, artifact, name, bytes);
    default:
      return loadPly(bytes, kind === "ply points");
  }
}

let draco: Promise<DRACOLoader> | undefined;

/** One for all files. Its decoder is downloaded when the first Draco file is decoded. */
function dracoLoader(): Promise<DRACOLoader> {
  draco ??= import("three/addons/loaders/DRACOLoader.js").then((m) => new m.DRACOLoader());
  return draco;
}

/** Whether the .glb or .gltf file in BYTES holds Draco-compressed geometry. */
function usesDraco(bytes: ArrayBuffer): boolean {
  const view = new DataView(bytes);
  const binary = bytes.byteLength >= 20 && view.getUint32(0, true) === 0x46546c67; // "glTF"
  const json = binary ? new Uint8Array(bytes, 20, view.getUint32(12, true)) : bytes;
  return JSON.parse(new TextDecoder().decode(json)).extensionsUsed?.includes("KHR_draco_mesh_compression");
}

async function loadGltf(bytes: ArrayBuffer, manager: ArtifactManager): Promise<Loaded> {
  const loader = new GLTFLoader(manager).setMeshoptDecoder(MeshoptDecoder);
  // The decoder stays out of a shared page, which would carry it inline; exports refuse Draco files.
  if (import.meta.env.MODE !== "static" && usesDraco(bytes)) loader.setDRACOLoader(await dracoLoader());
  const gltf = await loader.parseAsync(bytes, "").catch((error: Error) => {
    if (!error.message.includes("setKTX2Loader")) throw error;
    throw new Error(
      "This model has KTX2 textures, which the app cannot show. Save it with PNG, JPEG, WebP or AVIF textures.",
    );
  });
  if (manager.refused) throw manager.refused;
  const bare = !gltf.parser.json.materials?.length;
  gltf.scene.traverse((object) => {
    if (!(object instanceof THREE.Mesh)) return;
    // A file without materials gets the loader's default, a white metal; grey clay shows its shape.
    if (bare) object.material = greyMaterial();
    if (!object.geometry.attributes.normal) {
      // The loader turns on flat shading here, which would ignore the computed normals.
      object.geometry.computeVertexNormals();
      object.material.flatShading = false;
    }
  });
  const loaded = describe(gltf.scene);
  const { associations } = gltf.parser;
  const place = (mesh: THREE.Object3D): number[] => {
    let node: THREE.Object3D | null = mesh;
    while (node && associations.get(node)?.nodes === undefined) node = node.parent;
    return [node ? associations.get(node)!.nodes! : 0, associations.get(mesh)?.primitives ?? 0];
  };
  const places = new Map(loaded.meshes.map((mesh) => [mesh, place(mesh)]));
  loaded.meshes.sort((a, b) => {
    const [p, q] = [places.get(a)!, places.get(b)!];
    return p[0] - q[0] || p[1] - q[1];
  });
  return loaded;
}

async function loadObj(files: Files, artifact: Artifact, name: string, bytes: ArrayBuffer): Promise<Loaded> {
  const manager = new ArtifactManager(files, artifact, name);
  const text = new TextDecoder().decode(bytes);
  const loader = new OBJLoader(manager);
  const library = /^mtllib\s+(.+?)\s*$/m.exec(text)?.[1];
  const folder = name.slice(0, name.lastIndexOf("/") + 1);
  if (library && artifact.resources.some((r) => r.name === folder + library)) {
    const mtl = await files.text(artifact, folder + library);
    const textures = new Promise<void>((resolve, reject) => {
      if (!/^\s*(map_|bump|norm)/im.test(mtl)) return resolve();
      manager.onLoad = resolve;
      manager.onError = (url) => reject(new Error(`The texture ${url} could not be loaded.`));
    });
    const materials = new MTLLoader(manager).parse(mtl, "");
    materials.preload();
    loader.setMaterials(materials);
    const object = loader.parse(text);
    await textures;
    toStandard(object);
    return describe(object);
  }
  const object = loader.parse(text);
  object.traverse((o) => {
    if (o instanceof THREE.Mesh) o.material = greyMaterial(Boolean(o.geometry.attributes.color));
  });
  return describe(object);
}

/** OBJ materials are Phong, which image-based lighting does not light; keep their colour and maps. */
function toStandard(root: THREE.Object3D): void {
  const convert = (m: THREE.Material) => {
    const { map, normalMap, color } = m as THREE.MeshPhongMaterial;
    return new THREE.MeshStandardMaterial({
      map,
      normalMap,
      color: map ? 0xffffff : color,
      roughness: 1,
      metalness: 0,
      side: THREE.DoubleSide,
    });
  };
  root.traverse((o) => {
    if (o instanceof THREE.Mesh)
      o.material = Array.isArray(o.material) ? o.material.map(convert) : convert(o.material);
  });
}

function loadPly(bytes: ArrayBuffer, points: boolean): Loaded {
  const geometry = new PLYLoader().parse(bytes);
  if (points) return pointCloud(geometry);
  if (!geometry.attributes.normal) geometry.computeVertexNormals();
  return describe(new THREE.Mesh(geometry, greyMaterial(Boolean(geometry.attributes.color))));
}

function pointCloud(geometry: THREE.BufferGeometry): Loaded {
  const positions = geometry.attributes.position.array as Float32Array;
  const colour = geometry.attributes.color as THREE.BufferAttribute | undefined;
  const { radius } = extent(positions);
  // Neighbouring points roughly touch when they lie on a surface of the cloud's size.
  const size = Math.min(0.02, 1.6 / Math.sqrt(positions.length / 3)) * radius;
  if (!colour)
    return pointsLoaded(spritePoints({ positions, colours: "#b4b4b4", size }), positions.length / 3, false);
  const sprite = spritePoints({ positions, colours: srgbBytes(colour), size });
  return pointsLoaded(sprite, positions.length / 3, true);
}

/** The PLY loader's colours, which are linear, and normalized integers when the file holds integers. */
export function srgbBytes(colour: THREE.BufferAttribute): Uint8Array {
  return Uint8Array.from({ length: colour.count * 3 }, (_, i) => {
    const c = THREE.MathUtils.clamp(colour.getComponent(Math.floor(i / 3), i % 3), 0, 1);
    return Math.round(255 * (c <= 0.0031308 ? 12.92 * c : 1.055 * c ** (1 / 2.4) - 0.055));
  });
}

function pointsLoaded(object: THREE.Object3D, vertices: number, coloured: boolean): Loaded {
  const colour = coloured ? "vertex colours" : "none";
  return { object, meshes: [], kind: "points", vertices, triangles: 0, textures: [], colour, unlit: true };
}

function greyMaterial(vertexColors = false): THREE.MeshStandardMaterial {
  const color = vertexColors ? 0xffffff : 0xa6a6a6;
  return new THREE.MeshStandardMaterial({
    color,
    vertexColors,
    roughness: 1,
    metalness: 0,
    side: THREE.DoubleSide,
  });
}

function describe(object: THREE.Object3D): Loaded {
  let vertices = 0;
  let triangles = 0;
  let unlit = false;
  let vertexColours = false;
  const meshes: THREE.Mesh[] = [];
  const textures = new Map<THREE.Texture, TextureInfo>();
  object.traverse((o) => {
    if (!(o instanceof THREE.Mesh)) return;
    meshes.push(o);
    const { index, attributes } = o.geometry;
    vertices += attributes.position.count;
    triangles += (index?.count ?? attributes.position.count) / 3;
    for (const material of [o.material].flat() as THREE.MeshStandardMaterial[]) {
      unlit ||= material instanceof THREE.MeshBasicMaterial;
      vertexColours ||= material.vertexColors;
      for (const [key, map] of MAPS) {
        const value = material[key];
        if (!(value instanceof THREE.Texture) || textures.has(value)) continue;
        const { width = 0, height = 0 } = value.image as { width?: number; height?: number };
        textures.set(value, { map, width, height });
        value.anisotropy = 8;
      }
    }
  });
  if (!vertices) throw new Error("This file holds no triangles.");
  const maps = [...textures.values()];
  const colour = maps.some((t) => t.map === "base colour")
    ? "texture"
    : vertexColours
      ? "vertex colours"
      : "one colour";
  return { object, meshes, kind: "mesh", vertices, triangles, textures: maps, colour, unlit };
}

/** Centre and radius of the box that holds all but the outermost 2 percent of the points on each axis. */
export function extent(positions: ArrayLike<number>): { centre: THREE.Vector3; radius: number } {
  const count = positions.length / 3;
  const step = Math.max(1, Math.floor(count / 20000));
  const low = new THREE.Vector3();
  const high = new THREE.Vector3();
  for (let axis = 0; axis < 3; axis++) {
    const values = Float32Array.from(
      { length: Math.ceil(count / step) },
      (_, i) => positions[3 * i * step + axis],
    );
    values.sort();
    low.setComponent(axis, values[Math.floor(0.01 * values.length)] ?? 0);
    high.setComponent(axis, values[Math.ceil(0.99 * values.length) - 1] ?? 0);
  }
  return { centre: low.clone().add(high).multiplyScalar(0.5), radius: high.distanceTo(low) / 2 };
}

/** The same for every mesh below ROOT, in ROOT's parent frame. */
export function extentOf(root: THREE.Object3D): { centre: THREE.Vector3; radius: number } {
  root.updateWorldMatrix(true, true);
  const box = new THREE.Box3().setFromObject(root, true);
  const sphere = box.getBoundingSphere(new THREE.Sphere());
  return { centre: sphere.center, radius: sphere.radius };
}
