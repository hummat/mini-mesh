import {
  attribute,
  cameraViewMatrix,
  float,
  mix,
  positionLocal,
  positionView,
  sRGBTransferEOTF,
  texture,
  transformNormalToView,
  uniform,
  uv,
  vec2,
  vec3,
  vec4,
} from "three/tsl";
import * as THREE from "three/webgpu";
import type { FieldFrame, FieldSettingsCommand, FieldShape } from "../protocol.gen";
import { errorRamp } from "./channels";

const RISE_MS = 180; // a picture that comes in
const FALL_MS = 120; // one that has to go because the view moves
const GROW_MS = 700; // from one shape to the next

/** `lit`: the material under the viewer's own light instead of the light of the photos. */
export type FieldLook = FieldSettingsCommand["channel"] | "lit";

type Float = THREE.Node<"float">;
type Vec3 = THREE.Node<"vec3">;
type Vec4 = THREE.Node<"vec4">;

/** Where the channels of a point come from: a vertex of the shape, or a pixel of a picture. */
interface Source {
  /** RGB and roughness, the world normal in 0..1 and metalness, base colour: as they are displayed. */
  rgb: Vec3;
  normal: Vec3;
  base: Vec3;
  roughness: Float;
  metallic: Float;
  /** Along the camera's axis, in the training's units. */
  depth: Float;
  /** The unit normal in view space, for the light. */
  facing: Vec3;
}

/** The numbers that both sources share, so that nothing jumps between them. */
class Range {
  readonly near = uniform(0);
  readonly far = uniform(1);
}

/** The renderer encodes its output as sRGB; decoding first keeps the trainer's values as they are. */
const stored = (value: Vec3): Vec3 => sRGBTransferEOTF(value.clamp(0, 1)) as Vec3;

function paint(look: FieldLook, from: Source, range: Range): THREE.NodeMaterial {
  if (look === "lit") {
    const material = new THREE.MeshStandardNodeMaterial({ side: THREE.DoubleSide });
    material.colorNode = vec4(stored(from.base), 1);
    material.roughnessNode = from.roughness;
    material.metalnessNode = from.metallic;
    material.normalNode = from.facing;
    return material;
  }
  const material = new THREE.MeshBasicNodeMaterial({ side: THREE.DoubleSide });
  const share = from.depth.sub(range.near).div(range.far.sub(range.near)).clamp(0, 1);
  const colour: Record<Exclude<FieldLook, "lit">, () => Vec3> = {
    rgb: () => from.rgb,
    normal: () => from.normal,
    base_color: () => from.base,
    roughness: () => vec3(from.roughness),
    metallic: () => vec3(from.metallic),
    accumulation: () => vec3(1),
    depth: () => texture(errorRamp, vec2(float(1).sub(share), 0.5)).rgb as Vec3, // near is bright
  };
  material.colorNode = vec4(stored(colour[look]()), 1);
  return material;
}

/** The surface as the trainer last sent it. */
class Surface {
  readonly mesh = new THREE.Mesh<THREE.BufferGeometry, THREE.Material>(
    new THREE.BufferGeometry(),
    new THREE.MeshBasicMaterial(),
  );
  readonly grown = uniform(1);
  /** Display units per unit of the training. */
  readonly scale = uniform(1);
  private readonly looks = new Map<FieldLook, THREE.NodeMaterial>();
  private readonly source: Source;

  constructor(private readonly range: Range) {
    this.mesh.frustumCulled = false;
    this.mesh.visible = false;
    const rgb = attribute<"vec4">("rgb", "vec4");
    const normal = attribute<"vec4">("facing", "vec4");
    this.source = {
      rgb: rgb.xyz,
      roughness: rgb.w,
      normal: normal.xyz,
      metallic: normal.w,
      base: attribute<"vec4">("base", "vec4").xyz,
      depth: positionView.z.negate().div(this.scale) as Float,
      facing: transformNormalToView(normal.xyz.mul(2).sub(1)).normalize() as Vec3,
    };
  }

  look(look: FieldLook): void {
    let material = this.looks.get(look);
    if (!material) {
      material = paint(look, this.source, this.range);
      material.positionNode = mix(attribute<"vec3">("before", "vec3"), positionLocal, this.grown);
      this.looks.set(look, material);
    }
    this.mesh.material = material;
  }

  set(geometry: THREE.BufferGeometry): void {
    this.mesh.geometry.dispose();
    this.mesh.geometry = geometry;
  }

  dispose(): void {
    this.mesh.geometry.dispose();
    for (const material of this.looks.values()) material.dispose();
  }
}

/** The images of one frame, decoded: colour with opacity, and what came with it. */
export interface FieldImages {
  colour: ImageBitmap;
  normal: ImageBitmap | null;
  base_color: ImageBitmap | null;
  material: ImageBitmap | null;
  depth: Float32Array<ArrayBuffer> | null;
}

/** One picture, on a plane across the view that it was made for. */
class Picture {
  readonly mesh = new THREE.Mesh<THREE.BufferGeometry, THREE.Material>(
    new THREE.PlaneGeometry(),
    new THREE.MeshBasicMaterial(),
  );
  readonly opacity = uniform(0);
  private readonly textures: THREE.Texture[] = [];
  private readonly looks = new Map<FieldLook, THREE.NodeMaterial>();
  private readonly source: Source;
  private readonly seen: Float;

  constructor(
    images: FieldImages,
    width: number,
    height: number,
    toWorld: THREE.Matrix3,
    private readonly range: Range,
  ) {
    this.mesh.frustumCulled = false;
    // The first row of an image is at its top.
    const at = vec2(uv().x, float(1).sub(uv().y));
    const image = (bitmap: ImageBitmap | null): Vec4 => {
      if (!bitmap) return vec4(0, 0, 0, 1);
      const map = new THREE.Texture(bitmap);
      map.premultiplyAlpha = true;
      return this.sample(map, at);
    };
    const colour = image(images.colour);
    this.seen = colour.w;
    // Everything comes times opacity, which filters without fringes.
    const whole = (value: Vec3): Vec3 => value.div(this.seen.max(1 / 255)) as Vec3;
    const normal = whole(image(images.normal).xyz);
    const material = whole(image(images.material).xyz);
    let depth: Float = float(0);
    if (images.depth) {
      const map = new THREE.DataTexture(images.depth, width, height, THREE.RedFormat, THREE.FloatType);
      depth = this.sample(map, at, THREE.NearestFilter).x;
    }
    this.source = {
      rgb: whole(colour.xyz),
      normal,
      base: whole(image(images.base_color).xyz),
      roughness: material.x,
      metallic: material.y,
      depth,
      facing: cameraViewMatrix
        .mul(vec4(uniform(toWorld).mul(normal.mul(2).sub(1)), 0))
        .xyz.normalize() as Vec3,
    };
  }

  private sample(
    map: THREE.Texture,
    at: THREE.Node<"vec2">,
    filter: THREE.MagnificationTextureFilter = THREE.LinearFilter,
  ): Vec4 {
    map.colorSpace = THREE.NoColorSpace;
    map.generateMipmaps = false;
    map.magFilter = map.minFilter = filter;
    map.flipY = false;
    map.needsUpdate = true;
    this.textures.push(map);
    return texture(map, at) as unknown as Vec4;
  }

  look(look: FieldLook): void {
    let material = this.looks.get(look);
    if (!material) {
      material = paint(look, this.source, this.range);
      material.opacityNode = this.seen.mul(this.opacity) as Float;
      material.transparent = true;
      material.depthTest = material.depthWrite = false;
      this.looks.set(look, material);
    }
    this.mesh.material = material;
  }

  /** Span the whole view of CAMERA at DISTANCE from it. */
  place(camera: THREE.Camera, distance: number): void {
    const corners = this.mesh.geometry.attributes.position as THREE.BufferAttribute;
    const forward = new THREE.Vector3();
    camera.getWorldDirection(forward);
    const eye = new THREE.Vector3().setFromMatrixPosition(camera.matrixWorld);
    [
      [-1, 1],
      [1, 1],
      [-1, -1],
      [1, -1],
    ].forEach(([x, y], i) => {
      const ray = new THREE.Vector3(x, y, 0.5).unproject(camera).sub(eye);
      const { x: a, y: b, z: c } = ray.multiplyScalar(distance / ray.dot(forward)).add(eye);
      corners.setXYZ(i, a, b, c);
    });
    corners.needsUpdate = true;
  }

  dispose(): void {
    this.mesh.removeFromParent();
    this.mesh.geometry.dispose();
    for (const map of this.textures) {
      map.dispose();
      if (map.image instanceof ImageBitmap) map.image.close();
    }
    for (const material of this.looks.values()) material.dispose();
  }
}

/**
 * The model in training: the latest coarse surface, which turns with the view, and over it, while the view rests,
 * pictures of the field from exactly there. Both show the same channels in the same colours, so that one can blend
 * into the other.
 */
export class FieldModel {
  readonly group = new THREE.Group();
  /** The step of the surface on show; null before the first. */
  step: number | null = null;
  private readonly range = new Range();
  private readonly surface = new Surface(this.range);
  /** The newest last; the ones below it go once it is opaque. */
  private pictures: Picture[] = [];
  private falling = false;
  private shown: FieldLook = "rgb";
  private readonly centre = new THREE.Vector3();
  private radius = 1;
  private last = 0;

  constructor() {
    this.surface.look(this.shown);
    this.group.add(this.surface.mesh);
  }

  /** From the frame of the training to the one on display. */
  set placement(matrix: THREE.Matrix4) {
    this.surface.mesh.matrixAutoUpdate = false;
    this.surface.mesh.matrix.copy(matrix);
    this.surface.scale.value = new THREE.Vector3().setFromMatrixScale(matrix).x;
  }

  /** Whether a picture of the field covers the surface or is about to. */
  get pictured(): boolean {
    return this.pictures.length > 0 && !this.falling;
  }

  look(look: FieldLook): void {
    this.shown = look;
    this.surface.look(look);
    for (const picture of this.pictures) picture.look(look);
  }

  setShape(shape: FieldShape, data: ArrayBuffer): void {
    const { origin, size } = shape;
    this.surface.set(shapeGeometry(shape, data));
    this.surface.grown.value = this.step === null || this.pictured ? 1 : 0;
    this.surface.mesh.visible = !this.pictured || this.pictures.length > 1;
    this.step = shape.step;
    const { box } = this.surface.mesh.geometry.userData as { box: THREE.Box3 };
    box.getCenter(this.centre);
    this.radius = Math.max(
      1e-6,
      box.getSize(new THREE.Vector3()).length() / 2,
      1e-6 * (size + Math.abs(origin[0])),
    );
  }

  /** Blend in a picture of what CAMERA sees. */
  setPicture(frame: FieldFrame, images: FieldImages, camera: THREE.Camera): void {
    const toWorld = new THREE.Matrix3().setFromMatrix4(this.surface.mesh.matrix);
    toWorld.multiplyScalar(1 / this.surface.scale.value);
    const picture = new Picture(images, frame.w, frame.h, toWorld, this.range);
    if (this.falling) this.dropBelow(this.pictures.length);
    this.falling = false;
    const middle = this.centre.clone().applyMatrix4(this.surface.mesh.matrix);
    const eye = new THREE.Vector3().setFromMatrixPosition(camera.matrixWorld);
    picture.place(camera, Math.max(1e-3, middle.distanceTo(eye)));
    picture.look(this.shown);
    this.pictures.push(picture);
    this.pictures.forEach((p, i) => {
      p.mesh.renderOrder = 10 + i;
    });
    this.group.add(picture.mesh);
  }

  /** The view moves: back to the surface. */
  leave(): void {
    if (!this.pictures.length || this.falling) return;
    this.falling = true;
    this.surface.mesh.visible = this.step !== null;
    this.surface.grown.value = 1;
    this.dropBelow(this.pictures.length - 1);
  }

  private dropBelow(count: number): void {
    for (const picture of this.pictures.splice(0, count)) picture.dispose();
  }

  /** Bring everything to NOW (ms) for a frame from CAMERA; true while there is more to come. */
  tick(now: number, camera: THREE.Camera): boolean {
    const passed = Math.min(50, now - this.last); // the first frame after a pause starts a change, not ends it
    this.last = now;
    const { surface, range } = this;
    const eye = new THREE.Vector3().setFromMatrixPosition(camera.matrixWorld);
    const middle = this.centre.clone().applyMatrix4(surface.mesh.matrix);
    const away = middle.distanceTo(eye) / surface.scale.value;
    [range.near.value, range.far.value] = [away - this.radius, away + this.radius];

    let more = false;
    if (surface.grown.value < 1) {
      surface.grown.value = Math.min(1, surface.grown.value + passed / GROW_MS);
      more = true;
    }
    const top = this.pictures.at(-1);
    if (top && this.falling) {
      top.opacity.value -= passed / FALL_MS;
      if (top.opacity.value <= 0) this.dropBelow(this.pictures.length);
      more = true;
    } else if (top && top.opacity.value < 1) {
      top.opacity.value = Math.min(1, top.opacity.value + passed / RISE_MS);
      if (top.opacity.value === 1) {
        this.dropBelow(this.pictures.length - 1);
        surface.mesh.visible = false;
      }
      more = true;
    }
    return more;
  }

  dispose(): void {
    this.dropBelow(this.pictures.length);
    this.surface.dispose();
    this.group.removeFromParent();
  }
}

/** The mesh in DATA, the inflated payload of SHAPE. */
export function shapeGeometry(shape: FieldShape, data: ArrayBuffer): THREE.BufferGeometry {
  const { vertices, quads, origin, size, channels } = shape;
  const corners = new Uint32Array(data, 0, 4 * quads);
  const places = new Uint16Array(data, corners.byteLength, 6 * vertices);
  const values = new Uint8Array(data, corners.byteLength + places.byteLength);
  const index = new Uint32Array(6 * quads);
  for (let q = 0; q < quads; q++) {
    const [a, b, c, d] = [corners[4 * q], corners[4 * q + 1], corners[4 * q + 2], corners[4 * q + 3]];
    index.set([a, b, c, a, c, d], 6 * q);
  }
  const positions = new Float32Array(6 * vertices);
  for (let i = 0; i < positions.length; i++) positions[i] = origin[i % 3] + (places[i] / 65535) * size;

  // Attributes of four bytes, which the graphics card can read as they are.
  const packed = {
    rgb: new Uint8Array(4 * vertices),
    facing: new Uint8Array(4 * vertices),
    base: new Uint8Array(4 * vertices),
  };
  const target: Partial<Record<string, [Uint8Array, number]>> = {
    rgb: [packed.rgb, 0],
    roughness: [packed.rgb, 3],
    normal: [packed.facing, 0],
    metallic: [packed.facing, 3],
    base_color: [packed.base, 0],
  };
  const widths = channels.map((name) => (name === "roughness" || name === "metallic" ? 1 : 3));
  const stride = widths.reduce((sum, width) => sum + width, 0);
  let column = 0;
  channels.forEach((name, i) => {
    const place = target[name];
    if (place)
      for (let v = 0; v < vertices; v++)
        for (let k = 0; k < widths[i]; k++) place[0][4 * v + place[1] + k] = values[stride * v + column + k];
    column += widths[i];
  });

  const geometry = new THREE.BufferGeometry();
  const position = new THREE.BufferAttribute(positions.subarray(0, 3 * vertices), 3);
  geometry.setIndex(new THREE.BufferAttribute(index, 1));
  geometry.setAttribute("position", position);
  geometry.setAttribute("before", new THREE.BufferAttribute(positions.subarray(3 * vertices), 3));
  for (const [name, bytes] of Object.entries(packed))
    geometry.setAttribute(name, new THREE.BufferAttribute(bytes, 4, true));
  geometry.userData.box = new THREE.Box3().setFromBufferAttribute(position);
  return geometry;
}
