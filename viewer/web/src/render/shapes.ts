import { float, instancedBufferAttribute } from "three/tsl";
import * as THREE from "three/webgpu";

/** Points as typed arrays, shared by both renderers: positions xyz, colours rgb 0..255 sRGB or one colour. */
export interface Points {
  positions: Float32Array;
  colours: Uint8Array | string;
  /** Edge length of a point in world units. */
  size: number;
  opacity?: number;
}

const DECODE = Float32Array.from(
  { length: 256 },
  (_, i) => new THREE.Color().setRGB(i / 255, 0, 0, "srgb").r,
);

/** sRGB bytes as linear floats, the renderer's working space. */
export function linear(colours: Uint8Array): Float32Array {
  const out = new Float32Array(colours.length);
  for (let i = 0; i < colours.length; i++) out[i] = DECODE[colours[i]];
  return out;
}

/** Points as instanced camera-facing squares: WebGPU draws point primitives one pixel wide. */
export function spritePoints({ positions, colours, size, opacity = 1 }: Points): THREE.Sprite {
  const material = new THREE.SpriteNodeMaterial({
    transparent: opacity < 1,
    opacity,
    depthWrite: opacity === 1,
  });
  material.positionNode = instancedBufferAttribute<"vec3">(
    new THREE.InstancedBufferAttribute(positions, 3),
    "vec3",
  );
  material.scaleNode = float(size); // scaling the sprite itself would also scale the positions
  if (typeof colours === "string") material.color.set(colours);
  else
    material.colorNode = instancedBufferAttribute<"vec3">(
      new THREE.InstancedBufferAttribute(linear(colours), 3),
      "vec3",
    );
  const sprite = new THREE.Sprite(material);
  sprite.count = positions.length / 3;
  sprite.frustumCulled = false; // its bounds are one square's, not the cloud's
  return sprite;
}

/** A row-major matrix of the protocol for three. */
export const matrix4 = (rows: number[]): THREE.Matrix4 => new THREE.Matrix4().fromArray(rows).transpose();

/** A camera for display: its centre and the image's corners, top-left first and clockwise. */
export interface Frustum {
  frame: string;
  apex: THREE.Vector3;
  corners: THREE.Vector3[];
  /** Centre of the image plane. */
  mid: THREE.Vector3;
}

export function frustum(frame: string, points: ArrayLike<number>): Frustum {
  const [apex, ...corners] = Array.from(
    { length: 5 },
    (_, i) => new THREE.Vector3(points[3 * i], points[3 * i + 1], points[3 * i + 2]),
  );
  const mid = corners.reduce((sum, c) => sum.add(c), new THREE.Vector3()).multiplyScalar(0.25);
  return { frame, apex, corners, mid };
}

/** All frustums as one set of lines, coloured per camera. */
export class FrustumLines extends THREE.LineSegments<THREE.BufferGeometry, THREE.LineBasicMaterial> {
  private readonly frustums: Frustum[];

  constructor(frustums: Frustum[]) {
    const positions = new Float32Array(frustums.length * 48);
    let at = 0;
    const put = (v: THREE.Vector3) => {
      v.toArray(positions, at);
      at += 3;
    };
    for (const { apex, corners } of frustums) {
      for (const corner of corners) {
        put(apex);
        put(corner);
      }
      corners.forEach((corner, i) => {
        put(corner);
        put(corners[(i + 1) % 4]);
      });
    }
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
    geometry.setAttribute("color", new THREE.BufferAttribute(new Float32Array(positions.length), 3));
    super(geometry, new THREE.LineBasicMaterial({ vertexColors: true }));
    this.frustums = frustums;
    this.frustumCulled = false;
  }

  colour(of: (frame: string) => THREE.Color): void {
    const attribute = this.geometry.getAttribute("color") as THREE.BufferAttribute;
    this.frustums.forEach(({ frame }, i) => {
      const { r, g, b } = of(frame);
      for (let k = 0; k < 16; k++) attribute.setXYZ(16 * i + k, r, g, b);
    });
    attribute.needsUpdate = true;
  }
}

/** The frustum whose axis passes nearest to (X, Y), both in CSS pixels, within 12 px; null if none does. */
export function pickFrustum(
  frustums: Frustum[],
  camera: THREE.Camera,
  x: number,
  y: number,
  width: number,
  height: number,
): Frustum | null {
  const project = (v: THREE.Vector3) => {
    const p = v.clone().project(camera);
    return p.z < 1 ? [((p.x + 1) / 2) * width, ((1 - p.y) / 2) * height] : null;
  };
  let best: Frustum | null = null;
  let nearest = 12;
  for (const f of frustums) {
    const a = project(f.apex);
    const b = project(f.mid);
    if (!a || !b) continue;
    const [dx, dy] = [b[0] - a[0], b[1] - a[1]];
    const along = ((x - a[0]) * dx + (y - a[1]) * dy) / (dx * dx + dy * dy || 1);
    const t = Math.min(1, Math.max(0, along));
    const distance = Math.hypot(x - a[0] - t * dx, y - a[1] - t * dy);
    if (distance < nearest) {
      nearest = distance;
      best = f;
    }
  }
  return best;
}

/** Call PICK with canvas coordinates on a click that was not a drag; returns the clean-up. */
export function onCanvasClick(canvas: HTMLCanvasElement, pick: (x: number, y: number) => void): () => void {
  let down: [number, number] | null = null;
  const press = (e: PointerEvent) => {
    down = e.button === 0 ? [e.clientX, e.clientY] : null;
  };
  const release = (e: PointerEvent) => {
    if (!down || Math.hypot(e.clientX - down[0], e.clientY - down[1]) > 4) return;
    const box = canvas.getBoundingClientRect();
    pick(e.clientX - box.left, e.clientY - box.top);
  };
  canvas.addEventListener("pointerdown", press);
  canvas.addEventListener("pointerup", release);
  return () => {
    canvas.removeEventListener("pointerdown", press);
    canvas.removeEventListener("pointerup", release);
  };
}

/** A photo on part of a frustum's image plane. CROP is x0, y0, x1, y1 in units of the image size. */
export class PhotoPlane extends THREE.Mesh<THREE.BufferGeometry, THREE.MeshBasicMaterial> {
  private request = 0;

  constructor() {
    super(
      new THREE.BufferGeometry(),
      new THREE.MeshBasicMaterial({ side: THREE.DoubleSide, transparent: true, opacity: 0.9 }),
    );
    this.visible = false;
  }

  hide(): void {
    this.request++;
    this.visible = false;
  }

  async show(frustum: Frustum, url: string, crop: number[] = [0, 0, 1, 1]): Promise<void> {
    const request = ++this.request;
    const map = await new THREE.TextureLoader().loadAsync(url);
    if (request !== this.request) return map.dispose(); // another photo was chosen meanwhile
    map.colorSpace = THREE.SRGBColorSpace;
    const [a, b, c, d] = frustum.corners;
    const at = (u: number, v: number) => a.clone().lerp(b, u).lerp(d.clone().lerp(c, u), v);
    const [u0, v0, u1, v1] = crop;
    const quad = [at(u0, v0), at(u1, v0), at(u1, v1), at(u0, v1)];
    const geometry = new THREE.BufferGeometry().setFromPoints(quad);
    geometry.setAttribute("uv", new THREE.Float32BufferAttribute([0, 1, 1, 1, 1, 0, 0, 0], 2));
    geometry.setIndex([0, 3, 1, 1, 3, 2]);
    this.geometry.dispose();
    this.geometry = geometry;
    this.material.map?.dispose();
    this.material.map = map;
    this.material.needsUpdate = true;
    this.visible = true;
  }
}
