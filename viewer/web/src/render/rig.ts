import * as THREE from "three/webgpu";
import type { Camera } from "../protocol.gen";
import { frustumPoints } from "../scene/cameras";
import { disposeTree } from "./channels";
import type { OrbitView, Stand } from "./orbit";
import { type Frustum, FrustumLines, frustum, pickFrustum } from "./shapes";

const SHEET = 2048; // pixels, for all small photos together
const CELL = 128; // the most that one of them gets
const AT_ONCE = 8; // downloads
const REDRAW_MS = 250;
/** The image's corners in the order of a frustum's, as texture coordinates. */
const CORNERS = [
  [0, 1],
  [1, 1],
  [1, 0],
  [0, 0],
];

/** A photo's camera and where its small picture is. */
export interface Shot {
  frame: string;
  camera: Camera;
  /** The address of a picture of about SIDE pixels. */
  thumb: ((side: number) => string) | null;
}

/** The cameras of a capture as wires with their photos on them, and one photo that can be looked through. */
export class Rig extends THREE.Group {
  readonly frustums: Frustum[];
  private readonly lines: FrustumLines;
  private readonly pictures: THREE.Mesh<THREE.BufferGeometry, THREE.MeshBasicMaterial>;
  private readonly mark: THREE.LineSegments<THREE.BufferGeometry, THREE.LineBasicMaterial>;
  private photo: THREE.Mesh<THREE.BufferGeometry, THREE.MeshBasicMaterial> | null = null;
  private readonly sheet: CanvasRenderingContext2D;
  private readonly cell: number;
  private readonly columns: number;
  private closed = false;
  private changed = 0;
  /** Where the user looked from before looking through a photo. */
  private before: Stand | null = null;
  private view: OrbitView | null = null;

  /** SHOTS are placed by PLACE, with the image DEPTH in front of each camera's centre; LOADED keeps the small
   * photos for the next rig of the same capture. */
  constructor(shots: Shot[], place: THREE.Matrix4, depth: number, loaded: Map<string, ImageBitmap>) {
    super();
    const scale = new THREE.Vector3().setFromMatrixScale(place).x;
    this.frustums = shots.map(({ frame, camera }) => {
      const points = new THREE.Float32BufferAttribute(frustumPoints(camera, depth / scale), 3);
      return frustum(frame, points.applyMatrix4(place).array);
    });
    this.lines = new FrustumLines(this.frustums);
    this.lines.material.transparent = true;
    this.lines.material.opacity = 0.6;
    this.columns = Math.max(1, Math.ceil(Math.sqrt(shots.length)));
    this.cell = Math.min(CELL, Math.floor(SHEET / this.columns));
    const canvas = document.createElement("canvas");
    canvas.width = canvas.height = this.cell * this.columns;
    this.sheet = canvas.getContext("2d")!;
    this.pictures = new THREE.Mesh(
      this.quads(),
      new THREE.MeshBasicMaterial({ map: photoMap(canvas), side: THREE.DoubleSide, alphaTest: 0.5 }),
    );
    this.mark = new THREE.LineSegments(
      new THREE.BufferGeometry(),
      new THREE.LineBasicMaterial({ depthTest: false, transparent: true }),
    );
    this.mark.renderOrder = 5;
    this.mark.visible = false;
    for (const object of [this.lines, this.pictures, this.mark]) {
      object.frustumCulled = false;
      object.userData.staging = true;
    }
    this.add(this.lines, this.pictures, this.mark);
    void this.load(shots, loaded);
  }

  /** The view that shows the cameras, to be drawn again as their photos come in. */
  showIn(view: OrbitView): void {
    this.view = view;
    view.invalidate();
  }

  colour(of: (frame: string) => THREE.Color): void {
    this.lines.colour(of);
    this.view?.invalidate();
  }

  /** Mark the camera of FRAME in COLOUR, or none. */
  choose(frame: string | null, colour: string): void {
    const chosen = this.frustums.find((f) => f.frame === frame);
    this.mark.visible = chosen !== undefined;
    if (chosen) {
      const { apex, corners } = chosen;
      this.mark.geometry.dispose();
      this.mark.geometry = new THREE.BufferGeometry().setFromPoints(
        corners.flatMap((corner, i) => [apex, corner, corner, corners[(i + 1) % 4]]),
      );
      this.mark.material.color.set(colour);
    }
    this.view?.invalidate();
  }

  /** The frame whose camera or photo VIEW shows at (X, Y) in CSS pixels, or null. */
  at(view: OrbitView, x: number, y: number): string | null {
    const { clientWidth: width, clientHeight: height } = view.canvas;
    const ray = new THREE.Raycaster();
    ray.setFromCamera(new THREE.Vector2((2 * x) / width - 1, 1 - (2 * y) / height), view.camera);
    const [hit] = ray.intersectObject(this.pictures, false);
    if (hit?.faceIndex != null) return this.frustums[Math.floor(hit.faceIndex / 2)].frame;
    return pickFrustum(this.frustums, view.camera, x, y, width, height)?.frame ?? null;
  }

  /** The frame whose photo lies over the view. */
  get through(): string | null {
    return this.photo?.visible ? this.photo.name : null;
  }

  /**
   * Stand in the camera of FRAME with its photo URL over what is there; CENTRE is what the photos are about. Null
   * goes back to where the user was.
   */
  async look(frame: string | null, url = "", centre = new THREE.Vector3(), opacity = 0.5): Promise<void> {
    const { view } = this;
    if (!view) return;
    this.photo?.removeFromParent();
    if (this.photo) disposeTree(this.photo);
    this.photo = null;
    // The other photos would stand between this one's camera and the object.
    this.lines.visible = this.pictures.visible = !this.frustums.some((f) => f.frame === frame);
    const camera = this.frustums.find((f) => f.frame === frame);
    if (!camera) {
      if (this.before) {
        view.flyTo(this.before.target, this.before.eye);
        view.chosen = this.before.chosen;
      }
      this.before = null;
      return view.invalidate();
    }
    this.before ??= view.stand;
    view.chosen = true;
    const { apex, mid, corners } = camera;
    const ahead = mid.clone().sub(apex);
    const depth = ahead.length();
    ahead.normalize();
    const reach = Math.max(depth, centre.clone().sub(apex).dot(ahead));
    // The field of view spans the shorter side of the window, and the whole photo is to fit.
    const [wide, high] = [corners[0].distanceTo(corners[1]), corners[1].distanceTo(corners[2])];
    const { width, height } = view.free;
    const side = Math.min(width, height) * Math.max(high / height, wide / width);
    const fov = 2 * THREE.MathUtils.radToDeg(Math.atan((1.04 * side) / 2 / depth));
    view.flyTo(apex.clone().addScaledVector(ahead, reach), apex, undefined, fov);
    // Drawn as far out as the object, the photo stays on it when the camera is not quite at the apex yet;
    // close to the apex, what is left of the view's damping would slide it far off behind a long lens.
    const across = corners.map((c) =>
      c
        .clone()
        .sub(apex)
        .multiplyScalar(reach / depth)
        .add(apex),
    );
    const geometry = new THREE.BufferGeometry().setFromPoints(across);
    geometry.setAttribute("uv", new THREE.Float32BufferAttribute(CORNERS.flat(), 2));
    geometry.setIndex([0, 2, 1, 0, 3, 2]);
    const photo = new THREE.Mesh(
      geometry,
      new THREE.MeshBasicMaterial({ transparent: true, opacity, depthTest: false, side: THREE.DoubleSide }),
    );
    photo.name = camera.frame;
    photo.renderOrder = 4;
    photo.frustumCulled = false;
    photo.userData.staging = true;
    this.photo = photo;
    const map = await new THREE.TextureLoader().loadAsync(url);
    if (this.photo !== photo) return map.dispose();
    map.colorSpace = THREE.SRGBColorSpace;
    photo.material.map = map;
    this.parent?.add(photo); // not in the rig, which may be hidden
    view.invalidate();
  }

  /** How much of the photo shows, 0 to 1. */
  fade(opacity: number): void {
    if (this.photo) this.photo.material.opacity = opacity;
    this.view?.invalidate();
  }

  dispose(): void {
    this.closed = true;
    clearTimeout(this.changed);
    if (this.photo) disposeTree(this.photo);
    this.photo?.removeFromParent();
    this.removeFromParent();
    disposeTree(this);
  }

  private quads(): THREE.BufferGeometry {
    const [uv, index]: number[][] = [[], []];
    this.frustums.forEach((_, i) => {
      const [column, row] = [i % this.columns, Math.floor(i / this.columns)];
      for (const [u, v] of CORNERS) uv.push((column + u) / this.columns, 1 - (row + 1 - v) / this.columns);
      index.push(...[0, 2, 1, 0, 3, 2].map((k) => 4 * i + k));
    });
    const geometry = new THREE.BufferGeometry().setFromPoints(this.frustums.flatMap((f) => f.corners));
    geometry.setAttribute("uv", new THREE.Float32BufferAttribute(uv, 2));
    geometry.setIndex(index);
    return geometry;
  }

  private async load(shots: Shot[], loaded: Map<string, ImageBitmap>): Promise<void> {
    const { cell, columns, sheet } = this;
    const put = (i: number, image: ImageBitmap) =>
      sheet.drawImage(image, (i % columns) * cell, Math.floor(i / columns) * cell, cell, cell);
    const missing = shots.flatMap(({ frame, thumb }, i) => {
      const known = loaded.get(frame);
      if (known) put(i, known);
      return known || !thumb ? [] : [{ i, frame, url: thumb(CELL) }];
    });
    const next = async (): Promise<void> => {
      for (let job = missing.shift(); job && !this.closed; job = missing.shift()) {
        const response = await fetch(job.url).catch(() => null);
        if (!response?.ok) continue; // its wires stay
        const image = await createImageBitmap(await response.blob(), { resizeWidth: CELL }).catch(() => null);
        if (!image) continue;
        loaded.set(job.frame, image);
        if (this.closed) return;
        put(job.i, image);
        this.refresh();
      }
    };
    await Promise.all(Array.from({ length: AT_ONCE }, next));
  }

  private refresh(): void {
    if (this.changed) return;
    this.changed = window.setTimeout(() => {
      this.changed = 0;
      this.pictures.material.map!.needsUpdate = true;
      this.view?.invalidate();
    }, REDRAW_MS);
  }
}

function photoMap(canvas: HTMLCanvasElement): THREE.CanvasTexture {
  const map = new THREE.CanvasTexture(canvas);
  map.colorSpace = THREE.SRGBColorSpace;
  map.anisotropy = 4;
  return map;
}
