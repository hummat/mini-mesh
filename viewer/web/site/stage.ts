import * as THREE from "three/webgpu";
import type { Artifact } from "../src/protocol.gen";
import {
  applyChannel,
  type Channel,
  disposeTree,
  errorScale,
  isLit,
  setErrors,
} from "../src/render/channels";
import { Gpu } from "../src/render/gpu";
import { LIGHTS, type Light } from "../src/render/lighting";
import { kindOf, loadFile } from "../src/render/load";
import type { OrbitView } from "../src/render/orbit";
import { matrix4 } from "../src/render/shapes";
import type { SparkLayer } from "../src/render/splats";
import { Studio } from "../src/render/studio";
import type { Viewport } from "../src/render/viewport";
import { IDENTITY, type Matrix } from "../src/scene/frames";
import { isSplat, type Model, type PlaceView, type Surface } from "./catalogue";
import type { Overlay } from "./overlay";
import { RemoteFiles } from "./remote";

const Z_UP: Matrix = [1, 0, 0, 0, 0, 0, 1, 0, 0, -1, 0, 0, 0, 0, 0, 1];
const UP = new THREE.Vector3(0, 1, 0);
const FROM_ABOVE = 0.3; // height of the first view, for a horizontal distance of 1
const FILL = { painted: 1.6, clay: 0.8 }; // light beside the key lamp, as in the app

const MARGIN = 1.1; // room around a mesh in the first view
const HIDES = 0.05; // how far in front of a mesh its splats still hide behind it, as a share of the sharp radius

/** The app's channels, and the triangles drawn on the plain shape. */
export type Look = Channel | "wire";

/** The camera of a photo in the frame of the model's file: camera to world by rows, in pixels otherwise. */
export interface PhotoCamera {
  c2w: number[];
  fy: number;
  cx: number;
  cy: number;
  w: number;
  h: number;
}

interface Shown {
  view: OrbitView;
  /** The upright cylinder around a mesh, for its first view; splats bring their own. */
  extent?: Studio["extent"];
  dispose(): void;
}

/** The edges of the triangles of PART, which has its clay material, drawn over it. */
function edgesOf(part: THREE.Mesh): THREE.Mesh {
  // The surface steps back a little, so that it hides the edges behind it but not its own.
  Object.assign(part.material, { polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1 });
  const lines = new THREE.Mesh(
    part.geometry,
    new THREE.MeshBasicMaterial({ color: 0x192023, wireframe: true, transparent: true, opacity: 0.3 }),
  );
  lines.userData.staging = true; // keeps its material when the channel changes
  part.add(lines);
  return lines;
}

/** One model at a time, on the app's own 3D view. */
export class Stage {
  private readonly host: HTMLElement;
  private readonly clear: HTMLElement;
  private readonly files: RemoteFiles;
  private readonly gpu = new Gpu(new URLSearchParams(location.search).has("webgl"));
  private shown: Shown | null = null;
  private meshes: {
    scene: THREE.Scene;
    group: THREE.Group;
    viewport: Viewport;
    studio: Studio;
    parts: THREE.Mesh[];
    /** The same surface with its distances from the exact one, once someone asked for them. */
    measured?: THREE.Object3D;
  } | null = null;
  private splats: {
    layer: SparkLayer;
    look: Surface | null;
    loading?: Promise<Overlay>;
    overlay?: Overlay;
  } | null = null;
  private look: Look = "lit";
  /** The edges over each part of the mesh, once someone asked for them. */
  private edges: THREE.Mesh[] = [];
  /** The surroundings that light and stand behind a mesh, or null for the studio on a plain ground. */
  private light: Light | null = null;
  private fill = FILL.painted;
  private model: Model | null = null;
  private abort = new AbortController();

  /** The canvas goes into HOST and centres the model in the part of it that CLEAR covers. */
  constructor(host: HTMLElement, clear: HTMLElement, assets: string) {
    this.host = host;
    this.clear = clear;
    this.files = new RemoteFiles(assets);
    // The view nearly fills the window, so the wheel scrolls the page until a click on the model. From then on it
    // zooms, as Ctrl and the wheel or a pinch always do, until the pointer leaves.
    let entered = false;
    host.addEventListener("pointerdown", () => {
      entered = true;
    });
    host.addEventListener("pointerleave", () => {
      entered = false;
    });
    host.addEventListener(
      "wheel",
      (event) => {
        if (!entered && !event.ctrlKey && !event.metaKey) event.stopPropagation();
      },
      { capture: true, passive: true },
    );
  }

  /** Bring the camera to FACTOR times its distance. */
  zoom(factor: number): void {
    this.shown?.view.zoom(factor);
  }

  /** Back to the first view. */
  reset(): void {
    this.shown?.view.reset();
  }

  /** Turn the model by ACROSS and DOWN steps, or with SLIDE move it. */
  nudge(across: number, down: number, slide: boolean): void {
    if (!this.shown) return;
    const { view } = this.shown;
    view.chosen = true;
    if (slide) return view.controls.pan(-40 * across, -40 * down);
    view.controls.rotateLeft(-0.1 * across);
    view.controls.rotateUp(-0.1 * down);
  }

  /** Load MODEL and put it in the place of the present one. False if another call came in between. */
  async show(model: Model, onProgress: (share: number) => void): Promise<boolean> {
    this.abort.abort();
    this.abort = new AbortController();
    const { signal } = this.abort;
    const artifact = { resources: [{ name: model.file, size: model.size }] } as Artifact;
    const data = await this.files.bytes(artifact, model.file, { signal, onProgress });
    const matrix = matrix4(model.up === "z" ? Z_UP : IDENTITY);
    const next = isSplat(model)
      ? await this.splat(model, data, matrix, signal)
      : await this.mesh(model, artifact, data, matrix, signal);
    if (!next) return false;
    this.model = model;
    this.shown = next;
    this.home();
    // The first frames can lack materials or splats, and the caller shows the canvas after this.
    for (let i = 0; i < 3; i++) {
      await new Promise<void>((done) => {
        const drawn = () => {
          next.view.drawn.delete(drawn);
          done();
        };
        next.view.drawn.add(drawn);
        next.view.invalidate();
      });
      if (signal.aborted) return false;
    }
    if (!isSplat(model)) next.view.circle();
    return true;
  }

  /** Show the mesh in FILE among the splats, or with null take it out again. Rejects if it cannot be loaded. */
  async surface(look: Surface | null, file: string, size: number): Promise<void> {
    const { splats, model } = this;
    if (!splats || !model?.overlay) return;
    splats.look = look;
    if (look && !splats.overlay) {
      const artifact = { resources: [{ name: file, size }] } as Artifact;
      const { signal } = this.abort;
      splats.loading ??= this.files.bytes(artifact, file, { signal }).then(async (data) => {
        const [{ Overlay }, { object, meshes }] = await Promise.all([
          import("./overlay"),
          loadFile(this.files, artifact, file, data, "gltf"),
        ]);
        const matrix = matrix4([...model.overlay!.matrix, 0, 0, 0, 1] as unknown as Matrix);
        matrix.premultiply(matrix4(model.up === "z" ? Z_UP : IDENTITY));
        const { clear = 1 } = model.view as PlaceView;
        return new Overlay(meshes, object, matrix, HIDES * clear);
      });
      let overlay: Overlay;
      try {
        overlay = await splats.loading;
      } catch (error) {
        splats.loading = undefined;
        throw error;
      }
      if (this.splats !== splats) return overlay.dispose();
      if (!splats.overlay) {
        splats.overlay = overlay;
        splats.layer.overlays.add(overlay.group);
      }
    }
    splats.overlay?.show(splats.look);
    splats.layer.invalidate();
  }

  /** Show LOOK of a mesh; splats have only their colour. Rejects if the distances for "error" cannot be loaded. */
  async channel(look: Look): Promise<void> {
    const { meshes } = this;
    if (!meshes) return;
    this.look = look;
    if (look === "error") {
      meshes.measured ??= await this.measured();
      if (this.meshes !== meshes) return disposeTree(meshes.measured);
      if (this.look !== look) return;
      if (!meshes.measured.parent) meshes.group.add(meshes.measured);
    }
    if (meshes.measured) {
      meshes.measured.visible = look === "error";
      meshes.group.children[0].visible = look !== "error";
    }
    const channel = look === "wire" ? "clay" : look;
    applyChannel(meshes.scene, channel);
    if (look === "wire" && !this.edges.length) this.edges = meshes.parts.map(edgesOf);
    for (const lines of this.edges) lines.visible = look === "wire";
    this.fill = channel === "clay" ? FILL.clay : FILL.painted;
    if (!this.light) meshes.scene.environmentIntensity = this.fill;
    meshes.viewport.setToneMapping(isLit(channel));
  }

  private async measured(): Promise<THREE.Object3D> {
    const { file, size } = this.model!.truth!;
    const artifact = { resources: [{ name: file, size }] } as Artifact;
    const { signal } = this.abort;
    const data = await this.files.bytes(artifact, file, { signal });
    const { object, meshes } = await loadFile(this.files, artifact, file, data, "gltf");
    // One value a vertex: the file keeps it as a share of the scale, in the colour that every viewer reads.
    const values = meshes.flatMap(({ geometry: { attributes } }) =>
      Array.from({ length: attributes.position.count }, (_, i) => attributes.color.getX(i)),
    );
    setErrors(meshes, Float32Array.from(values));
    errorScale.value = 1;
    return object;
  }

  /** A PNG of LOOK through the camera of a photo, on a transparent ground, as a data address. The canvas has to have
   * the photo's shape. */
  async through({ c2w, fy, cx, cy, w, h }: PhotoCamera, look: Look): Promise<string> {
    await this.channel(look);
    const { view } = this.shown!;
    const { camera } = view;
    this.meshes?.scene.traverse((o) => {
      if (o.userData.staging && !this.edges.includes(o as THREE.Mesh)) o.visible = false; // the ground's shadow
    });
    const place = matrix4([...c2w.slice(0, 12), 0, 0, 0, 1] as unknown as Matrix).premultiply(
      matrix4(this.model!.up === "z" ? Z_UP : IDENTITY),
    );
    const near = 0.01;
    const stand = () => {
      place.decompose(camera.position, camera.quaternion, new THREE.Vector3());
      camera.updateMatrixWorld();
      camera.projectionMatrix.makePerspective(
        (-cx / fy) * near,
        ((w - cx) / fy) * near,
        (cy / fy) * near,
        ((cy - h) / fy) * near,
        near,
        100,
        camera.coordinateSystem,
      );
      camera.projectionMatrixInverse.copy(camera.projectionMatrix).invert();
    };
    view.controls.enabled = false;
    for (let i = 0; i < 8; i++) {
      stand();
      await view.drawNow();
      if (!this.meshes) await new Promise((done) => setTimeout(done, 250)); // splats sort themselves meanwhile
    }
    stand();
    return view.picture().toDataURL();
  }

  /** Put meshes into LIGHT, a panorama, or with null back onto the plain ground. Rejects if it cannot be loaded. */
  async backdrop(light: Light | null): Promise<void> {
    const { lighting } = await this.gpu.get();
    const surroundings = await lighting.get(light ?? "fill");
    this.light = light;
    if (!this.meshes) return;
    const { scene, studio, viewport } = this.meshes;
    scene.environment = surroundings;
    scene.environmentIntensity = light ? LIGHTS[light].intensity : this.fill;
    scene.background = light ? surroundings : null;
    scene.backgroundBlurriness = 0.15;
    scene.backgroundRotation.copy(scene.environmentRotation);
    studio.keyed = light !== "photostudio"; // outdoors the key lamp is the sun
    viewport.invalidate();
  }

  /** A PNG of the model from DEGREES beside the first view, on a transparent ground, as a data address. */
  async picture(degrees: number): Promise<string> {
    const { view } = this.shown!;
    this.home(degrees);
    // The first frame with new materials can miss some of them, and shadows take several to form.
    if (this.meshes) for (let i = 0; i < 40; i++) await view.drawNow();
    // Splats sort themselves while the page draws them.
    else await new Promise((done) => setTimeout(done, 2000));
    return view.picture().toDataURL();
  }

  private home(turned = 0): void {
    const { shown, model } = this;
    if (!shown || !model) return;
    const { view, extent } = shown;
    if (typeof model.view === "number") {
      const { centre, height, radius } = extent!;
      const angle = THREE.MathUtils.degToRad(model.view + turned);
      const from = new THREE.Vector3(Math.sin(angle), FROM_ABOVE, Math.cos(angle)).normalize();
      // The field of view spans the shorter side of the free part.
      const { free, camera } = view;
      const slope = Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)) / Math.min(free.width, free.height);
      const tall = (height / 2) * Math.hypot(from.x, from.z) + radius * from.y;
      const away = Math.max(tall / free.height, radius / free.width) / slope;
      const distance = MARGIN * away + radius;
      const eye = centre.clone().addScaledVector(from, distance);
      return view.setHome({ centre, eye, up: UP, near: distance / 100, far: distance * 100 });
    }
    const target = new THREE.Vector3(...model.view.target);
    const eye = new THREE.Vector3(...model.view.eye).sub(target);
    const up = model.view.up ? new THREE.Vector3(...model.view.up) : UP;
    eye.applyAxisAngle(up, THREE.MathUtils.degToRad(turned)).add(target);
    view.setHome({ centre: target, eye, up, near: 0.01, far: 100 });
    const { limits } = model.view;
    if (!limits) return;
    const { controls } = view;
    // A little panning; far from this centre the photos say nothing.
    controls.cursor.copy(target);
    controls.maxTargetRadius = 0.25 * eye.distanceTo(target);
    [controls.minPolarAngle, controls.maxPolarAngle] = limits.polar;
    [controls.minDistance, controls.maxDistance] = limits.distance;
    if (limits.azimuth) [controls.minAzimuthAngle, controls.maxAzimuthAngle] = limits.azimuth;
    controls.update();
  }

  private async mesh(
    model: Model,
    artifact: Artifact,
    data: ArrayBuffer,
    matrix: THREE.Matrix4,
    signal: AbortSignal,
  ): Promise<Shown | null> {
    const kind = kindOf(model.file, data);
    if (kind === "splat") throw new Error(`${model.file} holds splats`);
    const [{ viewport, lighting }, loaded] = await Promise.all([
      this.gpu.get(),
      loadFile(this.files, artifact, model.file, data, kind),
    ]);
    const environment = await lighting.get("fill");
    if (signal.aborted) {
      disposeTree(loaded.object);
      return null;
    }
    this.shown?.dispose();
    const group = new THREE.Group().add(loaded.object);
    group.applyMatrix4(matrix);
    const scene = new THREE.Scene().add(group);
    scene.environment = environment;
    scene.environmentIntensity = FILL.painted;
    applyChannel(scene, "lit"); // the loader leaves the materials to this
    const studio = new Studio(viewport.renderer, scene, loaded.meshes);
    studio.grid.visible = false;
    const angle = THREE.MathUtils.degToRad(model.view as number);
    scene.environmentRotation.y = angle;
    viewport.beforeDraw = () => {
      if (studio.turn(angle)) viewport.invalidate();
    };
    viewport.layout = null;
    viewport.setPanes([{ scene, rect: null }]);
    viewport.setToneMapping(true);
    viewport.mount(this.host, this.clear);
    this.meshes = { scene, group, viewport, studio, parts: loaded.meshes };
    this.edges = [];
    if (this.light) await this.backdrop(this.light);
    return {
      view: viewport,
      extent: studio.extent,
      dispose: () => {
        studio.dispose();
        viewport.beforeDraw = null;
        viewport.setPanes([]);
        viewport.unmount();
        disposeTree(scene);
        this.meshes = null;
      },
    };
  }

  private async splat(
    model: Model,
    data: ArrayBuffer,
    matrix: THREE.Matrix4,
    signal: AbortSignal,
  ): Promise<Shown | null> {
    // Its own download, since most models are meshes.
    const splats = await import("../src/render/splats");
    if (signal.aborted) return null;
    const layer: SparkLayer = new splats.SparkLayer();
    await layer.load(model.file, data, matrix);
    if (signal.aborted) {
      layer.dispose();
      return null;
    }
    const { target, clear } = model.view as PlaceView;
    if (clear && !new URLSearchParams(location.search).has("sharp"))
      layer.soften(new THREE.Vector3(...target), clear); // `cli.ts` compares without the blur
    this.shown?.dispose();
    layer.mount(this.host, this.clear);
    const splatted: NonNullable<Stage["splats"]> = { layer, look: null };
    this.splats = splatted;
    return {
      view: layer,
      dispose: () => {
        splatted.overlay?.dispose();
        layer.dispose();
        this.splats = null;
      },
    };
  }
}
