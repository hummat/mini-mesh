import * as THREE from "three/webgpu";
import { type Files, json, type ReadOptions } from "../net/files";
import type { Artifact, SfmScene } from "../protocol.gen";
import { IDENTITY, type Matrix } from "../scene/frames";
import { meta, type Work } from "../state/work";
import { applyChannel, type Channel, disposeTree } from "./channels";
import type { Gpu } from "./gpu";
import { LIGHTS } from "./lighting";
import { extent, extentOf, kindOf, type Loaded, loadFile } from "./load";
import { homeOf, noGraphics, type OrbitView } from "./orbit";
import { matrix4 } from "./shapes";
import type { SparkLayer } from "./splats";

const VIEWS = 12; // around the model, in one picture
const SIDE = 320; // pixels of one view
/** Where a finished model is first seen from when it has no photos. */
export const FROM = new THREE.Vector3(0.35, 0.3, 1);

/** The side of the first photo of WORK, seen from slightly above: people start filming at the front. */
export async function frontOf(files: Files, work: Work): Promise<THREE.Vector3> {
  const source = work.having("sfm_model").findLast((a) => a.status === "ok" && work.toDisplay(a.frame));
  if (!source) return FROM;
  const { cameras, centre } = await json<SfmScene>(files, source);
  if (!cameras.length) return FROM;
  const place = matrix4(work.toDisplay(source.frame)!);
  const { c2w } = cameras[0];
  const from = new THREE.Vector3(c2w[3], c2w[7], c2w[11]).applyMatrix4(place);
  from.sub(new THREE.Vector3(...centre).applyMatrix4(place)).setY(0);
  return from.lengthSq() < 1e-12 ? FROM : from.normalize().setY(FROM.y);
}

/** How LOADED is first shown: colour that already holds the light of the capture must not be lit again, nor
 * may points. */
export function firstChannel(artifact: Artifact, loaded: Loaded): Channel {
  const captured = meta(artifact).radiance && loaded.colour !== "one colour";
  return loaded.kind === "points" || loaded.unlit || captured ? "base" : "lit";
}

/** A finished model in the display frame: a lit scene for the main viewport, or splats with a view of their own. */
export interface Model {
  centre: THREE.Vector3;
  radius: number;
  scene: THREE.Scene | null;
  splats: SparkLayer | null;
  dispose(): void;
}

/** Read ARTIFACT, which TO_DISPLAY places in the display frame. */
export async function loadModel(
  files: Files,
  gpu: Gpu,
  artifact: Artifact,
  toDisplay: Matrix | null,
  options: ReadOptions = {},
): Promise<Model> {
  const { name } = artifact.resources[0];
  const data = await files.bytes(artifact, name, options);
  const kind = kindOf(name, data);
  const matrix = matrix4(toDisplay ?? IDENTITY);
  if (kind === "splat") {
    const { SparkLayer } = await import("./splats");
    options.signal?.throwIfAborted();
    let splats: SparkLayer;
    try {
      splats = new SparkLayer();
    } catch (error) {
      noGraphics(error);
    }
    try {
      const { centre, radius } = await splats.load(name, data, matrix);
      return { centre, radius, scene: null, splats, dispose: () => splats.dispose() };
    } catch (error) {
      splats.dispose();
      throw error;
    }
  }
  const [{ lighting }, loaded] = await Promise.all([gpu.get(), loadFile(files, artifact, name, data, kind)]);
  const group = new THREE.Group().add(loaded.object);
  group.applyMatrix4(matrix);
  applyChannel(group, firstChannel(artifact, loaded));
  const scene = new THREE.Scene().add(group);
  scene.environment = await lighting.get("room");
  scene.environmentIntensity = LIGHTS.room.intensity;
  const placed =
    loaded.positions && new THREE.BufferAttribute(loaded.positions.slice(), 3).applyMatrix4(matrix);
  const bounds = placed ? extent(placed.array) : extentOf(group);
  return { ...bounds, scene, splats: null, dispose: () => disposeTree(scene) };
}

/** Pictures of MODEL from all round, the first from FRONT, side by side on a transparent ground. The main viewport must be idle. */
export async function turntable(
  model: Model,
  front: THREE.Vector3,
  gpu: Gpu,
  signal: AbortSignal,
): Promise<Blob> {
  let view: OrbitView;
  let draw: () => Promise<void>;
  if (model.splats) {
    view = model.splats;
    draw = () => model.splats!.drawNow();
  } else {
    const { viewport } = await gpu.get();
    viewport.layout = viewport.beforeDraw = null;
    viewport.setPanes([{ scene: model.scene!, rect: null }]);
    viewport.setToneMapping(true);
    view = viewport;
    draw = () => viewport.drawNow();
  }
  view.setSquare(SIDE);
  const strip = new OffscreenCanvas(VIEWS * SIDE, SIDE);
  const context = strip.getContext("2d", { willReadFrequently: true })!;
  const up = new THREE.Vector3(0, 1, 0);
  for (let i = 0; i < VIEWS; i++) {
    const from = front.clone().applyAxisAngle(up, (2 * Math.PI * i) / VIEWS);
    view.setHome(homeOf(model.centre, model.radius, from, up, view.camera.fov));
    // The first frame with new materials can miss some of them.
    for (let turns = i ? 1 : 2; turns; turns--) {
      await draw();
      signal.throwIfAborted();
    }
    context.drawImage(view.canvas, i * SIDE, 0, SIDE, SIDE);
    const { data } = context.getImageData(i * SIDE, 0, SIDE, SIDE);
    if (!data.some((v, at) => at % 4 === 3 && v > 0)) throw new Error("the model did not show");
  }
  return strip.convertToBlob({ type: "image/webp", quality: 0.86 });
}
