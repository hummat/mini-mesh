import * as THREE from "three/webgpu";
import { type Files, floats, json, octets } from "../net/files";
import type { Artifact, PrepFrame, PrepScene } from "../protocol.gen";
import { disposeTree } from "../render/channels";
import {
  type Frustum,
  FrustumLines,
  frustum,
  onCanvasClick,
  PhotoPlane,
  pickFrustum,
  spritePoints,
} from "../render/shapes";
import { frustumPoints } from "../scene/cameras";
import { css, fill, h } from "../ui/dom";
import { count, fixed, percent, stem } from "../ui/format";
import { ScenePanel } from "./canvas";
import {
  bigFacts,
  emptyNotice,
  factsTable,
  notice,
  problemOf,
  stageState,
  type View,
  type ViewContext,
} from "./view";

type Flag = PrepFrame["flags"][number];
const FLAGS: Record<Flag, { label: string; colour: string }> = {
  empty: { label: "empty mask", colour: "--flag-empty" },
  hull: { label: "disagrees with hull", colour: "--flag-hull" },
  border: { label: "touches border", colour: "--flag-border" },
  unposed: { label: "no pose", colour: "--flag-unposed" },
};
const worst = (frame: PrepFrame) => (frame.flags.length ? FLAGS[frame.flags[0]].colour : "--ok");

/** The input image a frame was made from, where its name says more than the frame's own. */
const sourceOf = (frame: PrepFrame) =>
  frame.source && stem(frame.source) !== frame.name ? ` · ${frame.source}` : "";

const flagBadges = (frame: PrepFrame) =>
  frame.flags.map((f) => h("span", { class: "flag", style: `--c: var(${FLAGS[f].colour})` }, FLAGS[f].label));

interface Data {
  artifact: Artifact;
  scene: PrepScene;
  points: Float32Array | null;
  colours: Uint8Array | null;
  voxels: Float32Array | null;
}

async function read(files: Files, artifact: Artifact): Promise<Data> {
  const scene = await json<PrepScene>(files, artifact);
  const [points, colours, voxels] = await Promise.all([
    scene.points && floats(files, artifact, scene.points),
    scene.colours && octets(files, artifact, scene.colours),
    scene.voxels && floats(files, artifact, scene.voxels),
  ]);
  return { artifact, scene, points, colours, voxels };
}

/** Is the processed data fit for training? Poses, points and hull next to every frame, the worst first. */
export class PrepView implements View {
  readonly scene = h("div");
  readonly over = h("div");
  readonly tools = h("div");
  readonly task = h("div");
  readonly drawers = { photos: h("section", { hidden: true }) };
  readonly starts = "photos" as const;
  private readonly ctx: ViewContext;
  private shown = "";
  private panel: PrepPanel | null = null;
  private disposed = false;

  constructor(ctx: ViewContext) {
    this.ctx = ctx;
    this.update();
  }

  get orbit() {
    return this.panel?.orbit ?? null;
  }

  update(): void {
    const { work } = this.ctx;
    const artifact = work.having("prep").at(-1);
    const id = artifact ? `${artifact.id}:${artifact.rev}:${artifact.status}` : "";
    if (artifact && id === this.shown) return;
    this.shown = id;
    if (artifact) return void this.show(artifact);
    const { prep } = work;
    const inspect = !work.run || stageState(work, "process") === "skipped"; // a run makes its own preview
    if (inspect && prep?.state === "missing") this.ctx.buildPrep?.();
    if (inspect && (prep?.state === "building" || (prep?.state === "missing" && this.ctx.buildPrep)))
      fill(
        this.over,
        notice("busy", "Checking every photo", h("p", null, "The first look at a dataset takes a while.")),
      );
    else if (inspect && prep?.state === "failed")
      fill(this.over, notice("failed", "The check of the photos failed", h("p", null, prep.problem ?? "")));
    else fill(this.over, emptyNotice(work, "process", "This dataset is not prepared for training yet"));
  }

  private async show(artifact: Artifact): Promise<void> {
    const problem = problemOf(artifact);
    if (problem) return fill(this.over, problem);
    if (!this.panel) fill(this.over, notice("busy", "Loading the photos"));
    try {
      const data = await read(this.ctx.files, artifact);
      if (this.disposed || !this.shown.startsWith(`${artifact.id}:${artifact.rev}:`)) return;
      this.panel?.dispose();
      const { panel } = this;
      const next = new PrepPanel(this.ctx, data);
      this.panel = next;
      fill(this.scene, next.el);
      fill(this.over, next.legend);
      fill(this.tools, next.tools);
      fill(this.task, next.header());
      fill(this.drawers.photos, next.photos);
      this.drawers.photos.hidden = false;
      if (!panel) this.ctx.changed();
      await next.start();
      this.ctx.changed();
    } catch (error) {
      if (!this.disposed)
        fill(this.over, notice("failed", "The photos did not load", h("p", null, (error as Error).message)));
    }
  }

  key(event: KeyboardEvent): boolean {
    return this.panel?.key(event) ?? false;
  }

  recolour(): void {
    this.panel?.recolour();
  }

  dispose(): void {
    this.disposed = true;
    this.panel?.dispose();
  }
}

class PrepPanel {
  readonly photos: HTMLElement;
  private readonly ctx: ViewContext;
  private readonly data: Data;
  private readonly frames: PrepFrame[];
  private readonly panel = new ScenePanel("Camera poses, SfM points and mask hull");
  private readonly frustums: Frustum[];
  private readonly lines: FrustumLines;
  private readonly photo = new PhotoPlane();
  private readonly detail = h("div", { class: "frame-detail" });
  private readonly cards: HTMLButtonElement[];
  private readonly tinted: [THREE.Color, string][] = [];
  private filters: HTMLButtonElement[] = [];
  private selected = -1;
  private flaggedOnly = false;
  private stopPicking: (() => void) | null = null;

  constructor(ctx: ViewContext, data: Data) {
    this.ctx = ctx;
    this.data = data;
    this.frames = data.scene.frames;
    this.frustums = this.frames.flatMap((f) =>
      f.camera ? [frustum(f.name, frustumPoints(f.camera, data.scene.frustum_depth))] : [],
    );
    this.lines = new FrustumLines(this.frustums);
    this.cards = this.frames.map((frame, i) => this.card(frame, i));
    this.photos = this.strip();
  }

  get el(): HTMLElement {
    return this.panel.el;
  }

  get tools(): HTMLElement {
    return this.panel.switches;
  }

  get legend(): HTMLElement {
    return h("details", { class: "key" }, h("summary", null, "Colours"), this.panel.legend);
  }

  get orbit() {
    return this.panel.viewport;
  }

  async start(): Promise<void> {
    this.panel.setLayers(this.layers());
    this.panel.setLegend(this.meanings());
    if (!(await this.panel.attach(this.ctx))) return;
    const viewport = this.panel.viewport!;
    viewport.setHome(this.home());
    this.stopPicking = onCanvasClick(viewport.canvas, (x, y) => {
      const { clientWidth, clientHeight } = viewport.canvas;
      const hit = this.lines.parent?.visible
        ? pickFrustum(this.frustums, viewport.camera, x, y, clientWidth, clientHeight)
        : null;
      if (!hit) return;
      const index = this.frames.findIndex((f) => f.name === hit.frame);
      if (this.flaggedOnly && !this.frames[index].flags.length) this.filter(false);
      this.select(index);
    });
    const known = this.frames.findIndex((f) => f.name === this.ctx.selection.frame);
    this.select(Math.max(known, 0), known >= 0);
  }

  key(event: KeyboardEvent): boolean {
    if (event.key !== "ArrowRight" && event.key !== "ArrowLeft") return false;
    const step = event.key === "ArrowRight" ? 1 : -1;
    let i = this.selected < 0 ? (step > 0 ? 0 : this.frames.length - 1) : this.selected + step;
    while (this.frames[i] && this.cards[i].hidden) i += step;
    this.select(i);
    return true;
  }

  recolour(): void {
    for (const [colour, name] of this.tinted) colour.set(css(name));
    this.colourFrustums();
  }

  dispose(): void {
    this.stopPicking?.();
    this.photo.hide();
    disposeTree(this.panel.scene);
    this.panel.dispose();
  }

  /** The numbers of the whole dataset, for the card. */
  header(): Node[] {
    const { summary: s, warnings } = this.data.scene;
    const rows: [string, string][] = [];
    if (s.posed < s.inputs) rows.push(["photos without a place", count(s.inputs - s.posed)]);
    if (s.masked !== null) rows.push(["with a cut-out", count(s.masked)]);
    if (s.voxels !== null)
      rows.push(["blocks in the rough shape", count(s.voxels)], ["radius", fixed(s.radius, 4)]);
    const flagged = this.frames.filter((f) => f.flags.length).length;
    return [
      bigFacts([
        ["photos in use", count(s.posed)],
        ["to check", count(flagged)],
      ]),
      factsTable(rows),
      warnings.length
        ? h(
            "ul",
            { class: "warnings" },
            warnings.map((w) => h("li", null, w)),
          )
        : h("p", { class: "fine" }, "No warnings"),
    ];
  }

  private layers() {
    const { scene, points, colours, voxels } = this.data;
    const layers: { key: string; label: string; object: THREE.Object3D }[] = [];
    // PointsMaterial's size in the old page was tan(20 degrees) of a world unit at this field of view.
    const scale = Math.tan(THREE.MathUtils.degToRad(20));
    if (points?.length && colours) {
      const size = scale * (scene.bound ? scene.bound.radius * 0.012 : scene.distance * 0.004);
      layers.push({
        key: "points",
        label: "SfM points",
        object: spritePoints({ positions: points, colours, size }),
      });
    }
    if (voxels?.length) {
      const hull = spritePoints({
        positions: voxels,
        colours: css("--hull"),
        size: scale * scene.step * 1.6,
        opacity: 0.55,
      });
      this.tinted.push([hull.material.color, "--hull"]);
      layers.push({ key: "hull", label: "Hull", object: hull });
    }
    if (scene.bound) {
      const centre = new THREE.Vector3(...scene.bound.center);
      const half = new THREE.Vector3(...scene.bound.half_extents);
      const box = new THREE.Box3Helper(
        new THREE.Box3(centre.clone().sub(half), centre.clone().add(half)),
        new THREE.Color(css("--hull")),
      );
      this.tinted.push([(box.material as THREE.LineBasicMaterial).color, "--hull"]);
      layers.push({ key: "box", label: "Object box", object: box });
      if (scene.sphere) {
        const sphere = new THREE.LineSegments(
          new THREE.WireframeGeometry(new THREE.SphereGeometry(scene.sphere, 24, 12)),
          new THREE.LineBasicMaterial({ color: css("--accent"), transparent: true, opacity: 0.35 }),
        );
        sphere.position.copy(centre);
        sphere.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), new THREE.Vector3(...scene.up));
        this.tinted.push([sphere.material.color, "--accent"]);
        layers.push({ key: "sphere", label: "Training sphere", object: sphere });
      }
    }
    layers.push({ key: "cameras", label: "Cameras", object: new THREE.Group().add(this.lines, this.photo) });
    return layers;
  }

  private meanings() {
    const { scene } = this.data;
    const flags = Object.entries(FLAGS)
      .filter(([key]) => scene.summary.masked !== null || key === "unposed") // unmasked data has no mask flags
      .map(([, { label, colour }]) => ({ label, colour }));
    const rows = [...flags, { label: "no flag", colour: "--ok" }];
    if (scene.voxels) {
      rows.push({ label: "hull, its outline in thumbnails", colour: "--hull" });
      rows.push({ label: "mask outside the hull", colour: "--extra" });
    }
    if (scene.sphere) rows.push({ label: "sphere the object is scaled into", colour: "--accent" });
    return rows;
  }

  /** Beside the worst frame's camera, so that its frustum shows from the side. */
  private home() {
    const { scene } = this.data;
    const centre = new THREE.Vector3(...scene.centre);
    const up = new THREE.Vector3(...scene.up);
    const first = this.frustums.find((f) => f.frame === this.frames[0].name) ?? this.frustums[0];
    const toward = first ? first.apex.clone().sub(centre) : new THREE.Vector3(1, 0, 0);
    const side = toward.addScaledVector(up, -toward.dot(up)).cross(up);
    if (side.lengthSq() < 1e-12)
      side.set(Math.abs(up.x) < 0.9 ? 1 : 0, Math.abs(up.x) < 0.9 ? 0 : 1, 0).cross(up);
    const eye = centre
      .clone()
      .addScaledVector(side.normalize().addScaledVector(up, 0.7).normalize(), 3.2 * scene.distance);
    return { centre, eye, up, near: scene.distance / 1000, far: scene.distance * 100 };
  }

  private thumb(frame: PrepFrame, props: Record<string, unknown> = {}): HTMLElement {
    if (!frame.thumb) return h("div", { class: "no-image" }, "no image");
    return h("img", { src: this.ctx.files.url(this.data.artifact, frame.thumb), alt: "", ...props });
  }

  /** Width over height of the first posed frame's thumbnail, within what a card can hold. */
  private shape(): number {
    const { camera, crop } = this.frames.find((f) => f.camera) ?? {};
    if (!camera) return 1;
    const [u0, v0, u1, v1] = crop ?? [0, 0, 1, 1];
    const shape = (camera.width * (u1 - u0)) / (camera.height * (v1 - v0));
    return Math.min(1.8, Math.max(0.6, shape));
  }

  private card(frame: PrepFrame, index: number): HTMLButtonElement {
    const numbers =
      frame.iou !== null
        ? `IoU ${fixed(frame.iou, 2)} · out ${percent(frame.extra)}`
        : frame.mask !== null
          ? `mask ${percent(frame.mask)}`
          : "";
    return h(
      "button",
      {
        type: "button",
        class: "card",
        style: `--c: var(${worst(frame)})`,
        onclick: () => this.select(index, false),
      },
      this.thumb(frame, { loading: "lazy" }),
      h(
        "span",
        { class: "name", title: frame.source ? `${frame.name} (${frame.source})` : frame.name },
        frame.name.replace("frame_", "#") + sourceOf(frame),
      ),
      h("span", { class: "flags" }, flagBadges(frame)),
      h("span", { class: "num" }, numbers),
    );
  }

  private strip(): HTMLElement {
    const flagged = this.frames.filter((f) => f.flags.length).length;
    const button = (text: string, only: boolean) =>
      h("button", { type: "button", "aria-pressed": String(!only), onclick: () => this.filter(only) }, text);
    this.filters = [button(`All ${this.frames.length}`, false), button(`Flagged ${flagged}`, true)];
    return h(
      "div",
      { class: "photo-list" },
      this.detail,
      h(
        "div",
        { class: "side-head" },
        h("div", { class: "segmented" }, this.filters),
        h("span", { class: "hint" }, "Worst first ", h("kbd", null, "←"), " ", h("kbd", null, "→")),
      ),
      h("div", { class: "cards", style: `--shape: ${this.shape()}` }, this.cards),
    );
  }

  private filter(flaggedOnly: boolean): void {
    this.flaggedOnly = flaggedOnly;
    this.filters.forEach((b, i) => {
      b.setAttribute("aria-pressed", String(flaggedOnly === (i === 1)));
    });
    this.cards.forEach((card, i) => {
      card.hidden = flaggedOnly && !this.frames[i].flags.length;
    });
  }

  private select(index: number, scroll = true): void {
    const frame = this.frames[index];
    if (!frame) return;
    this.cards[this.selected]?.removeAttribute("aria-current");
    this.selected = index;
    this.ctx.selection.frame = frame.name;
    this.cards[index].setAttribute("aria-current", "true");
    if (scroll) this.cards[index].scrollIntoView({ block: "nearest" });
    this.describe(frame);
    this.colourFrustums();
    const camera = this.frustums.find((f) => f.frame === frame.name);
    this.photo.hide();
    if (camera && frame.thumb) {
      const url = this.ctx.files.url(this.data.artifact, frame.thumb);
      void this.photo.show(camera, url, frame.crop ?? undefined).then(this.panel.viewport?.invalidate);
    }
  }

  private describe(frame: PrepFrame): void {
    const rows: [string, string][] = [
      ["IoU with hull", fixed(frame.iou)],
      ["mask outside hull", percent(frame.extra)],
      ["hull outside mask", percent(frame.lost)],
      ["mask of image", percent(frame.mask)],
      ["mask on border", percent(frame.border)],
    ];
    const camera = this.frustums.find((f) => f.frame === frame.name);
    fill(
      this.detail,
      frame.thumb && this.thumb(frame, { alt: `Frame ${frame.name} with its mask and hull outline` }),
      h(
        "div",
        null,
        h("strong", null, frame.name, sourceOf(frame)),
        h(
          "div",
          { class: "flags" },
          frame.flags.length
            ? flagBadges(frame)
            : h("span", { class: "flag", style: "--c: var(--ok)" }, "no flag"),
        ),
        factsTable(rows.filter(([, value]) => value !== "–")),
        h(
          "button",
          { type: "button", disabled: !camera, onclick: () => camera && this.lookThrough(camera) },
          "View from this camera",
        ),
      ),
    );
  }

  private lookThrough({ apex, mid }: Frustum): void {
    const viewport = this.panel.viewport;
    if (!viewport) return;
    const forward = mid.clone().sub(apex).normalize();
    const centre = new THREE.Vector3(...this.data.scene.centre);
    // Just behind the camera, so that its frustum and image stay in view.
    viewport.camera.position.copy(apex).addScaledVector(forward, -0.3 * apex.distanceTo(mid));
    viewport.controls.target.copy(apex).addScaledVector(forward, apex.distanceTo(centre));
    viewport.invalidate();
  }

  private colourFrustums(): void {
    const byName = new Map(this.frames.map((f) => [f.name, f]));
    const chosen = this.frames[this.selected]?.name;
    this.lines.colour((name) => {
      if (name === chosen) return new THREE.Color(css("--fg"));
      const frame = byName.get(name)!;
      const colour = new THREE.Color(css(worst(frame)));
      return frame.flags.length ? colour : colour.lerp(new THREE.Color(css("--view")), 0.3);
    });
    this.panel.viewport?.invalidate();
  }
}
