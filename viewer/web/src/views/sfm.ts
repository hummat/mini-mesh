import * as THREE from "three/webgpu";
import { floats, json, octets } from "../net/files";
import type { Artifact, Camera, SfmScene } from "../protocol.gen";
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
import { count, stem } from "../ui/format";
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

/** Camera poses and points; while SfM runs, each new revision replaces the last. */
export class SfmView implements View {
  private readonly ctx: ViewContext;
  private readonly panel = new ScenePanel("Camera poses and SfM points");
  readonly scene = this.panel.el;
  readonly over = h("div");
  readonly tools = this.panel.switches;
  readonly task = h("div");
  private readonly chosen = h("div");
  readonly drawers = { photos: this.chosen };
  private readonly photo = new PhotoPlane();
  private shown: Artifact | null = null;
  private request = 0;
  private model: SfmScene | null = null;
  private frustums: Frustum[] = [];
  private lines: FrustumLines | null = null;
  private attached: Promise<boolean> | null = null;
  private stopPicking: (() => void) | null = null;

  constructor(ctx: ViewContext) {
    this.ctx = ctx;
    this.update();
  }

  get orbit() {
    return this.panel.viewport;
  }

  update(): void {
    const artifact = this.ctx.work.having("sfm_model").at(-1);
    if (!artifact) {
      this.drawers.photos.hidden = true;
      return fill(this.over, emptyNotice(this.ctx.work, "sfm", "No camera positions found"));
    }
    if (this.shown && key(this.shown) === key(artifact) && this.shown.status === artifact.status)
      return this.describe();
    this.shown = artifact;
    void this.show(artifact);
  }

  private async show(artifact: Artifact): Promise<void> {
    const request = ++this.request;
    const problem = problemOf(artifact);
    if (problem) return fill(this.over, problem);
    if (!this.model) fill(this.over, notice("busy", "Loading the cameras"));
    const { files } = this.ctx;
    try {
      const scene = await json<SfmScene>(files, artifact);
      const [points, colours] = await Promise.all([
        floats(files, artifact, scene.points),
        octets(files, artifact, scene.colours),
      ]);
      if (request !== this.request) return; // a newer revision arrived meanwhile
      this.attached ??= this.panel.attach(this.ctx);
      if (!(await this.attached) || request !== this.request) return;
      const first = !this.model;
      this.model = scene;
      this.build(scene, points, colours);
      if (first) this.start(scene);
      this.colour();
      fill(this.over);
      this.describe();
      if (first) this.ctx.changed();
    } catch (error) {
      if (request === this.request)
        fill(this.over, notice("failed", "The cameras did not load", h("p", null, (error as Error).message)));
    }
  }

  private build(scene: SfmScene, positions: Float32Array, colours: Uint8Array): void {
    this.panel.scene.remove(this.photo);
    this.photo.removeFromParent();
    this.photo.hide();
    disposeTree(this.panel.scene);
    this.frustums = scene.cameras.map((c) => frustum(stem(c.name), frustumPoints(c, 0.08 * scene.distance)));
    this.lines = new FrustumLines(this.frustums);
    this.panel.setLayers([
      {
        key: "points",
        label: "Points",
        object: spritePoints({ positions, colours, size: 0.004 * scene.distance }),
      },
      { key: "cameras", label: "Cameras", object: new THREE.Group().add(this.lines, this.photo) },
    ]);
    this.showPhoto();
  }

  private start(scene: SfmScene): void {
    const viewport = this.panel.viewport!;
    const centre = new THREE.Vector3(...scene.centre);
    const up = new THREE.Vector3(...scene.up).normalize();
    const side = new THREE.Vector3(1, 0, 0);
    if (this.frustums[0]) side.copy(this.frustums[0].apex).sub(centre);
    side.addScaledVector(up, -side.dot(up)).normalize();
    const eye = centre
      .clone()
      .addScaledVector(side.addScaledVector(up, 0.6).normalize(), 2.6 * scene.distance);
    viewport.setHome({ centre, eye, up, near: scene.distance / 1000, far: scene.distance * 100 });
    this.stopPicking = onCanvasClick(viewport.canvas, (x, y) => {
      const { clientWidth, clientHeight } = viewport.canvas;
      const hit = pickFrustum(this.frustums, viewport.camera, x, y, clientWidth, clientHeight);
      if (hit) this.select(hit.frame);
    });
  }

  private select(frame: string): void {
    this.ctx.selection.frame = frame;
    this.ctx.reveal("photos");
    this.colour();
    this.showPhoto();
    this.describe();
  }

  key(event: KeyboardEvent): boolean {
    if (event.key !== "ArrowRight" && event.key !== "ArrowLeft") return false;
    const at = this.frustums.findIndex((f) => f.frame === this.ctx.selection.frame);
    const next = this.frustums[at < 0 ? 0 : at + (event.key === "ArrowRight" ? 1 : -1)];
    if (next) this.select(next.frame);
    return true;
  }

  recolour(): void {
    this.colour();
  }

  private colour(): void {
    const chosen = this.ctx.selection.frame;
    this.lines?.colour((frame) => new THREE.Color(css(frame === chosen ? "--fg" : "--accent")));
    this.panel.viewport?.invalidate();
  }

  /** The chosen frame's photo as an artifact and a file, if this run or dataset lists it. */
  private photoOf(frame: string): string | null {
    for (const artifact of this.ctx.work.having("frames")) {
      const file = artifact.resources.find((r) => stem(r.name) === frame);
      if (file && artifact.status === "ok") return this.ctx.files.url(artifact, file.name, 512);
    }
    return null;
  }

  private showPhoto(): void {
    const camera = this.frustums.find((f) => f.frame === this.ctx.selection.frame);
    const url = camera && this.photoOf(camera.frame);
    if (camera && url) void this.photo.show(camera, url).then(this.panel.viewport?.invalidate);
    else this.photo.hide();
  }

  private describe(): void {
    const { model, shown } = this;
    if (!model || !shown) return;
    const live = stageState(this.ctx.work, "sfm") === "running";
    const { registered, total } = model;
    fill(
      this.task,
      bigFacts([
        ["photos placed", total === null ? count(registered) : `${count(registered)} of ${count(total)}`],
        ["points", count(model.points_total)],
      ]),
      total !== null &&
        registered < total &&
        !live &&
        h("p", { class: "warn" }, `${total - registered} without a place. Training leaves them out.`),
    );
    const camera = model.cameras.find((c) => stem(c.name) === this.ctx.selection.frame);
    this.chosen.hidden = false;
    fill(
      this.chosen,
      camera
        ? this.cameraFacts(camera)
        : h("p", { class: "hint" }, "Click a camera in the scene to see its photo."),
    );
  }

  private cameraFacts(camera: Camera): HTMLElement {
    const url = this.photoOf(stem(camera.name));
    const { distortion: d } = camera;
    return h(
      "section",
      null,
      url && h("img", { class: "photo", src: url, alt: `Photo ${camera.name}` }),
      h("h3", null, camera.name),
      factsTable([
        ["size", `${camera.width} × ${camera.height}`],
        ["focal length", `${camera.fx.toFixed(1)}, ${camera.fy.toFixed(1)}`],
        ["principal point", `${camera.cx.toFixed(1)}, ${camera.cy.toFixed(1)}`],
        ["distortion", d ? `${d.model} ${d.params.map((p) => p.toFixed(4)).join(", ")}` : "none"],
      ]),
    );
  }

  dispose(): void {
    this.request++;
    this.stopPicking?.();
    this.photo.hide();
    disposeTree(this.panel.scene);
    this.panel.dispose();
  }
}

const key = (a: Artifact) => `${a.id}:${a.rev}`;
