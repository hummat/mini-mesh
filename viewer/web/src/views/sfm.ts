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
import { meta } from "../state/work";
import { css, fill, h } from "../ui/dom";
import { count, stem } from "../ui/format";
import { ScenePanel } from "./canvas";
import {
  notice,
  problemOf,
  progressBars,
  stageNotice,
  stageState,
  type View,
  type ViewContext,
} from "./view";

/** Camera poses and points; while SfM runs, each new revision replaces the last. */
export class SfmView implements View {
  readonly el = h("div", { class: "view-body" });
  private readonly ctx: ViewContext;
  private readonly panel = new ScenePanel("Camera poses and SfM points");
  private readonly side = h("aside", { class: "side", "aria-label": "SfM model" });
  private readonly body = h("div", { class: "split" }, h("div", { class: "main" }, this.panel.el), this.side);
  private readonly photo = new PhotoPlane();
  private shown: Artifact | null = null;
  private chosen: string | null = null; // a revision the user opened; null follows the newest
  private request = 0;
  private scene: SfmScene | null = null;
  private frustums: Frustum[] = [];
  private lines: FrustumLines | null = null;
  private attached: Promise<boolean> | null = null;
  private stopPicking: (() => void) | null = null;

  constructor(ctx: ViewContext) {
    this.ctx = ctx;
    this.update();
  }

  private get revisions(): Artifact[] {
    return this.ctx.work.all.filter((a) => a.role === "sfm_model");
  }

  update(): void {
    const revisions = this.revisions;
    const artifact = revisions.find((a) => key(a) === this.chosen) ?? revisions.at(-1);
    if (!artifact) return fill(this.el, stageNotice(this.ctx, "sfm", "This dataset has no SfM model"));
    if (this.shown && key(this.shown) === key(artifact) && this.shown.status === artifact.status)
      return this.describe();
    this.shown = artifact;
    void this.show(artifact);
  }

  private async show(artifact: Artifact): Promise<void> {
    const request = ++this.request;
    const problem = problemOf(artifact);
    if (problem) return fill(this.el, problem);
    if (!this.scene) fill(this.el, notice("busy", "Loading the SfM model"));
    const { files, gpu } = this.ctx;
    try {
      const scene = await json<SfmScene>(files, artifact);
      const [points, colours] = await Promise.all([
        floats(files, artifact, scene.points),
        octets(files, artifact, scene.colours),
      ]);
      if (request !== this.request) return; // a newer revision arrived meanwhile
      if (!this.body.isConnected) fill(this.el, this.body);
      this.attached ??= this.panel.attach(gpu);
      if (!(await this.attached) || request !== this.request) return;
      const first = !this.scene;
      this.scene = scene;
      this.build(scene, points, colours);
      if (first) this.start(scene);
      this.colour();
      this.describe();
    } catch (error) {
      if (request === this.request)
        fill(this.el, notice("failed", "The SfM model did not load", h("p", null, (error as Error).message)));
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
        object: spritePoints({ positions, colours, size: 0.0015 * scene.distance }),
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
    this.panel.recolour();
    this.colour();
  }

  private colour(): void {
    const chosen = this.ctx.selection.frame;
    this.lines?.colour((frame) => new THREE.Color(css(frame === chosen ? "--fg" : "--accent")));
    this.panel.viewport?.invalidate();
  }

  /** The chosen frame's photo as an artifact and a file, if this run or dataset lists it. */
  private photoOf(frame: string): string | null {
    for (const artifact of this.ctx.work.newest("frames")) {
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
    const { scene, shown } = this;
    if (!scene || !shown) return;
    const revisions = this.revisions;
    const live = stageState(this.ctx.work, "sfm") === "running";
    const facts: [string, string][] = [
      [
        "registered",
        scene.total === null
          ? count(scene.registered)
          : `${count(scene.registered)} of ${count(scene.total)}`,
      ],
      ["points", count(scene.points_total)],
    ];
    const camera = scene.cameras.find((c) => stem(c.name) === this.ctx.selection.frame);
    fill(
      this.side,
      live && progressBars(this.ctx.work, "sfm"),
      h(
        "table",
        { class: "facts-table" },
        facts.map(([k, v]) => h("tr", null, h("th", { scope: "row" }, k), h("td", null, v))),
      ),
      scene.total !== null &&
        scene.registered < scene.total &&
        !live &&
        h(
          "p",
          { class: "warn" },
          `${scene.total - scene.registered} images have no pose; training leaves them out.`,
        ),
      revisions.length > 1 && this.revisionList(revisions, shown),
      camera
        ? this.cameraFacts(camera)
        : h("p", { class: "hint" }, "Click a camera to see its photo and intrinsics."),
    );
  }

  private revisionList(revisions: Artifact[], shown: Artifact): HTMLElement {
    const pick = (artifact: Artifact | null) => {
      this.chosen = artifact && key(artifact);
      this.update();
    };
    return h(
      "section",
      null,
      h("h3", null, "Revisions"),
      h(
        "p",
        { class: "hint" },
        "Bundle adjustment moves earlier cameras too, so each revision replaces the last.",
      ),
      h(
        "div",
        { class: "chips" },
        revisions.map((a) => {
          const label = meta(a).final ? "final" : String(meta(a).registered ?? a.rev);
          return h(
            "button",
            { type: "button", "aria-pressed": String(key(a) === key(shown)), onclick: () => pick(a) },
            label,
          );
        }),
        this.chosen && h("button", { type: "button", onclick: () => pick(null) }, "Follow newest"),
      ),
    );
  }

  private cameraFacts(camera: Camera): HTMLElement {
    const url = this.photoOf(stem(camera.name));
    const { distortion: d } = camera;
    const rows: [string, string][] = [
      ["size", `${camera.width} × ${camera.height}`],
      ["focal length", `${camera.fx.toFixed(1)}, ${camera.fy.toFixed(1)}`],
      ["principal point", `${camera.cx.toFixed(1)}, ${camera.cy.toFixed(1)}`],
      ["distortion", d ? `${d.model} ${d.params.map((p) => p.toFixed(4)).join(", ")}` : "none"],
    ];
    return h(
      "section",
      null,
      h("h3", null, camera.name),
      url && h("img", { class: "photo", src: url, alt: `Photo ${camera.name}` }),
      h(
        "table",
        { class: "facts-table" },
        rows.map(([k, v]) => h("tr", null, h("th", { scope: "row" }, k), h("td", null, v))),
      ),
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
