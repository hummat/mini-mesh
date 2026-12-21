import * as THREE from "three/webgpu";
import { json } from "../net/files";
import type { Artifact, Camera, PrepScene, SfmScene } from "../protocol.gen";
import { disposeTree } from "../render/channels";
import { extent, extentOf, kindOf, type Loaded, loadFile } from "../render/load";
import { homeOf, noGraphics, type OrbitView } from "../render/orbit";
import { FrustumLines, frustum, matrix4 } from "../render/shapes";
import type { SplatInfo, SplatLayer } from "../render/splats";
import type { Viewport } from "../render/viewport";
import { frustumPoints } from "../scene/cameras";
import { IDENTITY, type Matrix } from "../scene/frames";
import { meta } from "../state/work";
import { css, fill, h } from "../ui/dom";
import { bytes, count } from "../ui/format";
import { Look } from "./look";
import { StillPanel } from "./still";
import { notice, problemOf, stageNotice, type View, type ViewContext } from "./view";

const GROUPS = [
  { role: "mesh", label: "Meshes" },
  { role: "point_cloud", label: "Point clouds" },
  { role: "splat", label: "Gaussian splats" },
];
/** The turn that brings each choice of a file's own axis upright, for files without a recorded transform. */
const UPRIGHT: Record<string, Matrix> = {
  "+Y": IDENTITY,
  "+Z": [1, 0, 0, 0, 0, 0, 1, 0, 0, -1, 0, 0, 0, 0, 0, 1],
  "−Y": [1, 0, 0, 0, 0, -1, 0, 0, 0, 0, -1, 0, 0, 0, 0, 1],
};
const id = (a: Artifact) => `${a.id}:${a.rev}`;

interface Shown {
  view: OrbitView;
  radius: number;
  facts: [string, string][];
}

/** One exported file at a time: meshes with their texture channels, point clouds and splats. */
export class ResultView implements View {
  readonly el = h("div", { class: "view-body" });
  private readonly ctx: ViewContext;
  private readonly look: Look;
  private readonly still: StillPanel;
  private readonly stage = h("div", { class: "viewport", role: "region", "aria-label": "Result" });
  private readonly bar = h("div", { class: "viewbar" });
  private readonly list = h("nav", { class: "files", "aria-label": "Exported files" });
  private readonly details = h("section", { class: "details" });
  private readonly overlay = h("div", { class: "overlay" });
  private readonly body: HTMLElement;
  private readonly scene = new THREE.Scene();
  private viewport: Viewport | null = null;
  private splats: SplatLayer | null = null;
  private cameras: FrustumLines | null = null;
  private showCameras = false;
  private up = "+Y";
  private opened = "";
  /** The user chose the open file, so a better one that arrives later does not replace it. */
  private picked = false;
  private listed = "";
  private abort = new AbortController();

  constructor(ctx: ViewContext) {
    this.ctx = ctx;
    this.look = new Look(ctx.api !== null);
    this.stage.append(this.overlay);
    this.still = new StillPanel(ctx, this.look, this.stage);
    this.body = h(
      "div",
      { class: "split" },
      h("div", { class: "main" }, this.bar, this.stage),
      h(
        "aside",
        { class: "side", "aria-label": "Exported files and their details" },
        this.list,
        this.details,
        this.look.light,
        this.still.el,
      ),
    );
    this.update();
  }

  private get files(): Artifact[] {
    return this.ctx.work.having(...GROUPS.map((g) => g.role));
  }

  update(): void {
    const files = this.files;
    if (!files.length)
      return fill(this.el, stageNotice(this.ctx, "export", "This dataset has no exported results"));
    const listed = files.map((a) => id(a) + a.status).join();
    if (listed === this.listed) return;
    this.listed = listed;
    if (!this.body.isConnected) fill(this.el, this.body);
    this.renderList();
    if (this.picked && files.some((a) => id(a) === this.opened)) return;
    const first =
      files.find((a) => meta(a).preferred && a.status === "ok") ??
      files.findLast((a) => a.status === "ok") ??
      files[0];
    this.picked = false;
    if (id(first) !== this.opened) void this.open(first);
  }

  private renderList(): void {
    fill(
      this.list,
      GROUPS.map(({ role, label }) => {
        const files = this.files.filter((a) => a.role === role);
        if (!files.length) return null;
        return h(
          "section",
          null,
          h("h3", null, label),
          files.map((a) => {
            const { label: name, experiment, model } = meta(a);
            const size = a.resources.reduce((sum, r) => sum + r.size, 0);
            return h(
              "button",
              {
                type: "button",
                "aria-current": id(a) === this.opened ? "true" : undefined,
                onclick: () => {
                  this.picked = true;
                  void this.open(a);
                },
              },
              h("span", null, name ?? a.resources[0]?.name ?? a.role.replace("_", " ")),
              h("span", { class: "num" }, a.status === "ok" ? bytes(size) : a.status),
              experiment && h("small", null, [experiment, model].filter(Boolean).join(" / ")),
            );
          }),
        );
      }),
    );
  }

  private async open(artifact: Artifact): Promise<void> {
    this.opened = id(artifact);
    this.renderList();
    this.abort.abort();
    this.abort = new AbortController();
    const { signal } = this.abort;
    fill(this.details);
    this.clear();
    const problem = problemOf(artifact);
    if (problem) return fill(this.overlay, problem);
    const name = artifact.resources[0].name;
    const bar = h("progress", { max: 1, value: 0, "aria-label": `Loading ${name}` });
    fill(this.overlay, notice("busy", `Loading ${name}`, bar));
    try {
      const data = await this.ctx.files.bytes(artifact, name, {
        signal,
        onProgress: (share) => {
          bar.value = share;
        },
      });
      const kind = kindOf(name, data);
      const placed = this.ctx.work.toDisplay(artifact.frame);
      const matrix = placed ?? UPRIGHT[this.up];
      let shown: Shown | undefined;
      if (kind === "splat") shown = await this.openSplat(name, data, matrix, signal);
      else {
        const loaded = await loadFile(this.ctx.files, artifact, name, data, kind);
        if (signal.aborted) return disposeTree(loaded.object);
        shown = await this.openGeometry(artifact, loaded, matrix, signal);
      }
      if (!shown) return;
      this.describe(artifact, shown.facts, placed !== null);
      if (placed) await this.addCameras(shown.view, shown.radius, signal);
      if (!signal.aborted) fill(this.overlay);
    } catch (error) {
      if (!signal.aborted)
        fill(this.overlay, notice("failed", `${name} did not open`, h("p", null, (error as Error).message)));
    }
  }

  private async openGeometry(
    artifact: Artifact,
    loaded: Loaded,
    matrix: Matrix,
    signal: AbortSignal,
  ): Promise<Shown | undefined> {
    const { object, kind } = loaded;
    const viewport = await this.look.attach(this.ctx.gpu);
    if (signal.aborted) {
      disposeTree(object);
      return;
    }
    if (this.splats) this.splats.view.unmount();
    this.viewport = viewport;
    const group = new THREE.Group().add(object);
    group.matrixAutoUpdate = false;
    group.matrix.copy(matrix4(matrix));
    this.scene.add(group);
    viewport.layout = (width, height) => {
      pane.rect = { x: 0, y: 0, width, height };
    };
    const pane = {
      scene: this.scene,
      rect: null as { x: number; y: number; width: number; height: number } | null,
    };
    viewport.setPanes([pane]);
    viewport.mount(this.stage);
    fill(this.bar, kind === "mesh" && this.look.channels);
    this.look.light.hidden = kind !== "mesh";
    await this.look.use([this.scene]);
    // Colour that already holds the light of the capture, or points, must not be lit again.
    const captured = meta(artifact).radiance && loaded.colour !== "one colour";
    this.look.show(kind === "points" || loaded.unlit || captured ? "base" : "lit");
    const positions = loaded.positions && transformed(loaded.positions, group.matrix);
    const { centre, radius } = positions ? extent(positions) : extentOf(group);
    this.frame(viewport, centre, radius);
    if (kind === "mesh") this.still.show(viewport, this.scene, artifact.resources[0].name);
    return { view: viewport, radius, facts: meshFacts(loaded) };
  }

  private async openSplat(
    name: string,
    data: ArrayBuffer,
    matrix: Matrix,
    signal: AbortSignal,
  ): Promise<Shown | undefined> {
    const { SparkLayer } = await import("../render/splats");
    if (signal.aborted) return;
    try {
      this.splats ??= new SparkLayer();
    } catch (error) {
      noGraphics(error);
    }
    this.splats.onLost = (message) => this.ctx.gpu.onLost?.(message);
    this.viewport?.setPanes([]);
    this.viewport?.unmount();
    this.viewport = null;
    const { view } = this.splats;
    view.mount(this.stage);
    this.splats.setBackground(css("--view"));
    fill(this.bar);
    this.look.light.hidden = true;
    const info = await this.splats.load(name, data, matrix4(matrix));
    if (signal.aborted) return;
    this.frame(view, info.centre, info.radius);
    return { view, radius: info.radius, facts: splatFacts(info) };
  }

  private get view(): OrbitView | null {
    return this.viewport ?? this.splats?.view ?? null;
  }

  private frame(view: OrbitView, centre: THREE.Vector3, radius: number): void {
    view.setHome(
      homeOf(centre, radius, new THREE.Vector3(0.35, 0.3, 1), new THREE.Vector3(0, 1, 0), view.camera.fov),
    );
  }

  /** The capture's cameras in the display frame, from the data preview or the final SfM model. */
  private async addCameras(view: OrbitView, radius: number, signal: AbortSignal): Promise<void> {
    const { work, files } = this.ctx;
    const source = work
      .having("prep", "sfm_model")
      .findLast((a) => a.status === "ok" && work.toDisplay(a.frame));
    if (!source) return;
    const scene = await json<PrepScene | SfmScene>(files, source);
    if (signal.aborted) return;
    const cameras: Camera[] = "frames" in scene ? scene.frames.flatMap((f) => f.camera ?? []) : scene.cameras;
    if (!cameras.length) return;
    const to = matrix4(work.toDisplay(source.frame)!);
    const scale = new THREE.Vector3().setFromMatrixScale(to).x;
    const lines = new FrustumLines(
      cameras.map((c) => frustum(c.name, frustumPoints(c, (0.12 * radius) / scale))),
    );
    lines.applyMatrix4(to);
    lines.colour(() => new THREE.Color(css("--accent")));
    lines.visible = this.showCameras;
    this.cameras = lines;
    (this.viewport ? this.scene : this.splats!.overlays).add(lines);
    const onchange = (e: Event) => {
      this.showCameras = (e.target as HTMLInputElement).checked;
      lines.visible = this.showCameras;
      view.invalidate();
    };
    this.bar.append(
      h(
        "label",
        { class: "check" },
        h("input", { type: "checkbox", checked: this.showCameras, onchange }),
        "Cameras",
      ),
    );
    view.invalidate();
  }

  private describe(artifact: Artifact, facts: [string, string][], placed: boolean): void {
    const { radiance, experiment } = meta(artifact);
    if (radiance != null && !facts.some(([, value]) => value === "one colour"))
      facts.push(["colour holds", radiance ? "light and material together" : "material only"]);
    const rows = facts.map(([k, v]) => h("tr", null, h("th", { scope: "row" }, k), h("td", null, v)));
    fill(
      this.details,
      h("table", { class: "facts-table" }, rows),
      !placed &&
        h(
          "p",
          { class: "hint" },
          experiment
            ? "No recorded transform leads from this file to the capture, so it is shown in its own axes."
            : "Shown in the file's own axes.",
        ),
      !placed &&
        h(
          "label",
          { class: "field" },
          h("span", null, "Up axis"),
          h(
            "select",
            {
              onchange: (e: Event) => {
                this.up = (e.target as HTMLSelectElement).value;
                void this.open(artifact);
              },
            },
            Object.keys(UPRIGHT).map((axis) =>
              h("option", { value: axis, selected: axis === this.up }, axis),
            ),
          ),
        ),
      this.ctx.api &&
        h(
          "a",
          {
            class: "button",
            href: this.ctx.files.url(artifact, artifact.resources[0].name),
            download: artifact.resources[0].name,
          },
          "Download",
        ),
    );
  }

  private clear(): void {
    this.still.show(null, null, "");
    this.cameras?.removeFromParent();
    if (this.cameras) disposeTree(this.cameras);
    this.cameras = null;
    disposeTree(this.scene);
    this.scene.clear();
  }

  key(event: KeyboardEvent): boolean {
    return this.viewport !== null && !this.look.light.hidden && this.look.key(event);
  }

  recolour(): void {
    this.viewport?.setBackground(css("--view"));
    this.splats?.setBackground(css("--view"));
    this.cameras?.colour(() => new THREE.Color(css("--accent")));
    this.view?.invalidate();
  }

  dispose(): void {
    this.abort.abort();
    this.clear();
    this.still.dispose();
    this.viewport?.setPanes([]);
    this.viewport?.unmount();
    this.splats?.dispose();
  }
}

function transformed(positions: Float32Array, matrix: THREE.Matrix4): Float32Array {
  return new THREE.BufferAttribute(positions.slice(), 3).applyMatrix4(matrix).array as Float32Array;
}

function meshFacts(loaded: Loaded): [string, string][] {
  const facts: [string, string][] = [];
  if (loaded.kind === "points") facts.push(["points", count(loaded.vertices)]);
  else facts.push(["triangles", count(loaded.triangles)], ["vertices", count(loaded.vertices)]);
  facts.push(["colour", loaded.colour]);
  for (const t of loaded.textures) facts.push([t.map, `${t.width} × ${t.height}`]);
  return facts;
}

function splatFacts(info: SplatInfo): [string, string][] {
  return [
    ["Gaussians", count(info.count)],
    ["view-dependent colour", info.sh ? `degree ${info.sh}` : "none"],
  ];
}
