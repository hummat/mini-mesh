import * as THREE from "three/webgpu";
import { json } from "../net/files";
import type { Artifact, Camera, PrepScene, SfmScene } from "../protocol.gen";
import { disposeTree } from "../render/channels";
import { extent, extentOf, kindOf, type Loaded, loadFile } from "../render/load";
import { FROM, firstChannel, frontOf } from "../render/model";
import { homeOf, noGraphics, type OrbitView, type Stand } from "../render/orbit";
import { FrustumLines, frustum, matrix4 } from "../render/shapes";
import type { SplatInfo, SplatLayer } from "../render/splats";
import { Studio } from "../render/studio";
import type { Viewport } from "../render/viewport";
import { frustumPoints } from "../scene/cameras";
import { IDENTITY, type Matrix } from "../scene/frames";
import { meta } from "../state/work";
import { css, fill, h } from "../ui/dom";
import { bytes, count } from "../ui/format";
import { icon } from "../ui/icons";
import type { Command } from "../ui/palette";
import { theme } from "../ui/theme";
import { Look } from "./look";
import { StillPanel } from "./still";
import { bigFacts, emptyNotice, factsTable, notice, problemOf, type View, type ViewContext } from "./view";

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
  private readonly ctx: ViewContext;
  private readonly look: Look;
  private readonly still: StillPanel;
  readonly scene = h("div", { class: "viewport", role: "region", "aria-label": "Result" });
  private readonly note = h("div");
  readonly over = h("div", null, this.note);
  readonly tools = h("div");
  readonly task = h("div");
  readonly next = h("div");
  private readonly list = h("nav", { class: "files", "aria-label": "Exported files" });
  private readonly details = h("section", { class: "details" });
  readonly drawers: View["drawers"];
  private readonly world = new THREE.Scene();
  private viewport: Viewport | null = null;
  private splats: SplatLayer | null = null;
  private studio: Studio | null = null;
  private cameras: FrustumLines | null = null;
  private showCameras = false;
  private up = "+Y";
  /** The side that the open file is first seen from. */
  private front = FROM;
  private opened = "";
  /** Where the camera is to stay when the next file takes the place of what was there. */
  private stood: Stand | null;
  /** Whether the open file lies in the capture's frame, where a better one can take its place. */
  private placed = false;
  /** The user chose the open file, so a better one that arrives later does not replace it. */
  private picked = false;
  private listed = "";
  private abort = new AbortController();

  constructor(ctx: ViewContext) {
    this.ctx = ctx;
    this.stood = ctx.stood ?? null;
    this.look = new Look(ctx.api !== null);
    this.still = new StillPanel(ctx, this.look, this.over);
    this.drawers = {
      files: h("section", null, this.list, this.details),
      light: this.look.light,
      picture: this.still.el,
    };
    this.look.light.hidden = this.still.el.hidden = true;
    this.update();
  }

  private get files(): Artifact[] {
    return this.ctx.work.having(...GROUPS.map((g) => g.role));
  }

  update(): void {
    const files = this.files;
    this.drawers!.files!.hidden = !files.length;
    if (!files.length)
      return fill(this.note, emptyNotice(this.ctx.work, "export", "This dataset has no finished model"));
    const listed = files.map((a) => id(a) + a.status).join();
    if (listed === this.listed) return;
    this.listed = listed;
    this.renderList();
    if (this.picked && files.some((a) => id(a) === this.opened)) return;
    const asked = files.find((a) => a.id === this.ctx.asked);
    const first =
      asked ??
      files.find((a) => meta(a).preferred && a.status === "ok") ??
      files.findLast((a) => a.status === "ok") ??
      files[0];
    this.picked = asked !== undefined; // a later file does not take its place
    if (id(first) === this.opened) return;
    const swap = this.placed && this.viewport !== null && first.role === "mesh" && !this.picked;
    if (swap) this.stood = this.viewport!.stand;
    void this.open(first, swap);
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

  /** Show ARTIFACT; to SWAP it in, what is on show stays until it is loaded, and the camera where it is. */
  private async open(artifact: Artifact, swap = false): Promise<void> {
    this.opened = id(artifact);
    this.renderList();
    this.abort.abort();
    this.abort = new AbortController();
    const { signal } = this.abort;
    if (!swap) {
      for (const part of [this.details, this.task, this.next]) fill(part);
      this.clear();
      this.ctx.changed();
    }
    const problem = problemOf(artifact);
    if (problem) return fill(this.note, problem);
    const name = artifact.resources[0].name;
    const bar = h("progress", { max: 1, value: 0, "aria-label": `Loading ${name}` });
    fill(this.note, !swap && notice("busy", `Loading ${name}`, bar));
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
      this.front = placed ? await frontOf(this.ctx.files, this.ctx.work) : FROM;
      if (signal.aborted) return;
      this.placed = placed !== null;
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
      if (!signal.aborted) fill(this.note);
    } catch (error) {
      if (!signal.aborted)
        fill(this.note, notice("failed", `${name} did not open`, h("p", null, (error as Error).message)));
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
    if (this.world.children.length) this.clear(); // the file whose place this one takes
    if (this.splats) this.splats.view.unmount();
    this.viewport = viewport;
    const group = new THREE.Group().add(object);
    group.matrixAutoUpdate = false;
    group.matrix.copy(matrix4(matrix));
    this.world.add(group);
    viewport.layout = null;
    viewport.setPanes([{ scene: this.world, rect: null }]);
    viewport.mount(this.scene, this.ctx.clear);
    fill(this.tools, kind === "mesh" && this.look.channels);
    this.look.light.hidden = kind !== "mesh";
    const around = kind === "mesh" && (await this.filmedFromInside(artifact, group));
    if (signal.aborted) return;
    if (kind === "mesh" && !around)
      this.studio = new Studio(viewport.renderer, this.world, loaded.meshes, theme());
    await this.look.use([this.world], this.studio);
    if (signal.aborted) return;
    this.look.show(firstChannel(artifact, loaded));
    const positions = loaded.positions && transformed(loaded.positions, group.matrix);
    const { centre, radius } = this.studio?.extent ?? (positions ? extent(positions) : extentOf(group));
    this.frame(viewport, centre, radius);
    viewport.pick = (at) => pointUnder(viewport, group, at);
    if (this.studio) viewport.circle();
    if (kind === "mesh") {
      this.still.show(viewport, this.world, artifact.resources[0].name);
      this.still.el.hidden = !this.ctx.still;
    }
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
    view.mount(this.scene, this.ctx.clear);
    fill(this.tools);
    this.look.light.hidden = true;
    const info = await this.splats.load(name, data, matrix4(matrix));
    if (signal.aborted) return;
    this.frame(view, info.centre, info.radius);
    return { view, radius: info.radius, facts: splatFacts(info) };
  }

  /** Whether the photos were taken within OBJECT, as in a room: that is no thing to stand on a ground. */
  private async filmedFromInside(artifact: Artifact, object: THREE.Object3D): Promise<boolean> {
    const { work, files } = this.ctx;
    if (!work.toDisplay(artifact.frame)) return false;
    const source = work.having("sfm_model").findLast((a) => a.status === "ok" && work.toDisplay(a.frame));
    if (!source) return false;
    const { cameras } = await json<SfmScene>(files, source);
    const to = matrix4(work.toDisplay(source.frame)!);
    const box = new THREE.Box3().setFromObject(object);
    const inside = cameras.filter(({ c2w }) =>
      box.containsPoint(new THREE.Vector3(c2w[3], c2w[7], c2w[11]).applyMatrix4(to)),
    );
    return inside.length > cameras.length / 2;
  }

  get orbit(): OrbitView | null {
    return this.viewport ?? this.splats?.view ?? null;
  }

  private frame(view: OrbitView, centre: THREE.Vector3, radius: number): void {
    view.setHome(homeOf(centre, radius, this.front, new THREE.Vector3(0, 1, 0), view.camera.fov));
    if (this.stood) view.stand = this.stood;
    this.stood = null;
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
    (this.viewport ? this.world : this.splats!.overlays).add(lines);
    const onclick = () => {
      this.showCameras = !this.showCameras;
      lines.visible = this.showCameras;
      button.setAttribute("aria-pressed", String(this.showCameras));
      view.invalidate();
    };
    const button = h(
      "button",
      { type: "button", "aria-pressed": String(this.showCameras), onclick },
      icon("camera"),
      "Cameras",
    );
    this.tools.append(button);
    view.invalidate();
  }

  private describe(artifact: Artifact, facts: [string, string][], placed: boolean): void {
    const { radiance, experiment } = meta(artifact);
    const [{ name }] = artifact.resources;
    if (radiance != null && !facts.some(([, value]) => value === "one colour"))
      facts.push(["colour holds", radiance ? "light and material together" : "material only"]);
    const size = artifact.resources.reduce((sum, r) => sum + r.size, 0);
    fill(this.task, bigFacts([facts[0], ["size", bytes(size)]]));
    fill(
      this.details,
      h("h3", null, name),
      factsTable(facts),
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
    );
    fill(
      this.next,
      this.ctx.api &&
        h(
          "a",
          { class: "button primary", href: this.ctx.files.url(artifact, name), download: name },
          icon("download"),
          `Download ${name}`,
        ),
    );
    this.ctx.changed();
  }

  private clear(): void {
    this.still.show(null, null, "");
    this.still.el.hidden = true;
    this.cameras?.removeFromParent();
    if (this.cameras) disposeTree(this.cameras);
    this.cameras = null;
    this.studio?.dispose();
    this.studio = null;
    if (this.viewport) this.viewport.pick = null;
    disposeTree(this.world);
    this.world.clear();
  }

  commands(): Command[] {
    return this.look.light.hidden ? [] : this.look.commands();
  }

  key(event: KeyboardEvent): boolean {
    return this.viewport !== null && !this.look.light.hidden && this.look.key(event);
  }

  recolour(): void {
    this.cameras?.colour(() => new THREE.Color(css("--accent")));
    this.studio?.tone(theme());
    this.orbit?.invalidate();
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

/** The point of OBJECT that VIEW shows at a place of its canvas. */
function pointUnder(view: OrbitView, object: THREE.Object3D, at: THREE.Vector2): THREE.Vector3 | null {
  const ray = new THREE.Raycaster();
  ray.setFromCamera(at, view.camera);
  return ray.intersectObject(object)[0]?.point ?? null;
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
