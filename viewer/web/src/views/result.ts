import * as THREE from "three/webgpu";
import { json } from "../net/files";
import type { Artifact, PrepScene, SfmScene } from "../protocol.gen";
import { disposeTree } from "../render/channels";
import { extent, extentOf, kindOf, type Loaded, loadFile } from "../render/load";
import { FROM, firstChannel, frontOf } from "../render/model";
import { homeOf, noGraphics, type OrbitView, type Stand } from "../render/orbit";
import { Rig } from "../render/rig";
import { matrix4 } from "../render/shapes";
import type { SplatInfo, SplatLayer } from "../render/splats";
import { Studio } from "../render/studio";
import type { Viewport } from "../render/viewport";
import { IDENTITY, type Matrix } from "../scene/frames";
import { meta, OUTDATED } from "../state/work";
import { css, fill, h } from "../ui/dom";
import { bytes, count, stem } from "../ui/format";
import { textButton } from "../ui/icons";
import type { Command } from "../ui/palette";
import { field, withDefault } from "../ui/tip";
import { Look } from "./look";
import { NerfView } from "./nerf";
import { StillPanel } from "./still";
import {
  type Basis,
  carried,
  emptyNotice,
  factsTable,
  notice,
  problemOf,
  type View,
  type ViewContext,
} from "./view";

const GROUPS = [
  { role: "mesh", label: "Meshes" },
  { role: "point_cloud", label: "Point clouds" },
  { role: "splat", label: "Gaussian splats" },
  { role: "video", label: "Videos" },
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
  private readonly notice = h("div");
  readonly over = h("div", { class: "cover" }, this.notice);
  private readonly channels = h("div");
  private readonly photoTools = h("div");
  private readonly end = h("div");
  readonly tools = h("div", null, this.channels, h("span", { class: "grow" }), this.photoTools, this.end);
  readonly label = h("div");
  private readonly list = h("nav", { class: "files", "aria-label": "Exported files" });
  private readonly details = h("div");
  private readonly warnings = h("ul", { class: "warnings" });
  readonly sections: View["sections"];
  private readonly world = new THREE.Scene();
  private viewport: Viewport | null = null;
  private splats: SplatLayer | null = null;
  private player: HTMLVideoElement | null = null;
  private nerf: NerfView | null = null;
  private studio: Studio | null = null;
  private rig: Rig | null = null;
  private readonly small = new Map<string, ImageBitmap>();
  private showCameras = false;
  private showGrid = true;
  private opacity = 0.5;
  private up = "+Y";
  /** The side that the open file is first seen from. */
  private front = FROM;
  private opened = "";
  /** Where the camera is to stay when the next file takes the place of what was there. */
  private stood: Stand | null;
  /** Where the open file lies in the capture, where a better one can take its place; null for its own axes. */
  private where: Basis | null = null;
  /** The file on show. */
  file: Artifact | null = null;
  /** The user chose the open file, so a better one that arrives later does not replace it. */
  private picked = false;
  private listed = "";
  private abort = new AbortController();

  constructor(ctx: ViewContext) {
    this.ctx = ctx;
    this.stood = null;
    this.look = new Look(ctx.api !== null);
    this.still = new StillPanel(ctx, this.look, this.over);
    this.sections = {
      facts: h("div", null, this.warnings, this.details),
      files: this.list,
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
    this.offerPhoto();
    this.list.hidden = this.details.hidden = !files.length;
    // What the run warned about its result, once there is one.
    const notices = (files.length && this.ctx.work.run?.state.notices) || [];
    fill(
      this.warnings,
      notices.map((text) => h("li", null, text)),
    );
    this.warnings.hidden = !notices.length;
    if (!files.length) {
      this.ctx.ready();
      return fill(this.notice, emptyNotice(this.ctx.work, "export", "This scan has no finished model"));
    }
    const listed = [...files, ...this.ctx.work.having("sheet")]
      .map((a) => id(a) + a.status + meta(a).outdated)
      .join();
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
    const swap = this.where !== null && this.viewport !== null && first.role === "mesh" && !this.picked;
    if (swap) this.stood = this.viewport!.stand;
    void this.open(first, swap);
  }

  /** The export's picture of two photos beside the model, which opens full size. */
  private sheet(): HTMLElement | null {
    const sheet = this.ctx.work.having("sheet").findLast((a) => a.status === "ok");
    if (!sheet) return null;
    const [{ name }] = sheet.resources;
    return h(
      "section",
      null,
      h("h3", null, "Picture sheet"),
      h(
        "a",
        { href: this.ctx.files.url(sheet, name), target: "_blank", title: "Photos beside the model" },
        h("img", {
          src: this.ctx.files.url(sheet, name, 640),
          alt: "Photos beside the model",
          style: "width: 100%",
        }),
      ),
    );
  }

  private renderList(): void {
    fill(this.list, [
      this.sheet(),
      ...GROUPS.map(({ role, label }) => {
        const files = this.files.filter((a) => a.role === role);
        if (!files.length) return null;
        return h(
          "section",
          null,
          h("h3", null, label),
          files.map((a) => {
            const { label: name, experiment, model } = meta(a);
            const size = a.resources.reduce((sum, r) => sum + r.size, 0);
            const [shown, file] = [fileName(a, name), a.resources[0]?.name];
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
              h("span", null, shown, file && file !== shown && h("small", null, ` ${file}`)),
              h("span", { class: "num" }, a.status === "ok" ? bytes(size) : a.status),
              experiment && h("small", null, [experiment, model].filter(Boolean).join(" / ")),
              meta(a).outdated && h("small", null, OUTDATED),
            );
          }),
        );
      }),
    ]);
  }

  /** Show ARTIFACT; to SWAP it in, what is on show stays until it is loaded, and the camera where it is. */
  private async open(artifact: Artifact, swap = false): Promise<void> {
    this.opened = id(artifact);
    this.renderList();
    this.abort.abort();
    this.abort = new AbortController();
    const { signal } = this.abort;
    if (!swap) {
      for (const part of [this.details, this.channels, this.photoTools, this.end, this.label]) fill(part);
      this.file = null;
      this.clear();
      this.ctx.changed();
    }
    const problem = problemOf(artifact);
    if (problem) {
      this.ctx.ready();
      return fill(this.notice, problem);
    }
    const name = artifact.resources[0].name;
    this.player?.remove();
    this.player = null;
    if (artifact.role === "video") return this.openVideo(artifact, name);
    const bar = h("progress", { max: 1, value: 0, "aria-label": `Loading ${name}` });
    fill(this.notice, !swap && notice("busy", `Loading ${name}`, bar));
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
      this.where = placed && { frame: artifact.frame, matrix: placed };
      if (this.where && !swap) this.stood = carried(this.ctx, this.where);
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
      if (signal.aborted) return;
      fill(this.notice);
      this.ctx.ready();
    } catch (error) {
      if (signal.aborted) return;
      this.ctx.ready();
      fill(this.notice, notice("failed", `${name} did not open`, h("p", null, (error as Error).message)));
    }
  }

  /** The frame of the NeRF that the film ARTIFACT shows, if the app can render it: it does for what it trained. */
  private trainedIn(artifact: Artifact): string | null {
    const { api, work } = this.ctx;
    if (!api || !work.run || work.live || work.run.summary.imported) return null;
    return artifact.frame ?? work.run.state.train?.frame ?? null;
  }

  /** Show the NeRF itself in place of its film ARTIFACT. */
  private turn(artifact: Artifact, frame: string): void {
    this.player?.remove();
    this.player = null;
    this.picked = true; // no other file takes its place
    this.nerf = new NerfView(this.ctx, frame, this.scene, this.notice, () => {
      this.viewport = this.nerf?.viewport ?? null;
      this.where = this.nerf?.basis ?? null;
      this.ctx.changed();
    });
    fill(this.label, h("b", null, "NeRF"), this.nerf.state);
    fill(
      this.end,
      textButton("film", "Play the film", () => void this.open(artifact)),
    );
  }

  /** A NeRF has no file to turn in space: its export is a video along the filmed path. */
  private openVideo(artifact: Artifact, name: string): void {
    this.clear();
    this.splats?.view.unmount();
    this.viewport?.setPanes([]);
    this.viewport?.unmount();
    this.viewport = null;
    fill(this.channels);
    fill(this.notice);
    this.look.light.hidden = true;
    const player = h("video", {
      src: this.ctx.files.url(artifact, name),
      controls: true,
      loop: true,
      autoplay: true,
      muted: true,
      playsInline: true,
      style: "width: 100%; height: 100%; object-fit: contain",
    });
    player.onloadedmetadata = () =>
      // placed: a video has no axis of its own to turn upright
      this.describe(artifact, [["pixels", `${player.videoWidth} × ${player.videoHeight}`]], true);
    player.onerror = () =>
      fill(
        this.notice,
        notice("failed", `${name} did not open`, h("p", null, "This browser cannot play it.")),
      );
    this.player = player;
    this.scene.append(player);
    this.ctx.ready();
    this.ctx.changed();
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
    viewport.mount(this.scene, this.scene);
    fill(this.channels, kind === "mesh" && this.look.channels);
    this.look.light.hidden = kind !== "mesh";
    const around = kind === "mesh" && (await this.filmedFromInside(artifact, group));
    if (signal.aborted) return;
    if (kind === "mesh" && !around) this.studio = new Studio(viewport.renderer, this.world, loaded.meshes);
    this.recolour();
    this.look.bare = loaded.colour === "one colour";
    this.look.front = Math.atan2(this.front.x, this.front.z);
    await this.look.use([this.world], this.studio);
    if (signal.aborted) return;
    this.look.show(firstChannel(artifact, loaded));
    const positions = loaded.positions && transformed(loaded.positions, group.matrix);
    const { centre, radius } = this.studio?.extent ?? (positions ? extent(positions) : extentOf(group));
    const fresh = this.stood === null;
    this.frame(viewport, centre, radius);
    viewport.pick = (at) => pointUnder(viewport, group, at);
    if (this.studio && fresh) viewport.circle();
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
    view.mount(this.scene, this.scene);
    fill(this.channels);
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
    const cameras =
      "frames" in scene
        ? scene.frames.flatMap(({ name, camera }) => (camera ? [{ frame: name, camera }] : []))
        : scene.cameras.map((camera) => ({ frame: stem(camera.name), camera }));
    if (!cameras.length) return;
    const { photos } = this.ctx;
    const shots = cameras.map(({ frame, camera }) => ({
      frame,
      camera,
      thumb: photos.of(frame) ? (side: number) => photos.url(frame, side)! : null,
    }));
    this.rig = new Rig(shots, matrix4(work.toDisplay(source.frame)!), 0.16 * radius, this.small);
    this.rig.colour(() => new THREE.Color(css("--muted")));
    this.rig.visible = this.showCameras;
    (this.viewport ? this.world : this.splats!.overlays).add(this.rig);
    this.rig.showIn(view);
    this.offerPhoto();
    this.ctx.changed();
  }

  get photo(): string | null {
    return this.ctx.selection.frame;
  }

  /** What can be done with the chosen photo: stand where it was taken, with the photo over the model. */
  private offerPhoto(): void {
    const { rig, photo } = this;
    rig?.choose(photo, css("--pick"));
    const placed = photo !== null && rig?.frustums.some((f) => f.frame === photo);
    if (rig?.through && rig.through !== photo && placed) void this.lookThrough(photo);
    const through = rig?.through != null;
    fill(
      this.photoTools,
      (through || (placed && this.ctx.photos.of(photo) !== undefined)) &&
        textButton("image", through ? "Back to my view" : "With photo", () => this.togglePhoto(), {
          tip: "Lay the chosen photo over the model",
          key: "V",
          "aria-pressed": String(through),
        }),
      through &&
        h("input", {
          type: "range",
          min: 0,
          max: 1,
          step: 0.01,
          value: this.opacity,
          style: "width: 96px",
          "aria-label": "How much of the photo shows",
          oninput: (e: Event) => {
            this.opacity = Number((e.target as HTMLInputElement).value);
            rig?.fade(this.opacity);
          },
        }),
    );
  }

  private togglePhoto(): void {
    void this.lookThrough(this.rig?.through ? null : this.photo);
  }

  private async lookThrough(frame: string | null): Promise<void> {
    const centre = this.studio?.extent.centre ?? new THREE.Vector3();
    const turning = this.rig?.look(frame, this.ctx.photos.url(frame, 1600) ?? "", centre, this.opacity);
    this.offerPhoto();
    await turning;
  }

  /** Switches for the menu of overlays. */
  overlays(): HTMLElement[] {
    const line = (label: string, on: boolean, set: (on: boolean) => void) =>
      h(
        "label",
        { class: "check" },
        h("input", {
          type: "checkbox",
          checked: on,
          onchange: (e: Event) => {
            set((e.target as HTMLInputElement).checked);
            this.orbit?.invalidate();
          },
        }),
        label,
      );
    return [
      ...(this.studio
        ? [
            line("Grid", this.showGrid, (on) => {
              this.showGrid = this.studio!.grid.visible = on;
            }),
          ]
        : []),
      ...(this.rig
        ? [
            line("Cameras", this.showCameras, (on) => {
              this.showCameras = this.rig!.visible = on;
            }),
          ]
        : []),
    ];
  }

  get basis(): Basis | null {
    return this.where;
  }

  get titles() {
    const kind = { mesh: "Mesh", point_cloud: "Points", splat: "Splats", video: "Video" }[
      this.file?.role ?? "mesh"
    ];
    return { facts: kind, picture: "Still picture" };
  }

  private describe(artifact: Artifact, facts: [string, string][], placed: boolean): void {
    const { radiance } = meta(artifact);
    const [{ name }] = artifact.resources;
    if (radiance != null && !facts.some(([, value]) => value === "one colour"))
      facts.push(["light in the colour", radiance ? "yes" : "no"]);
    const size = artifact.resources.reduce((sum, r) => sum + r.size, 0);
    const trained = artifact.role === "video" ? this.trainedIn(artifact) : null;
    this.file = artifact;
    fill(
      this.label,
      h("b", null, fileName(artifact, meta(artifact).label)),
      h("span", { class: "hint" }, `${facts[0][1]} ${facts[0][0]}`),
      meta(artifact).outdated ? h("span", { class: "hint" }, OUTDATED) : "",
    );
    fill(
      this.end,
      !this.still.el.hidden &&
        textButton("aperture", "Picture", () => this.ctx.reveal("picture"), {
          tip: "Path-traced still picture",
        }),
      trained &&
        textButton("hand", "Turn it", () => this.turn(artifact, trained), {
          tip: "Loads the NeRF on the graphics card and shows it from any side",
        }),
    );
    fill(
      this.details,
      factsTable([
        ...facts.map(([k, v]): [string, string] => [k[0].toUpperCase() + k.slice(1), v]),
        ["File", `${name}, ${bytes(size)}`],
      ]),
      !placed && h("p", { class: "hint" }, "The position of this file in the scan was not recorded."),
      !placed &&
        field(
          "Up axis",
          withDefault(
            "The axis of the file that points up. Change it when the model lies on its side. The file stays as it is.",
            "+Y",
          ),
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
    this.ctx.changed();
  }

  private clear(): void {
    this.nerf?.dispose();
    this.nerf = null;
    this.still.show(null, null, "");
    this.still.el.hidden = true;
    this.rig?.dispose();
    this.rig = null;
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
    if (event.key === "v" && this.photoTools.children.length) this.togglePhoto();
    else return this.viewport !== null && !this.look.light.hidden && this.look.key(event);
    return true;
  }

  recolour(): void {
    this.rig?.colour(() => new THREE.Color(css("--muted")));
    if (this.studio) {
      this.studio.grid.material.color.set(css("--grid"));
      this.studio.grid.visible = this.showGrid;
    }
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

/** What FILE is, in words where the pipeline's own names are known. */
function fileName({ resources, role }: Artifact, label: string | null | undefined): string {
  const name = resources[0]?.name ?? "";
  const known = /(^|\/)mesh\.ply$/.test(name)
    ? "Mesh without texture"
    : /mesh\.clean\.\w+$/.test(name)
      ? "Finished model"
      : /(^|\/)mesh(\.clean)?(\.idarb)?\.round\.glb$/.test(name)
        ? "Finished model, new base"
        : /(^|\/)mesh\.(obj|glb)$/.test(name)
          ? "Textured model"
          : null;
  return known ?? label ?? (name || role.replace("_", " "));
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
  // Parts of a model can have textures of their own.
  const sizes = new Map<string, Set<string>>();
  for (const { map, width, height } of loaded.textures)
    sizes.set(map, (sizes.get(map) ?? new Set()).add(`${width} × ${height}`));
  for (const [map, all] of sizes) facts.push([map, [...all].join(", ")]);
  return facts;
}

function splatFacts(info: SplatInfo): [string, string][] {
  return [
    ["Gaussians", count(info.count)],
    ["view-dependent colour", info.sh ? `degree ${info.sh}` : "none"],
  ];
}
