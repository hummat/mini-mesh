import * as THREE from "three/webgpu";
import { floats, json, octets } from "../net/files";
import { type FieldState, inflate, LiveField } from "../net/live";
import type { Artifact, FieldFrame, FieldShape, SfmScene, TrainConfig } from "../protocol.gen";
import { applyChannel, disposeTree } from "../render/channels";
import { type FieldImages, type FieldLook, FieldModel } from "../render/field";
import { loadFile } from "../render/load";
import { type Home, homeOf, noGraphics } from "../render/orbit";
import { matrix4, spritePoints } from "../render/shapes";
import type { SplatLayer } from "../render/splats";
import type { Viewport } from "../render/viewport";
import { fieldView } from "../scene/cameras";
import type { Matrix } from "../scene/frames";
import { meta } from "../state/work";
import { fill, h, redraw, segmented } from "../ui/dom";
import { count, stem } from "../ui/format";
import { icon } from "../ui/icons";
import { menu } from "../ui/menu";
import { Curves } from "./curves";
import { factsTable, largeImage, notice, stageState, type View, type ViewContext } from "./view";

type Snapshots = "meshes" | "splats" | "evaluation";
type Mode = "field" | Snapshots;
const ROLE: Record<Snapshots, string> = {
  meshes: "mesh_snapshot",
  splats: "splat_snapshot",
  evaluation: "eval_image",
};
const MODES: { key: Mode; label: string; title: string }[] = [
  { key: "field", label: "Live", title: "What the model shows now, from any side" },
  { key: "meshes", label: "Meshes", title: "Coarse meshes from during training" },
  { key: "splats", label: "Splats", title: "The Gaussians from during training, without gloss" },
  { key: "evaluation", label: "Test photo", title: "Renders of a photo that is not trained on" },
];
const LOOKS: Record<FieldLook, string> = {
  rgb: "colour",
  normal: "normals",
  depth: "depth",
  accumulation: "opacity",
  base_color: "base colour",
  roughness: "roughness",
  metallic: "metalness",
  lit: "own light",
};
/** How much of the time live work may take; `balanced` is what the run was started with. */
type Level = "training" | "balanced" | "picture";
const LEVELS: { key: Level; label: string; title: string }[] = [
  { key: "training", label: "Faster training", title: "The view gets 3% of the time" },
  {
    key: "balanced",
    label: "Balanced",
    title: "The view gets as much as the run was started with, usually 10%",
  },
  { key: "picture", label: "Best picture", title: "The view gets 40% of the time while you watch" },
];
const LEVEL = "mm-live-level";
/** The evaluation pictures that the trainer names, in the order of the buttons. */
const PICTURES: Record<string, string> = {
  img: "colour",
  normal: "normals",
  depth: "depth",
  accumulation: "opacity",
  sensor_depth: "sensor depth",
};
const SOON_MS = 500; // a picture that comes this fast leaves no time to look at anything else
const FAINT = 24; // of 255: noise before the model has a shape differs less than this from pixel to pixel
const PATIENCE_MS = 1000; // how long a picture may take before the reason is given
const REST_MS = 300; // how long the view must rest before the trainer is asked for a picture
const HASTY_MS = 80; // the same when there is no surface to look at in the meantime
const SAME = 1e-3; // of the distance to the centre, and in radians: about a pixel
/** Training frames have +Z up; for one that nothing connects to the capture. */
const Z_UP: Matrix = [1, 0, 0, 0, 0, 0, 1, 0, 0, -1, 0, 0, 0, 0, 0, 1];
const time = (ms: number) => (ms < 1000 ? `${Math.round(ms)} ms` : `${(ms / 1000).toFixed(1)} s`);
const id = (a: Artifact) => `${a.id}:${a.rev}`;
const step = (a: Artifact) => meta(a).step ?? 0;

/** Where a view was taken from, to tell whether it moved. */
interface Pose {
  position: THREE.Vector3;
  turn: THREE.Quaternion;
  width: number;
  height: number;
  /** The part that no panel covers: x, y, width, height. */
  free: number[];
}

/** A training that reports its values: curves, evaluation images, meshes, and the field while it trains. */
export class Training implements View {
  private readonly ctx: ViewContext;
  private readonly live: LiveField | null;
  private readonly tabs = h("div");
  private readonly channels = h("div");
  readonly tools = h("div", null, this.tabs, this.channels);
  private readonly stage = h("div", {
    class: "viewport",
    role: "region",
    "aria-label": "The object in training",
  });
  private readonly cloud = h("div", {
    class: "viewport",
    role: "region",
    "aria-label": "The splats in training",
  });
  readonly scene = h("div", null, this.stage, this.cloud);
  private readonly note = h("div");
  private readonly picture = h("figure", { class: "sheet" });
  readonly over = h("div", null, this.picture, this.note);
  private readonly reading = h("p", { class: "reading num" });
  private readonly scrub = h("div", { class: "scrub" });
  readonly below = h("div", null, this.reading, this.scrub);
  private readonly message = h("div", { class: "live-state", role: "status" });
  private readonly orders = h("div", { class: "choices" });
  readonly task = h("div", null, this.message, this.orders);
  private readonly facts = h("section");
  private readonly curves = new Curves();
  readonly drawers = { numbers: h("section", null, this.curves.el, this.facts) };

  private mode: Mode | null = null;
  private picked: Mode | null = null;
  /** The artifact chosen with the slider; null follows the newest. */
  private readonly chosen: Record<Snapshots, string | null> = {
    meshes: null,
    splats: null,
    evaluation: null,
  };
  private pictureName = "img";

  private readonly world = new THREE.Scene();
  private readonly model = new FieldModel();
  private viewport: Viewport | null = null;
  private attached = false;
  /** The points and the placement of the training that the view was arranged for. */
  private arranged = "";
  private home = false;
  private points: THREE.Object3D | null = null;
  private mesh: THREE.Object3D | null = null;
  private splats: SplatLayer | null = null;
  private splatsShown = "";
  private meshShown = "";
  private meshProblem = "";
  private disposed = false;

  private asked: Pose | null = null;
  private seen: Pose | null = null;
  private askedAt = 0;
  private delay = 0;
  private resting = 0;
  private waiting = 0;
  private late = false;
  private frame: FieldFrame | null = null;
  /** What the field looks like at the edge of its picture. */
  private edge: number[] | null = null;
  /** A picture of the field that shows something has come; the first ones of a masked object are black. */
  private begun = false;
  /** The newest picture shows nothing, so the points stay. */
  private empty = false;
  private look: FieldLook = "rgb";
  private level: Level = LEVELS.find((l) => l.key === localStorage.getItem(LEVEL))?.key ?? "balanced";
  /** The last mesh and refusal there were when another was asked for. */
  private awaited: string | null = null;
  private answer = "";

  constructor(ctx: ViewContext) {
    this.ctx = ctx;
    this.live =
      ctx.api &&
      new LiveField(ctx.work.id, {
        frame: (header, payload) => void this.showFrame(header, payload),
        shape: (header, payload) => void this.showShape(header, payload),
        changed: () => this.update(),
      });
    this.spend();
    this.world.add(this.model.group);
    document.addEventListener("visibilitychange", this.sync);
    this.update();
  }

  get orbit() {
    return this.mode === "splats" ? (this.splats?.view ?? null) : this.stage.hidden ? null : this.viewport;
  }

  private get config(): TrainConfig {
    return this.ctx.work.run!.state.train!;
  }

  /** Whether the model is made of Gaussians, whose snapshots are splats. */
  private get gaussians(): boolean {
    return this.config.model.startsWith("splat");
  }

  private get snapshotName(): string {
    return this.gaussians ? "splats" : "meshes";
  }

  private get running(): boolean {
    return this.live !== null && stageState(this.ctx.work, "train") === "running";
  }

  /** Whether the last surface stands in until the run has saved the finished one. */
  private get saving(): boolean {
    return !this.running && this.ctx.work.live && this.model.step !== null;
  }

  private having(kind: Snapshots): Artifact[] {
    return this.ctx.work
      .having(ROLE[kind])
      .filter((a) => a.status === "ok")
      .sort((a, b) => step(a) - step(b));
  }

  update(): void {
    if (this.disposed) return;
    const { work } = this.ctx;
    const [meshes, splats, images] = [
      this.having("meshes"),
      this.having("splats"),
      this.having("evaluation"),
    ];
    const has = {
      field: this.running || this.saving,
      meshes: meshes.length > 0,
      splats: splats.length > 0,
      evaluation: images.length > 0,
    };
    const modes = MODES.filter((m) => has[m.key]);
    const preferred: Mode[] = ["field", "evaluation", "meshes", "splats"];
    this.mode = this.picked && has[this.picked] ? this.picked : (preferred.find((m) => has[m]) ?? null);
    const { mode } = this;

    redraw(this.tabs, `${modes.map((m) => m.key)}|${mode}`, () =>
      modes.length > 1
        ? segmented("Show", modes, mode!, (key) => {
            this.picked = key;
            this.update();
            this.tabs.querySelector<HTMLElement>(`[data-key=${key}]`)?.focus();
            this.ctx.changed();
          }).el
        : null,
    );
    const solid = mode === "field" || mode === "meshes";
    this.stage.hidden = !solid;
    this.cloud.hidden = mode !== "splats";
    this.picture.hidden = mode !== "evaluation";
    if (solid && !this.attached) void this.attach();
    if (mode === "evaluation") this.showPicture(images);
    if (mode === "splats") void this.showSplats(this.choice(splats, this.chosen.splats)!);
    if (mode !== "splats")
      redraw(this.note, `${mode === null}`, () =>
        mode === null ? notice("empty", "This training reported no images or snapshots") : null,
      );
    if (this.viewport) this.arrange(this.viewport).catch(this.failed);
    if (solid && this.home)
      void this.showMesh(this.choice(meshes, mode === "meshes" ? this.chosen.meshes : null));
    this.dress();
    this.showScrub(mode && mode !== "field" ? this.having(mode) : []);
    const made = [...meshes, ...splats].at(-1);
    this.showTools(`${made && id(made)}|${work.run!.state.snapshots_skipped.length}`);
    this.sync();
    this.read();

    this.showFacts();
    this.curves.update(work.run!.state.scalars);
  }

  private choice(from: Artifact[], chosen: string | null): Artifact | null {
    return from.find((a) => id(a) === chosen) ?? from.at(-1) ?? null;
  }

  // ---- drawer ----

  private showFacts(): void {
    const { checkpoints, snapshots_skipped: skipped } = this.ctx.work.run!.state;
    const { config } = this;
    const kept = checkpoints.filter((c) => c.present).map((c) => count(c.step));
    const meshes = {
      off: "off",
      "on-demand": "when asked for",
      periodic: `every ${count(config.snapshot_every)} steps`,
    }[config.snapshots];
    const rows: [string, string][] = [
      ["model", config.model],
      [
        "steps",
        config.start_step ? `${count(config.start_step)} to ${count(config.steps)}` : count(config.steps),
      ],
      ["checkpoints kept", kept.join(", ") || "none"],
      [`${this.snapshotName} while training`, meshes],
      ["training's share of the time", `${Math.round(100 * config.train_share)}%, at least`],
    ];
    redraw(this.facts, JSON.stringify([rows, skipped]), () => [
      h("h3", null, "Training"),
      factsTable(rows),
      ...skipped
        .slice(-3)
        .map((s) => h("p", { class: "warn" }, `No snapshot at step ${count(s.step)}: ${s.reason}`)),
    ]);
  }

  // ---- evaluation images and the slider ----

  private showPicture(images: Artifact[]): void {
    const shown = this.choice(images, this.chosen.evaluation)!;
    const names = shown.resources.map((r) => r.name);
    const name =
      names.find((n) => stem(n) === this.pictureName) ?? names.find((n) => stem(n) === "img") ?? names[0];
    const psnr = this.ctx.work.run!.state.scalars.find((s) => s.name === "Eval Images Metrics/psnr");
    const value = psnr?.values[psnr.steps.indexOf(step(shown))];
    redraw(this.picture, `${id(shown)}/${name}/${value}`, () => [
      largeImage(
        this.ctx.files.url(shown, name),
        `Evaluation at step ${count(step(shown))}: ${PICTURES[stem(name)] ?? stem(name)}`,
      ),
      h(
        "figcaption",
        null,
        stem(name) === "img" && "Left the photo, right the model. ",
        value != null && `PSNR ${value.toFixed(2)}`,
      ),
    ]);
  }

  private showScrub(from: Artifact[]): void {
    const mode = this.mode as Snapshots;
    const at = from.indexOf(this.choice(from, this.chosen[mode])!);
    this.scrub.hidden = from.length < 2;
    const slider = this.scrub.querySelector("input");
    if (!slider || this.scrub.dataset.mode !== mode) {
      this.scrub.dataset.mode = mode;
      const oninput = (e: Event) => this.go(Number((e.target as HTMLInputElement).value));
      fill(
        this.scrub,
        h(
          "label",
          null,
          h("span", null, "Step"),
          h("input", { type: "range", min: 0, max: from.length - 1, step: 1, value: at, oninput }),
          h("output", null),
        ),
      );
    } else {
      slider.max = String(from.length - 1);
      slider.value = String(at);
    }
    if (from[at]) {
      const label = `${count(step(from[at]))}`;
      this.scrub.querySelector("input")!.setAttribute("aria-valuetext", `step ${label}`);
      this.scrub.querySelector("output")!.textContent = `${label} (${at + 1} of ${from.length})`;
    }
  }

  /** Show the INDEX-th snapshot or evaluation; the last one goes on following the training. */
  private go(index: number): boolean {
    if (this.mode === null || this.mode === "field") return false;
    const from = this.having(this.mode);
    if (!from[index]) return true;
    this.chosen[this.mode] = index === from.length - 1 ? null : id(from[index]);
    this.update();
    return true;
  }

  key(event: KeyboardEvent): boolean {
    if (event.key !== "ArrowRight" && event.key !== "ArrowLeft") return false;
    if (this.mode === null || this.mode === "field") return false;
    if ((event.target as HTMLElement).matches("input[type=range]")) return false;
    const from = this.having(this.mode);
    const at = from.indexOf(this.choice(from, this.chosen[this.mode])!);
    return this.go(at + (event.key === "ArrowRight" ? 1 : -1));
  }

  // ---- tools ----

  /** The controls of the open mode; ANSWER names the last snapshot and refusal. */
  private showTools(answer: string): void {
    const { mode, live, config } = this;
    this.answer = answer;
    if (this.awaited !== answer) this.awaited = null;
    if (mode === "evaluation") {
      const shown = this.choice(this.having("evaluation"), this.chosen.evaluation)!;
      const names = shown.resources.map((r) => stem(r.name));
      const order = [...Object.keys(PICTURES), ...names].filter(
        (n, i, all) => names.includes(n) && all.indexOf(n) === i,
      );
      const current = names.includes(this.pictureName) ? this.pictureName : order[0];
      this.offer(order, current, PICTURES, (key) => {
        this.pictureName = key;
      });
    } else if (mode === "field") {
      const looks: FieldLook[] = [...config.channels];
      if (live!.shapes && looks.includes("base_color")) looks.push("lit");
      this.offer(looks, this.look, LOOKS, (key) => {
        this.look = key;
        // A trainer that sends shapes sends all channels with them.
        this.model.look(live!.shapes ? key : "rgb");
        if (!live!.shapes && key !== "lit") {
          live!.show(key);
          this.await();
        }
        this.dress();
      });
    } else redraw(this.channels, "", () => null);
    if (!live || !this.running) return redraw(this.orders, "", () => null);
    const usable = live.state === "open" && live.status?.problem == null;
    const focused = (document.activeElement as HTMLElement | null)?.dataset.tool;
    redraw(
      this.orders,
      [mode === "field", live.held, live.shapes, this.level, usable, this.awaited].join(),
      () => [
        mode === "field" &&
          live.shapes &&
          segmented("Time for the view", LEVELS, this.level, (key) => {
            this.level = key;
            localStorage.setItem(LEVEL, key);
            this.spend();
            this.update();
            this.orders.querySelector<HTMLElement>(`[data-key=${key}]`)?.focus();
          }).el,
        mode === "field" &&
          !live.shapes &&
          h(
            "button",
            {
              type: "button",
              "data-tool": "hold",
              "aria-pressed": String(live.held),
              disabled: !usable,
              title:
                "Training waits while the picture gets sharper, for five minutes at most after the last movement",
              onclick: () => live.hold(!live.held),
            },
            icon(live.held ? "play" : "hand"),
            live.held ? "Go on training" : "Hold for a sharp picture",
          ),
        config.snapshots !== "off" &&
          h(
            "button",
            {
              type: "button",
              "data-tool": "mesh",
              disabled: !usable || this.awaited !== null,
              onclick: () => {
                this.awaited = this.answer;
                live.snapshot();
                this.update();
              },
            },
            icon("box"),
            this.awaited === null ? `Make ${this.gaussians ? "splats" : "a mesh"} now` : "Making it…",
          ),
      ],
    );
    if (focused) this.orders.querySelector<HTMLElement>(`[data-tool=${focused}]`)?.focus();
  }

  /** The toolbar's menu of what to show: KEYS with their NAMES, of which CURRENT is on. */
  private offer<T extends string>(
    keys: T[],
    current: T,
    names: Record<string, string>,
    pick: (key: T) => void,
  ): void {
    redraw(this.channels, `${keys}|${current}`, () => {
      if (keys.length < 2) return null;
      const options = keys.map((key) => ({ key, label: names[key] ?? key }));
      const choose = (key: T) => {
        pick(key);
        this.update();
        this.channels.querySelector("summary")?.focus();
      };
      const { el, say } = menu("Show", "eye", segmented("Channel", options, current, choose).el);
      say(names[current] ?? current);
      return el;
    });
  }

  private spend(): void {
    const { train_share } = this.config;
    this.live?.spend({ training: 0.03, balanced: Math.min(0.5, 1 - train_share), picture: 0.4 }[this.level]);
  }

  // ---- scene ----

  private async attach(): Promise<void> {
    this.attached = true;
    try {
      const { viewport, lighting } = await this.ctx.gpu.get();
      if (this.disposed) return;
      viewport.beforeDraw = () => {
        if (this.model.tick(performance.now(), viewport.camera)) viewport.invalidate();
      };
      viewport.layout = null;
      viewport.setPanes([{ scene: this.world, rect: null }]);
      viewport.mount(this.stage, this.ctx.clear);
      this.world.environment = await lighting.get("room");
      if (this.disposed) return;
      viewport.onFrame = () => this.watch();
      this.viewport = viewport;
      this.update();
    } catch (error) {
      this.failed(error as Error);
    }
  }

  private readonly failed = (error: Error): void => {
    if (this.disposed) return;
    fill(this.note, notice("failed", "The 3D view did not start", h("p", null, error.message)));
  };

  /** Set up the scene, and again when the dataset's model comes in after the training has begun. */
  private async arrange(viewport: Viewport): Promise<void> {
    const { work } = this.ctx;
    const source = work.having("sfm_model").findLast((a) => a.status === "ok" && work.toDisplay(a.frame));
    const wanted = JSON.stringify([source && id(source), this.placement]);
    if (this.arranged === wanted) return;
    this.arranged = wanted;
    const { points, home } = await this.surroundings(source);
    if (this.disposed || this.arranged !== wanted) {
      if (points) disposeTree(points);
      return;
    }
    if (this.points) {
      this.points.removeFromParent();
      disposeTree(this.points);
    }
    this.points = points;
    if (points) this.world.add(points);
    this.model.placement = matrix4(this.placement);
    viewport.setHome(home);
    this.asked = null;
    this.meshShown = "";
    this.home = true;
    this.update();
    this.ctx.changed();
  }

  /** The capture's points, which stand in for the field while the view moves, and where to look from. */
  private async surroundings(
    source: Artifact | undefined,
  ): Promise<{ points: THREE.Object3D | null; home: Home }> {
    const { work, files } = this.ctx;
    if (!source || !work.toDisplay(this.config.frame)) {
      return { points: null, home: this.homeOfObject(new THREE.Vector3(0.35, 0.3, 1)) };
    }
    const model = await json<SfmScene>(files, source);
    const [positions, colours] = await Promise.all([
      floats(files, source, model.points),
      octets(files, source, model.colours),
    ]);
    const place = matrix4(work.toDisplay(source.frame)!);
    const points = spritePoints({ positions, colours, size: 0.004 * model.distance });
    points.applyMatrix4(place);
    const centre = new THREE.Vector3(...model.centre).applyMatrix4(place);
    const { c2w } = model.cameras[0] ?? { c2w: [] };
    const from = c2w.length
      ? new THREE.Vector3(c2w[3], c2w[7], c2w[11]).applyMatrix4(place).sub(centre)
      : new THREE.Vector3(0, 0, 1);
    // The points lie on the room as well as on the object, so their middle can be far from what is trained.
    if (this.config.channels.includes("normal")) return { points, home: this.homeOfObject(from) };
    const distance = model.distance * new THREE.Vector3().setFromMatrixScale(place).x;
    const eye = from.setLength(distance).add(centre);
    const up = new THREE.Vector3(0, 1, 0);
    return { points, home: { centre, eye, up, near: distance / 1000, far: distance * 100 } };
  }

  /** Seen from the side FROM: training of a surface scales its object into a sphere of radius 1. */
  private homeOfObject(from: THREE.Vector3): Home {
    const place = matrix4(this.placement);
    const centre = new THREE.Vector3().setFromMatrixPosition(place);
    const radius = new THREE.Vector3().setFromMatrixScale(place).x;
    return homeOf(centre, radius, from, new THREE.Vector3(0, 1, 0), this.fov);
  }

  private get fov(): number {
    return this.viewport?.camera.fov ?? 40;
  }

  /** From the frame of the training to the one on display. */
  private get placement(): Matrix {
    return this.ctx.work.toDisplay(this.config.frame) ?? Z_UP;
  }

  /** Show what belongs to the open mode, in its light. */
  private dress(): void {
    const field = this.mode === "field";
    const shapes = field && this.live?.shapes === true;
    this.model.group.visible = field;
    if (this.points) this.points.visible = field && this.model.step === null;
    // The last mesh from during training stands in where the trainer sends no surface.
    if (this.mesh) this.mesh.visible = !shapes && this.model.step === null;
    // The field's colours hold the light already, like a photo.
    this.viewport?.setToneMapping(!field || this.look === "lit");
    this.scene.dataset.shows = !field
      ? ""
      : this.model.pictured
        ? "picture"
        : this.model.step === null
          ? "points"
          : "shape";
  }

  private async showMesh(artifact: Artifact | null): Promise<void> {
    const wanted = artifact ? id(artifact) : "";
    if (!artifact || !this.viewport || wanted === this.meshShown) return;
    this.meshShown = wanted;
    this.meshProblem = "";
    const { name } = artifact.resources[0];
    try {
      const data = await this.ctx.files.bytes(artifact, name);
      const { object } = await loadFile(this.ctx.files, artifact, name, data, "ply mesh");
      if (this.disposed || this.meshShown !== wanted) return disposeTree(object);
      applyChannel(object, "clay");
      object.applyMatrix4(matrix4(this.placement));
      if (this.mesh) {
        this.mesh.removeFromParent();
        disposeTree(this.mesh);
      }
      this.mesh = object;
      this.world.add(object);
      this.dress();
    } catch (error) {
      if (this.disposed || this.meshShown !== wanted) return;
      this.meshProblem = `The mesh of step ${count(step(artifact))} did not load: ${(error as Error).message}`;
      this.read();
    }
  }

  private async showSplats(artifact: Artifact): Promise<void> {
    const wanted = id(artifact);
    if (wanted === this.splatsShown) return;
    this.splatsShown = wanted;
    const current = () => !this.disposed && this.splatsShown === wanted;
    try {
      const { name } = artifact.resources[0];
      if (!this.splats) this.say("busy", "Loading the splats");
      const [data, { SparkLayer }] = await Promise.all([
        this.ctx.files.bytes(artifact, name),
        import("../render/splats"),
      ]);
      if (!current()) return;
      const first = this.splats === null;
      try {
        this.splats ??= new SparkLayer();
      } catch (error) {
        noGraphics(error);
      }
      const { splats } = this;
      const { view } = splats;
      if (first) {
        splats.onLost = (message) => this.ctx.gpu.onLost?.(message);
        view.mount(this.cloud, this.ctx.clear);
      }
      const { centre, radius } = await splats.load(name, data, matrix4(this.placement));
      if (!current()) return;
      if (first)
        view.setHome(
          homeOf(centre, radius, new THREE.Vector3(0.35, 0.3, 1), new THREE.Vector3(0, 1, 0), this.fov),
        );
      this.say();
      if (first) this.ctx.changed();
    } catch (error) {
      if (current()) this.say("failed", "The splats did not open", (error as Error).message);
    }
  }

  /** A note over the splats, or none. */
  private say(kind?: "busy" | "failed", title = "", text = ""): void {
    redraw(this.note, `splats|${title}|${text}`, () =>
      kind ? notice(kind, title, text && h("p", null, text)) : null,
    );
  }

  // ---- the field ----

  /** Connect only while the field can be seen. */
  private readonly sync = (): void => {
    if (this.disposed || !this.live) return;
    this.live.want(this.running && this.mode === "field" && this.home && !document.hidden);
    this.watch();
  };

  /** Ask for a picture of the field once the view rests; until it arrives, the surface or the points are seen. */
  private watch(): void {
    const { viewport } = this;
    if (!viewport || !this.home || this.mode !== "field" || document.hidden) return;
    const { camera, free } = viewport;
    const density = window.devicePixelRatio;
    const now: Pose = {
      position: camera.position.clone(),
      turn: camera.quaternion.clone(),
      width: Math.round(this.stage.clientWidth * density),
      height: Math.round(this.stage.clientHeight * density),
      free: [free.x, free.y, free.width, free.height].map((v) => v * density),
    };
    const reach = camera.position.distanceTo(viewport.controls.target);
    const same = (a: Pose | null) =>
      a !== null &&
      a.width === now.width &&
      a.height === now.height &&
      a.free.join() === now.free.join() &&
      a.position.distanceTo(now.position) < SAME * reach &&
      a.turn.angleTo(now.turn) < SAME;
    if (same(this.asked)) return;
    this.asked = null;
    this.live?.move();
    this.leave();
    if (this.resting && same(this.seen)) return;
    this.seen = now;
    clearTimeout(this.resting);
    this.resting = window.setTimeout(
      () => {
        this.resting = 0;
        if (this.disposed) return;
        this.asked = now;
        const world = camera.matrixWorld.clone().transpose().toArray();
        const [x, y, width, height] = now.free;
        const middle = { x, y, width, height };
        this.live?.look(fieldView(this.placement, world, camera.fov, now.width, now.height, middle));
        this.await();
      },
      this.live?.shapes ? REST_MS : HASTY_MS,
    );
  }

  /** A picture was asked for; say so when it takes its time. */
  private await(): void {
    this.askedAt = performance.now();
    this.late = false;
    clearTimeout(this.waiting);
    this.waiting = window.setTimeout(() => {
      this.late = true;
      this.read();
    }, PATIENCE_MS);
  }

  /** The picture on show is not of this view. */
  private leave(): void {
    if (!this.model.pictured) return;
    this.model.leave();
    this.viewport?.invalidate();
    this.dress();
    this.ground();
    this.read();
  }

  private async showShape(header: FieldShape, payload: Uint8Array<ArrayBuffer>): Promise<void> {
    try {
      const data = await inflate(payload);
      if (this.disposed) return;
      const first = this.model.step === null;
      this.model.setShape(header, data);
      if (first) this.dress();
      this.viewport?.invalidate();
      this.read();
    } finally {
      this.live!.shown();
    }
  }

  private async showFrame(header: FieldFrame, payload: Uint8Array<ArrayBuffer>): Promise<void> {
    const live = this.live!;
    try {
      const images = await decode(header, payload);
      let edge: number[] | null = null;
      if (!live.shapes) {
        const { blank, edge: rim } = summary(images.colour);
        this.empty = blank;
        this.begun ||= !blank;
        edge = blank ? null : rim;
      }
      this.late = false;
      clearTimeout(this.waiting);
      if (this.disposed || this.resting || !live.current(header)) return close(images);
      if (!live.shapes && this.empty) {
        this.edge = null;
        close(images);
        this.leave();
        this.ground();
        return this.read();
      }
      this.edge = edge;
      const fresh = this.frame?.cam_rev !== header.cam_rev || this.frame.settings_rev !== header.settings_rev;
      if (fresh) this.delay = performance.now() - this.askedAt;
      this.frame = header;
      this.model.setPicture(header, images, this.viewport!.camera);
      this.viewport!.invalidate();
      this.dress();
      this.read();
    } finally {
      live.shown();
    }
  }

  /** The window has the colour of a picture that covers it, and keeps it for the moment until the next. */
  private ground(): void {
    const on = this.model.pictured || this.delay < SOON_MS;
    this.ctx.ground(this.mode === "field" && on ? this.edge : null);
  }

  /** Say what is on show: its step, size and age, or why there is no picture. */
  private read(): void {
    const { live, frame, mode } = this;
    const { work } = this.ctx;
    this.ground();
    this.reading.hidden = mode !== "field";
    this.reading.textContent = "";
    if (mode !== "field" || !live)
      return redraw(this.message, `mesh|${this.meshProblem}`, () =>
        this.meshProblem ? h("p", null, this.meshProblem) : null,
      );
    const pictured = frame !== null && this.model.pictured;
    const shown = pictured ? frame.step : this.model.step;
    if (shown !== null) {
      const latest = Math.max(
        ...work.run!.state.progress.filter((p) => p.data.stage === "train").map((p) => p.data.done),
        ...work.run!.state.scalars.map((s) => s.steps.at(-1) ?? 0),
        0,
      );
      const behind = latest - shown;
      this.reading.textContent = [
        `Step ${count(shown)}${behind > 0 ? `, ${count(behind)} behind` : ""}`,
        ...(pictured
          ? [
              `${frame.w} × ${frame.h} pixels${frame.passes > 1 ? `, ${frame.passes} passes` : ""}`,
              `${time(this.delay)} until shown`,
            ]
          : ["coarse surface"]),
      ].join(" · ");
    }
    if (this.saving)
      return redraw(this.message, "saving", () =>
        h("p", null, "Training is over. This is its last shape, until the finished one is saved."),
      );
    const problem = live.status?.problem;
    const texts: Record<FieldState, string> = {
      off: "",
      connecting: "",
      open: problem
        ? `The preview is off, training goes on: ${problem}`
        : live.status?.state === "paused"
          ? "Training waits while the picture gets sharper."
          : live.shapes
            ? this.model.step === null
              ? "Just started. The first shape comes in a moment."
              : "The shape as it is now. Turn it as you like; it gets sharper when you stop."
            : this.late && this.begun
              ? "The next picture comes when training has had its share of the time."
              : this.begun && this.empty
                ? "The model has nothing to show from here yet. You see the points from the photos."
                : this.begun
                  ? "Small and a little late, because training comes first. Hold it to see more."
                  : live.status
                    ? `Just started. ${this.points ? "You see the points from the photos" : "The view stays empty"} until the model has a first shape.`
                    : "",
      idle: "The preview rests, because nobody moved the view. Move it to go on.",
      absent: "The trainer does not answer yet. Trying again.",
      lost: "The connection was lost. Trying again.",
      replaced: "Another window shows this preview now.",
    };
    redraw(this.message, `${live.state}|${texts[live.state]}`, () => [
      texts[live.state] ? h("p", null, texts[live.state]) : null,
      live.state === "replaced" &&
        h("button", { type: "button", onclick: () => live.takeOver() }, "Show it here"),
    ]);
  }

  recolour(): void {
    this.curves.redraw();
  }

  dispose(): void {
    this.disposed = true; // first, or the change of the connection would open it again
    this.live?.want(false);
    this.model.dispose();
    clearTimeout(this.resting);
    clearTimeout(this.waiting);
    document.removeEventListener("visibilitychange", this.sync);
    this.curves.dispose();
    this.splats?.dispose();
    disposeTree(this.world);
    if (!this.viewport) return;
    this.viewport.onFrame = null;
    this.viewport.setPanes([]);
    this.viewport.unmount();
  }
}

/** The pictures and the depth in a frame's PAYLOAD. */
async function decode(header: FieldFrame, payload: Uint8Array<ArrayBuffer>): Promise<FieldImages> {
  const part = ({ offset, length }: { offset: number; length: number }) =>
    payload.subarray(offset, offset + length);
  const image = (place: FieldFrame["color"]) =>
    createImageBitmap(new Blob([part(place)], { type: `image/${place.format}` }), {
      premultiplyAlpha: "premultiply",
      colorSpaceConversion: "none",
    });
  const layer = async (name: string) => {
    // Trainers from before the layers leave the list out.
    const place = header.layers?.find((l) => l.name === name);
    return place ? image(place) : null;
  };
  const depth = async () => {
    if (!header.depth) return null;
    const { near, far } = header.depth;
    const steps = new Uint16Array(await inflate(part(header.depth)));
    return Float32Array.from(steps, (v) => near + (v / 65534) * (far - near));
  };
  const [colour, normal, base_color, material, z] = await Promise.all([
    image(header.color),
    layer("normal"),
    layer("base_color"),
    layer("material"),
    depth(),
  ]);
  return { colour, normal, base_color, material, depth: z };
}

function close({ colour, normal, base_color, material }: FieldImages): void {
  for (const image of [colour, normal, base_color, material]) image?.close();
}

/** Whether IMAGE has about one colour all over, as before the field has any shape, and the mean colour of its corners. */
function summary(image: ImageBitmap): { blank: boolean; edge: number[] } {
  const size = 24;
  const context = new OffscreenCanvas(size, size).getContext("2d")!;
  context.drawImage(image, 0, 0, size, size);
  const { data } = context.getImageData(0, 0, size, size);
  const corners = [0, size - 1, size * (size - 1), size * size - 1];
  const mean = (k: number) => Math.round(corners.reduce((sum, at) => sum + data[4 * at + k], 0) / 4);
  return { blank: data.every((v, i) => Math.abs(v - data[i % 4]) < FAINT), edge: [0, 1, 2].map(mean) };
}
