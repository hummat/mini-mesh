import * as THREE from "three/webgpu";
import { floats, json, octets } from "../net/files";
import { type FieldChannel, type FieldState, LiveField } from "../net/live";
import type { Artifact, FieldFrame, SfmScene, TrainConfig } from "../protocol.gen";
import { applyChannel, disposeTree } from "../render/channels";
import { loadFile } from "../render/load";
import { type Home, homeOf, noGraphics } from "../render/orbit";
import { matrix4, spritePoints } from "../render/shapes";
import type { SplatLayer } from "../render/splats";
import type { Viewport } from "../render/viewport";
import { fieldView } from "../scene/cameras";
import type { Matrix } from "../scene/frames";
import { meta } from "../state/work";
import { css, fill, h, segmented } from "../ui/dom";
import { count, stem } from "../ui/format";
import { Curves } from "./curves";
import { elapsed, notice, progressBars, stageState, type ViewContext } from "./view";

type Snapshots = "meshes" | "splats" | "evaluation";
type Mode = "field" | Snapshots;
const ROLE: Record<Snapshots, string> = {
  meshes: "mesh_snapshot",
  splats: "splat_snapshot",
  evaluation: "eval_image",
};
const MODES: { key: Mode; label: string; title: string }[] = [
  { key: "field", label: "Field", title: "What the model shows now, from any side" },
  { key: "meshes", label: "Meshes", title: "Coarse meshes from during training" },
  { key: "splats", label: "Splats", title: "The Gaussians from during training, without gloss" },
  { key: "evaluation", label: "Evaluation", title: "Renders of a photo that is not trained on" },
];
const CHANNELS: Record<FieldChannel, string> = {
  rgb: "colour",
  normal: "normals",
  depth: "depth",
  accumulation: "opacity",
  base_color: "base colour",
  roughness: "roughness",
  metallic: "metalness",
};
/** The evaluation pictures that the trainer names, in the order of the buttons. */
const PICTURES: Record<string, string> = {
  img: "colour",
  normal: "normals",
  depth: "depth",
  accumulation: "opacity",
  sensor_depth: "sensor depth",
};
const PATIENCE_MS = 1000; // how long a picture may take before the reason is given
const REST_MS = 80; // how long the view must rest before the trainer is asked for it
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
}

/** A training that reports its values: curves, evaluation images, meshes, and the field while it trains. */
export class Training {
  readonly el: HTMLElement;
  private readonly ctx: ViewContext;
  private readonly live: LiveField | null;
  private readonly tabs = h("div");
  private readonly tools = h("div", { class: "tools" });
  private readonly reading = h("p", { class: "num" });
  private readonly field = h("canvas", { class: "field-layer", "aria-hidden": "true" });
  private readonly message = h("div", { role: "status" });
  private readonly stage = h(
    "div",
    { class: "viewport", role: "region", "aria-label": "The object in training" },
    this.field,
    h("div", { class: "field-notes" }, this.message, this.reading),
  );
  private readonly cloud = h("div", {
    class: "viewport",
    role: "region",
    "aria-label": "The splats in training",
  });
  private readonly cloudNote = h("div", { class: "overlay" });
  private readonly picture = h("figure", { class: "big-photo" });
  private readonly scrub = h("div", { class: "scrub" });
  private readonly progress = h("div");
  private readonly outcome = h("div");
  private readonly facts = h("section");
  private readonly curves = new Curves();

  private mode: Mode | null = null;
  private picked: Mode | null = null;
  /** The artifact chosen with the slider; null follows the newest. */
  private readonly chosen: Record<Snapshots, string | null> = {
    meshes: null,
    splats: null,
    evaluation: null,
  };
  private pictureName = "img";
  /** What each part was last drawn for. */
  private readonly drawn = new Map<HTMLElement, string>();

  private readonly scene = new THREE.Scene();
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
  private channel: FieldChannel = "rgb";
  /** The last mesh and refusal there were when another was asked for. */
  private awaited: string | null = null;
  private answer = "";

  constructor(ctx: ViewContext) {
    this.ctx = ctx;
    this.live =
      ctx.api &&
      new LiveField(ctx.work.id, {
        frame: (header, picture) => void this.showFrame(header, picture),
        changed: () => this.update(),
      });
    this.el = h(
      "div",
      { class: "split wide-side" },
      h(
        "div",
        { class: "main" },
        h("div", { class: "viewbar" }, this.tabs, this.tools),
        this.stage,
        this.cloud,
        this.picture,
        this.scrub,
      ),
      h(
        "aside",
        { class: "side", "aria-label": "Curves and state of the training" },
        this.outcome,
        this.progress,
        this.curves.el,
        this.facts,
      ),
    );
    this.cloud.append(this.cloudNote);
    document.addEventListener("visibilitychange", this.sync);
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
      field: this.running,
      meshes: meshes.length > 0,
      splats: splats.length > 0,
      evaluation: images.length > 0,
    };
    const modes = MODES.filter((m) => has[m.key]);
    const preferred: Mode[] = ["field", "evaluation", "meshes", "splats"];
    this.mode = this.picked && has[this.picked] ? this.picked : (preferred.find((m) => has[m]) ?? null);
    const { mode } = this;

    this.draw(this.tabs, `${modes.map((m) => m.key)}|${mode}`, () =>
      modes.length > 1
        ? segmented("Show", modes, mode!, (key) => {
            this.picked = key;
            this.update();
            this.tabs.querySelector<HTMLElement>(`[data-key=${key}]`)?.focus();
          }).el
        : null,
    );
    const solid = mode === "field" || mode === "meshes";
    this.stage.hidden = !solid;
    this.cloud.hidden = mode !== "splats";
    this.picture.hidden = solid || mode === "splats";
    if (solid && !this.attached) void this.attach();
    if (mode === "evaluation") this.showPicture(images);
    if (mode === "splats") void this.showSplats(this.choice(splats, this.chosen.splats)!);
    if (mode === null)
      this.draw(this.picture, "none", () => notice("empty", "This training reported no images or snapshots"));
    if (this.viewport) this.arrange(this.viewport).catch(this.failed);
    if (solid && this.home)
      void this.showMesh(this.choice(meshes, mode === "meshes" ? this.chosen.meshes : null));
    if (this.points && this.points.visible !== (mode === "field")) {
      this.points.visible = mode === "field";
      this.viewport?.invalidate();
    }
    this.showScrub(mode && mode !== "field" ? this.having(mode) : []);
    const made = [...meshes, ...splats].at(-1);
    this.showTools(`${made && id(made)}|${work.run!.state.snapshots_skipped.length}`);
    this.sync();
    this.read();

    fill(this.progress, this.running && progressBars(work, "train"));
    this.showOutcome();
    this.showFacts();
    this.curves.update(work.run!.state.scalars);
  }

  /** Fill BOX when STATE is not what it was last filled for, so that its controls keep the focus. */
  private draw(box: HTMLElement, state: string, make: () => (Node | null | false)[] | Node | null): void {
    if (this.drawn.get(box) === state) return;
    this.drawn.set(box, state);
    fill(box, make());
  }

  private choice(from: Artifact[], chosen: string | null): Artifact | null {
    return from.find((a) => id(a) === chosen) ?? from.at(-1) ?? null;
  }

  // ---- side ----

  private showOutcome(): void {
    const { work, open, api } = this.ctx;
    const status = work.stage("train")!;
    const state = stageState(work, "train");
    this.draw(this.outcome, `${state}`, () => {
      const button = (label: string, view: "result" | "log") =>
        api && h("button", { type: "button", onclick: () => open(view) }, label);
      if (state === "done")
        return [
          h("h2", null, "Training finished"),
          h("p", null, `It took ${elapsed(status)}.`),
          button("Open the result", "result"),
        ];
      if (state === "failed" || state === "stopped")
        return [
          h("h2", null, state === "failed" ? "Training failed" : "Training was stopped"),
          status.reason ? h("p", null, status.reason) : null,
          button("Open the log", "log"),
        ];
      return null;
    });
    this.outcome.hidden = !this.outcome.children.length;
  }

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
    this.draw(this.facts, JSON.stringify([rows, skipped]), () => [
      h("h3", null, "Training"),
      h(
        "table",
        { class: "facts-table" },
        rows.map(([k, v]) => h("tr", null, h("th", { scope: "row" }, k), h("td", null, v))),
      ),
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
    this.draw(this.picture, `${id(shown)}/${name}/${value}`, () => [
      h("img", {
        src: this.ctx.files.url(shown, name),
        alt: `Evaluation at step ${count(step(shown))}: ${PICTURES[stem(name)] ?? stem(name)}`,
      }),
      h(
        "figcaption",
        null,
        stem(name) === "img" && "Left the photo, right the render. ",
        value != null && `PSNR ${value.toFixed(2)}`,
      ),
    ]);
  }

  private showScrub(from: Artifact[]): void {
    const mode = this.mode as Snapshots;
    const at = from.indexOf(this.choice(from, this.chosen[mode])!);
    this.scrub.hidden = from.length < 2;
    const slider = this.scrub.querySelector("input");
    if (!slider || this.drawn.get(this.scrub) !== mode) {
      this.drawn.set(this.scrub, mode);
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
    const problem = live?.status?.problem != null;
    const usable = live?.state === "open" && !problem;
    const focused = (document.activeElement as HTMLElement | null)?.dataset.tool;
    if (mode === "evaluation") {
      const shown = this.choice(this.having("evaluation"), this.chosen.evaluation)!;
      const names = shown.resources.map((r) => stem(r.name));
      const order = [...Object.keys(PICTURES), ...names].filter(
        (n, i, all) => names.includes(n) && all.indexOf(n) === i,
      );
      const current = names.includes(this.pictureName) ? this.pictureName : order[0];
      return this.draw(this.tools, `${order}|${current}`, () => {
        if (order.length < 2) return null;
        const options = order.map((key) => ({ key, label: PICTURES[key] ?? key }));
        return segmented("Picture", options, current, (key) => {
          this.pictureName = key;
          this.update();
          this.tools.querySelector<HTMLElement>(`[data-key="${key}"]`)?.focus();
        }).el;
      });
    }
    if (mode !== "field" || !live) return this.draw(this.tools, "", () => null);
    this.draw(this.tools, [live.held, usable, problem, this.channel, this.awaited].join(), () => {
      const channels = config.channels.map((key) => ({ key, label: CHANNELS[key] }));
      return [
        channels.length > 1 &&
          segmented("Channel", channels, this.channel, (key) => {
            this.channel = key;
            live.show(key);
            this.await();
            this.update();
            this.tools.querySelector<HTMLElement>(`[data-key=${key}]`)?.focus();
          }).el,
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
          "Hold training and refine",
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
            this.awaited === null ? `Make ${this.gaussians ? "splats" : "a mesh"} now` : "Making it…",
          ),
      ];
    });
    if (focused) this.tools.querySelector<HTMLElement>(`[data-tool=${focused}]`)?.focus();
  }

  // ---- scene ----

  private async attach(): Promise<void> {
    this.attached = true;
    try {
      const { viewport, lighting } = await this.ctx.gpu.get();
      if (this.disposed) return;
      viewport.beforeDraw = null;
      const pane = { scene: this.scene, rect: { x: 0, y: 0, width: 1, height: 1 } };
      viewport.layout = (width, height) => {
        pane.rect = { x: 0, y: 0, width, height };
      };
      viewport.setPanes([pane]);
      viewport.setToneMapping(true);
      viewport.setBackground(css("--view"));
      viewport.mount(this.stage);
      this.scene.environment = await lighting.get("room");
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
    fill(this.stage, notice("failed", "The 3D view did not start", h("p", null, error.message)));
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
    if (points) this.scene.add(points);
    viewport.setHome(home);
    this.asked = null;
    this.meshShown = "";
    this.home = true;
    this.update();
  }

  /** The capture's points, which stand in for the field while the view moves, and where to look from. */
  private async surroundings(
    source: Artifact | undefined,
  ): Promise<{ points: THREE.Object3D | null; home: Home }> {
    const { work, files } = this.ctx;
    const up = new THREE.Vector3(0, 1, 0);
    if (!source || !work.toDisplay(this.config.frame)) {
      const place = matrix4(this.placement); // training scales the object into a sphere of radius 1
      const centre = new THREE.Vector3().setFromMatrixPosition(place);
      const radius = new THREE.Vector3().setFromMatrixScale(place).x;
      return {
        points: null,
        home: homeOf(centre, radius, new THREE.Vector3(0.35, 0.3, 1), up, this.fov),
      };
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
    const distance = model.distance * new THREE.Vector3().setFromMatrixScale(place).x;
    const eye = from.setLength(distance).add(centre);
    return { points, home: { centre, eye, up, near: distance / 1000, far: distance * 100 } };
  }

  private get fov(): number {
    return this.viewport?.camera.fov ?? 40;
  }

  /** From the frame of the training to the one on display. */
  private get placement(): Matrix {
    return this.ctx.work.toDisplay(this.config.frame) ?? Z_UP;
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
      this.scene.add(object);
      this.viewport.invalidate();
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
      if (!this.splats) fill(this.cloudNote, notice("busy", "Loading the splats"));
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
        splats.setBackground(css("--view"));
        view.mount(this.cloud);
      }
      const { centre, radius } = await splats.load(name, data, matrix4(this.placement));
      if (!current()) return;
      if (first)
        view.setHome(
          homeOf(centre, radius, new THREE.Vector3(0.35, 0.3, 1), new THREE.Vector3(0, 1, 0), this.fov),
        );
      fill(this.cloudNote);
    } catch (error) {
      if (current())
        fill(
          this.cloudNote,
          notice("failed", "The splats did not open", h("p", null, (error as Error).message)),
        );
    }
  }

  // ---- the field ----

  /** Connect only while the field can be seen. */
  private readonly sync = (): void => {
    if (this.disposed || !this.live) return;
    this.live.want(this.mode === "field" && this.home && !document.hidden);
    this.watch();
  };

  /** Ask for the field once the view rests; until its picture arrives, the points and the last mesh are seen. */
  private watch(): void {
    const { viewport } = this;
    if (!viewport || !this.home || this.mode !== "field" || document.hidden) return;
    const { camera, canvas } = viewport;
    const now: Pose = {
      position: camera.position.clone(),
      turn: camera.quaternion.clone(),
      width: canvas.width,
      height: canvas.height,
    };
    const reach = camera.position.distanceTo(viewport.controls.target);
    const same = (a: Pose | null) =>
      a !== null &&
      a.width === now.width &&
      a.height === now.height &&
      a.position.distanceTo(now.position) < SAME * reach &&
      a.turn.angleTo(now.turn) < SAME;
    if (same(this.asked)) return;
    this.field.classList.remove("shown");
    if (this.resting && same(this.seen)) return;
    this.seen = now;
    clearTimeout(this.resting);
    this.resting = window.setTimeout(() => {
      this.resting = 0;
      if (this.disposed) return;
      this.asked = now;
      const world = camera.matrixWorld.clone().transpose().toArray();
      this.live?.look(fieldView(this.placement, world, camera.fov, canvas.width, canvas.height));
      this.await();
    }, REST_MS);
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

  private async showFrame(header: FieldFrame, picture: Blob): Promise<void> {
    const { live, field } = this;
    try {
      const image = await createImageBitmap(picture);
      if (live!.current(header) && !this.resting && !this.disposed) {
        [field.width, field.height] = [header.w, header.h];
        field.getContext("2d")!.drawImage(image, 0, 0);
        field.classList.add("shown");
        const fresh =
          this.frame?.cam_rev !== header.cam_rev || this.frame.settings_rev !== header.settings_rev;
        if (fresh) this.delay = performance.now() - this.askedAt;
        this.frame = header;
        this.late = false;
        clearTimeout(this.waiting);
        this.read();
      }
      image.close();
    } finally {
      live!.shown();
    }
  }

  /** Say what is on show: its step, size and age, or why there is no picture. */
  private read(): void {
    const { live, frame, mode } = this;
    const { work } = this.ctx;
    this.field.hidden = mode !== "field";
    this.reading.textContent = "";
    if (mode !== "field" || !live)
      return this.draw(this.message, `mesh|${this.meshProblem}`, () =>
        this.meshProblem ? h("span", null, this.meshProblem) : null,
      );
    if (frame && this.field.classList.contains("shown")) {
      const latest = Math.max(
        ...work.run!.state.progress.filter((p) => p.data.stage === "train").map((p) => p.data.done),
        ...work.run!.state.scalars.map((s) => s.steps.at(-1) ?? 0),
        0,
      );
      const behind = latest - frame.step;
      this.reading.textContent = [
        `Step ${count(frame.step)}${behind > 0 ? `, ${count(behind)} behind` : ""}`,
        `${frame.w} × ${frame.h}${frame.passes > 1 ? `, ${frame.passes} passes` : ""}`,
        `${time(frame.render_ms)} to render, ${time(this.delay)} until shown`,
      ].join(" · ");
    }
    const problem = live.status?.problem;
    const texts: Record<FieldState, string> = {
      off: "",
      connecting: "",
      open: problem
        ? `The preview is off, training goes on: ${problem}`
        : live.status?.state === "paused"
          ? "Training waits for you."
          : this.late
            ? "The next picture comes when training has had its share of the time."
            : "",
      idle: "The preview rests, because nobody moved the view. Move it to go on.",
      absent: "The trainer does not answer yet. Trying again.",
      lost: "The connection was lost. Trying again.",
      replaced: "Another window shows this preview now.",
    };
    this.draw(this.message, `${live.state}|${texts[live.state]}`, () => [
      texts[live.state] ? h("span", null, texts[live.state]) : null,
      live.state === "replaced" &&
        h("button", { type: "button", onclick: () => live.takeOver() }, "Show it here"),
    ]);
  }

  recolour(): void {
    this.viewport?.setBackground(css("--view"));
    this.splats?.setBackground(css("--view"));
    this.curves.redraw();
  }

  dispose(): void {
    this.disposed = true; // first, or the change of the connection would open it again
    this.live?.want(false);
    clearTimeout(this.resting);
    clearTimeout(this.waiting);
    document.removeEventListener("visibilitychange", this.sync);
    this.curves.dispose();
    this.splats?.dispose();
    disposeTree(this.scene);
    if (!this.viewport) return;
    this.viewport.onFrame = null;
    this.viewport.setPanes([]);
    this.viewport.unmount();
  }
}
