import * as THREE from "three/webgpu";
import type { Api } from "../net/api";
import type { Files } from "../net/files";
import type { Card, SettingsDiff } from "../protocol.gen";
import { applyChannel, CHANNELS, type Channel, isLit } from "../render/channels";
import type { Gpu } from "../render/gpu";
import { FROM, loadModel, type Model } from "../render/model";
import { homeOf, type OrbitView, type Rect } from "../render/orbit";
import type { Pane, Viewport } from "../render/viewport";
import type { Page } from "../shell";
import type { Scans } from "../state/scans";
import { OUTDATED } from "../state/work";
import { type Child, fill, h, segmented } from "../ui/dom";
import { duration, score } from "../ui/format";
import { iconButton, textButton } from "../ui/icons";
import { item, menu } from "../ui/menu";
import type { Command } from "../ui/palette";
import { scoreHelp } from "../ui/scores";
import { section } from "../ui/section";
import { term } from "../ui/tip";
import { hrefOf, scoreName, settingText } from "./library";
import { fileOf } from "./pictures";
import { notice } from "./view";

interface Side {
  id: string;
  card: Card | null;
  dataset: string;
  /** Its half of the viewport, which holds the canvas of splats. */
  el: HTMLElement;
  /** Its name, over the model. */
  who: HTMLElement;
  /** What is going on, while there is no model. */
  state: HTMLElement;
  model: Model | null;
  /** Whether it is known how it lies in its capture. */
  placed: boolean;
  front: THREE.Vector3;
  view: OrbitView | null;
}

type Split = "side" | "over";

/** One line of a table; BETTER is the side with the better value, where that is known. */
interface Line {
  name: string;
  values: [string, string];
  /** The tooltip of its name. */
  help?: string;
  better?: 0 | 1 | null;
}

/** The surfaces that any mesh can show, numbered as their keys; distances to a scan are not loaded here. */
const SURFACES = CHANNELS.filter((c) => c.key !== "error");
const [FIRST, REST] = [
  (["clay", "base", "lit"] as const).map((key) => SURFACES.find((c) => c.key === key)!),
  SURFACES.filter((c) => !["clay", "base", "lit"].includes(c.key)),
];

const STEP = 0.02; // of the width, for one press of an arrow key on the edge

// Accuracy and completeness are mean distances to and from the scan.
const LOWER_IS_BETTER =
  /(?:^|[^a-z])(?:cd|chamfer|off|lpips|error|rmse|mae|time)(?![a-z])|distance|^(?:accuracy|completeness)_.*mm$/i;
const HIGHER_IS_BETTER = /(?:^|[^a-z])(?:psnr|ssim|iou|f_?score|corr|consistency)(?![a-z])/i;

/** Which of two values of NAME is better, or null when they are equal or nobody can say. */
function betterOf(name: string, a: number | null | undefined, b: number | null | undefined): 0 | 1 | null {
  if (a == null || b == null || a === b) return null;
  const lower = LOWER_IS_BETTER.test(name);
  if (!lower && !HIGHER_IS_BETTER.test(name)) return null;
  return a < b === lower ? 0 : 1;
}

/** Two results under one camera, with what came out and the settings that differ between them. */
export class VersusView implements Page {
  readonly name = h("h1", null, "Compare");
  readonly main: HTMLElement;
  readonly tools = h("div", { class: "tools" });
  readonly stage = h("div");
  readonly details = h("div", null, notice("busy", "Loading"));
  private readonly api: Api;
  private readonly files: Files;
  private readonly gpu: Gpu;
  private readonly made: Scans;
  private readonly sides: [Side, Side];
  private readonly halves: HTMLElement;
  private readonly camera: HTMLElement;
  private readonly wipe: HTMLElement;
  private readonly splits = segmented<Split>(
    "Arrangement",
    [
      { key: "side", label: "Side by side" },
      { key: "over", label: "One over the other", title: "Drag the edge between them" },
    ],
    "side",
    (split) => this.arrange(split),
  );
  private readonly surfaces = segmented<Channel | "">(
    "Surface",
    FIRST,
    "",
    (channel) => channel && this.show(channel),
  );
  private readonly more = menu("More", null, () =>
    REST.map((c) =>
      item(c.label, () => this.show(c.key), {
        key: String(SURFACES.indexOf(c) + 1),
        tip: c.title,
        on: this.channel === c.key,
      }),
    ),
  );
  /** Said when it is not known how the two lie to each other. */
  private readonly unplaced = h("p", { class: "hint" });
  private readonly abort = new AbortController();
  /** The main viewport while meshes are on show in it. */
  private viewport: Viewport | null = null;
  /** Both meshes, which share the main viewport; empty when there are fewer. */
  private panes: Pane[] = [];
  private split: Split = "side";
  /** Where the first ends and the second begins, as a share of the width. */
  private edge = 0.5;
  /** Empty while the two began with different ones and nobody chose. */
  private channel: Channel | "" = "";
  /** The view someone moves; the other follows it. */
  private leader: OrbitView | null = null;

  /** A and B are the ids of two results in SCANS. */
  constructor(api: Api, files: Files, gpu: Gpu, scans: Scans, a: string, b: string) {
    this.api = api;
    this.files = files;
    this.gpu = gpu;
    this.made = scans;
    this.sides = [sideOf(a, "First"), sideOf(b, "Second")];
    this.halves = h(
      "div",
      { class: "halves" },
      this.sides.map((s) => s.el),
    );
    const step = "quiet square step";
    this.camera = h(
      "div",
      { class: "lay camera", role: "group", "aria-label": "Camera", hidden: true },
      iconButton("plus", "Closer", () => this.leader?.zoom(0.8), { key: "+", class: step }),
      iconButton("minus", "Further away", () => this.leader?.zoom(1.25), { key: "-", class: step }),
      iconButton("focus", "Back to the first view", () => this.leader?.reset(), { key: "." }),
    );
    this.wipe = h("div", {
      class: "wipe",
      tabIndex: 0,
      role: "slider",
      "aria-label": "Edge between the two",
      "aria-valuemin": 0,
      "aria-valuemax": 100,
      hidden: true,
      onpointerdown: (e: PointerEvent) => this.wipe.setPointerCapture(e.pointerId),
      onpointermove: (e: PointerEvent) => {
        if (!this.wipe.hasPointerCapture(e.pointerId)) return;
        const { x, width } = this.halves.getBoundingClientRect();
        this.moveEdge((e.clientX - x) / width);
      },
      onkeydown: (e: KeyboardEvent) => {
        if (e.key === "ArrowLeft" || e.key === "ArrowDown") this.moveEdge(this.edge - STEP);
        else if (e.key === "ArrowRight" || e.key === "ArrowUp") this.moveEdge(this.edge + STEP);
        else if (e.key === "Home") this.moveEdge(0);
        else if (e.key === "End") this.moveEdge(1);
        else return;
        e.preventDefault();
      },
    });
    this.main = textButton(null, "Done", () => {
      const [{ card, dataset }] = this.sides;
      location.hash = card ? hrefOf(dataset, card) : "#/";
    });
    fill(this.stage, this.halves, this.wipe, this.camera);
    this.renderTools();
    gpu.onLost = (message) => {
      this.arrange("side"); // or one notice would lie over the other
      this.panes = [];
      this.renderTools();
      for (const side of this.sides)
        fill(side.state, notice("failed", "The graphics device stopped", h("p", null, message)));
    };
    void this.load();
  }

  dispose(): void {
    this.abort.abort();
    for (const { model, view } of this.sides) {
      view?.drawn.delete(this.follow);
      model?.dispose();
    }
    if (!this.viewport) return;
    this.viewport.layout = null;
    this.viewport.setPanes([]);
    this.viewport.unmount();
  }

  private async load(): Promise<void> {
    const { signal } = this.abort;
    try {
      if (!this.made.captures) await this.made.refresh();
      if (!this.made.captures) throw new Error(this.made.problem ?? "The results did not load.");
      for (const side of this.sides) {
        const found = this.made.items.find(({ card }) => card?.result === side.id);
        if (!found) throw new Error("One of the two results no longer exists.");
        side.card = found.card;
        side.dataset = found.capture.dataset;
      }
      const diff = await this.api.settingsDiff(this.sides[0].id, this.sides[1].id);
      if (signal.aborted) return;
      this.tell(diff);
    } catch (error) {
      if (signal.aborted) return;
      fill(this.details);
      const text = h("p", null, (error as Error).message);
      const failed = notice("failed", "The comparison did not open", text);
      return fill(this.stage, h("div", { class: "cover" }, failed));
    }
    await Promise.all(this.sides.map((side) => this.open(side)));
    if (!signal.aborted) await this.mount().catch((error: Error) => this.gpu.onLost?.(error.message));
  }

  // ---- above the viewport ----

  private renderTools(): void {
    const [a, b] = this.sides.map((s) => encodeURIComponent(s.id));
    fill(
      this.tools,
      this.panes.length > 0 && [this.splits.el, h("span", { class: "sep" }), this.surfaces.el, this.more.el],
      h("span", { class: "grow" }),
      textButton("arrow-down-up", "Swap", () => {
        location.hash = `#/compare/${b}/${a}`;
      }),
    );
  }

  /** Show CHANNEL on both meshes. */
  private show(channel: Channel): void {
    for (const { scene } of this.panes) applyChannel(scene, channel);
    this.setChannel(channel);
  }

  /** Both meshes show CHANNEL now. */
  private setChannel(channel: Channel): void {
    this.channel = channel;
    this.surfaces.set(channel);
    const rest = REST.find((c) => c.key === channel);
    this.more.say(rest?.label ?? "More");
    this.viewport!.setToneMapping(isLit(channel));
  }

  private arrange(split: Split): void {
    this.split = split;
    this.splits.set(split);
    const over = split === "over";
    this.halves.classList.toggle("over", over);
    this.sides[1].who.classList.toggle("right", over);
    this.wipe.hidden = !over;
    this.moveEdge(this.edge);
    if (this.panes.length) this.viewport!.setPanes(this.panes);
  }

  private moveEdge(to: number): void {
    this.edge = THREE.MathUtils.clamp(to, 0, 1);
    this.wipe.style.left = `${100 * this.edge}%`;
    this.wipe.setAttribute("aria-valuenow", String(Math.round(100 * this.edge)));
    if (!this.panes.length) return;
    this.layOut(this.viewport!.free);
    this.viewport!.invalidate();
  }

  // ---- what came out, and what differs ----

  private tell({ rows, unknown_a, unknown_b }: SettingsDiff): void {
    const [a, b] = this.sides.map((s) => s.card!);
    const names = [...new Set([...Object.keys(a.scores), ...Object.keys(b.scores)])];
    const link = (side: Side) => h("a", { href: hrefOf(side.dataset, side.card) }, side.card!.name);
    const table = (label: string, lines: Line[]) =>
      h(
        "table",
        { class: "versus-table", "aria-label": label },
        h(
          "thead",
          null,
          h(
            "tr",
            null,
            h("td"),
            this.sides.map((side) => h("th", { scope: "col" }, link(side))),
          ),
        ),
        h(
          "tbody",
          null,
          lines.map(({ name, values, help, better }) =>
            h(
              "tr",
              null,
              h("th", { scope: "row" }, term(name, help)),
              values.map((v, i) => h("td", null, i === better ? h("b", null, v) : v)),
            ),
          ),
        ),
      );
    const took = (c: Card) => (c.duration_s === null ? "–" : duration(1000 * c.duration_s));
    const value = (c: Card, name: string) => (name in c.scores ? score(c.scores[name]) : "–");
    const results: Line[] = [
      { name: "Time", values: [took(a), took(b)], better: betterOf("time", a.duration_s, b.duration_s) },
      ...names.map(
        (n): Line => ({
          name: scoreName(n),
          help: scoreHelp(n),
          values: [value(a, n), value(b, n)],
          better: betterOf(n, a.scores[n], b.scores[n]),
        }),
      ),
    ];
    // Nothing is better when rounding makes both the same.
    for (const line of results) if (line.values[0] === line.values[1]) line.better = null;
    const unknown = (c: Card, missing: string[]): Child =>
      missing.length > 0 &&
      h(
        "p",
        { class: "hint" },
        c.settings === "unknown"
          ? `The settings of ${c.name} were not recorded.`
          : `${missing.length} settings of ${c.name} were not recorded.`,
      );
    const same = !rows.length && !unknown_a.length && !unknown_b.length;
    fill(
      this.details,
      section("versus-results", "Results", [
        table("Results", results),
        results.some((line) => line.better != null) && h("p", { class: "hint" }, "Bold is better."),
        this.unplaced,
      ]).el,
      section("versus-settings", "Settings", [
        rows.length > 0 &&
          table(
            "Settings that differ",
            rows.map((r) => ({
              name: r.label,
              values: [settingText(r.a), settingText(r.b)],
              help: r.help,
            })),
          ),
        same && h("p", null, "Both have the same settings."),
        unknown(a, unknown_a),
        unknown(b, unknown_b),
      ]).el,
    );
  }

  // ---- both models ----

  private async open(side: Side): Promise<void> {
    const { signal } = this.abort;
    const card = side.card!;
    side.who.textContent = card.outdated ? `${card.name}, ${OUTDATED}` : card.name;
    side.who.hidden = false;
    fill(side.state, h("p", { class: "hint" }, "Loading…"));
    try {
      const { artifact, toDisplay, front } = await fileOf(this.api, this.files, side.dataset, card);
      signal.throwIfAborted();
      const model = await loadModel(this.files, this.gpu, artifact, toDisplay, { signal });
      if (signal.aborted) return model.dispose();
      side.model = model;
      side.placed = toDisplay !== null;
      side.front = front;
      fill(side.state);
    } catch (error) {
      if (signal.aborted) return;
      const text = h("p", null, (error as Error).message);
      fill(side.state, notice("failed", "This result cannot be shown", text));
    }
  }

  /** Meshes share the main viewport, splats have one each; all of them follow whichever is moved. */
  private async mount(): Promise<void> {
    const open = this.sides.filter((s) => s.model);
    const meshes = open.filter((s) => s.model!.scene);
    if (meshes.length) {
      const { viewport } = await this.gpu.get();
      if (this.abort.signal.aborted) return;
      this.viewport = viewport;
      const panes: Pane[] = meshes.map((s) => ({ scene: s.model!.scene!, rect: null }));
      const both = panes.length === 2;
      if (both) this.panes = panes;
      viewport.beforeDraw = null;
      viewport.layout = both ? () => this.layOut(viewport.free) : null;
      viewport.setPanes(panes);
      viewport.setToneMapping(true);
      for (const side of meshes) side.view = viewport;
      if (both) {
        const host = h("div", { class: "viewport" });
        this.stage.prepend(host);
        this.halves.classList.add("shared");
        viewport.mount(host, this.halves);
        const first = new Set(panes.flatMap(({ scene }) => channelsOf(scene)));
        if (first.size === 1) this.setChannel([...first][0]);
        this.renderTools();
      } else viewport.mount(meshes[0].el, meshes[0].el);
    }
    for (const side of open) {
      if (!side.model!.splats) continue;
      side.view = side.model!.splats;
      side.view.mount(side.el, side.el);
    }
    this.aim(open);
  }

  /** Each mesh on its half of FREE, side by side or one above the other; or both on all of it, cut at the edge. */
  private layOut({ x, y, width, height }: Rect): void {
    const [a, b] = this.panes;
    if (this.split === "over") {
      a.rect = b.rect = { x, y, width, height };
      const at = Math.round(this.edge * width);
      a.clip = { x, y, width: at, height };
      b.clip = { x: x + at, y, width: width - at, height };
      return;
    }
    a.clip = b.clip = null;
    const across = width >= height; // as .halves in the style sheet
    this.panes.forEach((pane, i) => {
      pane.rect = across
        ? { x: x + (i * width) / 2, y, width: width / 2, height }
        : { x, y: y + (i * height) / 2, width, height: height / 2 };
    });
  }

  /** Two results placed in one capture stay as they are; others are brought to the same place and size. */
  private aim(open: Side[]): void {
    const [first, second] = open;
    if (!first) return;
    const together = second?.dataset === first.dataset && first.placed && second.placed;
    if (second && !together)
      this.unplaced.textContent =
        "The two have no common scale or heading: both are shown at the same size, maybe at different angles.";
    const { centre, radius } = first.model!;
    for (const side of open) {
      const { model } = side;
      if (side === first || together) continue;
      const scale = radius / model!.radius;
      const fit = new THREE.Matrix4()
        .makeTranslation(centre)
        .scale(new THREE.Vector3(scale, scale, scale))
        .multiply(new THREE.Matrix4().makeTranslation(model!.centre.clone().negate()));
      if (model!.scene) for (const child of model!.scene.children) child.applyMatrix4(fit);
      else model!.splats!.transform(fit);
    }
    const up = new THREE.Vector3(0, 1, 0);
    this.leader = first.view;
    for (const view of new Set(open.map((s) => s.view!))) {
      view.setHome(homeOf(centre, radius, first.front, up, view.camera.fov));
      view.drawn.add(this.follow);
      const lead = () => {
        this.leader = view;
      };
      const { signal } = this.abort;
      for (const type of ["pointerdown", "wheel", "keydown"])
        view.canvas.addEventListener(type, lead, { signal, capture: true, passive: true });
    }
    this.camera.hidden = false;
  }

  /** Give the other view the camera of the one that leads. */
  private readonly follow = (): void => {
    const leader = this.leader!;
    for (const { view } of this.sides) {
      if (!view || view === leader) continue;
      if (view.camera.position.distanceToSquared(leader.camera.position) < 1e-14) continue;
      view.camera.position.copy(leader.camera.position);
      view.controls.target.copy(leader.controls.target);
      view.controls.update();
      view.invalidate();
    }
  };

  // ---- keys and search ----

  get keys(): [key: string, what: string][] {
    const camera: [string, string][] = [
      ["+ -", "Closer, further away"],
      [".", "Back to the first view"],
    ];
    if (!this.panes.length) return camera;
    return [
      [`1 … ${SURFACES.length}`, "Lit, colour and the other surfaces"],
      ["\\", "Side by side, or one over the other"],
      ...camera,
    ];
  }

  commands(): Command[] {
    const reset: Command = { label: "Back to the first view", hint: ".", run: () => this.leader?.reset() };
    if (!this.panes.length) return this.leader ? [reset] : [];
    const [other, label]: [Split, string] =
      this.split === "side" ? ["over", "One over the other"] : ["side", "Side by side"];
    return [
      { label, hint: "\\", run: () => this.arrange(other) },
      ...SURFACES.map((c, i) => ({
        label: `Surface: ${c.label}`,
        hint: String(i + 1),
        run: () => this.show(c.key),
      })),
      reset,
    ];
  }

  key({ key }: KeyboardEvent): boolean {
    if (key === ".") this.leader?.reset();
    else if (key === "+" || key === "=") this.leader?.zoom(0.8);
    else if (key === "-") this.leader?.zoom(1.25);
    else if (!this.panes.length) return false;
    else if (key === "\\") this.arrange(this.split === "side" ? "over" : "side");
    else {
      const surface = SURFACES[Number(key) - 1];
      if (!surface) return false;
      this.show(surface.key);
    }
    return true;
  }
}

function sideOf(id: string, label: string): Side {
  const who = h("div", { class: "who cut", hidden: true });
  const state = h("div", { class: "cover" });
  const el = h("div", { class: "half viewport", role: "group", "aria-label": label }, state, who);
  return { id, card: null, dataset: "", el, who, state, model: null, placed: false, front: FROM, view: null };
}

/** The channels that loadModel gave the meshes of SCENE: their colour alone, or lit. */
function channelsOf(scene: THREE.Scene): Channel[] {
  const found = new Set<Channel>();
  scene.traverse((object) => {
    if (object instanceof THREE.Mesh)
      found.add(object.material instanceof THREE.MeshBasicMaterial ? "base" : "lit");
  });
  return [...found];
}
