import * as THREE from "three/webgpu";
import type { Api } from "../net/api";
import type { Files } from "../net/files";
import type { Card, SettingsDiff } from "../protocol.gen";
import type { Gpu } from "../render/gpu";
import { FROM, loadModel, type Model } from "../render/model";
import { homeOf, type OrbitView, type Rect } from "../render/orbit";
import { fill, h } from "../ui/dom";
import { duration, score, settingName } from "../ui/format";
import { iconButton } from "../ui/icons";
import { topBar } from "../ui/top";
import { hrefOf, scoreName, settingText } from "./gallery";
import { fileOf } from "./pictures";
import { notice } from "./view";

interface Side {
  id: string;
  card: Card | null;
  dataset: string;
  /** Its half of the window, which holds the canvas of splats. */
  el: HTMLElement;
  /** Its name and what is going on, over the model. */
  note: HTMLElement;
  model: Model | null;
  /** Whether it is known how it lies in its capture. */
  placed: boolean;
  front: THREE.Vector3;
  view: OrbitView | null;
}

/** Two results side by side under one camera, with the settings that differ between them. */
export class VersusView {
  readonly el: HTMLElement;
  private readonly api: Api;
  private readonly files: Files;
  private readonly gpu: Gpu;
  private readonly sides: Side[];
  private readonly stage = h("div", { class: "stage" });
  private readonly clear = h("div", { class: "clear" });
  private readonly told = h("div", { class: "body" }, notice("busy", "Reading both"));
  private readonly abort = new AbortController();
  /** The view someone moves; the other follows it. */
  private leader: OrbitView | null = null;

  constructor(api: Api, files: Files, gpu: Gpu, a: string, b: string) {
    this.api = api;
    this.files = files;
    this.gpu = gpu;
    this.sides = [a, b].map((id, i) => {
      const note = h("div", { class: "pane-note" });
      const el = h(
        "div",
        { class: "half viewport", role: "group", "aria-label": i ? "Second" : "First" },
        note,
      );
      return { id, card: null, dataset: "", el, note, model: null, placed: false, front: FROM, view: null };
    });
    fill(
      this.clear,
      h(
        "div",
        { class: "halves" },
        this.sides.map((s) => s.el),
      ),
    );
    gpu.onLost = (message) => {
      for (const side of this.sides)
        fill(side.note, notice("failed", "The graphics device stopped", h("p", null, message)));
    };
    this.el = h(
      "div",
      { class: "workspace versus" },
      this.stage,
      topBar(true, h("div", { class: "name" }, h("h1", null, "Compare")), null),
      h("section", { class: "task", "aria-label": "What differs" }, this.told),
      this.clear,
      h(
        "div",
        { class: "low" },
        h(
          "div",
          { class: "bar", role: "toolbar", "aria-label": "View" },
          h(
            "div",
            { class: "camera" },
            iconButton("focus", "Back to the first view", () => this.leader?.reset()),
            iconButton("minus", "Further away", () => this.leader?.zoom(1.25)),
            iconButton("plus", "Closer", () => this.leader?.zoom(0.8)),
          ),
        ),
      ),
    );
    void this.load();
  }

  dispose(): void {
    this.abort.abort();
    for (const { model, view } of this.sides) {
      if (view) view.onFrame = null;
      model?.dispose();
    }
    const shared = this.sides.find((s) => s.model?.scene)?.view;
    if (!shared) return;
    void this.gpu.get().then(({ viewport }) => {
      viewport.setPanes([]);
      viewport.unmount();
    });
  }

  private async load(): Promise<void> {
    const { signal } = this.abort;
    try {
      const { captures } = await this.api.gallery();
      for (const side of this.sides)
        for (const { dataset, runs } of captures) {
          const card = runs.find((r) => r.result === side.id);
          if (card) Object.assign(side, { card, dataset });
        }
      if (this.sides.some((s) => !s.card)) throw new Error("One of the two is no longer there.");
      const diff = await this.api.settingsDiff(this.sides[0].id, this.sides[1].id);
      if (signal.aborted) return;
      this.tell(diff);
    } catch (error) {
      if (!signal.aborted)
        fill(
          this.told,
          notice("failed", "This comparison did not open", h("p", null, (error as Error).message)),
        );
      return;
    }
    await Promise.all(this.sides.map((side) => this.open(side)));
    if (!signal.aborted) await this.show().catch((error: Error) => this.gpu.onLost?.(error.message));
  }

  // ---- what differs ----

  private tell({ rows, unknown_a, unknown_b }: SettingsDiff): void {
    const [a, b] = this.sides.map((s) => s.card!);
    const names = [...new Set([...Object.keys(a.scores), ...Object.keys(b.scores)])];
    const table = (label: string, entries: [string, string, string, string?][]) =>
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
            h("th", { scope: "col" }, link(this.sides[0])),
            h("th", { scope: "col" }, link(this.sides[1])),
          ),
        ),
        h(
          "tbody",
          null,
          entries.map(([name, x, y, title]) =>
            h("tr", { title }, h("th", { scope: "row" }, name), h("td", null, x), h("td", null, y)),
          ),
        ),
      );
    const link = (side: Side) => h("a", { href: hrefOf(side.dataset, side.card) }, side.card!.name);
    const took = (c: Card) => (c.duration_s === null ? "–" : duration(1000 * c.duration_s));
    const value = (c: Card, name: string) => (name in c.scores ? score(c.scores[name]) : "–");
    const unknown = (c: Card, missing: string[]) =>
      missing.length > 0 &&
      h(
        "p",
        { class: "hint" },
        c.settings === "unknown"
          ? `The settings of ${c.name} were never recorded, so they cannot be compared.`
          : `${missing.length} settings of ${c.name} were never recorded, so they are not compared.`,
      );
    const nothing = !unknown_a.length && !unknown_b.length ? "Both were made with the same settings." : null;
    fill(
      this.told,
      h(
        "div",
        null,
        h("h2", null, "What differs"),
        rows.length
          ? table(
              "Settings that differ",
              rows.map((r) => [
                settingName(r.flag),
                settingText(r.a),
                settingText(r.b),
                `${r.label} (${r.flag})`,
              ]),
            )
          : nothing && h("p", null, nothing),
        unknown(a, unknown_a),
        unknown(b, unknown_b),
        h("h3", null, "What came out"),
        table("Results", [
          ["Time", took(a), took(b)],
          ...names.map((n): [string, string, string] => [scoreName(n), value(a, n), value(b, n)]),
        ]),
      ),
    );
  }

  // ---- both models ----

  private async open(side: Side): Promise<void> {
    const { signal } = this.abort;
    const card = side.card!;
    fill(side.note, h("b", null, card.name), h("p", { class: "hint" }, "Loading…"));
    try {
      const { artifact, toDisplay, front } = await fileOf(this.api, this.files, side.dataset, card);
      signal.throwIfAborted();
      const model = await loadModel(this.files, this.gpu, artifact, toDisplay, { signal });
      if (signal.aborted) return model.dispose();
      side.model = model;
      side.placed = toDisplay !== null;
      side.front = front;
      fill(side.note, h("b", null, card.name));
    } catch (error) {
      if (!signal.aborted)
        fill(side.note, h("b", null, card.name), h("p", { class: "problem" }, (error as Error).message));
    }
  }

  /** Meshes share the main viewport, splats have one each; all of them follow whichever is moved. */
  private async show(): Promise<void> {
    const open = this.sides.filter((s) => s.model);
    const meshes = open.filter((s) => s.model!.scene);
    if (meshes.length) {
      const { viewport } = await this.gpu.get();
      if (this.abort.signal.aborted) return;
      const both = meshes.length === 2;
      const panes = meshes.map((s) => ({ scene: s.model!.scene!, rect: null as Rect | null }));
      viewport.beforeDraw = null;
      viewport.layout = both ? () => this.halve(viewport.free, panes) : null;
      viewport.setPanes(panes);
      viewport.setToneMapping(true);
      for (const side of meshes) side.view = viewport;
      if (both) {
        const host = h("div", { class: "viewport" });
        this.stage.append(host);
        viewport.mount(host, this.clear);
      } else viewport.mount(meshes[0].el, meshes[0].el);
    }
    for (const side of open) {
      if (!side.model!.splats) continue;
      side.view = side.model!.splats;
      side.view.mount(side.el, side.el);
    }
    this.aim(open);
  }

  /** One pane on each half of FREE, side by side or one above the other. */
  private halve({ x, y, width, height }: Rect, panes: { rect: Rect | null }[]): void {
    const across = width >= height;
    panes.forEach((pane, i) => {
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
      this.told.firstElementChild!.append(
        h(
          "p",
          { class: "hint" },
          "How the two lie to each other is not known, so both are shown at the same size.",
        ),
      );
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
    const views = [...new Set(open.map((s) => s.view!))];
    const up = new THREE.Vector3(0, 1, 0);
    this.leader = views[0];
    for (const view of views) {
      view.setHome(homeOf(centre, radius, first.front, up, view.camera.fov));
      view.onFrame = () => view === this.leader && this.follow(view, views);
      const lead = () => {
        this.leader = view;
      };
      const { signal } = this.abort;
      for (const type of ["pointerdown", "wheel", "keydown"])
        view.canvas.addEventListener(type, lead, { signal, capture: true, passive: true });
    }
  }

  /** Give the other view the camera of LEADER. */
  private follow(leader: OrbitView, views: OrbitView[]): void {
    for (const view of views) {
      if (view === leader) continue;
      if (view.camera.position.distanceToSquared(leader.camera.position) < 1e-14) continue;
      view.camera.position.copy(leader.camera.position);
      view.controls.target.copy(leader.controls.target);
      view.controls.update();
      view.invalidate();
    }
  }
}
