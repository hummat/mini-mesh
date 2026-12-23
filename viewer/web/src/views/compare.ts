import * as THREE from "three/webgpu";
import { floats, json } from "../net/files";
import type { Artifact, CompareManifest, ComparePane, CompareScene } from "../protocol.gen";
import { disposeTree, setErrors } from "../render/channels";
import { kindOf, loadFile } from "../render/load";
import { homeOf, type Rect } from "../render/orbit";
import { matrix4 } from "../render/shapes";
import type { Viewport } from "../render/viewport";
import { fill, h } from "../ui/dom";
import { bytes, score } from "../ui/format";
import type { Command } from "../ui/palette";
import { scoreHelp } from "../ui/scores";
import { term } from "../ui/tip";
import { ErrorLegend } from "./errors";
import { Look } from "./look";
import { emptyNotice, notice, problemOf, type View, type ViewContext } from "./view";

const LOWER_IS_BETTER = /^(cd|chamfer|off|lpips|error|rmse|mae)|distance/i;

interface Pane {
  data: ComparePane;
  scene: THREE.Scene;
  rect: Rect | null;
  shown: boolean;
  label: HTMLElement;
  /** What the pane is doing, or why it is empty. */
  state: string;
}

/** The benchmark's meshes side by side under one camera, with their scores. */
export class CompareView implements View {
  private readonly ctx: ViewContext;
  private readonly look: Look;
  readonly scene = h("div", {
    class: "viewport panes",
    role: "region",
    "aria-label": "Meshes side by side",
  });
  private readonly notice = h("div");
  readonly over = h("div", { class: "cover" }, this.notice);
  private readonly table = h("div", { class: "scores", hidden: true });
  readonly below = { name: "Scores", el: this.table };
  readonly tools = h("div");
  private readonly picker = h("div");
  private readonly status = h("p", { class: "hint", role: "status" });
  private readonly errors = new ErrorLegend(() => this.viewport?.invalidate());
  readonly task = h("div", null, this.picker, this.status, this.errors.el);
  private readonly photos = h("div", { hidden: true });
  readonly sections: View["sections"];
  readonly titles = { photo: "Input photos" };
  private viewport: Viewport | null = null;
  private panes: Pane[] = [];
  private shown = "";
  private artifact: Artifact | null = null;
  private request = 0;

  constructor(ctx: ViewContext) {
    this.ctx = ctx;
    this.look = new Look(ctx.api !== null, true);
    this.look.onChannel = () => this.renderErrors();
    this.look.light.hidden = this.errors.el.hidden = true;
    this.sections = { photo: this.photos, light: this.look.light };
    this.update();
  }

  get orbit() {
    return this.viewport;
  }

  update(): void {
    const artifact = this.ctx.work.having("scores").at(-1);
    if (!artifact) {
      this.ctx.ready();
      return fill(this.notice, emptyNotice(this.ctx.work, "score", "This scan has no comparison"));
    }
    const id = `${artifact.id}:${artifact.rev}:${artifact.status}`;
    if (id === this.shown) return;
    this.shown = id;
    void this.open(artifact).then(this.ctx.ready);
  }

  private async open(artifact: Artifact): Promise<void> {
    const problem = problemOf(artifact);
    if (problem) return fill(this.notice, problem);
    fill(this.notice, notice("busy", "Loading the comparison"));
    try {
      const { assets } = await json<CompareManifest>(this.ctx.files, artifact);
      this.viewport = await this.look.attach(this.ctx.gpu);
      if (!this.shown.startsWith(`${artifact.id}:${artifact.rev}:`)) return;
      if (!assets.length) return fill(this.notice, notice("empty", "The comparison is empty"));
      this.artifact = artifact;
      fill(this.notice);
      this.viewport.layout = () => this.layout();
      this.viewport.mount(this.scene, this.scene);
      this.look.light.hidden = this.table.hidden = false;
      const scenes = h(
        "select",
        { onchange: (e: Event) => this.show(assets[(e.target as HTMLSelectElement).selectedIndex]) },
        assets.map((a) => h("option", null, a.scene)),
      );
      fill(
        this.picker,
        assets.length > 1
          ? h("label", { class: "field" }, h("span", null, "Scene"), scenes)
          : h("h3", null, assets[0].scene),
      );
      fill(this.tools, this.look.channels);
      await this.show(assets[0]);
    } catch (error) {
      fill(
        this.notice,
        notice("failed", "The comparison did not load", h("p", null, (error as Error).message)),
      );
    }
  }

  private async show(asset: CompareScene): Promise<void> {
    const request = ++this.request;
    const { viewport, artifact } = this;
    if (!viewport || !artifact) return;
    this.clear();
    this.panes = asset.panes.map((data) => ({
      data: data.gt ? { ...data, name: "Exact mesh" } : data,
      scene: new THREE.Scene(),
      rect: null,
      shown: true,
      label: h("div", { class: "pane-label" }),
      state: "loading",
    }));
    this.over.append(...this.panes.map((p) => p.label));
    fill(
      this.photos,
      h(
        "div",
        { class: "photos" },
        asset.views.map((name) => this.photoLink(artifact, name)),
      ),
    );
    this.photos.hidden = !asset.views.length;
    this.ctx.changed();
    this.renderTable();
    const reason = noErrors(artifact, asset);
    this.look.allowErrors(!reason);
    this.errors.start(asset.units ?? "", reason);
    this.renderErrors();
    const centre = new THREE.Vector3(...asset.center);
    const from = new THREE.Vector3(...asset.eye).sub(centre);
    viewport.setHome(homeOf(centre, asset.radius, from, new THREE.Vector3(0, 1, 0), viewport.camera.fov));
    viewport.setPanes(this.panes);
    let done = 0;
    const tell = () => {
      this.status.textContent = done < this.panes.length ? `Loading ${done}/${this.panes.length}` : "";
    };
    tell();
    await Promise.all(
      this.panes.map(async (pane) => {
        const { mesh, matrix, error } = pane.data;
        try {
          const data = await this.ctx.files.bytes(artifact, mesh);
          const kind = kindOf(mesh, data);
          if (kind === "splat") throw new Error("The comparison shows meshes only.");
          const { object, meshes } = await loadFile(this.ctx.files, artifact, mesh, data, kind);
          const values = error && !reason ? await floats(this.ctx.files, artifact, error) : null;
          if (request !== this.request) return disposeTree(object);
          if (values) {
            setErrors(meshes, values);
            this.errors.add(values);
          }
          const group = new THREE.Group().add(object);
          group.matrixAutoUpdate = false;
          group.matrix.copy(matrix4(matrix));
          pane.scene.add(group);
          pane.state = "";
        } catch (error) {
          pane.state = `failed: ${(error as Error).message}`;
        }
        if (request !== this.request) return;
        done++;
        tell();
        this.renderLabel(pane);
        viewport.setPanes(this.panes); // the label's height may have changed
        await this.look.use(this.panes.map((p) => p.scene));
      }),
    );
  }

  /** The scale shows with its channel; the reason that there is none stays in view. */
  private renderErrors(): void {
    this.errors.el.hidden = !this.errors.reason && !this.look.errors;
  }

  private photoLink(artifact: Artifact, name: string): HTMLElement {
    const url = this.ctx.files.url(artifact, name);
    return h(
      "a",
      { href: url, target: "_blank", rel: "noopener", title: name },
      h("img", {
        src: this.ctx.files.url(artifact, name, 256),
        alt: `Input photo ${name.slice(name.lastIndexOf("/") + 1)}`,
        loading: "lazy",
      }),
    );
  }

  private renderLabel(pane: Pane): void {
    const { name, maps, mb } = pane.data;
    fill(
      pane.label,
      h("strong", null, name),
      h("span", null, `${maps.join(", ") || "no textures"} · ${bytes(mb * 2 ** 20)}`),
      pane.state && h("span", { class: "pane-state" }, `(${pane.state})`),
    );
  }

  private renderTable(): void {
    const metrics = [...new Set(this.panes.flatMap((p) => Object.keys(p.data.scores)))];
    const best = new Map(
      metrics.map((m) => {
        const values = this.panes
          .filter((p) => !p.data.gt && m in p.data.scores)
          .map((p) => p.data.scores[m]);
        const pick = LOWER_IS_BETTER.test(m) ? Math.min : Math.max;
        return [m, values.length > 1 ? pick(...values) : Number.NaN];
      }),
    );
    const row = (pane: Pane) => {
      this.renderLabel(pane);
      const { name, scores, gt } = pane.data;
      const onchange = (e: Event) => {
        pane.shown = (e.target as HTMLInputElement).checked;
        this.viewport?.setPanes(this.panes);
      };
      return h(
        "tr",
        null,
        h(
          "th",
          { scope: "row" },
          h("label", { class: "check" }, h("input", { type: "checkbox", checked: true, onchange }), name),
        ),
        metrics.map((m) => {
          const value = scores[m];
          if (value === undefined) return h("td", null, "–");
          return h("td", { class: !gt && value === best.get(m) ? "best" : undefined }, score(value));
        }),
      );
    };
    fill(
      this.table,
      h(
        "table",
        null,
        h(
          "thead",
          null,
          h(
            "tr",
            null,
            h("td", { class: "hint" }, best.size > 0 && "Bold is best"),
            metrics.map((m) => h("th", { scope: "col" }, term(m, scoreHelp(m)))),
          ),
        ),
        h("tbody", null, this.panes.map(row)),
      ),
    );
  }

  /** The grid that leaves the meshes the most room, each pane below a strip for its label. */
  private layout(): void {
    const { x: left, y: top, width, height } = this.viewport!.free;
    const visible = this.panes.filter((p) => p.shown);
    const n = visible.length;
    const side = (columns: number) => Math.min(width / columns, height / Math.ceil(n / columns));
    let columns = 1;
    for (let more = 2; more <= n; more++) if (side(more) > side(columns)) columns = more;
    const [w, h] = [Math.floor(width / columns), Math.floor(height / Math.ceil(n / columns))];
    for (const pane of this.panes) {
      const i = visible.indexOf(pane);
      pane.label.hidden = i < 0;
      pane.rect = null;
      if (i >= 0)
        pane.label.style.cssText = `left:${(i % columns) * w}px;top:${Math.floor(i / columns) * h}px;width:${w}px`;
    }
    const strip = Math.min(h / 2, Math.max(0, ...visible.map((p) => p.label.offsetHeight)));
    visible.forEach((pane, i) => {
      const [x, y] = [(i % columns) * w, Math.floor(i / columns) * h + strip];
      pane.rect = { x: left + x, y: top + y, width: w - 1, height: h - 1 - strip };
    });
  }

  private clear(): void {
    for (const pane of this.panes) {
      disposeTree(pane.scene);
      pane.label.remove();
    }
    this.panes = [];
  }

  commands(): Command[] {
    return this.look.commands();
  }

  key(event: KeyboardEvent): boolean {
    return this.look.key(event);
  }

  dispose(): void {
    this.request++;
    this.shown = "";
    this.clear();
    if (!this.viewport) return;
    this.viewport.setPanes([]);
    this.viewport.unmount();
  }
}

/** Why the panes of SCENE cannot show their distance to the exact mesh, or null. */
function noErrors(artifact: Artifact, scene: CompareScene): string | null {
  if (artifact.meta.preview)
    return "A compressed export has no distances. Export again without “Smaller file”.";
  if (!scene.panes.some((p) => p.gt)) return "This scene has no exact mesh to measure against.";
  if (!scene.panes.some((p) => p.error))
    return "This comparison has no distances. Write it again with scripts/benchmark_viewer.py to add them.";
  return null;
}
