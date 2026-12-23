import * as THREE from "three/webgpu";
import { lightSource } from "../render/lighting";
import type { Still } from "../render/still";
import type { Viewport } from "../render/viewport";
import { css, fill, h } from "../ui/dom";
import { checkField, field, withDefault } from "../ui/tip";
import type { Look } from "./look";
import type { ViewContext } from "./view";

const SIZES: [label: string, width: number, height: number][] = [
  ["1920 × 1080", 1920, 1080],
  ["2560 × 1440", 2560, 1440],
  ["3840 × 2160", 3840, 2160],
  ["2048 × 2048", 2048, 2048],
];
const SAMPLES: [count: number, name: string][] = [
  [64, "Quick"],
  [256, "Good"],
  [1024, "Fine"],
  [4096, "Best"],
];
const STAGE = {
  building: "Sorting triangles",
  compiling: "Compiling",
  rendering: "Tracing",
  denoising: "Denoising",
};

/** Path-traced pictures of what the viewport shows: the controls, and the picture over the viewport. */
export class StillPanel {
  readonly el = h("div", { class: "still" });
  private readonly ctx: ViewContext;
  private readonly look: Look;
  private readonly stage: HTMLElement;
  private readonly size = h("select", null);
  private readonly samples = h(
    "select",
    null,
    SAMPLES.map(([n, name]) =>
      h("option", { value: n, selected: n === 256 }, `${name}, ${n} samples per pixel`),
    ),
  );
  private readonly denoise = h("input", { type: "checkbox", checked: true });
  private readonly bar = h("progress", { max: 1, "aria-label": "Rendering" });
  private readonly status = h("p", { class: "hint", role: "status" });
  private readonly actions = h("div", { class: "buttons" });
  private readonly picture = h("div", { class: "picture", hidden: true });
  private viewport: Viewport | null = null;
  private scene: THREE.Scene | null = null;
  private name = "";
  private still: Still | null = null;
  private request = 0;

  constructor(ctx: ViewContext, look: Look, stage: HTMLElement) {
    this.ctx = ctx;
    this.look = look;
    this.stage = stage;
    look.onChannel = () => !this.still && this.offer();
  }

  /** Offer pictures of SCENE, the mesh NAME, as VIEWPORT shows it; null when there is no mesh to picture. */
  show(viewport: Viewport | null, scene: THREE.Scene | null, name: string): void {
    this.close();
    this.viewport = viewport;
    this.scene = scene;
    this.name = name.replace(/\.\w+$/, "");
    this.offer();
  }

  dispose(): void {
    this.close();
    this.look.onChannel = null;
  }

  /** Why no picture can be made now, or null. */
  private get obstacle(): string | null {
    if (this.viewport?.backend !== "WebGPU") return "Needs WebGPU, which this browser does not offer here.";
    return this.look.lit ? null : "Choose Lit or Solid first.";
  }

  private offer(): void {
    if (!this.ctx.still || !this.viewport || !this.scene) return fill(this.el);
    const { obstacle } = this;
    const { free } = this.viewport;
    const [width, height] = [free.width, free.height].map((v) => Math.round(v * window.devicePixelRatio));
    const chosen = this.size.selectedIndex;
    fill(
      this.size,
      [["As the view", width, height] as const, ...SIZES].map(([label, w, hh], i) =>
        h("option", { value: `${w}x${hh}`, selected: i === chosen }, i ? label : `${label}, ${w} × ${hh}`),
      ),
    );
    for (const input of [this.size, this.samples, this.denoise]) input.disabled = obstacle !== null;
    this.status.textContent = obstacle ?? "";
    fill(
      this.actions,
      h(
        "button",
        { type: "button", class: "primary", disabled: obstacle !== null, onclick: () => void this.render() },
        "Render",
      ),
    );
    fill(
      this.el,
      field(
        "Size",
        withDefault("Width and height of the picture in pixels. More pixels take longer.", "as the view"),
        this.size,
      ),
      field(
        "Quality",
        withDefault("Light paths per pixel. More take longer and leave less noise.", "Good, 256"),
        this.samples,
      ),
      checkField(
        "Remove noise",
        withDefault("Smooths the noise that is left after the last sample.", "on"),
        this.denoise,
      ),
      this.actions,
      this.status,
    );
  }

  private async render(): Promise<void> {
    const { viewport, look } = this;
    const [width, height] = this.size.value.split("x").map(Number);
    const samples = Number(this.samples.value);
    const request = ++this.request;
    this.busy("Starting", null);
    fill(this.actions, h("button", { type: "button", onclick: () => this.close() }, "Stop"));
    this.actions.after(this.bar);
    for (const input of [this.size, this.samples, this.denoise]) input.disabled = true;
    try {
      const scene = this.copy();
      const camera = viewport!.camera.clone();
      camera.clearViewOffset();
      camera.aspect = width / height;
      camera.zoom = Math.min(width, height) / height; // as the viewport fits it
      camera.updateProjectionMatrix();
      const { light, exposure } = look.setup;
      const [{ Still }, source] = await Promise.all([this.ctx.still!(), lightSource(light)]);
      const still = await Still.create();
      if (request !== this.request) return still.dispose();
      this.still = still;
      fill(this.picture, still.canvas);
      this.picture.hidden = false;
      this.stage.append(this.picture);
      const start = performance.now();
      const whole = await still.render({
        scene,
        light: source,
        camera,
        width,
        height,
        samples,
        denoise: this.denoise.checked,
        exposure,
        onProgress: (stage, share) => this.busy(STAGE[stage], share),
      });
      if (!whole) return;
      this.bar.remove();
      const seconds = ((performance.now() - start) / 1000).toFixed(1);
      this.status.textContent = `${width} × ${height}, ${samples} samples per pixel, ${seconds} s.`;
      const file = `${this.name}-${width}x${height}-${samples}spp.png`;
      fill(
        this.actions,
        h("button", { type: "button", onclick: () => void this.save(file) }, "Save PNG"),
        h("button", { type: "button", onclick: () => this.close() }, "Back to the mesh"),
      );
    } catch (error) {
      if (request !== this.request) return;
      this.close();
      this.status.textContent = `The picture was not made: ${(error as Error).message}`;
    }
  }

  private busy(stage: string, share: number | null): void {
    this.status.textContent = `${stage}…`;
    if (share === null) this.bar.removeAttribute("value");
    else this.bar.value = share;
  }

  private async save(file: string): Promise<void> {
    const href = URL.createObjectURL(await this.still!.png());
    h("a", { href, download: file }).click();
    setTimeout(() => URL.revokeObjectURL(href), 60_000);
  }

  /** Back to the live view and its controls. */
  private close(): void {
    this.request++;
    this.still?.dispose();
    this.still = null;
    this.bar.remove();
    this.picture.hidden = true;
    fill(this.picture);
    this.offer();
  }

  /** The meshes on show as they are lit and shaded now. */
  private copy(): THREE.Scene {
    const from = this.scene!;
    const scene = new THREE.Scene();
    from.updateMatrixWorld();
    from.traverse((object) => {
      if (!(object instanceof THREE.Mesh) || object.userData.staging) return;
      const mesh = new THREE.Mesh(object.geometry, object.material);
      mesh.matrixAutoUpdate = false;
      mesh.matrix.copy(object.matrixWorld);
      scene.add(mesh);
    });
    scene.background = new THREE.Color(css("--view"));
    scene.environmentRotation.copy(from.environmentRotation);
    scene.environmentIntensity = from.environmentIntensity;
    return scene;
  }
}
