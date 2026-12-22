import * as THREE from "three/webgpu";
import type { Home } from "../render/orbit";
import type { Rig } from "../render/rig";
import type { Frustum } from "../render/shapes";
import { onCanvasClick } from "../render/shapes";
import type { Viewport } from "../render/viewport";
import { type Child, css, fill, h, segmented } from "../ui/dom";
import { iconButton, textButton } from "../ui/icons";
import { PhotoPane } from "./photo";
import type { Basis, ViewContext } from "./view";
import { carried } from "./view";

export type Mode = "photo" | "scene" | "both";
const MODES: { key: Mode; label: string; title: string }[] = [
  { key: "photo", label: "Photo", title: "Only the chosen photo" },
  { key: "scene", label: "3D", title: "Only the scene" },
  { key: "both", label: "Both", title: "The chosen photo beside the scene" },
];
const phone = matchMedia("(max-width: 700px)");

/** The places of the photos in 3D beside the chosen photo; the steps before training put their layers in it. */
export class CaptureScene {
  readonly el: HTMLElement;
  readonly scene = new THREE.Scene();
  readonly photo: PhotoPane;
  readonly modes: HTMLElement;
  /** What can be done with the chosen photo. */
  readonly buttons = h("div");
  viewport: Viewport | null = null;
  private readonly ctx: ViewContext;
  private readonly canvas: HTMLElement;
  private readonly setMode: (mode: Mode) => void;
  private readonly redraw: () => void;
  mode: Mode;
  private rig: Rig | null = null;
  private frame: string | null = null;
  private centre = new THREE.Vector3();
  private opacity = 0.5;
  private layers: { key: string; label: string; object: THREE.Object3D }[] = [];
  private readonly hidden = new Set<string>();
  private stopPicking: (() => void) | null = null;
  private disposed = false;

  /** REDRAW runs after a change of the mode. */
  constructor(ctx: ViewContext, label: string, mode: Mode, redraw: () => void) {
    this.ctx = ctx;
    this.redraw = redraw;
    this.mode = phone.matches && mode === "both" ? "scene" : mode;
    this.photo = new PhotoPane(ctx.photos);
    this.canvas = h("div", { class: "viewport", role: "region", "aria-label": label });
    this.el = h("div", null, this.photo.el, h("div", { class: "scene" }, this.canvas));
    const { el, set } = segmented("View", MODES, this.mode, (key) => {
      this.mode = key;
      this.arrange();
      this.redraw();
      this.ctx.changed();
    });
    this.modes = el;
    this.setMode = set;
    this.arrange();
  }

  private arrange(): void {
    this.setMode(this.mode);
    this.el.classList.toggle("both", this.mode === "both");
    this.photo.el.hidden = this.mode === "scene";
    (this.canvas.parentElement as HTMLElement).hidden = this.mode === "photo";
  }

  /** The camera, while the scene is on show. */
  get orbit(): Viewport | null {
    return this.mode === "photo" ? null : this.viewport;
  }

  /** Attach the shared viewport; false when this scene closed while the viewport was being made. */
  async attach(): Promise<boolean> {
    const { viewport } = await this.ctx.gpu.get();
    if (this.disposed) return false;
    this.viewport = viewport;
    viewport.beforeDraw = null;
    viewport.layout = null;
    viewport.setPanes([{ scene: this.scene, rect: null }]);
    viewport.setToneMapping(false);
    viewport.mount(this.canvas, this.canvas);
    this.stopPicking = onCanvasClick(viewport.canvas, (x, y) => {
      const hit = this.hidden.has("cameras") ? null : this.rig?.at(viewport, x, y);
      if (hit) this.ctx.pick(hit);
    });
    return true;
  }

  /** Look at the scene from HOME, or from where the camera stood in the step before; BASIS is where it lies. */
  start(home: Home, basis: Basis): void {
    this.viewport!.setHome(home);
    const stand = carried(this.ctx, basis);
    if (stand) this.viewport!.stand = stand;
  }

  /** Put LAYERS in place of the last ones, each with a switch; RIG is among them. CENTRE is what the photos are about. */
  fill(
    layers: { key: string; label: string; object: THREE.Object3D }[],
    rig: Rig,
    centre: THREE.Vector3,
  ): void {
    this.scene.clear();
    this.layers = layers;
    this.rig = rig;
    this.centre = centre;
    for (const { key, object } of layers) {
      object.visible = !this.hidden.has(key);
      this.scene.add(object);
    }
    rig.showIn(this.viewport!);
    this.choose(this.frame);
  }

  get frustums(): Frustum[] {
    return this.rig?.frustums ?? [];
  }

  /** Switches for the menu of overlays. */
  switches(): Child[] {
    return this.layers.map(({ key, label, object }) =>
      h(
        "label",
        { class: "check" },
        h("input", {
          type: "checkbox",
          checked: object.visible,
          onchange: (e: Event) => {
            object.visible = (e.target as HTMLInputElement).checked;
            if (object.visible) this.hidden.delete(key);
            else this.hidden.add(key);
            this.viewport?.invalidate();
          },
        }),
        label,
      ),
    );
  }

  /** Show FRAME as the chosen photo. */
  choose(frame: string | null): void {
    const { rig } = this;
    this.frame = frame;
    this.photo.show(frame);
    rig?.choose(frame, css("--pick"));
    if (rig?.through && rig.through !== frame) void this.look(frame);
    else this.offer();
  }

  /** Stand where the photo of FRAME was taken, or with null where the user was before. */
  private async look(frame: string | null): Promise<void> {
    const url = this.ctx.photos.url(frame, 1600);
    if (this.mode === "photo") {
      this.mode = "scene";
      this.arrange();
    }
    const turning = this.rig?.look(url ? frame : null, url ?? "", this.centre, this.opacity);
    this.offer();
    await turning;
  }

  toggleLook(): boolean {
    if (!this.canLook) return false;
    void this.look(this.rig!.through ? null : this.frame);
    return true;
  }

  private get canLook(): boolean {
    const { rig, frame } = this;
    return (
      rig?.through != null ||
      (this.ctx.photos.of(frame) !== undefined && this.frustums.some((f) => f.frame === frame))
    );
  }

  private offer(): void {
    const through = this.rig?.through != null;
    fill(
      this.buttons,
      this.canLook &&
        textButton("eye", through ? "Back to my view" : "Look through", () => this.toggleLook(), {
          tip: "See the scene from where this photo was taken",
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
            this.rig?.fade(this.opacity);
          },
        }),
    );
  }

  /** A button that fills the view with the object, once it is known where that is. */
  nearButton(): HTMLElement | null {
    if (this.mode === "scene" || !this.photo.canGoNear) return null;
    return iconButton("scan", "Fill the view with the object", () => this.toggleNear(), {
      key: "Z",
      "aria-pressed": String(this.photo.near),
    });
  }

  toggleNear(): void {
    this.photo.near = !this.photo.near;
    this.photo.show(this.frame);
    this.redraw();
  }

  key(event: KeyboardEvent): boolean {
    if (event.key === "v") return this.toggleLook();
    if (event.key === "z" && this.photo.canGoNear) this.toggleNear();
    else return false;
    return true;
  }

  dispose(): void {
    this.disposed = true;
    this.stopPicking?.();
    this.rig?.dispose();
    this.viewport?.setPanes([]);
    this.viewport?.unmount();
  }
}
