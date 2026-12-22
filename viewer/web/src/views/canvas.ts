import * as THREE from "three/webgpu";
import type { Gpu } from "../render/gpu";
import type { Viewport } from "../render/viewport";
import { css, h } from "../ui/dom";

/** A single-scene 3D panel: canvas, layer switches and legend. Used by the SfM and Prep views. */
export class ScenePanel {
  readonly el: HTMLElement;
  readonly scene = new THREE.Scene();
  viewport: Viewport | null = null;
  private readonly switches = h("div", { class: "layers" });
  private readonly key = h("div", { class: "legend" });
  private readonly shown = new Map<string, boolean>();
  private disposed = false;

  constructor(label: string) {
    this.el = h("div", { class: "viewport", role: "region", "aria-label": label }, this.switches, this.key);
  }

  /** Attach the shared viewport; false when this panel closed while the viewport was being made. */
  async attach(gpu: Gpu): Promise<boolean> {
    const { viewport } = await gpu.get();
    if (this.disposed) return false;
    this.viewport = viewport;
    viewport.beforeDraw = null;
    viewport.layout = (width, height) => {
      pane.rect = { x: 0, y: 0, width, height };
    };
    const pane = {
      scene: this.scene,
      rect: null as { x: number; y: number; width: number; height: number } | null,
    };
    viewport.setPanes([pane]);
    viewport.setToneMapping(false);
    viewport.setBackground(css("--view"));
    viewport.mount(this.el);
    return true;
  }

  /** Show OBJECTS with one switch each; switches keep their state when a layer is replaced. */
  setLayers(layers: { key: string; label: string; object: THREE.Object3D }[]): void {
    this.scene.clear();
    this.switches.replaceChildren(
      ...layers.map(({ key, label, object }) => {
        object.visible = this.shown.get(key) ?? true;
        this.scene.add(object);
        const onchange = (e: Event) => {
          object.visible = (e.target as HTMLInputElement).checked;
          this.shown.set(key, object.visible);
          this.viewport?.invalidate();
        };
        return h("label", null, h("input", { type: "checkbox", checked: object.visible, onchange }), label);
      }),
    );
  }

  setLegend(rows: { colour: string; label: string }[]): void {
    this.key.replaceChildren(
      ...rows.map(({ colour, label }) =>
        h("div", null, h("span", { class: "swatch", style: `background: var(${colour})` }), label),
      ),
    );
  }

  recolour(): void {
    this.viewport?.setBackground(css("--view"));
  }

  dispose(): void {
    this.disposed = true;
    this.viewport?.setPanes([]);
    this.viewport?.unmount();
  }
}
