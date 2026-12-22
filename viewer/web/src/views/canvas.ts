import * as THREE from "three/webgpu";
import type { Gpu } from "../render/gpu";
import type { Viewport } from "../render/viewport";
import { h } from "../ui/dom";

/** A single-scene 3D panel: canvas, layer switches and legend. Used by the SfM and Prep views. */
export class ScenePanel {
  readonly el: HTMLElement;
  readonly scene = new THREE.Scene();
  viewport: Viewport | null = null;
  /** One switch for each layer, for the toolbar. */
  readonly switches = h("div", { class: "layers", role: "group", "aria-label": "Shown in the scene" });
  readonly legend = h("div", { class: "legend" });
  private readonly shown = new Map<string, boolean>();
  private disposed = false;

  constructor(label: string) {
    this.el = h("div", { class: "viewport", role: "region", "aria-label": label });
  }

  /** Attach the shared viewport; false when this panel closed while the viewport was being made. */
  async attach({ gpu, clear }: { gpu: Gpu; clear: HTMLElement }): Promise<boolean> {
    const { viewport } = await gpu.get();
    if (this.disposed) return false;
    this.viewport = viewport;
    viewport.beforeDraw = null;
    viewport.layout = null;
    viewport.setPanes([{ scene: this.scene, rect: null }]);
    viewport.setToneMapping(false);
    viewport.mount(this.el, clear);
    return true;
  }

  /** Show OBJECTS with one switch each; switches keep their state when a layer is replaced. */
  setLayers(layers: { key: string; label: string; object: THREE.Object3D }[]): void {
    this.scene.clear();
    this.switches.replaceChildren(
      ...layers.map(({ key, label, object }) => {
        object.visible = this.shown.get(key) ?? true;
        this.scene.add(object);
        const onclick = () => {
          object.visible = !object.visible;
          this.shown.set(key, object.visible);
          button.setAttribute("aria-pressed", String(object.visible));
          this.viewport?.invalidate();
        };
        const button = h(
          "button",
          { type: "button", "aria-pressed": String(object.visible), onclick },
          label,
        );
        return button;
      }),
    );
  }

  setLegend(rows: { colour: string; label: string }[]): void {
    this.legend.replaceChildren(
      ...rows.map(({ colour, label }) =>
        h("div", null, h("span", { class: "swatch", style: `background: var(${colour})` }), label),
      ),
    );
  }

  dispose(): void {
    this.disposed = true;
    this.viewport?.setPanes([]);
    this.viewport?.unmount();
  }
}
