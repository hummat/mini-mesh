import * as THREE from "three/webgpu";
import { noGraphics, OrbitView } from "./orbit";

export interface Rect {
  x: number;
  y: number;
  width: number;
  height: number;
}

/** One scene drawn into a part of the canvas (CSS pixels); null hides it. */
export interface Pane {
  scene: THREE.Scene;
  rect: Rect | null;
}

export type Backend = "WebGPU" | "WebGL2";

/** The main viewport: meshes, points and lines in one or more panes that share a camera. */
export class Viewport extends OrbitView {
  readonly renderer: THREE.WebGPURenderer;
  /** Lays the panes out for a canvas size; by default the only pane covers it. */
  layout: (width: number, height: number) => void = (width, height) => {
    for (const pane of this.panes) pane.rect = { x: 0, y: 0, width, height };
  };
  /** Runs before each frame, for state that follows the camera. */
  beforeDraw: (() => void) | null = null;
  onLost: ((message: string) => void) | null = null;
  /** GPU time of the last frame in milliseconds; null where the browser cannot measure it. */
  gpuTime: number | null = null;

  private panes: Pane[] = [];
  private readonly background = new THREE.Color();
  private readonly timer: THREE.GPUTimer;
  private timing = false;

  static async create(forceWebGL: boolean): Promise<Viewport> {
    // Chrome on Linux can drop the first request while its graphics process starts; the next one holds.
    if (!forceWebGL) await navigator.gpu?.requestAdapter({ powerPreference: "high-performance" });
    const view = new Viewport(forceWebGL);
    await view.renderer.init().catch(noGraphics);
    view.renderer.setScissorTest(true); // needs the backend
    return view;
  }

  private constructor(forceWebGL: boolean) {
    super(40);
    this.renderer = new THREE.WebGPURenderer({
      canvas: this.canvas,
      antialias: true,
      forceWebGL,
      powerPreference: "high-performance", // laptops; and Chrome on Linux may offer no other adapter
    });
    this.renderer.toneMapping = THREE.NoToneMapping;
    this.renderer.onDeviceLost = ({ message }) => {
      const reason = message && message !== "Unknown reason" ? ` It reported: ${message}` : "";
      this.onLost?.(`The browser lost its connection to the graphics card.${reason}`);
    };
    this.timer = new THREE.GPUTimer(this.renderer);
  }

  get backend(): Backend {
    return "isWebGPUBackend" in this.renderer.backend ? "WebGPU" : "WebGL2";
  }

  /** The graphics card as the browser names it; null on WebGL 2. */
  get adapter(): string | null {
    if (this.backend !== "WebGPU") return null;
    const { adapterInfo } = (this.renderer.backend as unknown as { device: GPUDevice }).device;
    const { description, vendor, architecture } = adapterInfo;
    return description || [vendor, architecture].filter(Boolean).join(" ") || "an unnamed adapter";
  }

  get canTime(): boolean {
    return this.backend === "WebGPU" && this.renderer.hasFeature("timestamp-query");
  }

  setPanes(panes: Pane[]): void {
    this.panes = panes;
    this.resize();
  }

  /**
   * Tone mapping for lit surfaces, or none for stored values and diagrams, which must reach the screen
   * unchanged. EXPOSURE is in stops.
   */
  setToneMapping(on: boolean, exposure = 0): void {
    this.renderer.toneMapping = on ? THREE.NeutralToneMapping : THREE.NoToneMapping;
    this.renderer.toneMappingExposure = on ? 2 ** exposure : 1;
    this.applyBackground();
  }

  setBackground(css: string): void {
    this.background.set(css);
    this.applyBackground();
  }

  /** The renderer tone-maps the whole image, so the background is stored as the colour that maps to it. */
  private applyBackground(): void {
    const { toneMapping, toneMappingExposure } = this.renderer;
    const colour = this.background.clone();
    if (toneMapping === THREE.NeutralToneMapping)
      beforeNeutral(colour).multiplyScalar(1 / toneMappingExposure);
    for (const pane of this.panes) pane.scene.background = colour;
    this.invalidate();
  }

  protected override setSize(width: number, height: number, pixelRatio: number): void {
    this.renderer.setPixelRatio(pixelRatio);
    this.renderer.setSize(width, height, false);
  }

  protected override setAspect(width: number, height: number): void {
    this.layout(width, height);
    const rect = this.panes.find((pane) => pane.rect)?.rect;
    if (rect) super.setAspect(rect.width, rect.height);
    this.applyBackground();
  }

  protected override draw(): void {
    this.beforeDraw?.();
    const time = !this.timing;
    if (time) this.timer.begin();
    for (const { scene, rect } of this.panes) {
      if (!rect) continue;
      this.renderer.setViewport(rect.x, rect.y, rect.width, rect.height);
      this.renderer.setScissor(rect.x, rect.y, rect.width, rect.height);
      this.renderer.render(scene, this.camera);
    }
    if (time) {
      this.timing = true;
      void this.timer.end().then((result) => {
        this.gpuTime = result?.delta ?? null;
        this.timing = false;
      });
    }
  }
}

/** The colour that Khronos PBR Neutral tone mapping turns into COLOUR (below its compression range). */
export function beforeNeutral(colour: THREE.Color): THREE.Color {
  const low = Math.min(colour.r, colour.g, colour.b);
  const offset = low < 0.04 ? Math.sqrt(low / 6.25) - low : 0.04;
  return colour.set(colour.r + offset, colour.g + offset, colour.b + offset);
}
