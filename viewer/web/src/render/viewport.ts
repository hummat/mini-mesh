import * as THREE from "three/webgpu";
import { noGraphics, OrbitView, type Rect } from "./orbit";

/** One scene drawn into a part of the canvas (CSS pixels); null hides it. */
export interface Pane {
  scene: THREE.Scene;
  rect: Rect | null;
  /** The part of `rect` to draw, without a change to its camera; all of it by default. */
  clip?: Rect | null;
}

export type Backend = "WebGPU" | "WebGL2";

/** The main viewport: meshes, points and lines in one or more panes that share a camera. */
export class Viewport extends OrbitView {
  readonly renderer: THREE.WebGPURenderer;
  /** Lays several panes out; null lets the only pane cover the canvas. */
  layout: (() => void) | null = null;
  /** Runs before each frame, for state that follows the camera. */
  beforeDraw: (() => void) | null = null;
  onLost: ((message: string) => void) | null = null;
  /** GPU time of the last frame in milliseconds; null where the browser cannot measure it. */
  gpuTime: number | null = null;

  private panes: Pane[] = [];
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
    this.invalidate();
  }

  protected override setSize(width: number, height: number, pixelRatio: number): void {
    this.renderer.setPixelRatio(pixelRatio);
    this.renderer.setSize(width, height, false);
  }

  protected override arrange(width: number, height: number): void {
    if (this.layout) this.layout();
    else for (const pane of this.panes) pane.rect = { x: 0, y: 0, width, height };
    const rect = this.panes.find((pane) => pane.rect)?.rect;
    if (rect) this.aim(rect);
  }

  override async drawNow(): Promise<void> {
    for (const { scene } of this.panes) await this.renderer.compileAsync(scene, this.camera);
    this.draw();
  }

  protected override draw(): void {
    this.beforeDraw?.();
    const time = !this.timing;
    if (time) this.timer.begin();
    for (const { scene, rect, clip } of this.panes) {
      const part = clip ?? rect;
      if (!rect || !part?.width) continue;
      this.renderer.setViewport(rect.x, rect.y, rect.width, rect.height);
      this.renderer.setScissor(part.x, part.y, part.width, part.height);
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
