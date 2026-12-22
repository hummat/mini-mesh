import { Lighting } from "./lighting";
import { Viewport } from "./viewport";

export interface Capability {
  feature: string;
  state: "ok" | "off";
  detail: string;
}

/** The page's one main viewport, made on first use and moved between views. */
export class Gpu {
  private made: Promise<{ viewport: Viewport; lighting: Lighting }> | null = null;
  private ready: Viewport | null = null;
  private readonly forceWebGL: boolean;
  /** Called when the graphics device is gone and everything drawn with it; `get` then makes a new one. */
  onLost: ((message: string) => void) | null = null;

  constructor(forceWebGL: boolean) {
    this.forceWebGL = forceWebGL;
  }

  get(): Promise<{ viewport: Viewport; lighting: Lighting }> {
    this.made ??= Viewport.create(this.forceWebGL).then((viewport) => {
      this.ready = viewport;
      viewport.onLost = (message) => {
        viewport.unmount();
        this.made = this.ready = null;
        this.onLost?.(message);
      };
      return { viewport, lighting: new Lighting(viewport.renderer) };
    });
    return this.made;
  }

  /** What runs in this browser, feature by feature; STILLS says whether this page can make them. */
  async capabilities(stills: boolean): Promise<Capability[]> {
    const rows: Capability[] = [];
    try {
      const { viewport } = await this.get();
      const why = this.forceWebGL
        ? "chosen with ?webgl"
        : "gpu" in navigator
          ? "the browser offered no WebGPU device"
          : "this browser or address has no WebGPU";
      const detail = viewport.adapter ? `WebGPU on ${viewport.adapter}` : `WebGL 2 (${why})`;
      rows.push({ feature: "Meshes, points and cameras", state: "ok", detail });
    } catch (error) {
      const detail = `No WebGPU and no WebGL 2: ${(error as Error).message}`;
      rows.push({ feature: "Meshes, points and cameras", state: "off", detail });
    }
    if (stills)
      rows.push(
        this.ready?.backend === "WebGPU"
          ? {
              feature: "Path-traced pictures",
              state: "ok",
              detail: "on the same device, noise removed by OIDN",
            }
          : { feature: "Path-traced pictures", state: "off", detail: "Needs WebGPU" },
      );
    const gl = document.createElement("canvas").getContext("webgl2");
    rows.push(
      gl
        ? { feature: "Gaussian splats", state: "ok", detail: "WebGL 2, through Spark" }
        : {
            feature: "Gaussian splats",
            state: "off",
            detail: "Needs WebGL 2, which this browser does not offer",
          },
    );
    const formats = gl
      ? [
          ["BC7", "EXT_texture_compression_bptc"],
          ["ETC2", "WEBGL_compressed_texture_etc"],
          ["ASTC", "WEBGL_compressed_texture_astc"],
        ].filter(([, name]) => gl.getExtension(name))
      : [];
    gl?.getExtension("WEBGL_lose_context")?.loseContext();
    rows.push({
      feature: "Compressed textures",
      state: formats.length ? "ok" : "off",
      detail: formats.map(([name]) => name).join(", ") || "none; textures upload uncompressed",
    });
    rows.push({ feature: "Antialiasing", state: "ok", detail: "4x multisampling at native resolution" });
    rows.push(this.timing());
    return rows;
  }

  private timing(): Capability {
    const view = this.ready;
    const feature = "Frame time";
    if (view?.gpuTime != null)
      return { feature, state: "ok", detail: `${view.gpuTime.toFixed(1)} ms on the GPU` };
    const interval = view?.interval;
    const detail = interval
      ? `${interval.toFixed(0)} ms between frames in motion`
      : "measured while the view moves";
    return { feature, state: "ok", detail: `${detail}; the browser reports no GPU time` };
  }
}
