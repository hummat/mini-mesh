import { initUNetFromURL } from "oidn-webgpu";
import * as THREE from "three/webgpu";
import { OIDNDenoiser, WebGPUPathTracer } from "three-gpu-pathtracer/webgpu";
import { GenerateMeshBVHWorker } from "three-mesh-bvh/worker";

export interface StillOptions {
  /** Meshes with standard materials, a plain background and the light's rotation and intensity. */
  scene: THREE.Scene;
  /** An equirectangular environment, or a scene of emitters to light with. */
  light: THREE.Texture | THREE.Scene;
  camera: THREE.PerspectiveCamera;
  width: number;
  height: number;
  samples: number;
  denoise: boolean;
  /** Of the linear image; the tone curve is the viewport's. */
  exposure: number;
  onProgress: (stage: "building" | "compiling" | "rendering" | "denoising", share: number | null) => void;
}

/**
 * A path-traced picture of a scene, on a canvas and a device of its own: a long render then never holds up
 * the viewport, and the canvas has exactly the picture's pixels.
 */
export class Still {
  readonly canvas = document.createElement("canvas");
  private readonly renderer: THREE.WebGPURenderer;
  private tracer: WebGPUPathTracer | null = null;
  private denoiser: OIDNDenoiser | null = null;
  private light: THREE.Texture | null = null;
  private frame = 0;
  private stop: (error: Error | null) => void = () => {};

  static async create(): Promise<Still> {
    const adapter = await navigator.gpu?.requestAdapter({ powerPreference: "high-performance" });
    if (!adapter) throw new Error("The browser offered no WebGPU device.");
    // The defaults allow 128 MB per buffer, which a mesh of about a million triangles outgrows.
    const { maxBufferSize, maxStorageBufferBindingSize } = adapter.limits;
    const still = new Still({ maxBufferSize, maxStorageBufferBindingSize });
    await still.renderer.init();
    return still;
  }

  private constructor(requiredLimits: Record<string, number>) {
    this.renderer = new THREE.WebGPURenderer({
      canvas: this.canvas,
      powerPreference: "high-performance",
      requiredLimits,
    });
    this.renderer.toneMapping = THREE.NeutralToneMapping;
    this.renderer.onDeviceLost = () =>
      this.stop(new Error("The browser lost its connection to the graphics card."));
  }

  /** Resolves with true once the picture is complete, or with false when `cancel` ended it early. */
  async render(options: StillOptions): Promise<boolean> {
    const { scene, camera, width, height, samples, onProgress } = options;
    const { renderer } = this;
    renderer.setPixelRatio(1);
    renderer.setSize(width, height, false);
    renderer.toneMappingExposure = options.exposure;
    this.light = options.light instanceof THREE.Scene ? this.capture(options.light) : options.light;
    scene.environment = this.light;

    const tracer = new WebGPUPathTracer(renderer);
    this.tracer = tracer;
    tracer.setBVHWorker(GenerateMeshBVHWorker);
    tracer.maxSamples = samples;
    tracer.dynamicLowRes = false;
    tracer.fadeDuration = 0;
    const { promise: finished, resolve, reject } = Promise.withResolvers<boolean>();
    this.stop = (error) => (error ? reject(error) : resolve(false));
    tracer.addEventListener("complete", () => resolve(true));
    if (options.denoise) {
      this.denoiser = new OIDNDenoiser({ initUNetFromURL, auxWeightsUrl: "oidn/rt_hdr_alb_nrm.tza" });
      this.denoiser.addEventListener("error", (event) => reject(event.error));
      tracer.setDenoiser(this.denoiser);
    }
    tracer.addEventListener("progress", (event) => onProgress(event.stage, event.progress));
    const draw = () => {
      tracer.renderSample();
      this.frame = requestAnimationFrame(draw);
    };
    try {
      const cancelled = await Promise.race([tracer.setScene(scene, camera), finished]);
      if (cancelled !== false) draw();
      return await finished;
    } finally {
      cancelAnimationFrame(this.frame);
    }
  }

  /** The picture as a file; only a frame drawn just now can be read back. */
  async png(): Promise<Blob> {
    this.tracer?.renderSample();
    const { promise, resolve } = Promise.withResolvers<Blob | null>();
    this.canvas.toBlob(resolve, "image/png");
    const blob = await promise;
    if (!blob) throw new Error("The browser could not encode the picture.");
    return blob;
  }

  cancel(): void {
    this.stop(null);
  }

  dispose(): void {
    this.cancel();
    this.tracer?.dispose();
    this.denoiser?.dispose();
    this.light?.dispose();
    this.renderer.dispose();
  }

  /** What a scene of emitters looks like from its centre, in all directions. */
  private capture(lights: THREE.Scene): THREE.CubeTexture {
    const target = new THREE.CubeRenderTarget(256, { type: THREE.HalfFloatType });
    const toneMapping = this.renderer.toneMapping;
    this.renderer.toneMapping = THREE.NoToneMapping;
    new THREE.CubeCamera(0.1, 100, target).update(this.renderer, lights);
    this.renderer.toneMapping = toneMapping;
    return target.texture;
  }
}
