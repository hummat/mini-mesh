import { SparkRenderer, SplatFileType, SplatMesh } from "@sparkjsdev/spark";
import * as THREE from "three";
import { extent } from "./load";
import { OrbitView } from "./orbit";
import { SplatBlur } from "./splat_blur";

/** A viewport that draws Gaussian splats, with overlays in the same scene. */
export interface SplatLayer {
  readonly view: OrbitView;
  /** Overlays such as cameras, drawn with the splats. */
  readonly overlays: THREE.Group;
  /** Replace the splats; MATRIX places them in the display frame. */
  load(name: string, bytes: ArrayBuffer, matrix: THREE.Matrix4): Promise<SplatInfo>;
  onLost: ((message: string) => void) | null;
  dispose(): void;
}

export interface SplatInfo {
  count: number;
  /** Degree of the view-dependent colour. */
  sh: number;
  centre: THREE.Vector3;
  radius: number;
}

const TYPES: Record<string, SplatFileType> = {
  ply: SplatFileType.PLY,
  spz: SplatFileType.SPZ,
  splat: SplatFileType.SPLAT,
  ksplat: SplatFileType.KSPLAT,
  sog: SplatFileType.PCSOGSZIP,
};

/** Spark on its own WebGL renderer: it does not run on three's WebGPU renderer yet (spark#394). */
export class SparkLayer extends OrbitView implements SplatLayer {
  readonly view = this;
  readonly overlays = new THREE.Group();
  private readonly renderer: THREE.WebGLRenderer;
  private readonly scene = new THREE.Scene();
  private readonly spark: SparkRenderer;
  private splats: SplatMesh | null = null;
  private blur: SplatBlur | null = null;
  onLost: ((message: string) => void) | null = null;
  private readonly lost = () => this.onLost?.("The browser lost its connection to the graphics card.");

  constructor() {
    super(40);
    this.renderer = new THREE.WebGLRenderer({ canvas: this.canvas, antialias: false, alpha: true });
    this.spark = new SparkRenderer({ renderer: this.renderer, onDirty: this.invalidate });
    this.scene.add(this.spark, this.overlays);
    this.canvas.addEventListener("webglcontextlost", this.lost);
  }

  async load(name: string, bytes: ArrayBuffer, matrix: THREE.Matrix4): Promise<SplatInfo> {
    this.clear();
    const fileType = TYPES[name.slice(name.lastIndexOf(".") + 1).toLowerCase()];
    const splats = new SplatMesh({ fileBytes: new Uint8Array(bytes), fileType, fileName: name });
    await splats.initialized;
    matrix.decompose(splats.position, splats.quaternion, splats.scale);
    splats.updateMatrixWorld();
    this.splats = splats;
    this.scene.add(splats);
    const centres: number[] = [];
    const count = splats.splats?.getNumSplats() ?? 0;
    const step = Math.max(1, Math.floor(count / 20000));
    splats.splats?.forEachSplat((i, centre) => {
      if (i % step === 0) centres.push(...centre.clone().applyMatrix4(splats.matrixWorld).toArray());
    });
    this.invalidate();
    return { count, sh: splats.splats?.getNumSh() ?? 0, ...extent(centres) };
  }

  /** Keep what lies within RADIUS of CENTRE sharp and blur the rest; for once, since it changes the shader. */
  soften(centre: THREE.Vector3, radius: number): void {
    this.blur = new SplatBlur(this.spark, centre, radius);
    this.invalidate();
  }

  /** Move the splats by MATRIX. */
  transform(matrix: THREE.Matrix4): void {
    this.splats?.applyMatrix4(matrix);
    this.splats?.updateMatrixWorld();
  }

  dispose(): void {
    this.unmount();
    this.clear();
    this.blur?.dispose();
    this.spark.dispose();
    this.controls.dispose();
    this.renderer.dispose();
    this.canvas.removeEventListener("webglcontextlost", this.lost);
    this.renderer.forceContextLoss(); // browsers allow only a few live contexts
  }

  override async drawNow(): Promise<void> {
    const { spark, scene, camera } = this;
    spark.minSortIntervalMs = 0;
    camera.updateMatrixWorld();
    await spark.update({ scene, camera });
    while (spark.sorting || spark.sortDirty) {
      await new Promise((done) => setTimeout(done, 5));
      if (!spark.sorting) await spark.update({ scene, camera });
    }
    this.draw();
  }

  protected override draw(): void {
    if (this.blur) this.blur.render(this.renderer, this.scene, this.camera);
    else this.renderer.render(this.scene, this.camera);
  }

  protected override setSize(width: number, height: number, pixelRatio: number): void {
    this.renderer.setPixelRatio(pixelRatio);
    this.renderer.setSize(width, height, false);
  }

  private clear(): void {
    if (!this.splats) return;
    this.scene.remove(this.splats);
    this.splats.dispose();
    this.splats = null;
  }
}
