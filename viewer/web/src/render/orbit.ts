import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const SLOW_MS = 40; // mean frame interval while moving above which the resolution drops
const MIN_SCALE = 0.5;

/** Turns a renderer's failure to start into something a user can act on. */
export function noGraphics(cause: unknown): never {
  throw new Error(
    "This browser gives the page neither WebGPU nor WebGL 2, which every 3D view needs. Hardware acceleration may be switched off in its settings.",
    { cause },
  );
}

/** What a view needs to look at something: a centre, a distance and a direction to look from. */
export interface Home {
  centre: THREE.Vector3;
  eye: THREE.Vector3;
  up: THREE.Vector3;
  near: number;
  far: number;
}

/** A canvas with an orbiting camera that draws only when `invalidate` asks for a frame. */
export abstract class OrbitView {
  readonly canvas = document.createElement("canvas");
  readonly camera: THREE.PerspectiveCamera;
  controls: OrbitControls;
  /** Mean time between frames during the last camera motion, in milliseconds. */
  interval: number | null = null;
  /** Called after every drawn frame. */
  onFrame: (() => void) | null = null;

  private scheduled = 0;
  private last = 0;
  private moving = 0;
  private scale = 1;
  private readonly observer = new ResizeObserver(() => this.resize());

  constructor(fov: number) {
    this.camera = new THREE.PerspectiveCamera(fov, 1, 0.01, 1000);
    this.controls = this.makeControls();
    this.canvas.tabIndex = 0;
  }

  protected abstract draw(): void;
  protected abstract setSize(width: number, height: number, pixelRatio: number): void;

  /** Move the canvas into HOST and follow its size. */
  mount(host: HTMLElement): void {
    this.observer.disconnect();
    host.prepend(this.canvas);
    this.observer.observe(host);
    this.resize();
  }

  unmount(): void {
    this.observer.disconnect();
    this.canvas.remove();
    cancelAnimationFrame(this.scheduled);
    this.scheduled = 0;
  }

  /** Draw one frame soon; calls before it is drawn are merged. */
  invalidate = (): void => {
    if (this.scheduled || !this.canvas.isConnected) return;
    this.scheduled = requestAnimationFrame((now) => {
      this.scheduled = 0;
      const moved = this.controls.update(); // damping keeps the camera moving after the pointer stops
      this.pace(now, moved);
      this.draw();
      this.onFrame?.();
      if (moved || this.scale < 1) this.invalidate();
    });
  };

  setHome(home: Home): void {
    this.controls.dispose();
    this.camera.up.copy(home.up); // OrbitControls reads camera.up once, when it is made
    this.controls = this.makeControls();
    this.camera.position.copy(home.eye);
    this.camera.near = home.near;
    this.camera.far = home.far;
    this.camera.updateProjectionMatrix();
    this.controls.target.copy(home.centre);
    this.controls.update();
    this.invalidate();
  }

  protected resize(): void {
    const host = this.canvas.parentElement;
    if (!host) return;
    const width = Math.max(1, host.clientWidth);
    const height = Math.max(1, host.clientHeight);
    this.setSize(width, height, Math.min(window.devicePixelRatio, 2) * this.scale);
    this.setAspect(width, height);
    this.invalidate();
  }

  protected setAspect(width: number, height: number): void {
    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();
  }

  /** Lower the resolution while a slow scene moves; restore it once the camera rests. */
  private pace(now: number, moved: boolean): void {
    const gap = now - this.last;
    this.last = now;
    if (!moved) {
      this.moving = 0;
      if (this.scale < 1) {
        this.scale = 1;
        this.resize();
      }
      return;
    }
    if (++this.moving < 3 || gap > 1000) return;
    this.interval = this.interval === null ? gap : 0.8 * this.interval + 0.2 * gap;
    if (this.moving % 8 === 0 && this.interval > SLOW_MS && this.scale > MIN_SCALE) {
      this.scale = Math.max(MIN_SCALE, this.scale * 0.75);
      this.resize();
    }
  }

  private makeControls(): OrbitControls {
    const controls = new OrbitControls(this.camera, this.canvas);
    controls.enableDamping = true;
    controls.dampingFactor = 0.12;
    controls.addEventListener("change", this.invalidate);
    return controls;
  }
}

/** A view of a sphere (CENTRE, RADIUS) that fills the camera's field of view, seen from direction FROM. */
export function homeOf(
  centre: THREE.Vector3,
  radius: number,
  from: THREE.Vector3,
  up: THREE.Vector3,
  fov: number,
): Home {
  const distance = (Math.max(radius, 1e-9) / Math.sin(THREE.MathUtils.degToRad(fov / 2))) * 1.05;
  return {
    centre: centre.clone(),
    eye: centre.clone().addScaledVector(from.clone().normalize(), distance),
    up,
    near: distance / 100,
    far: distance * 100,
  };
}
