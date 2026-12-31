import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const SLOW_MS = 40; // mean frame interval while moving above which the resolution drops
const MIN_SCALE = 0.5;
const FLIGHT_MS = 900; // the camera's way to another place
const CLOSER = 0.45; // share of the distance that is left after a double click
const FITS = 0.25; // how far from the best view, as a share of the distance, a scene still counts as in view
const CIRCLE_S = 75; // one turn around a finished object that nobody touches
const Y = new THREE.Vector3(0, 1, 0);
const calm = matchMedia("(prefers-reduced-motion: reduce)");

/** Turns a renderer's failure to start into something a user can act on. */
export function noGraphics(cause: unknown): never {
  throw new Error(
    "The 3D view needs WebGPU or WebGL 2. Turn on hardware acceleration in the browser's settings, or use another browser.",
    { cause },
  );
}

/** A part of a canvas in CSS pixels, from its top-left corner. */
export interface Rect {
  x: number;
  y: number;
  width: number;
  height: number;
}

/** What a view needs to look at something: a centre, a distance and a direction to look from. */
export interface Home {
  centre: THREE.Vector3;
  eye: THREE.Vector3;
  up: THREE.Vector3;
  near: number;
  far: number;
}

/** A camera on its way: what it looks at, and where it stands seen from there. */
interface Flight {
  target: [from: THREE.Vector3, to: THREE.Vector3];
  offset: [from: THREE.Spherical, to: THREE.Spherical];
  eye: THREE.Vector3;
  /** From the axes of `offset`, whose vertical is y, to the scene's. */
  upright: THREE.Quaternion;
  start: number | null;
  time: number;
  /** Field of view, in degrees. */
  fov: [from: number, to: number];
}

/** Quick to leave and slow to arrive, as something heavy that is let roll out; SHARE and result from 0 to 1. */
export const settle = (share: number): number => {
  const t = THREE.MathUtils.clamp(share, 0, 1);
  return (1 - (1 + 7 * t) * Math.exp(-7 * t)) / (1 - 8 * Math.exp(-7));
};

/** Where a camera is and what it looks at. */
export interface Stand {
  eye: THREE.Vector3;
  target: THREE.Vector3;
  /** Whether the user went there. Otherwise the camera may move to keep the object in view. */
  chosen: boolean;
}

/** A canvas with an orbiting camera that draws only when `invalidate` asks for a frame. */
export abstract class OrbitView {
  readonly canvas = document.createElement("canvas");
  readonly camera: THREE.PerspectiveCamera;
  controls: OrbitControls;
  /** Mean time between frames during the last camera motion, in milliseconds. */
  interval: number | null = null;
  /** Called after every drawn frame. */
  readonly drawn = new Set<() => void>();

  /** The point of the scene under a place of the canvas (-1 to 1), or null; a double click goes there. */
  pick: ((at: THREE.Vector2) => THREE.Vector3 | null) | null = null;

  /** The part of the canvas that no panel covers; the view is centred in it. */
  free: Rect = { x: 0, y: 0, width: 1, height: 1 };

  private home: Home | null = null;
  /** Whether the user brought the camera to where it is. */
  chosen = false;
  private readonly fov: number;
  private middle: HTMLElement | null = null;
  private scheduled = 0;
  private last = 0;
  private moving = 0;
  private scale = 1;
  private flight: Flight | null = null;
  /** Ends the circle at the first touch. */
  private touched: AbortController | null = null;
  private circled = 0; // seconds
  private readonly observer = new ResizeObserver(() => this.resize());

  constructor(fov: number) {
    this.fov = fov;
    this.camera = new THREE.PerspectiveCamera(fov, 1, 0.01, 1000);
    this.controls = this.makeControls();
    this.canvas.tabIndex = 0;
    this.canvas.addEventListener("dblclick", (event) => this.approach(event));
    for (const type of ["pointerdown", "wheel"])
      this.canvas.addEventListener(
        type,
        () => {
          this.stop();
          this.chosen = true;
        },
        { capture: true, passive: true },
      );
  }

  protected abstract draw(): void;
  protected abstract setSize(width: number, height: number, pixelRatio: number): void;

  /** Move the canvas into HOST and follow its size; CLEAR is the element over the part to centre the view in. */
  mount(host: HTMLElement, clear: HTMLElement): void {
    this.observer.disconnect();
    host.prepend(this.canvas);
    this.middle = clear;
    this.observer.observe(host);
    this.observer.observe(clear);
    this.resize();
  }

  unmount(): void {
    this.observer.disconnect();
    this.canvas.remove();
    cancelAnimationFrame(this.scheduled);
    this.scheduled = 0;
  }

  /** Give the canvas, which is on no page, SIDE by SIDE pixels. */
  setSquare(side: number): void {
    this.setSize(side, side, 1);
    this.free = { x: 0, y: 0, width: side, height: side };
    this.arrange(side, side);
  }

  /** Draw one complete frame, to be copied from the canvas at once. */
  abstract drawNow(): Promise<void>;

  /** Draw one frame soon; calls before it is drawn are merged. */
  invalidate = (): void => {
    if (this.scheduled || !this.canvas.isConnected) return;
    this.scheduled = requestAnimationFrame((now) => {
      this.scheduled = 0;
      const flying = this.fly(now);
      // Damping keeps the camera moving after the pointer stops.
      const moved = this.controls.update(Math.min(0.1, (now - this.last) / 1000)) || flying;
      this.pace(now, moved);
      this.draw();
      for (const listener of this.drawn) listener();
      if (moved || this.scale < 1) this.invalidate();
    });
  };

  /** Go back to where the view started. */
  reset(): void {
    if (!this.home) return;
    this.chosen = false;
    this.flyTo(this.home.centre, this.home.eye);
  }

  /**
   * Circle once around what is on show, then come to rest. The first press, turn of the wheel or key anywhere ends
   * it. A hidden tab draws no frames, so the circle waits there.
   */
  circle(): void {
    this.stop();
    if (calm.matches) return;
    this.touched = new AbortController();
    const { signal } = this.touched;
    for (const type of ["pointerdown", "wheel", "keydown"])
      window.addEventListener(type, () => this.stop(), { signal, capture: true, passive: true });
    this.circled = 0;
    this.controls.autoRotate = true;
    this.invalidate();
  }

  /** Bring the camera from where it is to EYE, looking at TARGET with the usual field of view or with FOV. */
  flyTo(target: THREE.Vector3, eye: THREE.Vector3, time = FLIGHT_MS, fov = this.fov): void {
    const { camera, controls } = this;
    this.stop();
    if (calm.matches || !this.canvas.isConnected) {
      camera.fov = fov;
      camera.updateProjectionMatrix();
      camera.position.copy(eye);
      controls.target.copy(target);
      controls.update();
      return this.invalidate();
    }
    // Angles about the vertical axis, whichever that is, so that the way there keeps the object upright.
    const level = new THREE.Quaternion().setFromUnitVectors(camera.up.clone().normalize(), Y);
    const seen = (at: THREE.Vector3, to: THREE.Vector3) =>
      new THREE.Spherical().setFromVector3(at.clone().sub(to).applyQuaternion(level));
    const [from, to] = [seen(camera.position, controls.target), seen(eye, target)];
    const turn = THREE.MathUtils.euclideanModulo(to.theta - from.theta + Math.PI, 2 * Math.PI) - Math.PI;
    to.theta = from.theta + turn;
    this.flight = {
      target: [controls.target.clone(), target.clone()],
      eye: eye.clone(),
      offset: [from, to],
      upright: level.invert(),
      start: null,
      time,
      fov: [camera.fov, fov],
    };
    this.invalidate();
  }

  /** End a flight or a circle where the camera is now. */
  private stop(): void {
    this.flight = null;
    this.controls.autoRotate = false;
    this.touched?.abort();
    this.touched = null;
  }

  /** Go closer to the point under the pointer, or back to the first view where there is none. */
  private approach(event: MouseEvent): void {
    if (!this.pick) return;
    const { left, top, width, height } = this.canvas.getBoundingClientRect();
    const at = new THREE.Vector2(
      (2 * (event.clientX - left)) / width - 1,
      1 - (2 * (event.clientY - top)) / height,
    );
    const point = this.pick(at);
    if (!point) return this.reset();
    const offset = this.camera.position.clone().sub(this.controls.target).multiplyScalar(CLOSER);
    this.flyTo(point, offset.add(point));
  }

  /** Move the camera along its way for the frame at NOW; whether it moved. */
  private fly(now: number): boolean {
    if (this.controls.autoRotate) {
      this.circled += Math.min(0.1, (now - this.last) / 1000);
      if (this.circled >= CIRCLE_S) this.stop();
      const { smoothstep } = THREE.MathUtils;
      const pace = smoothstep(this.circled, 0, 3) * (1 - smoothstep(this.circled, CIRCLE_S - 3, CIRCLE_S));
      this.controls.autoRotateSpeed = (60 / CIRCLE_S) * Math.max(0.01, pace);
    }
    const { flight, camera, controls } = this;
    if (!flight) return false;
    flight.start ??= now;
    const share = (now - flight.start) / flight.time;
    const t = settle(share);
    const [a, b] = flight.offset;
    // Distance changes by equal factors, which looks like an even speed.
    const radius = a.radius * (b.radius / a.radius) ** t;
    const offset = new THREE.Vector3().setFromSphericalCoords(
      radius,
      THREE.MathUtils.lerp(a.phi, b.phi, t),
      THREE.MathUtils.lerp(a.theta, b.theta, t),
    );
    controls.target.lerpVectors(...flight.target, t);
    camera.position.copy(offset.applyQuaternion(flight.upright)).add(controls.target);
    const [wide, narrow] = flight.fov;
    if (wide !== narrow) {
      camera.fov = THREE.MathUtils.lerp(wide, narrow, t);
      camera.updateProjectionMatrix();
    }
    if (share >= 1) this.flight = null;
    return true;
  }

  /** Move the camera to FACTOR times its distance from what it looks at. */
  zoom(factor: number): void {
    this.chosen = true;
    const { target } = this.controls;
    // A second press before the camera arrives goes on from where it is bound.
    const to = this.flight?.target[1] ?? target;
    const eye = (this.flight?.eye ?? this.camera.position).clone().sub(to).multiplyScalar(factor).add(to);
    this.flyTo(to, eye, FLIGHT_MS / 2);
  }

  /** Look along AXIS from where it points, at the same distance. */
  look(axis: THREE.Vector3): void {
    this.chosen = true;
    const { target } = this.controls;
    const from = axis.clone();
    // Straight from above or below has no way up; a trace of the present side gives one.
    if (Math.abs(axis.y) > 0.9)
      from.addScaledVector(this.camera.position.clone().sub(target).setY(0).normalize(), 0.001);
    const eye = from.setLength(this.camera.position.distanceTo(target)).add(target);
    this.flyTo(target.clone(), eye, FLIGHT_MS / 2);
  }

  /** What the canvas shows now, as a canvas that stays when the scene goes. */
  picture(): HTMLCanvasElement {
    const copy = document.createElement("canvas");
    copy.width = this.canvas.width;
    copy.height = this.canvas.height;
    this.draw(); // a canvas keeps its picture only until the browser has shown it
    copy.getContext("2d")!.drawImage(this.canvas, 0, 0);
    return copy;
  }

  get stand(): Stand {
    const { camera, controls, chosen } = this;
    return { eye: camera.position.clone(), target: controls.target.clone(), chosen };
  }

  /** Go on from a stand in another scene. Unless the user chose it, the camera then moves where this scene
   * would not be well in view, and keeps its side. */
  set stand({ eye, target, chosen }: Stand) {
    this.camera.position.copy(eye);
    this.controls.target.copy(target);
    this.controls.update();
    this.chosen = chosen;
    this.invalidate();
    const { home } = this;
    if (chosen || !home) return;
    const level = new THREE.Quaternion().setFromUnitVectors(home.up.clone().normalize(), Y);
    const [now, first] = [eye.clone().sub(target), home.eye.clone().sub(home.centre)].map((offset) =>
      new THREE.Spherical().setFromVector3(offset.applyQuaternion(level)),
    );
    first.theta = now.theta;
    const offset = new THREE.Vector3().setFromSpherical(first).applyQuaternion(level.invert());
    this.home = { ...home, eye: offset.add(home.centre) };
    const aside = target.distanceTo(home.centre) / first.radius;
    const nearer = Math.abs(Math.log(now.radius / first.radius));
    if (aside > FITS || nearer > FITS) this.reset();
  }

  /** The scene grew or shrank and is best seen from HOME now. */
  follow(home: Home): void {
    const { stand } = this;
    if (stand.chosen) {
      this.home = home;
      return;
    }
    this.setHome(home);
    this.stand = stand;
  }

  setHome(home: Home): void {
    this.home = home;
    this.chosen = false;
    this.stop();
    this.controls.dispose();
    this.camera.up.copy(home.up); // OrbitControls reads camera.up once, when it is made
    this.controls = this.makeControls();
    this.camera.position.copy(home.eye);
    this.camera.fov = this.fov;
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
    const [outer, inner] = [host.getBoundingClientRect(), this.middle!.getBoundingClientRect()];
    this.free = {
      x: inner.x - outer.x,
      y: inner.y - outer.y,
      width: Math.max(1, inner.width),
      height: Math.max(1, inner.height),
    };
    this.arrange(width, height);
    this.invalidate();
  }

  protected arrange(width: number, height: number): void {
    this.aim({ x: 0, y: 0, width, height });
  }

  /** Fit the camera to RECT, its field of view spanning the shorter side of the part of RECT that is free. */
  protected aim({ x, y, width, height }: Rect): void {
    const { free, camera } = this;
    const [left, top] = [Math.max(x, free.x), Math.max(y, free.y)];
    const wide = Math.max(1, Math.min(x + width, free.x + free.width) - left);
    const high = Math.max(1, Math.min(y + height, free.y + free.height) - top);
    camera.zoom = Math.min(wide, high) / height;
    const [dx, dy] = [left + wide / 2 - (x + width / 2), top + high / 2 - (y + height / 2)];
    camera.setViewOffset(width, height, -dx, -dy, width, height);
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

/** A view of what the photos of an SfM model show, from the side of the first; PLACE leads from its frame. */
export function homeOfPhotos(
  model: { centre: number[]; distance: number; cameras: { c2w: number[] }[] },
  place: THREE.Matrix4,
): Home & { from: THREE.Vector3 } {
  const centre = new THREE.Vector3(...model.centre).applyMatrix4(place);
  const { c2w } = model.cameras[0] ?? { c2w: [] };
  const from = c2w.length
    ? new THREE.Vector3(c2w[3], c2w[7], c2w[11]).applyMatrix4(place).sub(centre)
    : new THREE.Vector3(0, 0, 1);
  const distance = model.distance * new THREE.Vector3().setFromMatrixScale(place).x;
  const eye = from.clone().setLength(distance).add(centre);
  return {
    centre,
    eye,
    up: new THREE.Vector3(0, 1, 0),
    near: distance / 1000,
    far: distance * 100,
    from,
  };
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
