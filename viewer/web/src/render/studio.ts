import {
  cameraProjectionMatrix,
  cameraViewMatrix,
  exp,
  float,
  mix,
  positionWorld,
  screenCoordinate,
  screenUV,
  smoothstep,
  texture,
  uniform,
  vec2,
  vec4,
} from "three/tsl";
import * as THREE from "three/webgpu";
import { hueOf, oklch } from "./colour";
import { KEY, keyDirection } from "./lighting";
import { GroundShadow, lampPoints, skyPoints } from "./shadow";

/** Lightness of the backdrop behind the object and at the rim of the picture, and of the ground at its feet. */
const TONES = {
  dark: { behind: 0.43, rim: 0.17, ground: 0.44 },
  light: { behind: 0.93, rim: 0.78, ground: 0.92 },
};
export type Tone = keyof typeof TONES;
/** Strong enough to belong to the object, too weak to change how its colours look. */
const CHROMA = 0.006;
const SOFT = 0.13; // radius of the key lamp seen from the object, in radians
const SKY = 320; // points of the even light whose absence darkens the ground under the object
const STILL = 64; // points of the key lamp once the light rests
const MOVING = 4e6; // triangles that may be drawn for the shadow in a frame while the light moves

/** Where an object stands: the middle of its footprint, its height and how far it reaches sideways. */
export interface Footing {
  foot: THREE.Vector3;
  height: number;
  reach: number;
}

/** The footing of MESHES; a few stray points below the object do not lift it off the ground. */
export function footing(meshes: THREE.Mesh[]): Footing {
  const total = meshes.reduce((sum, mesh) => sum + mesh.geometry.attributes.position.count, 0);
  const step = Math.max(1, Math.floor(total / 40_000));
  const points: THREE.Vector3[] = [];
  for (const mesh of meshes) {
    mesh.updateWorldMatrix(true, false);
    const { position } = mesh.geometry.attributes;
    for (let i = 0; i < position.count; i += step)
      points.push(new THREE.Vector3().fromBufferAttribute(position, i).applyMatrix4(mesh.matrixWorld));
  }
  const sorted = (values: number[]) => values.sort((a, b) => a - b);
  const at = (values: number[], share: number) => values[Math.round(share * (values.length - 1))];
  const ys = sorted(points.map((p) => p.y));
  const [low, high] = [at(ys, 0.004), at(ys, 1)];
  const base = points.filter((p) => p.y < low + 0.08 * (high - low));
  const middle = (values: number[]) => (at(sorted(values), 0.01) + at(values, 0.99)) / 2;
  const foot = new THREE.Vector3(middle(base.map((p) => p.x)), low, middle(base.map((p) => p.z)));
  const reach = at(sorted(points.map((p) => Math.hypot(p.x - foot.x, p.z - foot.z))), 0.995);
  return { foot, height: high - low, reach };
}

/**
 * A photo studio around the meshes of a scene: a ground they stand on with soft shadows, a backdrop in a muted
 * colour of their own, and a key lamp. The lamps that light everything else are the scene's environment.
 */
export class Studio {
  private readonly renderer: THREE.WebGPURenderer;
  private readonly scene: THREE.Scene;
  private readonly key = new THREE.DirectionalLight(0xffffff, KEY.power);
  private readonly ground: THREE.Mesh<THREE.CircleGeometry, THREE.MeshBasicNodeMaterial>;
  private readonly under: GroundShadow;
  private readonly cast: GroundShadow;
  private readonly unit: number;
  private readonly foot: THREE.Vector3;
  private readonly height: number;
  private readonly reach: number;
  private readonly triangles: number;
  private readonly hue: number | null;
  private readonly colours = {
    behind: uniform(new THREE.Color()),
    rim: uniform(new THREE.Color()),
    ground: uniform(new THREE.Color()),
  };
  private readonly lit = uniform(1);
  private angle = Number.NaN;
  /** The angle whose shadow is drawn with all its points. */
  private finished = Number.NaN;

  /** MESHES are the ones in SCENE that stand on the ground; they must stay where they are. */
  constructor(renderer: THREE.WebGPURenderer, scene: THREE.Scene, meshes: THREE.Mesh[], tone: Tone) {
    this.renderer = renderer;
    this.scene = scene;
    const { foot, height, reach } = footing(meshes);
    this.foot = foot;
    this.height = height;
    this.reach = reach;
    this.unit = Math.max(height, reach, 1e-9);
    this.triangles = meshes.reduce(
      (sum, { geometry: g }) => sum + (g.index?.count ?? g.attributes.position.count) / 3,
      0,
    );
    const wide = reach / this.unit;
    const toStage = new THREE.Matrix4()
      .makeScale(1 / this.unit, 1 / this.unit, 1 / this.unit)
      .multiply(new THREE.Matrix4().makeTranslation(foot.clone().negate()));
    const shade = wide * 1.1 + 1.1; // the key lamp stands high enough for a shadow of about the height
    this.under = new GroundShadow(meshes, toStage, shade, 512);
    this.cast = new GroundShadow(meshes, toStage, shade, 768);
    this.under.render(renderer, skyPoints(SKY));

    this.ground = this.makeGround(wide);
    this.lamp(meshes, wide);
    this.scene.backgroundNode = this.backdrop();
    this.hue = hueOf(meshes);
    this.tone(tone);
  }

  /** What a view of the object has to hold whichever way it is turned, the axis it turns on in the middle. */
  get extent(): { centre: THREE.Vector3; radius: number } {
    const centre = this.foot.clone();
    centre.y += this.height / 2;
    return { centre, radius: 1.12 * Math.max(this.height / 2, this.reach) };
  }

  /** The backdrop and the ground for the dark or the light page. */
  tone(tone: Tone): void {
    const chroma = this.hue === null ? 0 : CHROMA;
    for (const [name, lightness] of Object.entries(TONES[tone]))
      this.colours[name as keyof typeof this.colours].value.copy(oklch(lightness, chroma, this.hue ?? 0));
  }

  /** Whether the key lamp is on; without it only the environment lights the object. */
  set keyed(on: boolean) {
    this.key.visible = on;
    this.lit.value = on ? 1 : 0;
  }

  get keyed(): boolean {
    return this.key.visible;
  }

  /**
   * Turn the lamps to ANGLE about the vertical axis, before a frame. Returns whether another frame is due: a
   * shadow drawn while the light moves has fewer points.
   */
  turn(angle: number): boolean {
    if (!this.keyed) return false;
    const moved = angle !== this.angle;
    if (!moved && this.finished === angle) return false;
    this.angle = angle;
    const direction = keyDirection(angle);
    this.key.position.copy(this.key.target.position).addScaledVector(direction, 6 * this.unit);
    const points = moved ? Math.round(Math.min(40, Math.max(6, MOVING / this.triangles))) : STILL;
    this.cast.render(this.renderer, lampPoints(direction, SOFT, points));
    if (!moved) this.finished = angle;
    return moved;
  }

  dispose(): void {
    this.scene.backgroundNode = null;
    this.key.removeFromParent();
    this.key.target.removeFromParent();
    this.key.dispose();
    this.ground.removeFromParent();
    this.ground.geometry.dispose();
    this.ground.material.dispose();
    this.under.dispose();
    this.cast.dispose();
  }

  private makeGround(wide: number): Studio["ground"] {
    const size = 2.2 * (wide + 1);
    const at = positionWorld.sub(uniform(this.foot)).div(this.unit).xz;
    const on = (shadow: GroundShadow) =>
      texture(shadow.map, vec2(at.x.div(shadow.reach), at.y.div(shadow.reach)).mul(0.5).add(0.5)).r;
    // The maps end where their shadows do; beyond, an edge pixel would be stretched over the ground.
    const inside = smoothstep(1, 0.86, at.length().div(this.under.reach));
    const under = on(this.under).mul(inside);
    const cast = on(this.cast).mul(inside).mul(this.lit);
    const material = new THREE.MeshBasicNodeMaterial({ transparent: true, depthWrite: false });
    const light = under.oneMinus().pow(1.6).mul(cast.mul(0.62).oneMinus());
    material.colorNode = vec4(this.colours.ground.mul(light), 1);
    material.opacityNode = smoothstep(size, wide * 0.6, at.length()).pow(1.5) as THREE.Node<"float">;
    const ground = new THREE.Mesh(new THREE.CircleGeometry(size * this.unit, 96), material);
    ground.rotation.x = -Math.PI / 2;
    ground.position.copy(this.foot);
    ground.position.y -= 0.0015 * this.unit; // what lies flat on it stays in front
    ground.renderOrder = -1;
    ground.userData.staging = true;
    this.scene.add(ground);
    return ground;
  }

  private lamp(meshes: THREE.Mesh[], wide: number): void {
    const { key, unit } = this;
    key.target.position.copy(this.foot);
    key.target.position.y += 0.5 * unit;
    key.castShadow = true;
    key.shadow.mapSize.set(2048, 2048);
    key.shadow.radius = 5;
    key.shadow.bias = -0.0006;
    key.shadow.normalBias = 0.012 * unit;
    const side = (0.75 + wide) * unit;
    Object.assign(key.shadow.camera, {
      left: -side,
      right: side,
      top: side,
      bottom: -side,
      near: unit,
      far: 12 * unit,
    });
    for (const mesh of meshes) mesh.castShadow = mesh.receiveShadow = true;
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFShadowMap;
    this.scene.add(key, key.target);
  }

  /** Light on the wall behind the object, wherever the camera is; its edge falls off evenly to the rim. */
  private backdrop(): THREE.Node {
    const middle = this.foot.clone();
    middle.y += 0.55 * this.height;
    const clip = cameraProjectionMatrix.mul(cameraViewMatrix.mul(vec4(uniform(middle), 1)));
    const centre = vec2(clip.x.div(clip.w), clip.y.div(clip.w).negate()).mul(0.5).add(0.5);
    const off = screenUV.sub(centre).mul(vec2(1.5, 1.25));
    const pool = exp(off.dot(off).mul(-2.6));
    // Less than one step of an 8-bit screen, or the wide dark gradient shows bands.
    const grain = screenCoordinate.xy
      .dot(vec2(12.9898, 78.233))
      .sin()
      .mul(43758.5453)
      .fract()
      .sub(0.5)
      .mul(float(1.6 / 255));
    return vec4(mix(this.colours.rim, this.colours.behind, pool).add(grain), 1);
  }
}
