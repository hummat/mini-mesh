import { modelWorldMatrix, positionLocal, texture, uniform, uv, vec3, vec4 } from "three/tsl";
import * as THREE from "three/webgpu";

const STRIDE = 89; // a prime that divides none of the numbers of points in use
const FAR = 60; // distance of a lamp in units of the stage, so that its rays are almost parallel

/** N points spread evenly on a disc of radius 1, in an order in which the first few are spread as well. */
export const disc = (n: number): [number, number][] =>
  Array.from({ length: n }, (_, at) => {
    const i = (at * STRIDE) % n;
    const [r, a] = [Math.sqrt((i + 0.5) / n), i * 2.399963]; // the golden angle
    return [r * Math.cos(a), r * Math.sin(a)];
  });

/** Points of an even sky, each with the same share of the light that falls on a level ground. */
export const skyPoints = (n: number): THREE.Vector3[] =>
  disc(n).map(([x, z]) =>
    new THREE.Vector3(x, Math.sqrt(Math.max(0.02, 1 - x * x - z * z)), z).multiplyScalar(FAR),
  );

/** Points of a round lamp in DIRECTION; SOFT is its radius seen from the object, in radians. */
export function lampPoints(direction: THREE.Vector3, soft: number, n: number): THREE.Vector3[] {
  const to = direction.clone().normalize();
  const side = new THREE.Vector3(0, 1, 0).cross(to).normalize();
  const up = to.clone().cross(side);
  return disc(n).map(([x, y]) =>
    to
      .clone()
      .addScaledVector(side, soft * x)
      .addScaledVector(up, soft * y)
      .multiplyScalar(FAR),
  );
}

/**
 * The share of a lamp that each point of the ground y = 0 does not see. The object is projected onto the
 * ground from points spread over the lamp, and the pictures are averaged: near the feet the edge comes out
 * sharp and further away soft, which a blurred shadow map cannot do.
 */
export class GroundShadow {
  /** Half the side of the square around the origin that `map` covers. */
  readonly reach: number;
  private readonly one: THREE.RenderTarget;
  private readonly sum: THREE.RenderTarget;
  private readonly lamp = uniform(new THREE.Vector3());
  private readonly share = uniform(1);
  private points: THREE.Vector3[] = [];
  private drawn = 0;
  /** What `map` has to be multiplied by: it grows with every point that is drawn. */
  readonly gain = uniform(1);
  private readonly flat: THREE.MeshBasicNodeMaterial;
  private readonly add: THREE.MeshBasicNodeMaterial;
  private readonly quad: THREE.QuadMesh;
  private readonly scene = new THREE.Scene();
  private readonly eye = new THREE.PerspectiveCamera();

  /** MESHES are placed on the stage by TO_STAGE. */
  constructor(meshes: THREE.Mesh[], toStage: THREE.Matrix4, reach: number, side: number) {
    this.reach = reach;
    const format = { type: THREE.HalfFloatType, depthBuffer: false } as const;
    this.one = new THREE.RenderTarget(side, side, format);
    this.sum = new THREE.RenderTarget(side, side, format);

    this.flat = new THREE.MeshBasicNodeMaterial({
      side: THREE.DoubleSide,
      depthTest: false,
      depthWrite: false,
    });
    const point = modelWorldMatrix.mul(vec4(positionLocal, 1)).xyz;
    const ray = point.sub(this.lamp);
    // Where the ray from the lamp through the point meets the ground, in homogeneous coordinates: a point
    // above the lamp then falls out of the picture instead of being mirrored into it.
    const w = ray.y.negate();
    const hit = this.lamp.mul(w).add(ray.mul(this.lamp.y));
    this.flat.vertexNode = vec4(hit.x.div(reach), hit.z.negate().div(reach), w.mul(0.5), w);
    this.flat.colorNode = vec4(1, 1, 1, 1);

    this.add = new THREE.MeshBasicNodeMaterial({
      blending: THREE.AdditiveBlending,
      transparent: true,
      depthTest: false,
      depthWrite: false,
    });
    this.add.colorNode = vec4(vec3(texture(this.one.texture, uv()).r.mul(this.share)), 1);
    this.quad = new THREE.QuadMesh(this.add);

    for (const mesh of meshes) {
      const copy = new THREE.Mesh(mesh.geometry, this.flat);
      copy.matrixAutoUpdate = false;
      copy.matrix.multiplyMatrices(toStage, mesh.matrixWorld);
      copy.frustumCulled = false; // the camera is not what places it
      this.scene.add(copy);
    }
  }

  /** How dark the ground is: 0 where the whole lamp is seen, 1 where nothing of it is. */
  get map(): THREE.Texture {
    return this.sum.texture;
  }

  /** Start over with a lamp of POINTS. */
  begin(points: THREE.Vector3[]): void {
    this.points = points;
    this.drawn = 0;
    this.share.value = 1 / points.length;
  }

  /** Draw the next COUNT points of the lamp. Returns whether there were any left. */
  draw(renderer: THREE.WebGPURenderer, count: number): boolean {
    const next = this.points.slice(this.drawn, this.drawn + count);
    if (!next.length) return false;
    const target = renderer.getRenderTarget();
    const { autoClear, toneMapping } = renderer;
    const colour = renderer.getClearColor(new THREE.Color());
    const alpha = renderer.getClearAlpha();
    renderer.toneMapping = THREE.NoToneMapping;
    renderer.setClearColor(0x000000, 1);
    if (!this.drawn) {
      renderer.setRenderTarget(this.sum);
      renderer.clear();
    }
    for (const point of next) {
      this.lamp.value.copy(point);
      renderer.autoClear = true;
      renderer.setRenderTarget(this.one);
      renderer.render(this.scene, this.eye);
      renderer.autoClear = false;
      renderer.setRenderTarget(this.sum);
      this.quad.render(renderer);
    }
    renderer.setRenderTarget(target);
    renderer.setClearColor(colour, alpha);
    Object.assign(renderer, { autoClear, toneMapping });
    this.drawn += next.length;
    this.gain.value = this.points.length / this.drawn;
    return true;
  }

  dispose(): void {
    this.one.dispose();
    this.sum.dispose();
    this.flat.dispose();
    this.add.dispose();
  }
}
