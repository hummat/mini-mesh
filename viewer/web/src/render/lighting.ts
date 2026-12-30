import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";
import { HDRLoader } from "three/addons/loaders/HDRLoader.js";
import { color, mix, positionLocal, smoothstep, uv, vec3, vec4 } from "three/tsl";
import * as THREE from "three/webgpu";

// HDRIs: Poly Haven (polyhaven.com), CC0, 2k, loaded from its download server when chosen.
const HDRI = (slug: string) => `https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr/2k/${slug}_2k.hdr`;

const BRIGHTEST = 5000;

/** The key lamp of the studio: a big soft box in front, to the left and above. White, so that it tints no paint. */
export const KEY = { power: 2.7, azimuth: -0.75, height: 0.85, size: 7, distance: 12.7 };

/** Where the key lamp stands when the lamps are turned by ANGLE about the vertical axis. */
export function keyDirection(angle: number): THREE.Vector3 {
  const azimuth = KEY.azimuth + angle;
  return new THREE.Vector3(
    Math.sin(azimuth) * Math.cos(KEY.height),
    Math.sin(KEY.height),
    Math.cos(azimuth) * Math.cos(KEY.height),
  );
}

/** Image-based lighting, so that highlights show roughness, metalness and normal maps; the lamps of a `Studio`
 * add their key lamp to it. */
export const LIGHTS = {
  lamps: { label: "Studio lamps", url: null, intensity: 1 },
  // The room is about 1.4 times as bright as the HDRIs, enough to clip a light surface that faces its panel.
  room: { label: "Room", url: null, intensity: 0.7 },
  studio: { label: "Studio, from Poly Haven", url: HDRI("studio_small_09"), intensity: 1 },
  photostudio: { label: "Photo studio, from Poly Haven", url: HDRI("brown_photostudio_02"), intensity: 1 },
  outdoor: {
    label: "Outdoor sun, from Poly Haven",
    url: HDRI("kloofendal_48d_partly_cloudy_puresky"),
    intensity: 1,
  },
} as const;
export type Light = keyof typeof LIGHTS;

/** What LIGHT shines from: an equirectangular image, or a room of lamps to capture. */
export async function lightSource(light: Light): Promise<THREE.DataTexture | THREE.Scene> {
  const { url } = LIGHTS[light];
  if (url) {
    const picture = await new HDRLoader().loadAsync(url);
    // The sun is as bright as a half float can be; prefiltering it would overflow and turn every surface black.
    const half = picture.image.data as Uint16Array;
    const most = THREE.DataUtils.toHalfFloat(BRIGHTEST);
    for (let i = 0; i < half.length; i++) if (half[i] > most) half[i] = most;
    return picture;
  }
  return light === "lamps" ? lampRoom(true) : new RoomEnvironment();
}

/**
 * The lamps of the studio as glowing surfaces in a dark room. WHOLE gives the soft box all of the key lamp's light;
 * otherwise it keeps only what highlights need, and a directional light brings the rest and its shadows.
 */
function lampRoom(whole: boolean): THREE.Scene {
  const scene = new THREE.Scene();
  const panel = (width: number, height: number, at: THREE.Vector3, power: number) => {
    const ramp = (v: THREE.Node<"float">) => smoothstep(0, 0.22, v).mul(smoothstep(0, 0.22, v.oneMinus()));
    const material = new THREE.MeshBasicNodeMaterial({ side: THREE.DoubleSide });
    material.colorNode = vec4(color(0xffffff).mul(power).mul(ramp(uv().x)).mul(ramp(uv().y)), 1);
    const mesh = new THREE.Mesh(new THREE.PlaneGeometry(width, height), material);
    mesh.position.copy(at);
    mesh.lookAt(0, 0, 0);
    scene.add(mesh);
  };
  const walls = new THREE.MeshBasicNodeMaterial({ side: THREE.BackSide });
  const up = smoothstep(-0.6, 0.9, positionLocal.y.div(20));
  walls.colorNode = vec4(mix(vec3(0.07), vec3(0.24), up), 1);
  scene.add(new THREE.Mesh(new THREE.SphereGeometry(20, 32, 16), walls));

  const { power, size, distance } = KEY;
  // A directional light of power P lights a surface like a small panel whose radiance times solid angle is P. The
  // soft edge leaves 0.61 of the panel's light.
  const solid = (0.61 * size ** 2) / distance ** 2;
  panel(size, size, keyDirection(0).multiplyScalar(distance), 7 + (whole ? power / solid : 0));
  panel(5, 9, new THREE.Vector3(11, 3, 5), 1.6); // fill: a pale wall on the right
  panel(2.2, 10, new THREE.Vector3(-9, 4, -8), 8); // two strips behind draw the outline
  panel(2.2, 10, new THREE.Vector3(9, 5, -8), 9);
  panel(9, 3, new THREE.Vector3(0, 12, -3), 3);
  return scene;
}

export class Lighting {
  private readonly pmrem: THREE.PMREMGenerator;
  private readonly cache = new Map<Light | "fill", Promise<THREE.Texture>>();

  constructor(renderer: THREE.WebGPURenderer) {
    this.pmrem = new THREE.PMREMGenerator(renderer);
  }

  /** The prefiltered environment for LIGHT, or for the studio lamps beside a key lamp (`fill`); rejects when its
   * HDRI cannot be downloaded. */
  get(light: Light | "fill"): Promise<THREE.Texture> {
    let environment = this.cache.get(light);
    if (!environment) {
      environment = this.load(light);
      environment.catch(() => this.cache.delete(light)); // so choosing it again retries
      this.cache.set(light, environment);
    }
    return environment;
  }

  private async load(light: Light | "fill"): Promise<THREE.Texture> {
    const source = light === "fill" ? lampRoom(false) : await lightSource(light);
    if (source instanceof THREE.Scene) return this.pmrem.fromScene(source, 0.02).texture;
    const { texture } = this.pmrem.fromEquirectangular(source);
    source.dispose();
    return texture;
  }
}
