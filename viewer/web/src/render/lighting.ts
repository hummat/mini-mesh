import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";
import { HDRLoader } from "three/addons/loaders/HDRLoader.js";
import * as THREE from "three/webgpu";

// HDRIs: Poly Haven (polyhaven.com), CC0, 2k, loaded from its download server when chosen.
const HDRI = (slug: string) => `https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr/2k/${slug}_2k.hdr`;

/** Image-based lighting only, no lamps, so highlights show roughness, metalness and normal maps. */
export const LIGHTS = {
  // The room is about 1.4 times as bright as the HDRIs, enough to clip a light surface that faces its panel.
  room: { label: "room (built in)", url: null, intensity: 0.7 },
  studio: { label: "studio (HDRI, online)", url: HDRI("studio_small_09"), intensity: 1 },
  photostudio: { label: "photo studio (HDRI, online)", url: HDRI("brown_photostudio_02"), intensity: 1 },
  outdoor: {
    label: "outdoor sun (HDRI, online)",
    url: HDRI("kloofendal_48d_partly_cloudy_puresky"),
    intensity: 1,
  },
} as const;
export type Light = keyof typeof LIGHTS;

/** What LIGHT shines from: an equirectangular image, or a room of lamps to capture. */
export async function lightSource(light: Light): Promise<THREE.DataTexture | THREE.Scene> {
  const { url } = LIGHTS[light];
  return url ? new HDRLoader().loadAsync(url) : new RoomEnvironment();
}

export class Lighting {
  private readonly pmrem: THREE.PMREMGenerator;
  private readonly cache = new Map<Light, Promise<THREE.Texture>>();

  constructor(renderer: THREE.WebGPURenderer) {
    this.pmrem = new THREE.PMREMGenerator(renderer);
  }

  /** The prefiltered environment for LIGHT; rejects when its HDRI cannot be downloaded. */
  get(light: Light): Promise<THREE.Texture> {
    let environment = this.cache.get(light);
    if (!environment) {
      environment = this.load(light);
      environment.catch(() => this.cache.delete(light)); // so choosing it again retries
      this.cache.set(light, environment);
    }
    return environment;
  }

  private async load(light: Light): Promise<THREE.Texture> {
    const source = await lightSource(light);
    if (source instanceof THREE.Scene) return this.pmrem.fromScene(source, 0.04).texture;
    const { texture } = this.pmrem.fromEquirectangular(source);
    source.dispose();
    return texture;
  }
}
