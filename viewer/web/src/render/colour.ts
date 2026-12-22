import * as THREE from "three/webgpu";

const SIDE = 128; // pixels of a texture that are looked at, on each side
const BINS = 24;

/** The sRGB colour (0 to 1) as OKLab lightness, a and b. */
export function oklab(r: number, g: number, b: number): [number, number, number] {
  const [x, y, z] = [r, g, b].map((v) => (v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4));
  const l = Math.cbrt(0.4122214708 * x + 0.5363325363 * y + 0.0514459929 * z);
  const m = Math.cbrt(0.2119034982 * x + 0.6806995451 * y + 0.1073969566 * z);
  const s = Math.cbrt(0.0883024619 * x + 0.2817188376 * y + 0.6299787005 * z);
  return [
    0.2104542553 * l + 0.793617785 * m - 0.0040720468 * s,
    1.9779984951 * l - 2.428592205 * m + 0.4505937099 * s,
    0.0259040371 * l + 0.7827717662 * m - 0.808675766 * s,
  ];
}

/** OKLCH, HUE in degrees, as a colour of the scene; channels that a screen cannot show are clipped. */
export function oklch(lightness: number, chroma: number, hue: number): THREE.Color {
  const turn = THREE.MathUtils.degToRad(hue);
  const [a, b] = [chroma * Math.cos(turn), chroma * Math.sin(turn)];
  const l = (lightness + 0.3963377774 * a + 0.2158037573 * b) ** 3;
  const m = (lightness - 0.1055613458 * a - 0.0638541728 * b) ** 3;
  const s = (lightness - 0.0894841775 * a - 1.291485548 * b) ** 3;
  const clip = (v: number) => THREE.MathUtils.clamp(v, 0, 1);
  return new THREE.Color().setRGB(
    clip(4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s),
    clip(-1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s),
    clip(-0.0041960863 * l - 0.7034186147 * m + 1.707614701 * s),
  );
}

/** The hue in degrees that PIXELS (RGBA bytes) show most, stronger colours counting more; null when all are grey. */
export function strongestHue(pixels: Uint8ClampedArray): number | null {
  const bins = Array.from({ length: BINS }, () => ({ weight: 0, a: 0, b: 0 }));
  let seen = 0;
  for (let i = 0; i < pixels.length; i += 4) {
    if (!pixels[i + 3]) continue;
    seen++;
    const [, a, b] = oklab(pixels[i] / 255, pixels[i + 1] / 255, pixels[i + 2] / 255);
    const weight = Math.hypot(a, b) ** 1.5;
    const bin = bins[Math.floor(((Math.atan2(b, a) / (2 * Math.PI) + 1) % 1) * BINS)];
    bin.weight += weight;
    bin.a += a * weight;
    bin.b += b * weight;
  }
  const best = bins.reduce((top, bin) => (bin.weight > top.weight ? bin : top));
  if (best.weight <= 0.0005 * seen) return null;
  return ((Math.atan2(best.b, best.a) * 180) / Math.PI + 360) % 360;
}

/** The strongest hue in the base colour of MESHES; null when there is none to read. */
export function hueOf(meshes: THREE.Mesh[]): number | null {
  const maps = new Set(
    meshes.flatMap((mesh) => [mesh.material].flat().map((m) => (m as THREE.MeshStandardMaterial).map)),
  );
  const context = new OffscreenCanvas(SIDE, SIDE).getContext("2d", { willReadFrequently: true })!;
  for (const map of maps) {
    const image = map?.image as CanvasImageSource | undefined;
    if (!(image instanceof ImageBitmap || image instanceof HTMLImageElement)) continue;
    context.drawImage(image, 0, 0, SIDE, SIDE);
    return strongestHue(context.getImageData(0, 0, SIDE, SIDE).data);
  }
  return null;
}
