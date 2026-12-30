import type { SparkRenderer } from "@sparkjsdev/spark";
import * as THREE from "three";
import { FullScreenQuad } from "three/addons/postprocessing/Pass.js";

/** Standard deviation of the blur outside the band, for a view 1000 pixels high. */
const SIGMA = 11;

/** Changes to Spark's shader. Each splat outside a sphere gets wider and fainter by the same light. */
const VERTEX: [string, string][] = [
  [
    "void main() {",
    `uniform vec3 clearCentre;
uniform float clearRadius;
uniform float clearBand;
uniform float clearSigma;
flat out float vMinAlpha;
void main() {
    vMinAlpha = minAlpha;`,
  ],
  [
    "float fullBlurAmount = blurAmount;",
    `float fullBlurAmount = blurAmount;
    float sigma = clearSigma * smoothstep(0.0, 1.0, (length(viewCenter - clearCentre) - clearRadius) / clearBand);`,
  ],
  [
    "float detOrig = a * d - b * b;",
    `float sharpDet = (a + fullBlurAmount) * (d + fullBlurAmount) - b * b;
    fullBlurAmount += sigma * sigma;
    float detOrig = a * d - b * b;`,
  ],
  [
    "float blurAdjust = sqrt(max(0.0, detOrig / det));",
    `float blurAdjust = sqrt(max(0.0, detOrig / det));
    // Otherwise the cut for faint splats would remove what the blur has spread out.
    if (sharpDet > 0.0 && det > 0.0) vMinAlpha = minAlpha * sqrt(clamp(sharpDet / det, 0.0, 1.0));`,
  ],
  [
    "rgba.a *= blurAdjust;\n    if (rgba.a < minAlpha) {",
    "rgba.a *= blurAdjust;\n    if (rgba.a < vMinAlpha) {",
  ],
];
const FRAGMENT: [string, string][] = [
  ["void main() {", "flat in float vMinAlpha;\nvoid main() {"],
  ["if (rgba.a < minAlpha)", "if (rgba.a < vMinAlpha)"],
  // Spark turns colours linear for a render target, but splats are trained to blend in display colours.
  ["if (encodeLinear)", "if (false)"],
];

function patched(shader: string, changes: [string, string][]): string {
  for (const [from, to] of changes) {
    if (shader.split(from).length !== 2) throw new Error(`Spark's shader has changed: ${from}`);
    shader = shader.replace(from, to);
  }
  return shader;
}

/** Draws splats sharp within a sphere and ever softer beyond it, where the photos hardly saw them. */
export class SplatBlur {
  private readonly uniforms = {
    clearCentre: { value: new THREE.Vector3() },
    clearRadius: { value: 0 },
    clearBand: { value: 1 },
    clearSigma: { value: 0 },
  };
  private readonly centre: THREE.Vector3;
  // Wide faint splats add up to nothing in 8 bits.
  private readonly target = new THREE.WebGLRenderTarget(1, 1, {
    type: THREE.HalfFloatType,
    depthBuffer: false,
  });
  private readonly copy = new FullScreenQuad(
    new THREE.ShaderMaterial({
      uniforms: { picture: { value: this.target.texture } },
      vertexShader: "varying vec2 at; void main() { at = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }",
      fragmentShader:
        "uniform sampler2D picture; varying vec2 at; void main() { gl_FragColor = texture2D(picture, at); }",
      blending: THREE.NoBlending,
      depthTest: false,
      depthWrite: false,
      toneMapped: false,
    }),
  );
  private readonly size = new THREE.Vector2();

  constructor(spark: SparkRenderer, centre: THREE.Vector3, radius: number) {
    const { material } = spark;
    material.vertexShader = patched(material.vertexShader, VERTEX);
    material.fragmentShader = patched(material.fragmentShader, FRAGMENT);
    Object.assign(material.uniforms, this.uniforms);
    material.needsUpdate = true;
    this.centre = centre;
    this.uniforms.clearRadius.value = radius;
    this.uniforms.clearBand.value = 0.8 * radius;
  }

  render(renderer: THREE.WebGLRenderer, scene: THREE.Scene, camera: THREE.PerspectiveCamera): void {
    const { uniforms, target, size } = this;
    renderer.getDrawingBufferSize(size);
    if (target.width !== size.x || target.height !== size.y) target.setSize(size.x, size.y);
    camera.updateMatrixWorld();
    uniforms.clearCentre.value.copy(this.centre).applyMatrix4(camera.matrixWorldInverse);
    uniforms.clearSigma.value = (SIGMA * size.y) / 1000;
    renderer.setRenderTarget(target);
    renderer.render(scene, camera);
    renderer.setRenderTarget(null);
    this.copy.render(renderer);
  }

  dispose(): void {
    this.target.dispose();
    this.copy.material.dispose();
    this.copy.dispose();
  }
}
