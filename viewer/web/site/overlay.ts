import * as THREE from "three";
import type { Surface } from "./catalogue";

const VERTEX = `
uniform mat3 place;
uniform float nearer;
varying vec2 at;
varying vec3 facing;
void main() {
  at = (place * vec3(uv, 1.0)).xy;
  facing = normalMatrix * normal;
  vec4 eye = modelViewMatrix * vec4(position, 1.0);
  gl_Position = projectionMatrix * eye;
  // Drawn where it is, but counted as closer: the splats of a surface lie on both sides of it.
  eye.z = min(eye.z + nearer, 0.1 * eye.z);
  vec4 close = projectionMatrix * eye;
  gl_Position.z = close.z / close.w * gl_Position.w;
}`;
// Splats blend in display colours, so the mesh is written in them too.
const FRAGMENT = `
uniform sampler2D map;
uniform int look;
varying vec2 at;
varying vec3 facing;
void main() {
  float light = 0.3 + 0.6 * abs(dot(normalize(facing), normalize(vec3(-0.5, 0.6, 0.7))));
  gl_FragColor = look == 0 ? vec4(texture2D(map, at).rgb, 1.0) : look == 1 ? vec4(vec3(light), 1.0) : vec4(1.0, 1.0, 1.0, 0.2);
}`;

/** A mesh for Spark's WebGL scene, which hides the splats of its own surface. */
export class Overlay {
  readonly group = new THREE.Group();
  private readonly passes: Record<Surface | "hidden", THREE.Mesh[]> = {
    lit: [],
    clay: [],
    wire: [],
    hidden: [],
  };

  /** MATRIX moves the file's frame into that of the splats; the surface counts as NEARER by so much. */
  constructor(parts: THREE.Mesh[], root: THREE.Object3D, matrix: THREE.Matrix4, nearer: number) {
    root.updateMatrixWorld(true);
    for (const part of parts) {
      const source = (part.material as THREE.MeshStandardMaterial).map;
      const map = source?.clone() ?? null;
      if (map) map.colorSpace = THREE.NoColorSpace;
      map?.updateMatrix();
      const add = (
        pass: Surface | "hidden",
        look: number,
        step: number,
        more: THREE.ShaderMaterialParameters,
      ) => {
        const mesh = new THREE.Mesh(
          part.geometry,
          new THREE.ShaderMaterial({
            uniforms: {
              map: { value: map },
              place: { value: map?.matrix ?? new THREE.Matrix3() },
              nearer: { value: step },
              look: { value: look },
            },
            vertexShader: VERTEX,
            fragmentShader: FRAGMENT,
            side: THREE.DoubleSide,
            ...more,
          }),
        );
        mesh.matrixAutoUpdate = false;
        mesh.matrix.multiplyMatrices(matrix, part.matrixWorld);
        mesh.frustumCulled = false;
        this.passes[pass].push(mesh);
        this.group.add(mesh);
        return mesh;
      };
      add("lit", 0, nearer, {});
      add("clay", 1, nearer, {});
      // Over the splats, without the edges on the far side.
      add("hidden", 1, 0, { colorWrite: false, transparent: true }).renderOrder = 1;
      add("wire", 2, 0.2 * nearer, { wireframe: true, transparent: true, depthWrite: false }).renderOrder = 2;
    }
    this.show(null);
  }

  show(surface: Surface | null): void {
    for (const [pass, meshes] of Object.entries(this.passes))
      for (const mesh of meshes) mesh.visible = pass === surface || (pass === "hidden" && surface === "wire");
  }

  dispose(): void {
    for (const mesh of Object.values(this.passes).flat()) {
      const material = mesh.material as THREE.ShaderMaterial;
      (material.uniforms.map.value as THREE.Texture | null)?.dispose();
      material.dispose();
      mesh.geometry.dispose();
    }
  }
}
