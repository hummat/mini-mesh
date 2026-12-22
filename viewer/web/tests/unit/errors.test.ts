import type * as THREE from "three/webgpu";
import { expect, it } from "vitest";
import type { Files } from "../../src/net/files";
import type { Artifact } from "../../src/protocol.gen";
import { setErrors } from "../../src/render/channels";
import { loadFile } from "../../src/render/load";
import { fullScale } from "../../src/views/errors";

it("gives each vertex of a glTF its own distance, whatever the scene's order", async () => {
  const points = Float32Array.from({ length: 27 }, (_, i) => i);
  const accessor = (byteOffset: number) => ({
    ...{ bufferView: 0, byteOffset, componentType: 5126, count: 3, type: "VEC3" },
    ...{ min: [0, 0, 0], max: [26, 26, 26] },
  });
  const primitive = (POSITION: number) => ({ attributes: { POSITION } });
  const doc = {
    asset: { version: "2.0" },
    scene: 0,
    scenes: [{ nodes: [2, 0] }],
    nodes: [{ mesh: 0 }, { mesh: 0 }, { mesh: 1, children: [1] }],
    meshes: [{ primitives: [primitive(0)] }, { primitives: [primitive(1), primitive(2)] }],
    accessors: [accessor(0), accessor(36), accessor(72)],
    bufferViews: [{ buffer: 0, byteLength: 108 }],
    buffers: [{ byteLength: 108 }],
  };
  const text = JSON.stringify(doc).padEnd(1024);
  const bytes = new Uint8Array(12 + 8 + 1024 + 8 + 108);
  const words = [0x46546c67, 2, bytes.length, 1024, 0x4e4f534a];
  bytes.set(new Uint8Array(Uint32Array.from(words).buffer));
  bytes.set(new TextEncoder().encode(text), 20);
  bytes.set(new Uint8Array(Uint32Array.of(108, 0x004e4942).buffer), 1044);
  bytes.set(new Uint8Array(points.buffer), 1052);
  const { object, meshes } = await loadFile({} as Files, {} as Artifact, "a.glb", bytes.buffer, "gltf");
  // Nodes 0 and 1 show the same mesh, then come the two primitives of node 2.
  setErrors(
    meshes,
    Float32Array.from({ length: 12 }, (_, i) => i),
  );
  const found: number[][] = [];
  object.traverse((o) => {
    const attributes = (o as THREE.Mesh).geometry?.attributes;
    if (attributes) found.push([attributes.position.getX(0), attributes.gtError.getX(0)]);
  });
  // The first x of the three accessors is 0, 9 and 18.
  expect(found.sort((a, b) => a[1] - b[1])).toEqual([
    [0, 0],
    [0, 3],
    [9, 6],
    [18, 9],
  ]);
  expect(() => setErrors(meshes, new Float32Array(11))).toThrow("do not fit");
});

it("scales to a round distance that few vertices exceed", () => {
  const upTo = (most: number) => Float32Array.from({ length: 100 }, (_, i) => (most * i) / 75);
  expect(fullScale([upTo(0.13)])).toBe(0.2);
  expect(fullScale([upTo(0.05)])).toBe(0.05);
  expect(fullScale([upTo(7)])).toBe(10);
  expect(fullScale([new Float32Array(10)])).toBe(1);
});
