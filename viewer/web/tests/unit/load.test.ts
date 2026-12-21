import { PLYLoader } from "three/examples/jsm/loaders/PLYLoader.js";
import type { BufferAttribute } from "three/webgpu";
import { expect, it } from "vitest";
import { srgbBytes } from "../../src/render/load";

it.each([
  ["uchar", "120 99 66"],
  ["float", "0.470588 0.388235 0.258824"],
])("reads a point cloud's %s colours as the file has them", (type, rgb) => {
  const header = ["ply", "format ascii 1.0", "element vertex 1"];
  for (const axis of ["x", "y", "z"]) header.push(`property float ${axis}`);
  for (const channel of ["red", "green", "blue"]) header.push(`property ${type} ${channel}`);
  const cloud = new PLYLoader().parse(`${[...header, "end_header", `0 0 0 ${rgb}`].join("\n")}\n`);
  srgbBytes(cloud.attributes.color as BufferAttribute).forEach((value, i) => {
    // Eight bits of linear light resolve these to within a few steps.
    expect(Math.abs(value - [120, 99, 66][i])).toBeLessThanOrEqual(3);
  });
});
