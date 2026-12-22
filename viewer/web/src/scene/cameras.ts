import type { Camera } from "../protocol.gen";

/**
 * A camera's centre and its image's corners at DEPTH in front of it, top-left first and clockwise in the image:
 * 15 numbers in the camera's world frame.
 */
export function frustumPoints(camera: Camera, depth: number): number[] {
  const { c2w, fx, fy, cx, cy, width, height } = camera;
  const world = (x: number, y: number, z: number) =>
    [0, 4, 8].map((r) => c2w[r] * x + c2w[r + 1] * y + c2w[r + 2] * z + c2w[r + 3]);
  const corners = [
    [0, 0],
    [width, 0],
    [width, height],
    [0, height],
  ];
  return [
    ...world(0, 0, 0),
    ...corners.flatMap(([u, v]) => world(((u - cx) / fx) * depth, ((v - cy) / fy) * depth, depth)),
  ];
}
