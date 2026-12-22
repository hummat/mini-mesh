import type { Camera } from "../protocol.gen";
import { invert, type Matrix, multiply } from "./frames";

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

/**
 * A viewport's camera as the live preview wants it: OpenCV axes in the frame that TO_DISPLAY leads from, without
 * scale. WORLD is the camera's placement in the display frame with OpenGL axes (x right, y up, looking along -z);
 * the picture has WIDTH by HEIGHT pixels, and FOV spans the shorter side of its part FREE, whose middle the camera
 * looks at.
 */
export function fieldView(
  toDisplay: Matrix,
  world: Matrix,
  fov: number,
  width: number,
  height: number,
  free: { x: number; y: number; width: number; height: number },
) {
  const placed = multiply(
    invert(toDisplay),
    multiply(world, [1, 0, 0, 0, 0, -1, 0, 0, 0, 0, -1, 0, 0, 0, 0, 1]),
  );
  const scale = Math.hypot(placed[0], placed[4], placed[8]);
  const c2w = placed.map((v, i) => (i % 4 < 3 && i < 12 ? v / scale : v));
  const f = Math.min(free.width, free.height) / 2 / Math.tan((fov * Math.PI) / 360);
  return { width, height, fx: f, fy: f, cx: free.x + free.width / 2, cy: free.y + free.height / 2, c2w };
}
