import type { FrameEdge } from "../protocol.gen";

/** A 4x4 matrix as 16 numbers, row-major, acting on column vectors. */
export type Matrix = number[];

export const IDENTITY: Matrix = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];

export function multiply(a: Matrix, b: Matrix): Matrix {
  return Array.from({ length: 16 }, (_, k) => {
    const [row, column] = [Math.floor(k / 4), k % 4];
    return [0, 1, 2, 3].reduce((sum, i) => sum + a[4 * row + i] * b[4 * i + column], 0);
  });
}

/** The inverse of an affine matrix. */
export function invert(m: Matrix): Matrix {
  const [a, b, c, x, d, e, f, y, g, h, i, z] = m;
  const det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
  if (!det) throw new Error("A frame's transform has no inverse.");
  const r = [
    [e * i - f * h, c * h - b * i, b * f - c * e],
    [f * g - d * i, a * i - c * g, c * d - a * f],
    [d * h - e * g, b * g - a * h, a * e - b * d],
  ].map((row) => row.map((v) => v / det));
  return [...r.flatMap((row) => [...row, -(row[0] * x + row[1] * y + row[2] * z)]), ...[0, 0, 0, 1]];
}

/**
 * The transform from frame FROM to frame TO along the shortest path of EDGES, which can be walked both ways;
 * null when they are not connected. Provisional edges count only when no path exists without them.
 */
export function between(edges: FrameEdge[], from: string, to: string): Matrix | null {
  return (
    walk(
      edges.filter((edge) => !edge.provisional),
      from,
      to,
    ) ?? (edges.some((e) => e.provisional) ? walk(edges, from, to) : null)
  );
}

function walk(edges: FrameEdge[], from: string, to: string): Matrix | null {
  const reached = new Map([[from, IDENTITY]]);
  const queue = [from];
  for (let frame = queue.shift(); frame !== undefined; frame = queue.shift()) {
    const here = reached.get(frame)!;
    if (frame === to) return here;
    for (const edge of edges) {
      const [next, step] =
        edge.from === frame
          ? [edge.to, () => edge.matrix]
          : edge.to === frame
            ? [edge.from, () => invert(edge.matrix)]
            : [null, null];
      if (next === null || reached.has(next)) continue;
      reached.set(next, multiply(step(), here));
      queue.push(next);
    }
  }
  return null;
}
