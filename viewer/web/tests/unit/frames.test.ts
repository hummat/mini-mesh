import { describe, expect, it } from "vitest";
import type { FrameEdge } from "../../src/protocol.gen";
import { between, IDENTITY, type Matrix, multiply } from "../../src/scene/frames";

const edge = (from: string, to: string, matrix: Matrix, provisional = false): FrameEdge => ({
  from,
  to,
  matrix,
  provisional,
  scale: 1,
});
const at = (m: Matrix, [x, y, z]: number[]) =>
  [0, 4, 8].map((r) => m[r] * x + m[r + 1] * y + m[r + 2] * z + m[r + 3]);

// Half the size, shifted; and a quarter turn about z.
const shrink: Matrix = [0.5, 0, 0, 1, 0, 0.5, 0, 2, 0, 0, 0.5, 3, 0, 0, 0, 1];
const turn: Matrix = [0, -1, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];

describe("between", () => {
  const edges = [edge("data", "train", shrink), edge("data", "display", turn)];

  it("walks an edge backwards to reach the display from the training frame", () => {
    const m = between(edges, "train", "display")!;
    // The data frame's (2, 0, 0) is (2, 2, 3) in the training frame and (0, 2, 0) on display.
    at(m, [2, 2, 3]).forEach((v, i) => {
      expect(v).toBeCloseTo([0, 2, 0][i], 10);
    });
  });

  it("gives the identity on a way there and back", () => {
    const there = between(edges, "train", "display")!;
    multiply(between(edges, "display", "train")!, there).forEach((v, i) => {
      expect(v).toBeCloseTo(IDENTITY[i], 10);
    });
  });

  it("says when nothing connects two frames", () => {
    expect(between(edges, "sfm/final", "display")).toBeNull();
  });

  it("uses a provisional edge only when there is no other way", () => {
    const guess = edge("train", "display", IDENTITY, true);
    expect(between([guess, ...edges], "train", "display")).not.toEqual(IDENTITY);
    expect(between([guess], "train", "display")).toEqual(IDENTITY);
  });
});
