import { describe, expect, it, vi } from "vitest";
import type { Files } from "../../src/net/files";
import type { Artifact } from "../../src/protocol.gen";
import { Photos } from "../../src/state/photos";
import type { Work } from "../../src/state/work";

const artifact = (role: string, ...names: string[]) =>
  ({
    id: role,
    rev: 1,
    role,
    status: "ok",
    meta: {},
    resources: names.map((name) => ({ name })),
  }) as unknown as Artifact;

describe("the photos of a video", () => {
  it("go by the frame names of processing, so a mask finds its photo", async () => {
    const found: Record<string, Artifact[]> = {
      frames: [artifact("frames", "0064.png")],
      masks: [artifact("masks", "0064.png")],
      prep: [artifact("prep", "prep.json")],
    };
    const prep = { frames: [{ name: "frame_00064", source: "0064.png", flags: ["border"] }] };
    const work = { having: (role: string) => found[role] ?? [] } as unknown as Work;
    const files = { text: async () => JSON.stringify(prep) } as unknown as Files;
    const changed = vi.fn();
    const photos = new Photos(work, files, changed);

    photos.update();
    await vi.waitFor(() => expect(changed).toHaveBeenCalled());

    expect(photos.of("frame_00064")?.file).toBe("0064.png");
    expect(photos.masks.get("frame_00064")?.file).toBe("0064.png");
    expect(photos.marks.get("frame_00064")?.kind).toBe("flagged");
  });
});
