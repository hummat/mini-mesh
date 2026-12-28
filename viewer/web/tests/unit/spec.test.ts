import { describe, expect, it } from "vitest";
import type { Override, Preset } from "../../src/protocol.gen";
import { blockedBy, type Draft, draftOf, freeName, specOf } from "../../src/state/spec";

const flag = (context: Override["context"], name: string, more: Partial<Override> = {}): Override => ({
  context,
  name,
  label: name,
  flag: `--${name}`,
  off_flag: null,
  type: "string_list",
  default: null,
  choices: null,
  min: null,
  max: null,
  help: "",
  excludes: [],
  requires: {},
  ...more,
});

const preset: Preset = {
  name: "object",
  label: "",
  help: "",
  fields: [],
  model: "neus-facto",
  trainer: "sdf",
  purpose: "",
  evidence: "",
  steps: 20000,
  default_for: "masked",
  needs_masks: true,
  overrides: [
    flag("video", "fps", { type: "float", excludes: ["frames"] }),
    flag("video", "frames", { type: "int", excludes: ["fps"] }),
    flag("process", "mask", { type: "choice", default: "alpha", choices: ["alpha", "sam3"] }),
    flag("process", "mask_prompt", { requires: { mask: "sam3" } }),
  ],
};

const draft = (values: Draft["values"] = new Map()): Draft => ({
  root: "data",
  input: "a.mp4",
  preset,
  mode: "local",
  steps: null,
  name: " ",
  values,
  stages: new Map([["sfm", "skip"]]),
  scene: "",
  ownMasks: false,
});

describe("specOf", () => {
  it("sends what the user changed, plus the mask source a masked preset shows", () => {
    const spec = specOf(draft(new Map([["video.fps", 4]])));
    expect(spec.overrides).toEqual({ video: { fps: 4 }, process: { mask: "alpha" } });
    expect(spec).toMatchObject({ preset: "object", steps: null, name: null, skip: ["sfm"], benchmark: null });
  });

  it("keeps the user's own masks unless a source is chosen", () => {
    const own = { ...draft(), ownMasks: true };
    expect(specOf(own).overrides.process).toEqual({ mask: "true" });
    own.values.set("process.mask", "alpha");
    expect(specOf(own).overrides.process).toEqual({ mask: "alpha" });
  });

  it("holds back a flag whose condition no longer holds", () => {
    const values: Draft["values"] = new Map([["process.mask_prompt", ["statue"]]]);
    expect(specOf(draft(values)).overrides.process).toEqual({ mask: "alpha" });
    values.set("process.mask", "sam3");
    expect(specOf(draft(values)).overrides.process).toEqual({ mask: "sam3", mask_prompt: ["statue"] });
  });

  it("blocks a flag while the one that excludes it is set", () => {
    const [fps, frames] = preset.overrides;
    expect(blockedBy(draft(new Map([["video.fps", 4]])), frames)).toMatch(/fps/);
    expect(blockedBy(draft(), fps)).toBeNull();
  });
});

describe("a run repeated with changes", () => {
  it("fills the form so that it asks for the same run again", () => {
    const first = specOf(draft(new Map([["video.fps", 4]])));
    const again = draftOf({ ...first, steps: 500, overwrite: ["train"] }, [preset], draft());
    expect([...again.values]).toEqual([["video.fps", 4]]); // the mask source is the preset's own
    expect(specOf(again)).toEqual({ ...first, steps: 500 });
  });

  it("is named so that it replaces no result", () => {
    expect(freeName("statue", ["statue", null])).toBe("statue-2");
    expect(freeName("statue-2", ["statue-2", "statue-3"])).toBe("statue-4");
  });
});
