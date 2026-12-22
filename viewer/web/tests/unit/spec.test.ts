import { describe, expect, it } from "vitest";
import type { Override, Preset } from "../../src/protocol.gen";
import { blockedBy, type Draft, specOf } from "../../src/state/spec";

const flag = (context: Override["context"], name: string, more: Partial<Override> = {}): Override => ({
  context,
  name,
  flag: `--${name}`,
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
});

describe("specOf", () => {
  it("sends what the user changed, plus the mask source a masked preset shows", () => {
    const spec = specOf(draft(new Map([["video.fps", 4]])));
    expect(spec.overrides).toEqual({ video: { fps: 4 }, process: { mask: "alpha" } });
    expect(spec).toMatchObject({ preset: "object", steps: null, name: null, skip: ["sfm"], benchmark: null });
  });

  it("holds back a flag whose condition no longer holds", () => {
    const values: Draft["values"] = new Map([["process.mask_prompt", ["statue"]]]);
    expect(specOf(draft(values)).overrides.process).toEqual({ mask: "alpha" });
    values.set("process.mask", "sam3");
    expect(specOf(draft(values)).overrides.process).toEqual({ mask: "sam3", mask_prompt: ["statue"] });
  });

  it("blocks a flag while the one that excludes it is set", () => {
    const [fps, frames] = preset.overrides;
    expect(blockedBy(draft(new Map([["video.fps", 4]])), frames)).toBe("not together with --fps");
    expect(blockedBy(draft(), fps)).toBeNull();
  });
});
