import type { Override, Preset, RunSpec } from "../protocol.gen";
import type { Stage } from "./reduce";

export type Value = boolean | number | string | string[];

/** The launcher's form as data; `values` holds only the overrides the user changed. */
export interface Draft {
  root: string;
  input: string;
  preset: Preset;
  mode: "local" | "docker";
  steps: number | null;
  name: string;
  values: Map<string, Value>;
  stages: Map<Stage, "skip" | "overwrite">;
  scene: string;
  /** Whether the input's masks/ holds masks the pipeline did not make. */
  ownMasks: boolean;
}

export const overrideKey = (o: Override): string => `${o.context}.${o.name}`;

const isMask = (o: Override): boolean => o.context === "process" && o.name === "mask";

/** What an override is when the user does not set it: the preset's default, except that the user's
 * own masks are kept rather than replaced by a preset that makes them. */
export const defaultOf = (draft: Draft, o: Override): Value | null =>
  draft.ownMasks && draft.preset.needs_masks && isMask(o) ? "true" : o.default;

/** An override's current value: what the user set, else its default. */
export const currentValue = (draft: Draft, o: Override): Value | null =>
  draft.values.get(overrideKey(o)) ?? defaultOf(draft, o);

/** Why an override cannot be set now, given the others; null when it can. */
export function blockedBy(draft: Draft, override: Override): string | null {
  const flagOf = (name: string) =>
    draft.preset.overrides.find((o) => o.context === override.context && o.name === name);
  for (const name of override.excludes) {
    const other = flagOf(name);
    if (other && draft.values.has(overrideKey(other))) return `Not together with “${other.label}”`;
  }
  for (const [name, wanted] of Object.entries(override.requires)) {
    const other = flagOf(name);
    if (other && String(currentValue(draft, other)) !== wanted)
      return `Needs “${other.label}” set to ${wanted}`;
  }
  return null;
}

export function specOf(draft: Draft): RunSpec {
  const overrides: RunSpec["overrides"] = {};
  for (const o of draft.preset.overrides) {
    const set = draft.values.get(overrideKey(o));
    // Where the masks come from decides the result, so a preset that needs them names the source it shows.
    const explicit = draft.preset.needs_masks && isMask(o);
    const value = set ?? (explicit ? defaultOf(draft, o) : null);
    if (value === null || blockedBy(draft, o)) continue;
    overrides[o.context] = { ...overrides[o.context], [o.name]: value };
  }
  const stages = (action: "skip" | "overwrite") =>
    [...draft.stages].filter(([, a]) => a === action).map(([s]) => s);
  return {
    root: draft.root,
    input: draft.input,
    mode: draft.mode,
    preset: draft.preset.name,
    steps: draft.steps,
    name: draft.name.trim() || null,
    overrides,
    skip: stages("skip"),
    overwrite: stages("overwrite"),
    benchmark: draft.scene.trim() ? { scene: draft.scene.trim() } : null,
  };
}

/** The form as it was filled for SPEC, for a run that repeats it; what PRESETS no longer offer falls back to BLANK
 * or is left out. */
export function draftOf(spec: RunSpec, presets: Preset[], blank: Draft): Draft {
  const preset = presets.find((p) => p.name === spec.preset) ?? blank.preset;
  const values: Draft["values"] = new Map();
  for (const o of preset.overrides) {
    const value = spec.overrides[o.context]?.[o.name];
    if (value !== undefined && String(value) !== String(o.default)) values.set(overrideKey(o), value);
  }
  return {
    ...blank,
    root: spec.root,
    input: spec.input,
    preset,
    mode: spec.mode,
    steps: spec.steps === preset.steps ? null : spec.steps,
    values,
    // Replacing a result was meant for that run only.
    stages: new Map(spec.skip.map((stage) => [stage, "skip"])),
    scene: spec.benchmark?.scene ?? "",
  };
}

/** NAME with the next number that none of TAKEN has, so that the new result does not replace an old one. */
export function freeName(name: string, taken: (string | null)[]): string {
  const base = name.replace(/-\d+$/, "").replaceAll(/[^\w.-]+/g, "-");
  let n = 2;
  while (taken.includes(`${base}-${n}`)) n++;
  return `${base}-${n}`;
}
