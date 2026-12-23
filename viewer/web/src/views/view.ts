import type { Api } from "../net/api";
import type { Files } from "../net/files";
import type { Artifact, ProgressData, StageStatus } from "../protocol.gen";
import type { Gpu } from "../render/gpu";
import type { OrbitView, Stand } from "../render/orbit";
import { matrix4 } from "../render/shapes";
import { invert, type Matrix, multiply } from "../scene/frames";
import type { Photos } from "../state/photos";
import type { Stage } from "../state/reduce";
import type { Work } from "../state/work";
import { type Child, h } from "../ui/dom";
import { duration } from "../ui/format";
import type { Command } from "../ui/palette";

export type ViewName = "capture" | "sfm" | "prep" | "train" | "result" | "compare";

/** The parts of the details that a view may fill, in their order; whether they are open is remembered by name. */
export type SectionName = "photo" | "check" | "numbers" | "facts" | "light" | "files" | "picture" | "layers";

/** The frame chosen in any view, by name without suffix, so that it stays chosen in the others; null follows the newest. */
export interface Selection {
  frame: string | null;
}

/** Where a view put what it shows: FRAME of an artifact, and MATRIX from there to the display. */
export interface Basis {
  frame: string | null;
  matrix: Matrix;
}

export interface ViewContext {
  work: Work;
  /** The id of the finished file to show first, when the address names one. */
  asked: string | null;
  files: Files;
  photos: Photos;
  gpu: Gpu;
  selection: Selection;
  /** The web service; null in an export. */
  api: Api | null;
  open: (view: ViewName) => void;
  /** Choose a photo, or with null follow the newest one. */
  pick: (frame: string | null) => void;
  /** Unfold a part of the details of this view. */
  reveal: (section: SectionName) => void;
  /** The view changed what it offers: a part of the details, the camera or the next step. */
  changed: () => void;
  /** The view has its first picture, so that what the last one showed can go. */
  ready: () => void;
  /** A picture of the video, for as long as no photo is taken from it. */
  first?: HTMLCanvasElement | null;
  /** Loads the path tracer; absent in an export, which leaves it out for its size. */
  still?: () => Promise<typeof import("../render/still")>;
  /** Where the camera stood in the last view with a scene, for the next one to go on from there. */
  stood: { stand: Stand; basis: Basis } | null;
  /** Have the service build the dataset's preview. */
  buildPrep?: () => void;
}

/** One stage's view, as the parts that the workspace puts in their places. */
export interface View {
  /** Fills the viewport, behind everything else. */
  readonly scene: HTMLElement;
  /** Lies over the viewport: notes, labels and pictures. */
  readonly over: HTMLElement;
  /** Below the viewport in place of the photos: the training as a line, a table of scores. */
  readonly below?: { name: string; el: HTMLElement };
  /** What the user has to know about the picture, in the corner below it. */
  readonly note?: HTMLElement;
  /** Above the viewport: what it shows and what can be done with it. */
  readonly tools?: HTMLElement;
  /** What is on show, in the corner of the viewport. */
  readonly label?: HTMLElement;
  /** The switches of what lies over a model, for the menu in the other corner. */
  readonly overlays?: () => Child[];
  /** In the details, below what is happening. */
  readonly task?: HTMLElement;
  /** Shown while they are not hidden. */
  readonly sections?: Partial<Record<SectionName, HTMLElement>>;
  /** What a part of the details is called when its usual name says too little. */
  readonly titles?: Partial<Record<SectionName, string>>;
  /** The photo on show, chosen or followed. */
  readonly photo?: string | null;
  /** Where the scene lies, once it is there. */
  readonly basis?: Basis | null;
  /** The camera; null while there is no 3D scene. */
  readonly orbit?: OrbitView | null;
  /** The work got past what this view can show, and the workspace makes it anew. */
  readonly stale?: boolean;
  /** The run or dataset changed, or another photo was chosen. */
  update(): void;
  /** What the view can do, for the search over everything. */
  commands?(): Command[];
  /** Returns true when the view used the key. */
  key?(event: KeyboardEvent): boolean;
  /** The theme changed: colours drawn from script need setting again. */
  recolour?(): void;
  dispose(): void;
}

export const STAGE_LABEL: Record<Stage, string> = {
  video: "Photos",
  sfm: "Cameras",
  process: "Mask",
  train: "Shape",
  export: "Model",
  score: "Compare",
};
export type StageState = StageStatus["state"] | "stopped" | null;
export const STATUS_LABEL = {
  starting: "starting",
  running: "running",
  succeeded: "finished",
  failed: "failed",
  cancelled: "stopped",
  cleaning: "cleaning up",
  unfinished: "unfinished",
};
/** How a stage stands in the open attempt; a stage cut short by a stop counts as stopped. */
export function stageState(work: Work, stage: Stage): StageState {
  const status = work.stage(stage);
  if (!status) return null;
  if (status.state !== "running" || work.live) return status.state;
  return work.run?.state.status === "failed" ? "failed" : "stopped";
}

/** What STAGE does now: of its tasks, the one that reported last. */
export function progressOf(work: Work, stage: Stage): ProgressData | null {
  const all = work.run?.state.progress.filter((p) => p.data.stage === stage) ?? [];
  return all.reduce((a, b) => (a && a.seq > b.seq ? a : b), all[0])?.data ?? null;
}

/** The stand of the last view's camera for a view whose scene lies at BASIS, or null when nothing connects them.
 * What is known about the way up can change between two steps; the camera then turns with the scene. */
export function carried({ work, stood }: ViewContext, basis: Basis): Stand | null {
  if (!stood) return null;
  const { stand, basis: before } = stood;
  const now = before.frame === basis.frame ? basis.matrix : work.toDisplay(before.frame);
  if (!now) return null;
  const moved = matrix4(multiply(now, invert(before.matrix)));
  const [eye, target] = [stand.eye, stand.target].map((v) => v.clone().applyMatrix4(moved));
  return { eye, target, chosen: stand.chosen };
}

/** The tasks that the scripts report by a short name. */
const TASKS: Record<string, string> = {
  frames: "Taking photos",
  features: "Finding features",
  matching: "Matching photos",
  mapping: "Placing cameras",
  masks: "Masking photos",
  "sam3.track": "Following the object",
  "sam3.track_back": "Following the object backwards",
  "sam3.write": "Writing masks",
};
export const taskName = (task: string): string => TASKS[task] ?? task.replaceAll(/[._]/g, " ");
/** Frames and images are photos everywhere else on the page. */
export const unitName = (unit: string): string => (/^(frames|images)$/.test(unit) ? "photos" : unit);

/** Bars for what a stage is doing now. */
export function progressBars(work: Work, stage: Stage): HTMLElement | null {
  const rows = work.run?.state.progress.filter((p) => p.data.stage === stage) ?? [];
  if (!rows.length) return null;
  return h(
    "div",
    { class: "progress-list" },
    rows.map(({ data: { task, done, total, unit } }) => {
      const share = total ? Math.min(1, done / total) : null;
      const of = total ? ` / ${total.toLocaleString("en")}` : "";
      // What has no unit is one piece of work, done or not.
      const amount = unit ? `${done.toLocaleString("en")}${of} ${unitName(unit)}` : share === 1 ? "done" : "";
      return h(
        "div",
        { class: "progress-row" },
        h("span", null, taskName(task)),
        h("span", { class: "num" }, amount),
        h("progress", { max: 1, ...(share === null ? {} : { value: share }), "aria-label": taskName(task) }),
      );
    }),
  );
}

/** Why a view has nothing to show; the card beside it has the state of the stage and what to do about it. */
export function emptyNotice(work: Work, stage: Stage, missing: string): HTMLElement {
  switch (stageState(work, stage)) {
    case "pending":
      return notice("empty", work.live ? "This step has not started" : "This step did not run");
    case "running":
      return notice("busy", "No results yet");
    case "stopped":
      return notice("empty", "Stopped before the first result");
    case "failed":
      return notice("empty", "This step left no results");
    case "skipped": {
      const reason = work.stage(stage)?.reason;
      return notice(
        "empty",
        missing,
        h("p", null, reason ? `Skipped: ${reason}` : "This run skipped the step."),
      );
    }
    default:
      return notice("empty", missing);
  }
}

export function notice(
  kind: "empty" | "busy" | "failed" | "superseded",
  title: string,
  ...more: (Node | string | null | undefined | false)[]
): HTMLElement {
  return h(
    "div",
    { class: `notice ${kind}`, role: kind === "failed" ? "alert" : "status" },
    h("h2", null, title),
    more,
  );
}

/** What stops an artifact from being shown, if anything does. */
export function problemOf(artifact: Artifact): HTMLElement | null {
  if (artifact.status === "superseded")
    return notice(
      "superseded",
      "This file was replaced",
      h("p", null, "Open the later run that replaced it."),
    );
  if (artifact.status === "broken")
    return notice(
      "failed",
      "This file cannot be shown",
      h("p", null, artifact.problem ?? "It is damaged or incomplete."),
    );
  return null;
}

export function elapsed(status: StageStatus, now = Date.now()): string {
  return status.started === null ? "" : duration((status.ended ?? now) - status.started);
}

/** A table of names and values. */
export const factsTable = (rows: [Node | string, string][]): HTMLElement =>
  h(
    "table",
    { class: "facts-table" },
    rows.map(([k, v]) => h("tr", null, h("th", { scope: "row" }, k), h("td", null, v))),
  );

/** A picture as large as the free part of the scene allows. */
export const largeImage = (src: string, alt: string): HTMLImageElement => {
  const image = h("img", {
    src,
    alt,
    onload: () => image.style.setProperty("--shape", String(image.naturalWidth / image.naturalHeight)),
  });
  return image;
};
