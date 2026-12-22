import type { Api } from "../net/api";
import type { Files } from "../net/files";
import type { Artifact, StageStatus } from "../protocol.gen";
import type { Gpu } from "../render/gpu";
import type { OrbitView, Stand } from "../render/orbit";
import type { Stage } from "../state/reduce";
import type { Work } from "../state/work";
import { h } from "../ui/dom";
import { duration } from "../ui/format";
import type { Command } from "../ui/palette";

export type ViewName = "capture" | "sfm" | "prep" | "train" | "result" | "compare";

/** What a drawer beside the scene holds; the names are kept in the browser for the ones pinned open. */
export type DrawerName = "photos" | "numbers" | "files" | "light" | "picture" | "details" | "log";

/** The frame chosen in any view, by name without suffix, so that it stays chosen in the others. */
export interface Selection {
  frame: string | null;
}

export interface ViewContext {
  work: Work;
  /** The id of the finished file to show first, when the address names one. */
  asked: string | null;
  files: Files;
  gpu: Gpu;
  selection: Selection;
  /** The web service; null in an export. */
  api: Api | null;
  open: (view: ViewName) => void;
  /** The part of the window that no panel covers. A view centres its scene in it. */
  clear: HTMLElement;
  /** Paint the whole window in COLOUR (r, g, b) behind the scene, or as usual. */
  ground: (colour: number[] | null) => void;
  /** Open a drawer of this view. */
  reveal: (drawer: DrawerName) => void;
  /** The view changed what it offers: a drawer, the camera or the next step. */
  changed: () => void;
  /** Loads the path tracer; absent in an export, which leaves it out for its size. */
  still?: () => Promise<typeof import("../render/still")>;
  /** Where the camera stood in the view before, when a view that takes its place is to go on from there. */
  stood?: Stand | null;
  /** Have the service build the dataset's preview. */
  buildPrep?: () => void;
}

/** One stage's view, as the parts that the workspace puts in their places. */
export interface View {
  /** Fills the window behind everything else. */
  readonly scene: HTMLElement;
  /** Lies over the part of the scene that stays free: notes, labels and pictures. */
  readonly over: HTMLElement;
  /** Above the toolbar: a slider, a table of scores. */
  readonly below?: HTMLElement;
  /** In the toolbar: what the scene shows. */
  readonly tools?: HTMLElement;
  /** In the card, below what is happening. */
  readonly task?: HTMLElement;
  /** The one thing to do next, at the end of the card. */
  readonly next?: HTMLElement;
  /** Shown while they are not hidden. */
  readonly drawers?: Partial<Record<DrawerName, HTMLElement>>;
  /** The drawer to open together with the view. */
  readonly starts?: DrawerName;
  /** The camera that the toolbar moves; null while there is no 3D scene. */
  readonly orbit?: OrbitView | null;
  /** The work got past what this view can show, and the workspace makes it anew. */
  readonly stale?: boolean;
  /** The run or dataset changed. */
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
  process: "Cut-out",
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
  return status.state === "running" && !work.live ? "stopped" : status.state;
}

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
      const amount = unit ? `${done.toLocaleString("en")}${of} ${unit}` : share === 1 ? "done" : "";
      return h(
        "div",
        { class: "progress-row" },
        h("span", null, task.replaceAll(/[._]/g, " ")),
        h("span", { class: "num" }, amount),
        h("progress", { max: 1, ...(share === null ? {} : { value: share }), "aria-label": task }),
      );
    }),
  );
}

/** Why a view has nothing to show; the card beside it has the state of the stage and what to do about it. */
export function emptyNotice(work: Work, stage: Stage, missing: string): HTMLElement {
  switch (stageState(work, stage)) {
    case "pending":
      return notice("empty", work.live ? "This step has not started yet" : "This step did not run");
    case "running":
      return notice("busy", "The first results appear here soon");
    case "stopped":
      return notice("empty", "Stopped before there was anything to show");
    case "failed":
      return notice("empty", "There is nothing to show from this step");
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
      h("p", null, "A later run wrote a new version. Open that run to see it."),
    );
  if (artifact.status === "broken")
    return notice(
      "failed",
      "This file cannot be shown",
      h("p", null, artifact.problem ?? "It was registered as broken."),
    );
  return null;
}

export function elapsed(status: StageStatus, now = Date.now()): string {
  return status.started === null ? "" : duration((status.ended ?? now) - status.started);
}

/** A table of names and values. */
export const factsTable = (rows: [string, string][]): HTMLElement =>
  h(
    "table",
    { class: "facts-table" },
    rows.map(([k, v]) => h("tr", null, h("th", { scope: "row" }, k), h("td", null, v))),
  );

/** The few numbers that matter, large, on the card. */
export const bigFacts = (rows: [string, string][]): HTMLElement =>
  h(
    "dl",
    { class: "big" },
    rows.map(([k, v]) => h("div", null, h("dt", null, k), h("dd", { class: "num" }, v))),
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
