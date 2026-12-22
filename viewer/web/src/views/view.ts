import type { Api } from "../net/api";
import type { Files } from "../net/files";
import type { Artifact, StageStatus } from "../protocol.gen";
import type { Gpu } from "../render/gpu";
import type { Stage } from "../state/reduce";
import type { Work } from "../state/work";
import { h } from "../ui/dom";
import { duration } from "../ui/format";

export type ViewName = "capture" | "sfm" | "prep" | "train" | "result" | "compare" | "log";

/** The frame chosen in any view, by name without suffix, so that it stays chosen in the others. */
export interface Selection {
  frame: string | null;
}

export interface ViewContext {
  work: Work;
  files: Files;
  gpu: Gpu;
  selection: Selection;
  /** The web service; null in an export. */
  api: Api | null;
  open: (view: ViewName) => void;
  /** Loads the path tracer; absent in an export, which leaves it out for its size. */
  still?: () => Promise<typeof import("../render/still")>;
  /** Have the service build the dataset's preview. */
  buildPrep?: () => void;
}

export interface View {
  readonly el: HTMLElement;
  /** The run or dataset changed. */
  update(): void;
  /** Returns true when the view used the key. */
  key?(event: KeyboardEvent): boolean;
  /** The theme changed: colours drawn from script need setting again. */
  recolour?(): void;
  dispose(): void;
}

export const STAGE_LABEL: Record<Stage, string> = {
  video: "Capture",
  sfm: "SfM",
  process: "Prep",
  train: "Train",
  export: "Result",
  score: "Compare",
};
export const STATUS_LABEL = {
  starting: "starting",
  running: "running",
  succeeded: "finished",
  failed: "failed",
  cancelled: "stopped",
  cleaning: "cleaning up",
  unfinished: "unfinished",
};
const VERB: Record<Stage, string> = {
  video: "Extracting frames",
  sfm: "Recovering camera poses",
  process: "Preparing the data",
  train: "Training",
  export: "Exporting",
  score: "Scoring",
};

/** How a stage stands in the open attempt; a stage cut short by a stop counts as stopped. */
export function stageState(work: Work, stage: Stage): StageStatus["state"] | "stopped" | null {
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
      const amount =
        `${done.toLocaleString("en")}${total ? ` / ${total.toLocaleString("en")}` : ""} ${unit}`.trim();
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

/** Why a view has nothing to show yet: the stage's state, its progress and where to look next. */
export function stageNotice(ctx: ViewContext, stage: Stage, missing: string, linkLog = true): HTMLElement {
  const { work } = ctx;
  const status = work.stage(stage);
  const toLog =
    linkLog &&
    ctx.work.run &&
    ctx.api &&
    h("button", { type: "button", onclick: () => ctx.open("log") }, "Open the log");
  switch (stageState(work, stage)) {
    case "pending":
      return notice(
        "empty",
        work.live ? `${STAGE_LABEL[stage]} has not started yet` : `${STAGE_LABEL[stage]} did not run`,
      );
    case "running":
      return notice(
        "busy",
        VERB[stage],
        progressBars(work, stage) ?? h("p", null, "Results appear here as they are written."),
      );
    case "stopped":
      return notice("empty", `${STAGE_LABEL[stage]} was stopped before it finished`, toLog);
    case "failed":
      return notice(
        "failed",
        `${STAGE_LABEL[stage]} failed`,
        h("p", null, status?.reason ?? "The log has the details."),
        toLog,
      );
    case "skipped":
      return notice(
        "empty",
        missing,
        h("p", null, status?.reason ? `Skipped: ${status.reason}` : "This run skipped the stage."),
      );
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
