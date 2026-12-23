import { fill, h } from "../ui/dom";
import { count } from "../ui/format";
import { emptyNotice, stageState, type View, type ViewContext } from "./view";

const OLDER = "Docker images with an older trainer send none.";
/** What to say while a trainer has reported nothing. */
export const SILENT = `No curves or previews yet. ${OLDER} The log shows the progress.`;

/** A training that reports no values, with its console output beside it; for a dataset, which experiments it
 * holds. `Training` takes over once the trainer reports. */
export class TrainView implements View {
  readonly scene = h("div");
  readonly over = h("div", { class: "cover" });
  readonly task = h("div");
  private readonly ctx: ViewContext;

  constructor(ctx: ViewContext) {
    this.ctx = ctx;
    this.update();
    ctx.ready();
  }

  get stale(): boolean {
    return Boolean(this.ctx.work.run?.state.train);
  }

  update(): void {
    const { work } = this.ctx;
    const state = stageState(work, "train");
    if (work.run && (state === "done" || state === "running")) {
      fill(this.over, emptyNotice(work, "train", "No pictures from this training"));
      return fill(
        this.task,
        h(
          "p",
          { class: "hint" },
          state === "done" ? `This training sent no curves or pictures to the app. ${OLDER}` : SILENT,
        ),
      );
    }
    const experiments = work.dataset?.experiments ?? [];
    fill(
      this.over,
      experiments.length === 0
        ? emptyNotice(work, "train", "No training runs found")
        : h(
            "div",
            { class: "sheet table-scroll" },
            h(
              "table",
              { class: "list" },
              h(
                "thead",
                null,
                h(
                  "tr",
                  null,
                  ["Name", "Training method", "Steps", "Last checkpoint", "State"].map((t) =>
                    h("th", { scope: "col" }, t),
                  ),
                ),
              ),
              h(
                "tbody",
                null,
                experiments.map((e) =>
                  h(
                    "tr",
                    null,
                    h("th", { scope: "row" }, e.name),
                    h("td", null, e.model),
                    h("td", { class: "num" }, e.steps === null ? "–" : count(e.steps)),
                    h("td", { class: "num" }, e.last_checkpoint === null ? "none" : count(e.last_checkpoint)),
                    h(
                      "td",
                      null,
                      e.complete ? "finished" : e.complete === false ? "stopped early" : "not known",
                    ),
                  ),
                ),
              ),
            ),
          ),
    );
  }

  dispose(): void {}
}
