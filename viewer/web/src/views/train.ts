import { fill, h } from "../ui/dom";
import { count } from "../ui/format";
import { elapsed, progressBars, stageNotice, stageState, type View, type ViewContext } from "./view";

/** How far training is, and which experiments a dataset holds. */
export class TrainView implements View {
  readonly el = h("div", { class: "view-body" });
  private readonly ctx: ViewContext;

  constructor(ctx: ViewContext) {
    this.ctx = ctx;
    this.update();
  }

  update(): void {
    const { work } = this.ctx;
    const status = work.stage("train");
    if (work.run && stageState(work, "train") === "done" && status) {
      const { spec } = work.run.summary;
      return fill(
        this.el,
        h(
          "div",
          { class: "page" },
          h("h2", null, "Training finished"),
          h("p", null, `${spec.preset}, ${elapsed(status)}. The exported files are under Result.`),
          progressBars(work, "train"),
          h("button", { type: "button", onclick: () => this.ctx.open("result") }, "Open the result"),
        ),
      );
    }
    const experiments = work.dataset?.experiments ?? [];
    if (!experiments.length) return fill(this.el, stageNotice(this.ctx, "train", "No training runs found"));
    fill(
      this.el,
      h(
        "div",
        { class: "page" },
        h("h2", null, "Experiments"),
        h(
          "div",
          { class: "table-scroll" },
          h(
            "table",
            { class: "list" },
            h(
              "thead",
              null,
              h(
                "tr",
                null,
                ["Experiment", "Model", "Steps", "Last checkpoint", "State"].map((t) =>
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
      ),
    );
  }

  dispose(): void {}
}
