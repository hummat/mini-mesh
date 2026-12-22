import { fill, h } from "../ui/dom";
import { count } from "../ui/format";
import { LogView } from "./log";
import { Training } from "./training";
import { elapsed, progressBars, stageNotice, stageState, type View, type ViewContext } from "./view";

/** A training that reports its values, or how far one is above its console output; for a dataset, which
 * experiments it holds. */
export class TrainView implements View {
  readonly el = h("div", { class: "view-body" });
  private readonly ctx: ViewContext;
  private state: HTMLElement = this.el;
  private log: LogView | null = null;
  private training: Training | null = null;

  constructor(ctx: ViewContext) {
    this.ctx = ctx;
    if (ctx.work.run && ctx.api && !ctx.work.run.state.train) {
      this.state = h("div", { class: "above-log" });
      this.log = new LogView(ctx, false);
      this.el.append(this.state, this.log.el);
    }
    this.update();
  }

  update(): void {
    const { work } = this.ctx;
    if (work.run?.state.train) {
      if (!this.training) {
        this.log?.dispose();
        this.log = null;
        this.training = new Training(this.ctx);
        fill(this.el, this.training.el);
      }
      return this.training.update();
    }
    const state = stageState(work, "train");
    const status = work.stage("train");
    if (work.run && status && (state === "done" || state === "running")) {
      const done = state === "done";
      return fill(
        this.state,
        h(
          "div",
          { class: "page" },
          h("h2", null, done ? "Training finished" : "Training"),
          done && h("p", null, `It took ${elapsed(status)}. The exported files are under Result.`),
          progressBars(work, "train"),
          h(
            "p",
            { class: "hint" },
            done
              ? "This training reported no curves or images: its trainer has no connection to the viewer. "
              : "No curves or previews so far. They start once the trainer is ready. ",
            "Nerfstudio methods and images with an older sdfstudio have none; the output below shows how far they are.",
          ),
          done && h("button", { type: "button", onclick: () => this.ctx.open("result") }, "Open the result"),
        ),
      );
    }
    const experiments = work.dataset?.experiments ?? [];
    if (!experiments.length)
      return fill(this.state, stageNotice(this.ctx, "train", "No training runs found", this.log === null));
    fill(
      this.state,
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

  key(event: KeyboardEvent): boolean {
    return this.training?.key(event) ?? false;
  }

  recolour(): void {
    this.training?.recolour();
  }

  dispose(): void {
    this.log?.dispose();
    this.training?.dispose();
  }
}
