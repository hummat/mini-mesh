import type { Api, Connection } from "./net/api";
import type { Files } from "./net/files";
import type { Gpu } from "./render/gpu";
import { activeStage, type Stage } from "./state/reduce";
import type { Work } from "./state/work";
import { dialog } from "./ui/dialog";
import { fill, h } from "./ui/dom";
import { duration } from "./ui/format";
import { onThemeChange, toggleTheme } from "./ui/theme";
import { CaptureView } from "./views/capture";
import { CompareView } from "./views/compare";
import { LogView } from "./views/log";
import { PrepView } from "./views/prep";
import { ResultView } from "./views/result";
import { SfmView } from "./views/sfm";
import { TrainView } from "./views/train";
import {
  elapsed,
  notice,
  STATUS_LABEL,
  stageState,
  type View,
  type ViewContext,
  type ViewName,
} from "./views/view";

const ENTRIES: {
  view: ViewName;
  label: string;
  stage: Stage | null;
  make: new (ctx: ViewContext) => View;
}[] = [
  { view: "capture", label: "Capture", stage: "video", make: CaptureView },
  { view: "sfm", label: "SfM", stage: "sfm", make: SfmView },
  { view: "prep", label: "Prep", stage: "process", make: PrepView },
  { view: "train", label: "Train", stage: "train", make: TrainView },
  { view: "result", label: "Result", stage: "export", make: ResultView },
  { view: "compare", label: "Compare", stage: "score", make: CompareView },
  { view: "log", label: "Log", stage: null, make: LogView },
];
const ROLES: Partial<Record<ViewName, string[]>> = {
  capture: ["frames"],
  sfm: ["sfm_model"],
  prep: ["prep"],
  train: ["eval_image", "mesh_snapshot", "splat_snapshot"],
  result: ["mesh", "point_cloud", "splat"],
  compare: ["scores"],
};
const STATE_LABEL = {
  pending: "not started",
  running: "running",
  skipped: "skipped",
  done: "done",
  failed: "failed",
  stopped: "stopped",
};

interface Options {
  work: Work;
  files: Files;
  gpu: Gpu;
  api: Api | null;
  /** The view to open; null follows the run or picks the most telling one. */
  view: ViewName | null;
  /** Buttons at the end of the header. */
  actions?: (work: Work) => (Node | false | null)[];
  /** The user opened a view. */
  opened?: (view: ViewName) => void;
  pickAttempt?: (attempt: number) => void;
  buildPrep?: () => void;
  still?: ViewContext["still"];
}

/** One run or dataset: its stages on the left, the open stage's view in the rest of the window. */
export class Workspace {
  readonly el: HTMLElement;
  private readonly options: Options;
  private readonly ctx: ViewContext;
  private readonly head = h("div", { class: "title" });
  private readonly rail = h("nav", { class: "rail", "aria-label": "Stages" });
  private readonly main = h("main", { class: "view" });
  private readonly foot = h("footer", { class: "status-line" });
  private view: View | null = null;
  private name: ViewName | null = null;
  private following: boolean;
  private connection: Connection = "on";
  private scheduled = 0;
  private readonly clock: number;
  private readonly stopTheme: () => void;

  constructor(options: Options) {
    this.options = options;
    const { work, files, gpu, api, view } = options;
    this.following = view === null;
    this.ctx = {
      work,
      files,
      gpu,
      api,
      selection: { frame: null },
      open: (name) => this.choose(name),
      buildPrep: options.buildPrep,
      still: options.still,
    };
    this.el = h(
      "div",
      { class: "workspace" },
      h("header", { class: "top" }, api && h("a", { href: "#/", class: "back" }, "All runs"), this.head),
      this.rail,
      this.main,
      this.foot,
    );
    gpu.onLost = (message) => this.lost(message);
    this.stopTheme = onThemeChange(() => this.view?.recolour?.());
    this.clock = window.setInterval(() => work.open && this.update(), 1000);
    this.show(view && this.entries.some((e) => e.view === view) ? view : this.preferred());
    this.render();
  }

  /** Open the view that someone typed into the address, if this work has it. */
  visit(name: ViewName): void {
    if (this.entries.some((e) => e.view === name)) this.choose(name);
  }

  /** The run or dataset changed; redraws at most once per frame. */
  update(): void {
    if (this.scheduled) return;
    this.scheduled = requestAnimationFrame(() => {
      this.scheduled = 0;
      if (this.following && this.ctx.work.live) this.show(this.preferred());
      this.render();
      this.view?.update();
    });
  }

  setConnection(connection: Connection): void {
    this.connection = connection;
    this.update();
  }

  key(event: KeyboardEvent): void {
    if (event.ctrlKey || event.metaKey || event.altKey || document.querySelector("dialog[open]")) return;
    const target = event.target as HTMLElement;
    if (target.matches("input:not([type=checkbox]), select, textarea, pre")) return;
    if (event.key === "?") this.shortcuts();
    else if (event.key === "[" || event.key === "]") {
      const entries = this.entries;
      const at = entries.findIndex((e) => e.view === this.name) + (event.key === "]" ? 1 : -1);
      if (entries[at]) this.choose(entries[at].view);
    } else if (!this.view?.key?.(event)) return;
    event.preventDefault();
  }

  dispose(): void {
    cancelAnimationFrame(this.scheduled);
    clearInterval(this.clock);
    this.stopTheme();
    this.view?.dispose();
    this.el.remove();
  }

  /** The views that have something to show, or that the run still has to reach. */
  private get entries() {
    const { work, api } = this.ctx;
    return ENTRIES.filter(({ view, stage }) => {
      if (work.having(...(ROLES[view] ?? [])).length) return true;
      if (view === "train" && work.run?.state.train) return true;
      if (view === "log") return work.run !== null && api !== null;
      if (!api) return false;
      if (work.run) return stage !== "score" || work.run.summary.spec.benchmark !== null;
      if (view === "prep") return work.prep !== null && work.prep.state !== "unavailable";
      return view === "train" && Boolean(work.dataset?.experiments.length);
    });
  }

  private preferred(): ViewName {
    const { work } = this.ctx;
    const entries = this.entries;
    if (work.run && work.run.state.status !== "succeeded") {
      const stage = activeStage(work.run.state);
      const view = entries.find((e) => e.stage === stage)?.view;
      if (view) return view;
    }
    const filled = (view: ViewName) => work.having(...(ROLES[view] ?? [])).length > 0;
    const order: ViewName[] = ["compare", "result", "prep", "sfm", "capture"];
    return order.find(filled) ?? entries[0]?.view ?? "capture";
  }

  private choose(name: ViewName): void {
    this.following = false;
    this.show(name);
    this.options.opened?.(name);
    this.render();
  }

  private show(name: ViewName): void {
    if (name === this.name) return;
    this.view?.dispose();
    this.name = name;
    const entry = ENTRIES.find((e) => e.view === name)!;
    this.view = new entry.make(this.ctx);
    fill(this.main, this.view.el);
  }

  /** The graphics device is gone, and with it whatever the open view had on it. */
  private lost(message: string): void {
    const name = this.name!;
    this.view?.dispose();
    this.view = null;
    const again = h("button", { type: "button", onclick: () => this.reopen(name) }, "Load the view again");
    fill(this.main, notice("failed", "The graphics device stopped", h("p", null, message), again));
  }

  private reopen(name: ViewName): void {
    this.name = null;
    this.show(name);
  }

  private render(): void {
    this.renderHead();
    this.renderRail();
    this.renderFoot();
  }

  private renderHead(): void {
    const { work, api } = this.ctx;
    const { run } = work;
    const status = run?.state.status;
    const pick = this.options.pickAttempt;
    // Rebuilding the header each second would close an open attempt list.
    if (this.head.contains(document.activeElement) && document.activeElement?.matches("select")) return;
    const focused = (document.activeElement as HTMLElement | null)?.dataset.action;
    fill(
      this.head,
      h("h1", { title: run ? run.summary.path : work.dataset?.dataset.path }, work.title),
      run &&
        status &&
        h("span", { class: `status ${status}`, title: run.state.reason ?? undefined }, STATUS_LABEL[status]),
      api &&
        run?.summary.imported &&
        h(
          "span",
          { class: "hint", title: "It can be looked at and exported, but not stopped or resumed from here." },
          "started elsewhere",
        ),
      run && h("span", { class: "num elapsed" }, this.time()),
      run &&
        pick &&
        run.attempts.length > 1 &&
        h(
          "select",
          {
            "aria-label": "Attempt",
            onchange: (e: Event) => pick(Number((e.target as HTMLSelectElement).value)),
          },
          run.attempts.map((a) =>
            h(
              "option",
              { value: a.attempt, selected: a.attempt === run.state.attempt },
              `Attempt ${a.attempt}, ${STATUS_LABEL[a.status]}`,
            ),
          ),
        ),
      h(
        "div",
        { class: "actions" },
        this.options.actions?.(work),
        h("button", { type: "button", "data-action": "details", onclick: () => this.details() }, "Details"),
        h("button", { type: "button", "data-action": "theme", onclick: toggleTheme }, "Theme"),
        !api && h("span", { class: "hint" }, "Offline export"),
      ),
    );
    if (focused) this.head.querySelector<HTMLElement>(`[data-action="${focused}"]`)?.focus();
  }

  private time(): string {
    const { run } = this.ctx.work;
    const attempt = run?.attempts.find((a) => a.attempt === run.state.attempt);
    if (!attempt?.started) return "";
    return duration((attempt.ended ?? (this.ctx.work.open ? Date.now() : attempt.started)) - attempt.started);
  }

  private renderRail(): void {
    const { work } = this.ctx;
    const entries = this.entries;
    this.rail.hidden = entries.length < 2;
    this.el.classList.toggle("solo", entries.length < 2);
    const focused = (document.activeElement as HTMLElement | null)?.dataset.view;
    fill(
      this.rail,
      entries.map(({ view, label, stage }) => {
        const state = stage && stageState(work, stage);
        const status = stage && work.stage(stage);
        const tasks =
          state === "running" ? work.run?.state.progress.filter((p) => p.data.stage === stage) : [];
        const last = tasks?.at(-1)?.data;
        const share = last?.total ? last.done / last.total : null;
        const time =
          status && (state === "running" || state === "done" || state === "failed") ? elapsed(status) : "";
        const detail = state === "running" && share !== null ? `${Math.floor(100 * share)}% · ${time}` : time;
        return h(
          "button",
          {
            type: "button",
            "data-view": view,
            class: state ?? "plain",
            "aria-current": view === this.name ? "page" : undefined,
            onclick: () => this.choose(view),
          },
          h("span", { class: "mark", "aria-hidden": "true" }),
          h("span", null, label),
          h("small", { class: "num" }, detail || (state && state !== "done" ? STATE_LABEL[state] : "")),
          share !== null && h("progress", { max: 1, value: share, "aria-label": `${label} progress` }),
        );
      }),
      work.live &&
        !this.following &&
        h(
          "button",
          {
            type: "button",
            class: "follow",
            onclick: () => {
              this.following = true;
              this.update();
            },
          },
          "Follow the run",
        ),
    );
    if (focused) this.rail.querySelector<HTMLElement>(`[data-view="${focused}"]`)?.focus();
  }

  private renderFoot(): void {
    const { work, api } = this.ctx;
    const last = work.live ? work.run?.state.progress.at(-1)?.data : null;
    const error = work.run?.state.errors.at(-1);
    fill(
      this.foot,
      api && this.connection === "lost" && h("span", { class: "bad" }, "Connection lost, trying again"),
      api &&
        this.connection === "signed out" &&
        h(
          "span",
          { class: "bad" },
          "The viewer was restarted. Open the address it printed in another tab; this page then goes on.",
        ),
      error && h("span", { class: "bad", title: error.message }, `${error.producer}: ${error.message}`),
      work.open && !work.live && h("span", null, work.run?.state.reason),
      last &&
        h(
          "span",
          null,
          `${last.task.replaceAll(/[._]/g, " ")} ${last.done}${last.total ? ` / ${last.total}` : ""} ${last.unit}`,
        ),
      h(
        "button",
        { type: "button", class: "quiet", onclick: () => this.shortcuts() },
        "Keys ",
        h("kbd", null, "?"),
      ),
    );
  }

  private shortcuts(): void {
    const rows: [string, string][] = [
      ["1 … 9", "channel (Result, Compare)"],
      ["← →", "previous and next frame (Capture, SfM, Prep) or step (Train)"],
      ["[ ]", "previous and next stage"],
      ["drag", "turn the view; right button or two fingers move it, wheel zooms"],
      ["click a camera", "choose its frame"],
      ["?", "this list"],
    ];
    dialog(
      "Keys",
      h(
        "table",
        { class: "facts-table" },
        rows.map(([k, v]) => h("tr", null, h("th", { scope: "row" }, h("kbd", null, k)), h("td", null, v))),
      ),
    );
  }

  private details(): void {
    const { run } = this.ctx.work;
    const attempt = run?.attempts.find((a) => a.attempt === run.state.attempt);
    const table = (rows: [string, string][]) =>
      h(
        "table",
        { class: "facts-table" },
        rows.map(([k, v]) => h("tr", null, h("th", { scope: "row" }, k), h("td", null, v))),
      );
    const versions = Object.entries(run?.state.versions ?? {}).filter(
      (v): v is [string, string] => v[1] !== null,
    );
    const abilities = h("div", null, h("p", { class: "hint" }, "Checking…"));
    void this.ctx.gpu.capabilities(this.ctx.still !== undefined).then((rows) => {
      fill(abilities, table(rows.map((r) => [r.feature, r.state === "off" ? `off: ${r.detail}` : r.detail])));
    });
    dialog(
      "Details",
      attempt &&
        h(
          "section",
          null,
          h("h3", null, "Command"),
          h("pre", { class: "command", tabIndex: 0 }, attempt.command),
        ),
      run?.state.reason ? h("p", { class: "problem" }, run.state.reason) : null,
      versions.length > 0 && h("section", null, h("h3", null, "Versions"), table(versions)),
      h("section", null, h("h3", null, "What this browser can show"), abilities),
    );
  }
}
