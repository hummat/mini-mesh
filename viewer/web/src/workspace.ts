import type { Api, Connection } from "./net/api";
import type { Files } from "./net/files";
import type { Gpu } from "./render/gpu";
import { activeStage, type Stage } from "./state/reduce";
import type { Work } from "./state/work";
import { dialog } from "./ui/dialog";
import { fill, h, redraw } from "./ui/dom";
import { duration } from "./ui/format";
import { icon, iconButton } from "./ui/icons";
import type { Command } from "./ui/palette";
import { onThemeChange } from "./ui/theme";
import { topBar } from "./ui/top";
import { CaptureView } from "./views/capture";
import { CompareView } from "./views/compare";
import { LogView } from "./views/log";
import { PrepView } from "./views/prep";
import { ResultView } from "./views/result";
import { SfmView } from "./views/sfm";
import { TrainView } from "./views/train";
import { Training } from "./views/training";
import {
  type DrawerName,
  elapsed,
  factsTable,
  notice,
  progressBars,
  STAGE_LABEL,
  STATUS_LABEL,
  type StageState,
  stageState,
  type View,
  type ViewContext,
  type ViewName,
} from "./views/view";

/** A step: what it is called, and what the card says while it runs and once it is done. */
interface Step {
  view: ViewName;
  stage: Stage;
  label: string;
  doing: string;
  why: string;
  done: string;
  after: string;
  make: (ctx: ViewContext) => View;
}

const STEPS: Step[] = [
  {
    view: "capture",
    stage: "video",
    label: STAGE_LABEL.video,
    doing: "Picking sharp photos",
    why: "The sharpest frames are taken from the video.",
    done: "The photos",
    after: "These photos go into the model.",
    make: (ctx) => new CaptureView(ctx),
  },
  {
    view: "sfm",
    stage: "sfm",
    label: STAGE_LABEL.sfm,
    doing: "Finding the cameras",
    why: "The computer works out where each photo was taken. Every small frame in the scene is one of those places.",
    done: "Cameras found",
    after: "Every small frame is the place of one photo. Click one to see its photo.",
    make: (ctx) => new SfmView(ctx),
  },
  {
    view: "prep",
    stage: "process",
    label: STAGE_LABEL.process,
    doing: "Cutting out the object",
    why: "The object is separated from the table and the room.",
    done: "Ready for training",
    after: "Look at the marked photos. If parts are missing there, the model will miss them too.",
    make: (ctx) => new PrepView(ctx),
  },
  {
    view: "train",
    stage: "train",
    label: STAGE_LABEL.train,
    doing: "Building the shape",
    why: "The model learns to look like the photos. It starts as a lump and gets sharper.",
    done: "Training finished",
    after: "Move the slider to see how the shape grew.",
    make: (ctx) => (ctx.work.run?.state.train ? new Training(ctx) : new TrainView(ctx)),
  },
  {
    view: "result",
    stage: "export",
    label: STAGE_LABEL.export,
    doing: "Saving the model",
    why: "The shape becomes a file that other programs can open.",
    done: "Your model is ready",
    after: "Drag to look at it from all sides.",
    make: (ctx) => new ResultView(ctx),
  },
  {
    view: "compare",
    stage: "score",
    label: STAGE_LABEL.score,
    doing: "Comparing with the exact scan",
    why: "The distance to an exact scan of the object shows where a model is wrong.",
    done: "Side by side",
    after: "Turn one model and all others turn with it.",
    make: (ctx) => new CompareView(ctx),
  },
];
/** The third step for presets without masks, which cut nothing out. */
const WHOLE: Partial<Step> = {
  label: "Data",
  doing: "Preparing the photos",
  why: "The photos and their places are written the way training reads them.",
};
const WHOLE_SCENE = /^(splat|nerf|unmasked)/;
const ROLES: Record<ViewName, string[]> = {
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
const MARKS: Record<string, string> = { done: "check", failed: "x", stopped: "square", skipped: "minus" };
const DRAWERS: Record<DrawerName, { label: string; icon: string }> = {
  photos: { label: "Photos", icon: "images" },
  numbers: { label: "Numbers", icon: "chart-line" },
  files: { label: "Files", icon: "file-box" },
  light: { label: "Light", icon: "sun" },
  picture: { label: "Picture", icon: "aperture" },
  details: { label: "Details", icon: "sliders-horizontal" },
  log: { label: "Log", icon: "terminal" },
};
const PINNED = "mm-pinned";

/** What can be done with the open work; what is missing is not offered. */
export interface Actions {
  /** End the run; `stopping` while that is under way. */
  stop?: () => void;
  stopping?: boolean;
  /** Go on from the last checkpoint. */
  resume?: () => void;
  /** Write a page that opens without the service. */
  share?: () => void;
  /** Open the form with this run's settings. */
  again?: () => void;
}

interface Options {
  work: Work;
  files: Files;
  gpu: Gpu;
  api: Api | null;
  /** The view to open; null follows the run or picks the most telling one. */
  view: ViewName | null;
  asked?: string | null;
  actions?: (work: Work) => Actions;
  /** Said beside the title, such as how an export was made. */
  remark?: string;
  /** The user opened a view. */
  opened?: (view: ViewName) => void;
  pickAttempt?: (attempt: number) => void;
  buildPrep?: () => void;
  still?: ViewContext["still"];
}

/** One run or dataset: the open step's scene in the middle, one card with what happens and what to do next,
 * and everything else in drawers. */
export class Workspace {
  readonly el: HTMLElement;
  private readonly options: Options;
  private readonly ctx: ViewContext;
  private readonly name = h("div", { class: "name" });
  private readonly steps = h("nav", { class: "steps", "aria-label": "Steps" });
  private readonly status = h("div", { class: "run-state" });
  private readonly stage = h("div", { class: "stage" });
  private readonly clear = h("div", { class: "clear" });
  private readonly below = h("div", { class: "below" });
  private readonly tools = h("div", { class: "tools" });
  private readonly camera: HTMLElement;
  private readonly bareButton: HTMLElement;
  private readonly alerts = h("div", { class: "alerts", role: "status" });
  private readonly told = h("div");
  private readonly progress = h("div");
  private readonly task = h("div");
  private readonly choices = h("div", { class: "choices" });
  private readonly next = h("footer", { class: "next" });
  private readonly rail = h("nav", { class: "rail", "aria-label": "Drawers" });
  private readonly drawers = h("div", { class: "drawers" });
  private readonly details = h("section");
  private view: View | null = null;
  private shown: ViewName | null = null;
  private following: boolean;
  private connection: Connection = "on";
  private log: LogView | null = null;
  private frames = new Map<DrawerName, HTMLElement>();
  /** The open drawer that is not pinned, and whether the view opened it rather than the user. */
  private drawer: DrawerName | null = null;
  private automatic = false;
  private readonly pinned = new Set((localStorage.getItem(PINNED) ?? "").split(",") as DrawerName[]);
  private bare = false;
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
      clear: this.clear,
      asked: options.asked ?? null,
      selection: { frame: null },
      open: (name) => this.choose(name),
      ground: (colour) => this.ground(colour),
      reveal: (name) => this.reveal(name),
      changed: () => this.update(),
      buildPrep: options.buildPrep,
      still: options.still,
    };
    this.camera = h(
      "div",
      { class: "camera" },
      iconButton("focus", "Back to the first view", () => this.view?.orbit?.reset()),
      iconButton("minus", "Further away", () => this.view?.orbit?.zoom(1.25), { class: "quiet square step" }),
      iconButton("plus", "Closer", () => this.view?.orbit?.zoom(0.8), { class: "quiet square step" }),
    );
    this.bareButton = iconButton("maximize", "Only the scene (H)", () => this.toggleBare(), {
      "aria-pressed": "false",
    });
    this.el = h(
      "div",
      { class: "workspace" },
      this.stage,
      topBar(
        api !== null,
        this.name,
        this.steps,
        this.status,
        iconButton("keyboard", "Keys (?)", () => this.shortcuts()),
      ),
      h(
        "section",
        { class: "task", "aria-label": "What happens now" },
        h("div", { class: "body" }, this.alerts, this.told, this.progress, this.task, this.choices),
        this.next,
      ),
      this.clear,
      h(
        "div",
        { class: "low" },
        this.below,
        h(
          "div",
          { class: "bar", role: "toolbar", "aria-label": "View" },
          this.tools,
          this.camera,
          this.bareButton,
        ),
      ),
      this.drawers,
      this.rail,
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
      if (this.view?.stale) this.reopen(this.shown!);
      this.view?.update();
      this.render();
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
    else if (event.key === "h") this.toggleBare();
    else if (event.key === "[" || event.key === "]") {
      const { entries } = this;
      const at = entries.findIndex((e) => e.view === this.shown) + (event.key === "]" ? 1 : -1);
      if (entries[at]) this.choose(entries[at].view);
    } else if (!this.view?.key?.(event)) return;
    event.preventDefault();
  }

  dispose(): void {
    cancelAnimationFrame(this.scheduled);
    clearInterval(this.clock);
    this.stopTheme();
    this.view?.dispose();
    this.log?.dispose();
    this.el.remove();
  }

  /** The steps that have something to show, or that the run still has to reach. */
  private get entries(): Step[] {
    const { work, api } = this.ctx;
    return STEPS.filter(({ view }) => {
      if (work.having(...ROLES[view]).length) return true;
      if (view === "train" && work.run?.state.train) return true;
      if (!api) return false;
      if (work.run) return view !== "compare" || work.run.summary.spec.benchmark !== null;
      if (view === "prep") return work.prep !== null && work.prep.state !== "unavailable";
      return view === "train" && Boolean(work.dataset?.experiments.length);
    }).map((step) => (step.view === "prep" && this.whole ? { ...step, ...WHOLE } : step));
  }

  /** Whether nothing is cut out of the photos. */
  private get whole(): boolean {
    const { work } = this.ctx;
    return !work.having("masks").length && WHOLE_SCENE.test(work.run?.summary.spec.preset ?? "");
  }

  private preferred(): ViewName {
    const { work } = this.ctx;
    const { entries } = this;
    const filled = (view: ViewName) => work.having(...ROLES[view]).length > 0;
    if (work.run && work.run.state.status !== "succeeded") {
      const stage = activeStage(work.run.state);
      const view = entries.find((e) => e.stage === stage)?.view;
      // Until the first file is written, the shape from training is the best there is.
      if (view === "result" && work.run.state.train && !filled("result")) return "train";
      if (view) return view;
    }
    const order: ViewName[] = ["compare", "result", "prep", "sfm", "capture"];
    return order.find(filled) ?? entries[0]?.view ?? "capture";
  }

  private choose(name: ViewName): void {
    this.following = false;
    this.show(name);
    this.options.opened?.(name);
    this.render();
  }

  /** Text right on the scene takes the theme that reads on COLOUR. */
  private ground(colour: number[] | null): void {
    this.el.style.background = colour ? `rgb(${colour.join(" ")})` : "";
    if (!colour) delete this.el.dataset.ground;
    else {
      const [r, g, b] = colour;
      this.el.dataset.ground = 0.299 * r + 0.587 * g + 0.114 * b > 120 ? "light" : "dark";
    }
  }

  private show(name: ViewName): void {
    if (name === this.shown) return;
    // The finished model takes the place of the one in training, seen from the same side.
    const goesOn = this.following && this.shown === "train" && name === "result";
    this.ctx.stood = goesOn ? (this.view?.orbit?.stand ?? null) : null;
    this.view?.dispose();
    this.ground(null);
    this.shown = name;
    this.view = STEPS.find((e) => e.view === name)!.make(this.ctx);
    fill(this.stage, this.view.scene);
    fill(this.clear, this.view.over);
    fill(this.below, this.view.below);
    fill(this.tools, this.view.tools);
    fill(this.task, this.view.task);
    // The other drawers hold what the last view put there.
    this.frames = new Map([...this.frames].filter(([key]) => key === "details" || key === "log"));
    if (this.automatic) this.drawer = null;
    this.automatic = false;
    if (!this.available(this.drawer) && this.view.starts) {
      this.drawer = this.view.starts;
      this.automatic = true;
    }
  }

  /** The graphics device is gone, and with it whatever the open view had on it. */
  private lost(message: string): void {
    const name = this.shown!;
    this.view?.dispose();
    this.view = null;
    for (const box of [this.stage, this.below, this.tools, this.task]) fill(box);
    const again = h(
      "button",
      { type: "button", class: "primary", onclick: () => this.reopen(name) },
      "Load the view again",
    );
    fill(this.clear, notice("failed", "The graphics device stopped", h("p", null, message), again));
    this.render();
  }

  private reopen(name: ViewName): void {
    this.shown = null;
    this.show(name);
    this.render();
  }

  private render(): void {
    this.renderTop();
    this.renderSteps();
    this.renderTask();
    this.renderDrawers();
    this.camera.hidden = !this.view?.orbit;
  }

  // ---- top ----

  private renderTop(): void {
    const { work } = this.ctx;
    const { run } = work;
    const status = run?.state.status;
    const attempts = run?.attempts.length ?? 0;
    redraw(this.name, `${work.title}|${run?.state.attempt}|${attempts}`, () => [
      h("h1", { title: run ? run.summary.path : work.dataset?.dataset.path }, work.title),
      attempts > 1 && h("span", { class: "hint" }, `attempt ${run!.state.attempt} of ${attempts}`),
      this.options.remark && h("span", { class: "hint" }, this.options.remark),
    ]);
    redraw(this.status, `${status}|${this.time()}`, () => {
      if (!run || !status) return null;
      return h(
        "span",
        { class: `status ${status}`, title: run.state.reason ?? undefined },
        h("span", null, STATUS_LABEL[status]),
        h("span", { class: "num elapsed" }, this.time()),
      );
    });
  }

  private time(): string {
    const { run } = this.ctx.work;
    const attempt = run?.attempts.find((a) => a.attempt === run.state.attempt);
    if (!attempt?.started) return "";
    return duration((attempt.ended ?? (this.ctx.work.open ? Date.now() : attempt.started)) - attempt.started);
  }

  private renderSteps(): void {
    const { work } = this.ctx;
    const { entries } = this;
    this.steps.hidden = entries.length < 2;
    const focused = (document.activeElement as HTMLElement | null)?.dataset.view;
    // What a dataset without a run has was made by something else.
    const states = entries.map((e) => (work.run ? stageState(work, e.stage) : (this.stateOf(e) ?? "done")));
    redraw(this.steps, JSON.stringify([entries.map((e) => e.label), states, this.shown]), () =>
      entries.map(({ view, label }, i) => {
        const state = states[i];
        const mark = MARKS[state ?? ""];
        return h(
          "button",
          {
            type: "button",
            "data-view": view,
            class: state ?? "plain",
            "aria-current": view === this.shown ? "step" : undefined,
            title: state ? `${label}: ${STATE_LABEL[state]}` : label,
            onclick: () => this.choose(view),
          },
          h("span", { class: "mark", "aria-hidden": "true" }, mark ? icon(mark) : i + 1),
          h("span", { class: "text" }, label),
        );
      }),
    );
    if (focused) this.steps.querySelector<HTMLElement>(`[data-view="${focused}"]`)?.focus();
  }

  // ---- the card ----

  private renderTask(): void {
    const { work, api } = this.ctx;
    const step = this.entries.find((e) => e.view === this.shown) ?? STEPS.find((e) => e.view === this.shown)!;
    const state = this.stateOf(step);
    const error = work.run?.state.errors.at(-1);
    redraw(this.alerts, `${this.connection}|${error?.message}`, () => [
      api && this.connection === "lost" && h("p", { class: "bad" }, "Connection lost, trying again."),
      api &&
        this.connection === "signed out" &&
        h(
          "p",
          { class: "bad" },
          "The viewer was restarted. Open the address it printed in another tab; this page then goes on.",
        ),
      error && h("p", { class: "bad" }, `${error.producer}: ${error.message}`),
    ]);
    const status = work.stage(step.stage);
    redraw(this.told, [step.view, step.label, state, status?.reason, work.run?.state.status].join("|"), () =>
      this.tell(step, state),
    );
    const saving = step.view === "train" && work.live && stageState(work, "export") === "running";
    fill(
      this.progress,
      (saving || state === "running") && progressBars(work, saving ? "export" : step.stage),
    );
    this.renderChoices(step, state);
    this.renderNext(step, state);
  }

  /** Whether the run failed before its first step. */
  private get unstarted(): boolean {
    const { run } = this.ctx.work;
    return run?.state.status === "failed" && run.state.stages.every((s) => s.state === "pending");
  }

  /** How the open step stands; the check of a dataset's photos, which no run makes, counts as one. */
  private stateOf({ view, stage }: Step): StageState {
    const { work } = this.ctx;
    if (this.unstarted) return "failed";
    if (work.run || view !== "prep" || !work.prep) return stageState(work, stage);
    const { state } = work.prep;
    return state === "failed" ? "failed" : state === "ready" ? null : "running";
  }

  /** What the open step is about, in words. */
  private tell(step: Step, state: StageState): (Node | false | null)[] {
    const { work } = this.ctx;
    const status = work.stage(step.stage);
    const reason = status?.reason ?? work.run?.state.reason ?? work.prep?.problem ?? "";
    const line = (kind: string, image: string, text: string) =>
      h("p", { class: `line ${kind}` }, icon(image), text);
    const title = (text: string) => h("h2", null, text);
    switch (state) {
      case "pending":
        return [
          title(step.label),
          h("p", null, work.live ? `This step comes later. ${step.why}` : "The run ended before this step."),
        ];
      case "running":
        if (!work.run)
          return [title("Checking the photos"), h("p", null, "This looks for photos with a wrong cut-out.")];
        return [title(step.doing), h("p", null, step.why)];
      case "stopped":
        return [
          line("", "square", "Stopped"),
          title(`${step.doing} was stopped`),
          reason !== "" && h("p", null, reason),
        ];
      case "failed":
        return [
          line("bad", "circle-alert", this.unstarted ? "The run failed" : "This step failed"),
          title(this.unstarted ? "The run did not start" : `${step.doing} did not work`),
          h("p", { class: "problem", role: "alert" }, reason || "The log has the details."),
        ];
      case "skipped":
        return [
          title(step.done),
          h("p", null, `This run skipped the step and used what was there. ${step.after}`),
        ];
      default:
        return [
          status && line("good", "check", `Done in ${elapsed(status)}`),
          title(step.done),
          h("p", null, step.after),
        ];
    }
  }

  private renderChoices(step: Step, state: StageState): void {
    const { work, api } = this.ctx;
    const { share, again } = this.options.actions?.(work) ?? {};
    const log = api !== null && work.run !== null && (state === "failed" || state === "stopped");
    const picture = step.view === "result" && this.available("picture");
    const files = step.view === "result" && this.available("files");
    const closing = !work.live && (step.view === "compare" || files || !work.having(...ROLES.result).length);
    redraw(this.choices, [log, picture, files, closing].join(), () => {
      const choice = (image: string, text: string, onclick: () => void, action?: string) =>
        h("button", { type: "button", "data-action": action, onclick }, icon(image), text);
      return [
        log && choice("terminal", "Read the log", () => this.reveal("log")),
        picture && choice("aperture", "Take a picture", () => this.reveal("picture")),
        files && choice("file-box", "Other files", () => this.reveal("files")),
        files && again && choice("refresh-cw", "Run again with changes", again),
        share && closing && choice("share-2", "Share as a web page", share, "export"),
      ];
    });
  }

  private renderNext(step: Step, state: StageState): void {
    const { work, api } = this.ctx;
    const { stop, stopping, resume, again } = this.options.actions?.(work) ?? {};
    const elsewhere = api !== null && work.run?.summary.imported === true;
    const back = work.live && !this.following && state !== "running";
    const result = !work.live && step.view !== "result" && work.having(...ROLES.result).length > 0;
    const own = this.view?.next?.children.length ? this.view.next : null;
    const retry = state === "failed" || state === "stopped" ? again : undefined;
    const key = [work.live, back, stop, stopping, resume, retry, result, elsewhere].map(Boolean);
    redraw(this.next, `${key}|${own ? step.view : ""}`, () => {
      const button = (
        text: string,
        image: string,
        onclick: () => void,
        props: Record<string, unknown> = {},
      ) => h("button", { type: "button", onclick, ...props }, icon(image), text);
      return [
        elsewhere &&
          h(
            "p",
            { class: "hint" },
            "This run was started outside the viewer. You can look at it and share it, but not stop it or go on with it here.",
          ),
        work.live &&
          !elsewhere &&
          h("p", { class: "hint" }, "Nothing to do here. You can close this page, the run goes on."),
        back && button("Back to what runs now", "play", () => this.follow(), { class: "primary" }),
        stop &&
          button(stopping ? "Stopping…" : "Stop the run", "square", stop, {
            "data-action": "stop",
            disabled: stopping,
          }),
        resume &&
          button("Go on with training", "play", resume, { "data-action": "resume", class: "primary" }),
        retry &&
          button("Run again with changes", "refresh-cw", retry, { class: resume || result ? "" : "primary" }),
        result &&
          button("Open the model", "box", () => this.choose("result"), { class: resume ? "" : "primary" }),
        own,
      ];
    });
    this.next.hidden = !this.next.children.length;
  }

  private follow(): void {
    this.following = true;
    this.update();
  }

  // ---- drawers ----

  private available(name: DrawerName | null): boolean {
    if (name === null) return false;
    if (name === "details") return true;
    if (name === "log") return this.ctx.api !== null && this.ctx.work.run !== null;
    const el = this.view?.drawers?.[name];
    return el !== undefined && !el.hidden;
  }

  private reveal(name: DrawerName): void {
    if (!this.pinned.has(name)) this.drawer = name;
    this.automatic = false;
    this.toggleBare(false);
    this.renderDrawers();
    // On a narrow screen the drawers follow below the card.
    if (getComputedStyle(this.stage).position === "relative")
      this.frames.get(name)?.scrollIntoView({ block: "start" });
  }

  private shut(name: DrawerName): void {
    this.pin(name, false);
    if (this.drawer === name) this.drawer = null;
    this.renderDrawers();
    this.rail.querySelector<HTMLElement>(`[data-drawer=${name}]`)?.focus();
  }

  private pin(name: DrawerName, on: boolean): void {
    if (on === this.pinned.has(name)) return;
    if (on) this.pinned.add(name);
    else this.pinned.delete(name);
    this.drawer = on ? null : name;
    localStorage.setItem(PINNED, [...this.pinned].filter(Boolean).join());
  }

  private renderDrawers(): void {
    const names = (Object.keys(DRAWERS) as DrawerName[]).filter((name) => this.available(name));
    const open = names.filter((name) => name === this.drawer || this.pinned.has(name));
    const focused = (document.activeElement as HTMLElement | null)?.dataset.drawer;
    redraw(this.rail, `${names}|${open}`, () =>
      names.map((name) =>
        h(
          "button",
          {
            type: "button",
            "data-drawer": name,
            "aria-pressed": String(open.includes(name)),
            onclick: () => (open.includes(name) ? this.shut(name) : this.reveal(name)),
          },
          icon(DRAWERS[name].icon),
          h("span", null, DRAWERS[name].label),
        ),
      ),
    );
    if (focused) this.rail.querySelector<HTMLElement>(`[data-drawer=${focused}]`)?.focus();
    if (this.log && !open.includes("log")) {
      this.log.dispose();
      this.log = null;
      this.frames.delete("log");
    }
    if (open.includes("details")) this.renderDetails();
    const frames = open.map((name) => this.frame(name));
    const { children } = this.drawers;
    if (frames.length !== children.length || frames.some((el, i) => el !== children[i]))
      this.drawers.replaceChildren(...frames);
    open.forEach((name, i) => {
      frames[i].querySelector("[data-pin]")!.setAttribute("aria-pressed", String(this.pinned.has(name)));
    });
  }

  private frame(name: DrawerName): HTMLElement {
    const known = this.frames.get(name);
    if (known) return known;
    const { label } = DRAWERS[name];
    if (name === "log") this.log = new LogView(this.ctx);
    const own: Partial<Record<DrawerName, HTMLElement>> = { details: this.details, log: this.log?.el };
    const pin = () => {
      this.pin(name, !this.pinned.has(name));
      this.renderDrawers();
    };
    const el = h(
      "aside",
      { class: `drawer ${name}-drawer`, "aria-label": label },
      h(
        "header",
        null,
        h("h2", null, label),
        iconButton("pin", "Keep open", pin, { "data-pin": "" }),
        iconButton("x", `Close ${label}`, () => this.shut(name)),
      ),
      h("div", { class: "body" }, own[name] ?? this.view?.drawers?.[name]),
    );
    this.frames.set(name, el);
    return el;
  }

  /** How this was made: the attempt, its command and versions, and what the browser can show. */
  private renderDetails(): void {
    const { run } = this.ctx.work;
    const pick = this.options.pickAttempt;
    const attempt = run?.attempts.find((a) => a.attempt === run.state.attempt);
    const versions = Object.entries(run?.state.versions ?? {}).filter(
      (v): v is [string, string] => v[1] !== null,
    );
    const key = JSON.stringify([
      run?.attempts.map((a) => [a.attempt, a.status]),
      run?.state.attempt,
      versions,
    ]);
    redraw(this.details, key, () => {
      const abilities = h("div", null, h("p", { class: "hint" }, "Checking…"));
      void this.ctx.gpu.capabilities(this.ctx.still !== undefined).then((rows) => {
        fill(
          abilities,
          factsTable(rows.map((r) => [r.feature, r.state === "off" ? `off: ${r.detail}` : r.detail])),
        );
      });
      const preset = run?.summary.spec.preset;
      return [
        run &&
          pick &&
          run.attempts.length > 1 &&
          h(
            "label",
            { class: "field" },
            h("span", null, "Attempt"),
            h(
              "select",
              { onchange: (e: Event) => pick(Number((e.target as HTMLSelectElement).value)) },
              run.attempts.map((a) =>
                h(
                  "option",
                  { value: a.attempt, selected: a.attempt === run.state.attempt },
                  `${a.attempt}, ${STATUS_LABEL[a.status]}`,
                ),
              ),
            ),
          ),
        preset ? h("p", null, "Started from the preset ", h("b", null, preset), ".") : null,
        attempt && [
          h("h3", null, "Command"),
          h("pre", { class: "command", tabIndex: 0, "aria-label": "Command" }, attempt.command),
        ],
        versions.length > 0 && [h("h3", null, "Versions"), factsTable(versions)],
        h("h3", null, "What this browser can show"),
        abilities,
      ].flat();
    });
  }

  // ---- keys ----

  /** What the search over everything finds here. */
  commands(): Command[] {
    const { stop, resume, share, again } = this.options.actions?.(this.ctx.work) ?? {};
    const action = (label: string, run: (() => void) | undefined, hint?: string) =>
      run ? [{ label, hint, run }] : [];
    return [
      ...this.entries.map(({ view, label }) => ({ label, hint: "step", run: () => this.choose(view) })),
      ...(Object.keys(DRAWERS) as DrawerName[])
        .filter((name) => this.available(name))
        .map((name) => ({ label: DRAWERS[name].label, hint: "drawer", run: () => this.reveal(name) })),
      ...(this.view?.commands?.() ?? []),
      ...action("Stop the run", stop),
      ...action("Go on with training", resume),
      ...action("Share as a web page", share),
      ...action("Run again with changes", again),
      ...action("Only the scene", () => this.toggleBare(), "H"),
      ...action("Keys", () => this.shortcuts(), "?"),
    ];
  }

  private toggleBare(on = !this.bare): void {
    this.bare = on;
    this.el.classList.toggle("alone", on);
    this.bareButton.setAttribute("aria-pressed", String(on));
  }

  private shortcuts(): void {
    const rows: [string, string][] = [
      ["1 … 9", "what the model shows: lit, base colour and so on"],
      ["← →", "previous and next photo, or training step"],
      ["[ ]", "previous and next step"],
      ["H", "only the scene, or everything"],
      ["drag", "turn the view; right button or two fingers move it, wheel zooms"],
      ["click a camera", "choose its photo"],
      ["Ctrl K", "search settings and actions"],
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
}
