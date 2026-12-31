import type { Api, Connection } from "./net/api";
import type { Files } from "./net/files";
import type { Artifact } from "./protocol.gen";
import type { Gpu } from "./render/gpu";
import type { Page } from "./shell";
import { Photos } from "./state/photos";
import { activeStage, type Stage } from "./state/reduce";
import { OUTDATED, type Work } from "./state/work";
import { fill, h, redraw } from "./ui/dom";
import { bytes, count, duration } from "./ui/format";
import type { Form } from "./ui/forms";
import { Gizmo } from "./ui/gizmo";
import { formLabel, icon, iconButton, textButton } from "./ui/icons";
import { item, menu } from "./ui/menu";
import type { Command } from "./ui/palette";
import { type Section, section } from "./ui/section";
import { onThemeChange } from "./ui/theme";
import { term } from "./ui/tip";
import { CaptureView } from "./views/capture";
import { CompareView } from "./views/compare";
import { settingText } from "./views/library";
import { LogView } from "./views/log";
import { PrepView } from "./views/prep";
import { ResultView } from "./views/result";
import { SfmView } from "./views/sfm";
import { Strip } from "./views/strip";
import { SILENT, TrainView } from "./views/train";
import { Training } from "./views/training";
import {
  elapsed,
  factsTable,
  notice,
  progressBars,
  progressOf,
  type SectionName,
  STAGE_LABEL,
  STATUS_LABEL,
  type StageState,
  stageState,
  taskName,
  unitName,
  type View,
  type ViewContext,
  type ViewName,
} from "./views/view";

/** A step: what it is called, and what the details say while it runs. */
interface Step {
  view: ViewName;
  stage: Stage;
  label: string;
  doing: string;
  make: (ctx: ViewContext) => View;
}

const STEPS: Step[] = [
  {
    view: "capture",
    stage: "video",
    label: STAGE_LABEL.video,
    doing: "Taking photos from the video",
    make: (ctx) => new CaptureView(ctx),
  },
  {
    view: "sfm",
    stage: "sfm",
    label: STAGE_LABEL.sfm,
    doing: "Finding the cameras",
    make: (ctx) => new SfmView(ctx),
  },
  {
    view: "prep",
    stage: "process",
    label: STAGE_LABEL.process,
    doing: "Masking the object",
    make: (ctx) => new PrepView(ctx),
  },
  {
    view: "train",
    stage: "train",
    label: STAGE_LABEL.train,
    doing: "Training the shape",
    make: (ctx) => (ctx.work.run?.state.train ? new Training(ctx) : new TrainView(ctx)),
  },
  {
    view: "result",
    stage: "export",
    label: STAGE_LABEL.export,
    doing: "Extracting the model",
    make: (ctx) => new ResultView(ctx),
  },
  {
    view: "compare",
    stage: "score",
    label: STAGE_LABEL.score,
    doing: "Comparing with the exact mesh",
    make: (ctx) => new CompareView(ctx),
  },
];
/** The third step for presets without masks. */
const WHOLE: Partial<Step> = { label: "Data", doing: "Preparing the photos" };
const WHOLE_SCENE = /^(splat|unmasked)/;
const ROLES: Record<ViewName, string[]> = {
  capture: ["frames"],
  sfm: ["sfm_model"],
  prep: ["prep"],
  train: ["eval_image", "mesh_snapshot", "splat_snapshot"],
  result: ["mesh", "point_cloud", "splat", "video"],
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
const MARKS: Record<string, string> = {
  pending: "circle-dashed",
  done: "check",
  failed: "circle-alert",
  stopped: "square",
  skipped: "minus",
};
const SECTIONS: Record<SectionName, { title: string; open?: boolean }> = {
  photo: { title: "Photo" },
  check: { title: "To check" },
  numbers: { title: "Numbers" },
  facts: { title: "Facts" },
  light: { title: "Light" },
  files: { title: "Files" },
  picture: { title: "Picture", open: false },
  layers: { title: "Colours", open: false },
};

/** What the same capture was made into, and where that opens. */
export interface Version {
  form: Form;
  href: string;
  open: boolean;
}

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
  /** Other results to put beside this one. */
  others?: () => { name: string; href: string }[];
  /** What this capture was made into, the open result among it. */
  versions?: () => Version[];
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
  /** The user opened a view, or with null follows the run again. */
  opened?: (view: ViewName | null) => void;
  pickAttempt?: (attempt: number) => void;
  buildPrep?: () => void;
  still?: ViewContext["still"];
  first?: ViewContext["first"];
  /** Where the camera stood in another result of the same scan. */
  stood?: ViewContext["stood"];
  /** What the status bar says when this work is at rest. */
  around?: HTMLElement;
  /** The frame around the page. */
  shell: { refresh: () => void; showDetails: () => void; showLog: (on: boolean) => void };
}

/** One run or dataset: its newest state in the viewport, the steps that led there, and what is known about them. */
export class Workspace implements Page {
  private readonly options: Options;
  private readonly ctx: ViewContext;
  private readonly photos: Photos;
  private readonly film: Strip;
  readonly name = h("div", { class: "name" });
  private readonly row = h("nav", { class: "steps", "aria-label": "Steps" });
  private readonly pick = h("div", { class: "steps-menu" });
  readonly middle = h("div", null, this.row, this.pick);
  readonly main = h("div", { class: "main" });
  private readonly versions = h("div");
  readonly banner = h("div");
  readonly tools = h("div", { class: "tools", role: "toolbar", "aria-label": "View" });
  readonly stage = h("div", { class: "stage" });
  readonly strip = h("div", { class: "strip" });
  readonly details = h("div");
  readonly now = h("div", { class: "now" });
  readonly keys: Page["keys"] = [
    ["1 … 9", "Lit, colour and the other surfaces"],
    ["← →", "Previous and next photo or snapshot"],
    ["[ ]", "Previous and next step"],
    ["Esc", "Back to the running step"],
    ["+ -", "Closer, further away"],
    [".", "Back to the first view"],
    ["V", "Look from where the photo was taken"],
    ["Z", "Fill the view with the object"],
  ];
  private readonly corner = h("div", { class: "lay label" });
  private readonly dot = h("span", { class: "dot running" });
  private readonly layers = h("div", { class: "lay layers" });
  private readonly gizmo = new Gizmo();
  private readonly camera: HTMLElement;
  private readonly note = h("div", { class: "lay note" });
  private readonly going = h("span");
  private readonly told = h("div");
  private readonly progress = h("div");
  private readonly choices = h("div", { class: "buttons" });
  private readonly task = h("div");
  private readonly step: Section;
  private readonly parts = h("div");
  private readonly used = h("div");
  private readonly made = h("div");
  private frames = new Map<SectionName, Section>();
  private view: View | null = null;
  private shown: ViewName | null = null;
  /** What the last view showed, until the open one has something to show. */
  private last: HTMLElement | null = null;
  private following: boolean;
  private connection: Connection = "on";
  private scheduled = 0;
  private readonly clock: number;
  private readonly stopTheme: () => void;

  constructor(options: Options) {
    this.options = options;
    const { work, files, gpu, api, view } = options;
    this.following = view === null;
    this.photos = new Photos(work, files, () => this.update());
    this.film = new Strip(this.photos, (frame) => this.ctx.pick(frame));
    this.strip.append(this.film.el);
    this.ctx = {
      work,
      files,
      photos: this.photos,
      gpu,
      api,
      asked: options.asked ?? null,
      selection: { frame: null },
      stood: options.stood ?? null,
      open: (name) => this.choose(name),
      pick: (frame) => {
        this.ctx.selection.frame = frame;
        this.view?.update();
        this.film.update(this.view?.photo ?? frame);
      },
      reveal: (name) => this.reveal(name),
      changed: () => this.update(),
      ready: () => this.uncover(),
      buildPrep: options.buildPrep,
      still: options.still,
      first: options.first,
    };
    this.camera = h(
      "div",
      { class: "lay camera" },
      iconButton("plus", "Closer", () => this.view?.orbit?.zoom(0.8), {
        class: "quiet square step",
        key: "+",
      }),
      iconButton("minus", "Further away", () => this.view?.orbit?.zoom(1.25), {
        class: "quiet square step",
        key: "-",
      }),
      iconButton("focus", "Back to the first view", () => this.view?.orbit?.reset(), { key: "." }),
    );
    this.step = section("step", "", [this.told, this.progress, this.task, this.choices]);
    this.details.append(
      this.step.el,
      this.parts,
      ...(work.run ? [section("used", "Settings used", this.used, false).el] : []),
      section("made", work.run ? "This run" : "This browser", this.made, false).el,
    );
    gpu.onLost = (message) => this.lost(message);
    this.stopTheme = onThemeChange(() => this.view?.recolour?.());
    this.clock = window.setInterval(() => work.open && this.update(), 1000);
    this.photos.update();
    // Whoever looks at the step that runs wants to see how it goes on.
    if (view !== null && view === this.active?.view) this.following = true;
    this.show(view && !this.following && this.entries.some((e) => e.view === view) ? view : this.preferred());
    this.render();
  }

  get work(): Work {
    return this.ctx.work;
  }

  /** Where the camera is, in a frame that every result of the same scan knows; null when nothing connects them. */
  standing(): ViewContext["stood"] {
    const { orbit, basis } = this.view ?? {};
    const stood = orbit && basis ? { stand: orbit.stand, basis } : this.ctx.stood;
    if (!stood) return null;
    for (const frame of ["sfm/final", "data"]) {
      const matrix = this.ctx.work.toDisplay(frame);
      if (matrix) return { stand: stood.stand, basis: { frame, matrix } };
    }
    return null;
  }

  /** What the programs write, for a run of this service. */
  get log(): Page["log"] {
    return this.ctx.api && this.ctx.work.run ? () => new LogView(this.ctx) : undefined;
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
      this.photos.update();
      if (this.shown === this.active?.view) this.following = true;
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

  key(event: KeyboardEvent): boolean {
    const { orbit } = this.view ?? {};
    if (event.key === "[" || event.key === "]") {
      const { entries } = this;
      const at = entries.findIndex((e) => e.view === this.current.view) + (event.key === "]" ? 1 : -1);
      if (entries[at]) this.choose(entries[at].view);
    } else if (event.key === "Escape" && this.ctx.work.live && !this.following) this.follow();
    else if ((event.key === "+" || event.key === "-") && orbit) orbit.zoom(event.key === "+" ? 0.8 : 1.25);
    else if (event.key === "." && orbit) orbit.reset();
    else return this.view?.key?.(event) ?? false;
    return true;
  }

  dispose(): void {
    cancelAnimationFrame(this.scheduled);
    clearInterval(this.clock);
    this.stopTheme();
    this.gizmo.follow(null);
    this.view?.dispose();
  }

  /** The steps that have something to show, or that the run still has to reach. */
  private get entries(): Step[] {
    const { work, api } = this.ctx;
    return STEPS.filter(({ view }) => {
      if (this.filled(view) || (view === "train" && work.run?.state.train)) return true;
      if (!api) return false;
      if (work.run) return view !== "compare" || work.run.summary.spec.benchmark !== null;
      if (view === "prep") return work.prep !== null && work.prep.state !== "unavailable";
      return view === "train" && Boolean(work.dataset?.experiments.length);
    }).map((step) => (step.view === "prep" && this.whole ? { ...step, ...WHOLE } : step));
  }

  /** Whether the step has something to look at. */
  private filled(view: ViewName): boolean {
    const { work } = this.ctx;
    const training = view === "train" && work.live && work.run?.state.train;
    return Boolean(training) || work.having(...ROLES[view]).length > 0;
  }

  /** Whether no photo has a mask. */
  private get whole(): boolean {
    const { work } = this.ctx;
    return !work.having("masks").length && WHOLE_SCENE.test(work.run?.summary.spec.preset ?? "");
  }

  /** The step that runs now, or where the run ended. */
  private get active(): Step | undefined {
    const { run } = this.ctx.work;
    const stage = run && activeStage(run.state);
    return this.entries.find((e) => e.stage === stage);
  }

  /** The newest state there is: a step that has made nothing yet leaves the one before it in view. */
  private preferred(): ViewName {
    const { work } = this.ctx;
    const { entries, active } = this;
    if (work.run && work.run.state.status !== "succeeded" && active) {
      const until = entries.slice(0, entries.indexOf(active) + 1);
      return until.findLast((e) => this.filled(e.view))?.view ?? active.view;
    }
    const order: ViewName[] = ["compare", "result", "prep", "sfm", "capture"];
    return order.find((view) => this.filled(view)) ?? entries[0]?.view ?? "capture";
  }

  /** The step that the page is about: the open one, or the running one while nothing else was chosen. */
  private get current(): Step {
    const { active, entries } = this;
    if (this.following && this.ctx.work.live && active) return active;
    return entries.find((e) => e.view === this.shown) ?? STEPS.find((e) => e.view === this.shown)!;
  }

  private choose(name: ViewName): void {
    if (this.ctx.work.live && name === this.active?.view) return this.follow();
    this.following = false;
    this.show(name);
    this.options.opened?.(name);
    this.render();
  }

  private follow(): void {
    this.following = true;
    this.ctx.selection.frame = null;
    this.options.opened?.(null);
    this.update();
  }

  private show(name: ViewName): void {
    if (name === this.shown) return;
    this.leave();
    this.shown = name;
    const view = STEPS.find((e) => e.view === name)!.make(this.ctx);
    this.view = view;
    fill(
      this.stage,
      view.scene,
      this.last,
      view.over,
      this.corner,
      this.layers,
      this.gizmo.el,
      this.camera,
      this.note,
    );
    fill(this.corner, this.dot, view.label);
    fill(this.note, this.going, view.note);
    fill(this.tools, this.versions, view.tools);
    fill(this.task, view.task);
    this.film.offer(view.below ?? null);
    this.frames = new Map(
      (Object.keys(SECTIONS) as SectionName[]).flatMap((key) => {
        const el = view.sections?.[key];
        const { title, open } = SECTIONS[key];
        return el ? [[key, section(key, title, el, open)] as const] : [];
      }),
    );
    fill(
      this.parts,
      [...this.frames.values()].map((s) => s.el),
    );
  }

  /** Close the open view. Its camera and its last picture stay for the next. */
  private leave(): void {
    const { view } = this;
    if (!view) return;
    const { orbit, basis } = view;
    if (orbit && basis) this.ctx.stood = { stand: orbit.stand, basis };
    if (orbit && !this.last && orbit.canvas.isConnected) {
      const [inner, outer] = [orbit.canvas, this.stage].map((el) => el.getBoundingClientRect());
      this.last = orbit.picture();
      this.last.style.cssText = `position:absolute;left:${inner.x - outer.x}px;top:${inner.y - outer.y}px;width:${inner.width}px;height:${inner.height}px`;
    }
    view.dispose();
    this.view = null;
  }

  private uncover(): void {
    const { last } = this;
    if (!last) return;
    this.last = null;
    // The new view draws in the next frame.
    requestAnimationFrame(() => requestAnimationFrame(() => last.remove()));
  }

  /** The graphics device is gone, and with it whatever the open view had on it. */
  private lost(message: string): void {
    const name = this.shown!;
    this.gizmo.follow(null);
    this.view?.dispose();
    this.view = null;
    this.last = null;
    for (const box of [this.tools, this.task, this.parts]) fill(box);
    this.frames.clear();
    fill(
      this.stage,
      h(
        "div",
        { class: "cover" },
        notice(
          "failed",
          "The graphics device stopped",
          h("p", null, message),
          textButton(null, "Load the view again", () => this.reopen(name), { class: "primary" }),
        ),
      ),
    );
    this.render();
  }

  private reopen(name: ViewName): void {
    this.shown = null;
    this.show(name);
    this.render();
  }

  private reveal(name: SectionName): void {
    const part = this.frames.get(name);
    if (!part) return;
    this.options.shell.showDetails();
    part.el.open = true;
    part.el.scrollIntoView({ block: "nearest" });
  }

  // ---- bars ----

  private render(): void {
    this.renderName();
    this.renderVersions();
    this.renderSteps();
    this.renderMain();
    this.renderBanner();
    this.renderStage();
    this.renderStep();
    this.renderParts();
    this.renderUsed();
    this.renderMade();
    this.renderNow();
    this.film.update(this.view?.photo ?? null);
    if (this.strip.hidden !== this.film.el.hidden) {
      this.strip.hidden = this.film.el.hidden;
      this.options.shell.refresh();
    }
  }

  private renderName(): void {
    const { work, api } = this.ctx;
    const { run } = work;
    const attempts = run?.attempts.length ?? 0;
    const { share, again } = this.options.actions?.(work) ?? {};
    const state = `${work.title}|${run?.state.attempt}|${attempts}|${[share, again].map(Boolean)}`;
    redraw(this.name, state, () => [
      h("h1", { title: run ? run.summary.path : work.dataset?.dataset.path }, work.title),
      api &&
        menu(
          "",
          "chevron-down",
          () => [
            again && item("Run again with changes", again, { icon: "rotate-cw" }),
            share && item("Share as a web page", share, { icon: "share-2" }),
            h("a", { href: "#/" }, icon("layout-grid"), "All scans"),
          ],
          "More about this scan",
        ).el,
      attempts > 1 && h("span", { class: "hint wide" }, `attempt ${run!.state.attempt} of ${attempts}`),
      this.options.remark && h("span", { class: "hint" }, this.options.remark),
    ]);
  }

  /** What the open result is, and the other forms of the same capture. */
  private renderVersions(): void {
    const all = (this.shown === "result" && this.options.actions?.(this.ctx.work).versions?.()) || [];
    redraw(this.versions, JSON.stringify(all), () => {
      if (all.length < 2) return all.map(({ form }) => h("span", { class: "form" }, formLabel(form)));
      return h(
        "nav",
        { class: "segmented", "aria-label": "Versions of this scan" },
        all.map(({ form, href, open }) =>
          h("a", { href, "aria-current": open ? "page" : undefined }, formLabel(form)),
        ),
      );
    });
  }

  /** How long the open attempt took, or takes so far. */
  private time(): string {
    const { run } = this.ctx.work;
    const attempt = run?.attempts.find((a) => a.attempt === run.state.attempt);
    if (!attempt?.started) return "";
    return duration((attempt.ended ?? (this.ctx.work.open ? Date.now() : attempt.started)) - attempt.started);
  }

  private renderSteps(): void {
    const { work } = this.ctx;
    const { entries, current } = this;
    this.middle.hidden = entries.length < 2;
    const focused = (document.activeElement as HTMLElement | null)?.dataset.view;
    // What a dataset without a run has was made by something else.
    const states = entries.map((e) => (work.run ? stageState(work, e.stage) : (this.stateOf(e) ?? "done")));
    const mark = (state: StageState) =>
      state === "running" ? h("span", { class: "ring", "aria-hidden": "true" }) : state && icon(MARKS[state]);
    const drawn = JSON.stringify([entries.map((e) => e.label), states, current.view]);
    redraw(this.row, drawn, () =>
      entries.map(({ view, label }, i) => {
        const state = states[i];
        return h(
          "button",
          {
            type: "button",
            "data-view": view,
            class: state ?? "plain",
            "aria-current": view === current.view ? "step" : undefined,
            "data-tip": state ? `${label}: ${STATE_LABEL[state]}` : label,
            onclick: () => this.choose(view),
          },
          mark(state),
          h("span", { class: "text" }, label),
        );
      }),
    );
    if (focused) this.row.querySelector<HTMLElement>(`[data-view="${focused}"]`)?.focus();
    redraw(this.pick, drawn, () => {
      const list = menu(current.label, null, () =>
        entries.map(({ view, label }, i) => {
          const choice = item(label, () => this.choose(view), { on: view === current.view });
          choice.prepend(mark(states[i]) || "");
          return choice;
        }),
      );
      const at = entries.findIndex((e) => e.view === current.view);
      list.el.firstElementChild!.prepend(mark(states[at] ?? null) || "");
      return list.el;
    });
    const share = String(this.share ?? 0.25);
    for (const ring of this.middle.querySelectorAll<HTMLElement>(".ring"))
      ring.style.setProperty("--share", share);
  }

  /** How far the running step is, 0 to 1, or null when it does not say. */
  private get share(): number | null {
    const { active } = this;
    const progress = active && progressOf(this.ctx.work, active.stage);
    return progress?.total ? Math.min(1, progress.done / progress.total) : null;
  }

  /** The one thing to do next. */
  private renderMain(): void {
    const { work, api, files } = this.ctx;
    const { resume, share, again } = this.options.actions?.(work) ?? {};
    const results = work.live ? [] : work.having(...ROLES.result).filter((a) => a.status === "ok");
    const back = work.live && !this.following;
    const state = [back, resume, share, again].map(Boolean);
    const shown = results.map((a) => `${a.id}:${a.rev}:${a.meta.outdated}`);
    redraw(this.main, `${state}|${work.live}|${shown}`, () => {
      if (back)
        return textButton("arrow-right", "Back to live", () => this.follow(), {
          class: "primary",
          key: "Esc",
        });
      if (work.live || !api) return null;
      if (!results.length && resume)
        return textButton("play", "Resume training", resume, { class: "primary", "data-action": "resume" });
      if (!results.length && work.run && again)
        return textButton("rotate-cw", "Run again with changes", again, { class: "primary" });
      if (!results.length) return share ? textButton("share-2", "Share", share) : null;
      const list = menu("Export", "download", () => {
        const open = (this.view as { file?: Artifact | null } | null)?.file;
        const first = (a: Artifact) => Number(a.id !== open?.id);
        return [
          ...[...results]
            .sort((a, b) => first(a) - first(b))
            .map((artifact) => {
              const { name, size } = artifact.resources[0];
              return h(
                "a",
                { href: files.url(artifact, name), download: name },
                icon("download"),
                h(
                  "span",
                  { class: "grow" },
                  h("div", { class: "cut" }, `Download ${name}`),
                  artifact.meta.outdated ? h("div", { class: "hint" }, OUTDATED) : null,
                ),
                h(
                  "small",
                  { class: "hint" },
                  `${artifact.meta.preferred ? "Recommended, " : ""}${bytes(size)}`,
                ),
              );
            }),
          share && h("hr"),
          share && item("Share as a web page", share, { icon: "share-2" }),
        ];
      });
      list.el.classList.add("primary");
      return list.el;
    });
  }

  /** What went wrong, wherever the user looks. */
  private renderBanner(): void {
    const { work, api } = this.ctx;
    const { run } = work;
    const error = run?.state.errors.at(-1);
    const step = this.entries.find((e) => work.run && stageState(work, e.stage) === "failed");
    const failed = run?.state.status === "failed" || step !== undefined;
    const reason = (step && work.stage(step.stage)?.reason) || run?.state.reason || "The log shows why.";
    const banner = (role: string, image: string, ...content: (Node | string | null | undefined)[]) =>
      h("div", { class: `banner ${role}`, role }, icon(image), ...content);
    const stopped = run?.state.status === "cancelled";
    redraw(
      this.banner,
      `${failed}|${stopped}|${step?.view}|${reason}|${error?.message}|${this.connection}`,
      () => [
        stopped &&
          banner(
            "status",
            "circle-stop",
            h("div", null, "This run was stopped before it finished, so some steps are missing."),
          ),
        failed &&
          banner(
            "alert",
            "circle-alert",
            h(
              "div",
              null,
              h("b", null, this.unstarted ? "The run did not start" : `${step?.label ?? "The run"} failed`),
              h("p", null, reason),
            ),
            this.log && textButton("terminal", "Read the log", () => this.options.shell.showLog(true)),
          ),
        api &&
          this.connection !== "on" &&
          banner(
            "status",
            "triangle-alert",
            h(
              "div",
              null,
              this.connection === "lost"
                ? "Connection lost, trying again."
                : "The app was restarted. Open the address it printed in another tab, then this page reconnects.",
            ),
          ),
        error &&
          !failed &&
          banner("status", "triangle-alert", h("div", null, `${error.producer}: ${error.message}`)),
      ],
    );
  }

  // ---- over the viewport ----

  private renderStage(): void {
    const { work } = this.ctx;
    const { view, active } = this;
    this.gizmo.follow(view?.orbit ?? null);
    this.camera.hidden = !view?.orbit;
    const own = active !== undefined && active.view === this.shown;
    this.dot.hidden = !(work.live && this.following && own);
    this.corner.hidden = !view?.label?.childNodes.length;
    const light = view?.sections?.light?.hidden === false;
    const overlays = view?.orbit ? (view.overlays?.().length ?? 0) : 0;
    redraw(this.layers, `${this.shown}|${light}|${overlays}`, () => [
      light && iconButton("lightbulb", "Light", () => this.reveal("light")),
      overlays > 0 && menu("Overlays", "square-stack", () => this.view?.overlays?.() ?? []).el,
    ]);
    // Say what goes on when the picture is not of it.
    const text = work.live && active && !(this.following && own) ? "Running now: " : "";
    const doing = text && this.doing(active!);
    redraw(this.going, `${text}|${doing}`, () => (text ? [text, h("b", null, doing)] : null));
    this.going.hidden = !text;
    this.note.hidden = !text && !view?.note?.childNodes.length;
  }

  /** What the running STEP does; the tasks of the extraction tell more than its name. */
  private doing(step: Step): string {
    const task = progressOf(this.ctx.work, step.stage)?.task;
    const text = step.stage === "export" && task ? taskName(task) : step.doing;
    return text[0].toLowerCase() + text.slice(1);
  }

  // ---- details ----

  private renderStep(): void {
    const { work } = this.ctx;
    const step = this.current;
    const state = this.stateOf(step);
    const status = work.stage(step.stage);
    const running = state === "running";
    const { share } = this;
    this.step.title(step.label);
    if (running && share !== null) this.step.end(`${Math.floor(100 * share)}%`);
    else this.step.end(state === "done" && status ? elapsed(status) : state && STATE_LABEL[state]);
    redraw(this.told, [step.view, step.label, state, status?.reason, work.run?.state.status].join("|"), () =>
      this.tell(step, state),
    );
    this.told.hidden = !this.told.children.length;
    fill(this.progress, running && progressBars(work, step.stage), running && status && this.timing(step));
    this.renderChoices(step, state);
  }

  /** How long the running STEP takes. */
  private timing(step: Step): HTMLElement {
    const rows: [string, string][] = [["Time so far", elapsed(this.ctx.work.stage(step.stage)!)]];
    const { left } = this;
    if (left && step.stage === "train") rows.push(["Time left", left]);
    return factsTable(rows);
  }

  /** How long the training still takes, as the trainer sees it. */
  private get left(): string | null {
    const { work } = this.ctx;
    if (stageState(work, "train") !== "running") return null;
    const seconds = work.run?.state.scalars.find((s) => s.name === "ETA (time)")?.values.at(-1);
    return seconds == null ? null : duration(1000 * seconds);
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

  /** What the state of the open step does not say. */
  private tell(step: Step, state: StageState): (Node | false | null)[] {
    const { work } = this.ctx;
    const reason = work.stage(step.stage)?.reason ?? work.run?.state.reason ?? work.prep?.problem ?? "";
    const say = (text: string) => h("p", { class: "hint" }, text);
    switch (state) {
      case "pending":
        return [!work.live && say("The run ended before this step.")];
      case "running":
        return [h("h2", null, work.run ? step.doing : "Checking the masks")];
      case "stopped":
        return [reason !== "" && say(reason)];
      case "failed":
        return [h("p", { class: "problem" }, reason || "The log shows why.")];
      case "skipped":
        return [say("This run used the result that was there.")];
      default:
        return [];
    }
  }

  private renderChoices(step: Step, state: StageState): void {
    const { work, api } = this.ctx;
    const { resume, again } = this.options.actions?.(work) ?? {};
    const elsewhere = api !== null && work.run?.summary.imported === true;
    const log = this.log !== undefined && (state === "failed" || state === "stopped");
    const result = !work.live && step.view !== "result" && this.filled("result");
    const silent =
      work.live && this.active?.view === "train" && step.view === "train" && this.shown !== "train";
    redraw(
      this.choices,
      [work.live, resume, again, result, elsewhere, log, silent].map(Boolean).join(),
      () => [
        silent && h("p", { class: "hint" }, SILENT),
        elsewhere &&
          h(
            "p",
            { class: "hint" },
            "This run was started outside the app, so it cannot be stopped or resumed here.",
          ),
        work.live && !elsewhere && h("p", { class: "hint" }, "The run continues when this page is closed."),
        log && textButton("terminal", "Read the log", () => this.options.shell.showLog(true)),
        resume && textButton("play", "Resume training", resume),
        result && textButton("box", "Open the model", () => this.choose("result")),
        again && textButton("rotate-cw", "Run again with changes", again),
      ],
    );
    this.choices.hidden = !this.choices.children.length;
  }

  private renderParts(): void {
    const { view } = this;
    for (const [name, part] of this.frames) {
      part.el.hidden = view?.sections?.[name]?.hidden ?? true;
      const title = view?.titles?.[name];
      if (title) part.title(title);
    }
    if (this.shown === "result" && !this.ctx.work.live && this.filled("result")) this.renderEnd();
  }

  /** At the end of the tools of a finished model: other results beside it, and sharing it. */
  private renderEnd(): void {
    const { others, share } = this.options.actions?.(this.ctx.work) ?? {};
    let end = this.tools.querySelector(":scope > [data-end]");
    if (!end) {
      end = h("div", { "data-end": "" });
      this.tools.append(end);
    }
    const some = Boolean(others?.().length);
    redraw(end, `${some}|${share !== undefined}`, () => [
      some &&
        menu(
          "Compare",
          "columns-2",
          () =>
            others!().map(({ name, href }) =>
              h("a", { href }, icon("box"), h("span", { class: "cut" }, name)),
            ),
          "Compare with another result",
        ).el,
      share &&
        textButton("share-2", "Share", share, {
          tip: "One HTML file that opens offline",
          "data-action": "export",
        }),
    ]);
  }

  /** What the run was asked to do. */
  private renderUsed(): void {
    const { run } = this.ctx.work;
    if (!run) return;
    const { spec } = run.summary;
    redraw(this.used, JSON.stringify([spec, run.settings]), () => {
      const told = ["--preset", "--steps"];
      const rows: [Node | string, string][] = run.settings
        // One without a default is known only because the run set it.
        .filter((s) => s.changed || told.includes(s.flag) || (s.default === null && s.value !== null))
        .map((s) => [term(s.label, s.help), settingText(s.value)]);
      if (spec.skip.length) rows.push(["Skipped", spec.skip.map((s) => STAGE_LABEL[s]).join(", ")]);
      rows.push(["Input", spec.input]);
      return factsTable(rows);
    });
  }

  /** How this was made: the attempt, its command and versions, and what the browser can show. */
  private renderMade(): void {
    const { run } = this.ctx.work;
    const pick = this.options.pickAttempt;
    const attempt = run?.attempts.find((a) => a.attempt === run.state.attempt);
    const versions = Object.entries(run?.state.versions ?? {}).filter(
      (v): v is [string, string] => v[1] !== null,
    );
    const took = run?.state.stages.filter((s) => s.ended !== null && s.started !== null) ?? [];
    const key = JSON.stringify([
      run?.attempts.map((a) => [a.attempt, a.status]),
      run?.state.attempt,
      versions,
      took.length,
      run?.state.status,
    ]);
    redraw(this.made, key, () => {
      const abilities = h("div", null, h("p", { class: "hint" }, "Checking…"));
      void this.ctx.gpu.capabilities(this.ctx.still !== undefined).then((rows) => {
        fill(
          abilities,
          factsTable(rows.map((r) => [r.feature, r.state === "off" ? `off: ${r.detail}` : r.detail])),
        );
      });
      const times: [string, string][] = took.map((s) => [STAGE_LABEL[s.stage], elapsed(s)]);
      if (!this.ctx.work.open) times.push(["Total", this.time()]);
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
        run && factsTable([["State", STATUS_LABEL[run.state.status]], ...times]),
        attempt && [
          h("h3", null, "Command"),
          h("pre", { class: "command", tabIndex: 0, "aria-label": "Command" }, attempt.command),
        ],
        versions.length > 0 && [h("h3", null, "Versions"), factsTable(versions)],
        h("h3", null, "Browser support"),
        abilities,
      ].flat();
    });
  }

  // ---- status bar ----

  private renderNow(): void {
    const { work } = this.ctx;
    const { active, now } = this;
    const { stop, stopping } = this.options.actions?.(work) ?? {};
    const status = work.run?.state.status;
    if (!work.open || !status) {
      const words = status && status !== "succeeded" ? `${work.title}: ${STATUS_LABEL[status]}` : "";
      return redraw(now, `rest|${words}`, () => [words && h("span", null, words), this.options.around]);
    }
    const doing = active?.doing ?? "Starting";
    redraw(now, `${doing}|${status}|${stopping}|${stop !== undefined}`, () => [
      h("span", { class: "icon spin", "aria-hidden": "true" }, icon("loader-circle")),
      h("b", { class: "cut" }, work.title),
      h("span", { class: "cut" }, status === "running" ? doing : STATUS_LABEL[status]),
      h("progress", { max: 1, "aria-label": doing }),
      h("span", { class: "amount" }),
      h("span", { class: "left" }),
      stop &&
        textButton("circle-stop", stopping ? "Stopping…" : "Stop", stop, {
          class: "quiet small",
          tip: "Stop the run",
          "data-action": "stop",
          disabled: stopping,
        }),
    ]);
    const { share, left } = this;
    const bar = now.querySelector("progress")!;
    if (share === null) bar.removeAttribute("value");
    else bar.value = share;
    const { done, total, unit } = (active && progressOf(work, active.stage)) ?? {};
    now.querySelector(".amount")!.textContent =
      done !== undefined && total && unit ? `${count(done)} of ${count(total)} ${unitName(unit)}` : "";
    now.querySelector(".left")!.textContent = left ? `${left} left` : this.time();
  }

  /** What the search over everything finds here. */
  commands(): Command[] {
    const { stop, resume, share, again } = this.options.actions?.(this.ctx.work) ?? {};
    const action = (label: string, run: (() => void) | undefined) => (run ? [{ label, run }] : []);
    return [
      ...this.entries.map(({ view, label }) => ({ label, hint: "step", run: () => this.choose(view) })),
      ...[...this.frames.keys()]
        .filter((name) => this.view?.sections?.[name]?.hidden === false)
        .map((name) => ({
          label: this.view?.titles?.[name] ?? SECTIONS[name].title,
          hint: "details",
          run: () => this.reveal(name),
        })),
      ...(this.view?.commands?.() ?? []),
      ...action("Stop the run", stop),
      ...action("Resume training", resume),
      ...action("Share as a web page", share),
      ...action("Run again with changes", again),
    ];
  }
}
