import { type Api, Refused } from "../net/api";
import type { Override, Preset, RunSpec, UploadResult } from "../protocol.gen";
import type { Page } from "../shell";
import { STAGES, type Stage } from "../state/reduce";
import type { Scans } from "../state/scans";
import {
  blockedBy,
  currentValue,
  type Draft,
  defaultOf,
  draftOf,
  freeName,
  overrideKey,
  specOf,
  type Value,
} from "../state/spec";
import { type Child, fill, h, segmented } from "../ui/dom";
import { type Chosen, dropped } from "../ui/drop";
import { bytes, count, duration } from "../ui/format";
import { icon, textButton } from "../ui/icons";
import type { Command } from "../ui/palette";
import { type Section, section } from "../ui/section";
import { why, withDefault } from "../ui/tip";
import { settingText } from "./library";
import { notice, STAGE_LABEL } from "./view";

/** What someone wants to make, and the presets for it: the first one is taken, the others are finer choices. */
const GOALS: { label: string; text: string; kinds: string[] }[] = [
  {
    label: "Figure",
    text: "A painted miniature on its base",
    kinds: ["miniature", "miniature-best"],
  },
  {
    label: "Object",
    text: "A mesh without the background",
    kinds: ["object", "object-best", "glossy", "asset-pbr"],
  },
  {
    label: "Place",
    text: "Everything in the video",
    kinds: ["splat", "splat-web", "unmasked", "nerf"],
  },
  { label: "Preview", text: "An object with half the training", kinds: ["preview"] },
];
const goalOf = (preset: string) => GOALS.find((g) => g.kinds.includes(preset));
const TIPS: [icon: string, text: string][] = [
  ["rotate-cw", "Film all the way round, once level and once from above."],
  ["focus", "Keep the object centred and in focus."],
  ["sun", "Move slowly, in even light."],
];
/** When a step runs, by what the form sends. */
const WHEN: Record<string, string> = {
  "": "if its result is missing",
  overwrite: "always, replacing its result",
  skip: "never",
};
const FORM = "new-scan";
const MASKS: Record<string, string> = {
  sam3: "sam3 (needs a Hugging Face login)",
  true: "My own masks",
};
const PHOTO = /\.(png|jpe?g|webp|tiff?|bmp)$/i;

/** Called when RUN began, with a picture of its video if there is one. */
type Started = (run: string, picture: HTMLCanvasElement | null) => void;

/** One folding part of all settings. */
interface Group {
  part: Section;
  rows: HTMLElement;
  /** Settings that are not as in the preset. */
  changed: number;
}

/** Start a scan: an input, what to make of it, and every setting of the preset for that. */
export class LauncherView implements Page {
  readonly name = h("div", { class: "name" });
  readonly main: HTMLButtonElement;
  readonly tools = h("div", { class: "tools" });
  readonly stage = h("div", { class: "fresh" }, notice("busy", "Loading the presets"));
  readonly details: HTMLElement;
  readonly banner: HTMLElement;
  readonly keys: [key: string, what: string][] = [["Ctrl Enter", "Start"]];
  /** Runs before a setting gets the focus, which may be in a closed panel. */
  onFocus: (() => void) | null = null;
  private readonly api: Api;
  private readonly library: Scans;
  private readonly started: Started;
  private draft!: Draft;
  private presets: Preset[] = [];
  /** The run this one repeats with changes. */
  private from: { title: string; spec: RunSpec } | null = null;
  private readonly goals = h("div");
  private readonly called = h("div");
  private readonly browser = h("div", { class: "browser" });
  /** The folders of this computer are on show. */
  private browsing = false;
  private readonly tally = h("div", { class: "side-head" });
  private readonly find = h("input", {
    type: "search",
    placeholder: "Search settings",
    "aria-label": "Search settings",
    oninput: () => this.filter(),
    onkeydown: (e: KeyboardEvent) => e.key === "Enter" && !e.ctrlKey && e.preventDefault(), // it starts nothing
  });
  private readonly goal: Section;
  private readonly all: Section;
  private readonly groups = new Map<"run" | Stage, Group>();
  /** The groups that were open before a search. */
  private before: Set<Group> | null = null;
  /** Parts that opened or closed without a click on them, which is not worth remembering. */
  private readonly unasked = new Set<EventTarget>();
  private readonly command = h("pre", { class: "command", tabIndex: 0, "aria-label": "Command" });
  private readonly problem = h("p", { class: "problem" });
  /** The problem again, in the banner. */
  private readonly said = h("p");
  private readonly gone = new AbortController();
  private pending = new AbortController();
  private timer = 0;
  /** The service is being asked about the settings. */
  private checking = false;
  /** Start as soon as the service has agreed to the settings. */
  private eager = false;
  private playing = "";
  /** What is known about the input beside its name. */
  private known = "";
  /** Counts the choices of an input: an upload that was overtaken by another choice does not become the input. */
  private choice = 0;

  /** AGAIN is the run to take the settings from, FILM a video or photos to begin with. */
  constructor(api: Api, scans: Scans, again: string | null, film: Chosen | null, started: Started) {
    this.api = api;
    this.library = scans;
    this.started = started;
    fill(this.name, h("h1", null, again ? "Run again" : "New scan"));
    this.main = h(
      "button",
      {
        type: "submit",
        class: "primary",
        disabled: true,
        "data-tip": "The run continues when this page is closed.",
        "data-hotkey": "Ctrl Enter",
      },
      "Start",
    );
    this.main.setAttribute("form", FORM); // Enter in a field presses it, though it is in the top bar
    this.banner = h(
      "div",
      { class: "banner", role: "alert", hidden: true },
      icon("circle-alert"),
      h("div", null, this.said),
    );
    this.goal = section("new-goal", "Preset", [this.goals, this.called]);
    this.all = section("new-settings", "All settings", [this.find, this.tally]);
    for (const key of ["run", ...STAGES.filter((s) => s !== "score")] as const) {
      const rows = h("div");
      this.groups.set(key, {
        part: section(`new-${key}`, key === "run" ? "Run" : STAGE_LABEL[key], rows, false),
        rows,
        changed: 0,
      });
    }
    this.details = h("form", {
      class: "setup",
      id: FORM,
      noValidate: true,
      onsubmit: (e: Event) => {
        e.preventDefault();
        void this.submit();
      },
    });
    // `toggle` does not bubble; on its way down it can be kept from the section, which would remember it.
    this.details.addEventListener(
      "toggle",
      (e) => this.unasked.delete(e.target!) && e.stopPropagation(),
      true,
    );
    this.renderTools();
    this.listen();
    void this.load(again).then(() => film && this.draft && this.upload(film));
  }

  dispose(): void {
    clearTimeout(this.timer);
    this.gone.abort();
    this.pending.abort();
    if (this.playing) URL.revokeObjectURL(this.playing);
  }

  /** A video, photos or a folder of them may be dropped anywhere; Ctrl Enter starts from any field. */
  private listen(): void {
    const { signal } = this.gone;
    const over = (on: boolean) => this.stage.querySelector(".drop")?.classList.toggle("over-it", on);
    addEventListener(
      "dragover",
      (e) => {
        e.preventDefault();
        over(e.dataTransfer?.types.includes("Files") ?? false);
      },
      { signal },
    );
    addEventListener("dragleave", (e) => !e.relatedTarget && over(false), { signal });
    addEventListener(
      "drop",
      (e) => {
        e.preventDefault();
        over(false);
        if (e.dataTransfer?.types.includes("Files")) void dropped(e.dataTransfer).then((c) => this.upload(c));
      },
      { signal },
    );
    addEventListener(
      "keydown",
      (e) => {
        if (e.key !== "Enter" || !(e.ctrlKey || e.metaKey) || document.querySelector("dialog[open]")) return;
        e.preventDefault();
        (document.activeElement as HTMLElement | null)?.blur(); // a number counts once its field is left
        if (this.checking) this.eager = true;
        else void this.submit();
      },
      { signal },
    );
  }

  private async load(again: string | null): Promise<void> {
    const { session } = this.api;
    try {
      const [presets, index, earlier] = await Promise.all([
        this.api.presets(),
        again ? this.api.index() : null,
        again ? this.api.run(again) : null,
      ]);
      if (this.gone.signal.aborted) return;
      this.presets = presets;
      const preset = presets.find((p) => p.default_for === "masked") ?? presets[0];
      this.draft = {
        root: session.roots[0]?.label ?? "",
        input: "",
        preset,
        mode: session.mode,
        steps: null,
        name: "",
        values: new Map(),
        stages: new Map(),
        scene: "",
        ownMasks: false,
      };
      if (earlier) {
        const { spec, title } = earlier.run;
        this.from = { title, spec };
        this.draft = draftOf(spec, presets, this.draft);
        const names = index!.runs
          .filter((r) => r.dataset_id === earlier.run.dataset_id)
          .map((r) => r.spec.name);
        this.draft.name = freeName(spec.name ?? title, names);
        this.name.append(h("span", { class: "hint cut" }, title));
      }
    } catch (error) {
      if (this.gone.signal.aborted) return;
      const text = h("p", null, (error as Error).message);
      return fill(this.stage, notice("failed", "The settings did not load", text));
    }
    fill(this.called, this.fieldRow("name", "the name of the input", this.text("name", "name of the input")));
    fill(
      this.details,
      this.problem,
      this.goal.el,
      this.all.el,
      [...this.groups.values()].map(({ part }) => part.el),
      section("new-command", "Command", this.command).el,
    );
    this.renderSource();
    this.renderPreset();
    for (const { part, changed } of this.groups.values()) if (changed) this.fold(part.el, true);
  }

  /** What the search over everything finds here. */
  commands(): Command[] {
    if (!this.draft) return [];
    return [
      { label: "Start", run: () => void this.submit() },
      ...GOALS.flatMap((g) =>
        this.presets
          .filter(({ name }) => g.kinds.includes(name))
          .map((preset) => ({
            label: `${g.label}: ${preset.label}`,
            hint: `preset ${preset.name}`,
            about: preset.help,
            run: () => this.pickPreset(preset),
          })),
      ),
      ...[...this.details.querySelectorAll<HTMLElement>(".row")].map((row) => ({
        label: row.querySelector("label")!.textContent!,
        hint: row.closest("details")!.querySelector("summary > span:not(.icon)")!.textContent!,
        about: row.querySelector(".more")!.textContent!,
        run: () => this.focus(row.dataset.field!),
      })),
    ];
  }

  // ---- input ----

  private renderTools(): void {
    const input = this.draft?.input;
    fill(
      this.tools,
      input
        ? [
            icon("film"),
            h("b", null, input),
            h("span", { class: "hint" }, this.known),
            h("span", { class: "grow" }),
            textButton(null, "Choose another", () => this.pickInput("")),
          ]
        : h("span", { class: "hint" }, "No video or photos chosen"),
    );
  }

  /** The input, or where to get one and how to film. */
  private renderSource(): void {
    this.renderTools();
    if (this.draft.input) {
      const again =
        this.from && h("p", { class: "hint" }, "Finished steps are used again. The old result stays.");
      return fill(
        this.stage,
        h("div", { "data-field": "input" }, this.playing ? [this.player(), again] : this.quiet(again)),
      );
    }
    const { roots, upload_limit } = this.api.session;
    const file = h("input", {
      type: "file",
      id: "upload",
      accept: "video/*,image/*",
      multiple: true,
      class: "unseen",
      onchange: () => file.files?.length && void this.upload({ files: [...file.files], name: "" }),
    });
    const browse = textButton(
      "folder-open",
      "Browse folders",
      () => {
        this.browsing = !this.browsing;
        showBrowser();
      },
      { "aria-expanded": "false" },
    );
    const folders = h(
      "div",
      { class: "folders" },
      roots.length > 1 &&
        h(
          "select",
          {
            id: "root",
            "aria-label": "Folder the app was opened on",
            onchange: (e: Event) => {
              this.draft.root = (e.target as HTMLSelectElement).value;
              void this.browse("");
            },
          },
          roots.map((r) => h("option", { value: r.label, selected: r.label === this.draft.root }, r.name)),
        ),
      this.browser,
    );
    const showBrowser = () => {
      browse.setAttribute("aria-expanded", String(this.browsing));
      folders.hidden = !this.browsing;
      if (this.browsing) void this.browse("");
    };
    showBrowser();
    fill(
      this.stage,
      h(
        "div",
        { "data-field": "input" },
        h(
          "div",
          { class: "drop" },
          icon("video"),
          h("h2", null, "Drop a video, or photos, here"),
          h("p", { class: "hint", role: "status" }, `Up to ${bytes(upload_limit)}`),
          h(
            "div",
            { class: "buttons" },
            h("label", { class: "button primary" }, file, "Choose files"),
            browse,
          ),
        ),
        folders,
        h(
          "section",
          { class: "tips", "aria-label": "How to film" },
          TIPS.map(([image, text]) => h("div", null, icon(image), h("span", null, text))),
        ),
      ),
    );
  }

  /** The uploaded video, or its name where the browser does not know the format. */
  private player(): HTMLElement {
    const [size, name] = [this.known, this.draft.input];
    const video = h("video", {
      src: this.playing,
      muted: true,
      controls: true,
      "aria-label": name,
      onloadedmetadata: () => {
        if (!video.videoWidth) return unknown(); // only the sound can be played
        this.known = `${video.videoWidth} × ${video.videoHeight}, ${duration(1000 * video.duration)}, ${size}`;
        this.renderTools();
      },
      onerror: () => unknown(),
    });
    const unknown = () => video.replaceWith(this.quiet(h("p", null, "This browser cannot play the video.")));
    return video;
  }

  /** The input without a picture of it. */
  private quiet(more: Child): HTMLElement {
    const { input, root } = this.draft;
    const capture = this.library.captures?.find(
      (c) => c.root === root && (input === c.name || input.startsWith(`${c.name}/`)),
    );
    return h(
      "div",
      { class: "notice" },
      capture?.photo && h("img", { src: capture.photo, alt: "" }),
      h("h2", null, input),
      more,
    );
  }

  /** Take PATH as the input, or none; KNOWN is what is known about it, FILE the video itself after an upload. */
  private pickInput(path: string, known = "", file: File | null = null): void {
    this.choice++;
    this.draft.input = path;
    this.known = known;
    if (this.playing) URL.revokeObjectURL(this.playing);
    this.playing = file ? URL.createObjectURL(file) : "";
    this.renderSource();
    this.changed();
  }

  /** Videos, folders of photos and prepared datasets in PATH. */
  private async browse(path: string): Promise<void> {
    try {
      const listing = await this.api.browse(this.draft.root, path);
      const parent = path.includes("/") ? path.slice(0, path.lastIndexOf("/")) : "";
      const entry = (image: string, name: string, extra: string, onclick: () => void) =>
        h(
          "button",
          { type: "button", onclick },
          icon(image),
          h("span", null, name),
          h("span", { class: "num hint" }, extra),
        );
      fill(
        this.browser,
        path && entry("chevron-up", `Back from ${path}`, "", () => void this.browse(parent)),
        listing.entries.map((e) => {
          if (e.kind === "directory") return entry("folder", e.name, "", () => void this.browse(e.path));
          const extra =
            e.kind === "images" ? `${count(e.count ?? 0)} photos` : e.size === null ? "" : bytes(e.size);
          return entry(e.kind === "images" ? "images" : "film", e.name, extra, () =>
            this.pickInput(e.path, extra),
          );
        }),
        path && entry("check", "Use this folder", "", () => this.pickInput(path)),
        !listing.entries.length && h("p", { class: "hint" }, "No videos or folders here."),
      );
    } catch (error) {
      fill(this.browser, h("p", { class: "problem" }, (error as Error).message));
    }
  }

  /** A video, else all the photos, into one new scan. */
  private async upload({ files, name }: Chosen): Promise<void> {
    if (!this.draft || !files.length) return;
    const video = files.find((f) => f.type.startsWith("video/"));
    const photos = video ? [] : files.filter((f) => PHOTO.test(f.name));
    const sent = photos.length ? photos : [video ?? files[0]];
    this.pickInput("");
    const { choice } = this;
    const drop = this.stage.querySelector(".drop")!;
    const state = drop.querySelector("[role=status]")!;
    const limit = this.api.session.upload_limit;
    const large = sent.find((f) => f.size > limit);
    if (large) {
      state.textContent = `${large.name} is ${bytes(large.size)}; the limit is ${bytes(limit)}.`;
      return;
    }
    const what = photos.length ? `${count(sent.length)} photos` : sent[0].name;
    const total = sent.reduce((sum, f) => sum + f.size, 0);
    const bar = h("progress", { max: 1, value: 0, "aria-label": `Uploading ${what}` });
    state.after(bar);
    try {
      let folder = "";
      let before = 0;
      let done: UploadResult | null = null;
      for (const file of sent) {
        const progress = (share: number) => {
          bar.value = (before + share * file.size) / total;
          state.textContent = `Uploading ${what}, ${Math.round(100 * bar.value)}%`;
        };
        done = await this.api.upload(this.draft.root, file, progress, { folder, scan: name });
        if (choice !== this.choice || this.gone.signal.aborted) return;
        folder = done.input.split("/")[0];
        before += file.size;
      }
      this.draft.root = done!.root;
      this.pickInput(done!.input, photos.length ? what : bytes(total), photos.length ? null : sent[0]);
    } catch (error) {
      bar.remove();
      state.textContent = (error as Error).message;
    }
  }

  // ---- what to make ----

  private renderGoals(): void {
    const current = this.draft.preset;
    const goal = goalOf(current.name);
    const of = (g: (typeof GOALS)[number] | undefined) =>
      this.presets
        .filter(({ name }) => g?.kinds.includes(name))
        .sort((a, b) => g!.kinds.indexOf(a.name) - g!.kinds.indexOf(b.name));
    const kinds = of(goal);
    const focused = (document.activeElement as HTMLInputElement | null)?.id;
    const radio = (group: string, preset: Preset, on: boolean, ...content: (Node | string)[]) =>
      h(
        "label",
        null,
        h("input", {
          type: "radio",
          name: group,
          id: `${group}-${preset.name}`,
          checked: on,
          onchange: () => this.pickPreset(preset),
        }),
        ...content,
      );
    const about = (preset: Preset) =>
      why(preset.label, `${preset.help}\nPreset ${preset.name}, ${count(preset.steps)} steps`);
    fill(
      this.goals,
      h(
        "div",
        { class: "options", role: "radiogroup", "aria-label": "What to make" },
        GOALS.map((g) => ({ g, presets: of(g) }))
          .filter(({ presets }) => presets.length > 0)
          .map(({ g, presets: [first, ...others] }) =>
            h(
              "div",
              { class: "option" },
              radio(
                "goal",
                first,
                g === goal,
                h("b", null, g.label, " ", h("code", { class: "cli" }, first.name)),
                h("small", null, g.text),
              ),
              !others.length && about(first),
            ),
          ),
      ),
      kinds.length > 1 && h("h3", null, "Variant"),
      kinds.length > 1 &&
        h(
          "div",
          { class: "options kinds", role: "radiogroup", "aria-label": "Variant" },
          kinds.map((kind) =>
            h(
              "div",
              { class: "option" },
              radio(
                "kind",
                kind,
                kind === current,
                h("span", null, kind.label, " ", h("code", { class: "cli" }, kind.name)),
              ),
              about(kind),
            ),
          ),
        ),
    );
    if (focused) document.getElementById(focused)?.focus();
    // On a phone the choice is out of sight behind the panel's button.
    const chosen = goal && kinds[0] === current ? goal.label : current.label;
    fill(this.main, "Start", h("span", { class: "chosen" }, `· ${chosen}`));
  }

  private pickPreset(preset: Preset): void {
    this.draft.preset = preset;
    const allowed = new Set(preset.overrides.map(overrideKey));
    for (const key of this.draft.values.keys()) if (!allowed.has(key)) this.draft.values.delete(key);
    this.renderPreset();
  }

  private renderPreset(): void {
    this.renderGoals();
    this.renderSettings();
    this.changed();
  }

  // ---- all settings ----

  /** Open or close PART for now. */
  private fold(part: HTMLDetailsElement, open: boolean): void {
    if (part.open === open) return;
    this.unasked.add(part);
    part.open = open;
  }

  private focus(field: string): void {
    this.onFocus?.();
    this.find.value = "";
    this.filter();
    const row = this.details.querySelector<HTMLElement>(`[data-field="${CSS.escape(field)}"]`);
    if (!row) return;
    this.fold(row.closest("details")!, true);
    row.scrollIntoView({ block: "center" });
    row.querySelector<HTMLElement>(".value :is(input, select, button)")?.focus();
  }

  private renderSettings(): void {
    const { draft } = this;
    const set = (key: "run" | Stage, changed: number, ...rows: Child[]) => {
      const group = this.groups.get(key)!;
      group.changed = changed;
      group.part.end(changed > 0 && `${changed} changed`);
      fill(group.rows, rows);
    };
    set("run", [draft.steps, draft.scene].filter(Boolean).length, ...this.runRows());
    for (const stage of STAGES) {
      if (stage === "score") continue;
      const flags = draft.preset.overrides.filter((o) => o.context === stage);
      const changed = flags.filter((o) => draft.values.has(overrideKey(o))).length;
      set(
        stage,
        changed + (draft.stages.has(stage) ? 1 : 0),
        ...flags.map((o) => this.overrideRow(o)),
        this.reuse(stage),
        this.stageRow(stage),
      );
    }
    this.filter();
    this.renderTally();
  }

  private renderTally(): void {
    const { values, stages, steps } = this.draft;
    const n = values.size + stages.size + (steps === null ? 0 : 1);
    this.all.end(n ? `${n} changed` : "As in the preset");
    fill(
      this.tally,
      n > 0 &&
        h(
          "button",
          {
            type: "button",
            onclick: () => {
              values.clear();
              stages.clear();
              this.draft.steps = null;
              this.renderSettings();
              this.changed();
            },
          },
          "Reset all",
        ),
    );
  }

  /** Show only the settings that the search names. */
  private filter(): void {
    const words = this.find.value.toLowerCase().split(/\s+/).filter(Boolean);
    if (words.length) this.before ??= new Set([...this.groups.values()].filter((g) => g.part.el.open));
    for (const group of this.groups.values()) {
      const { el } = group.part;
      let any = false;
      for (const row of group.rows.querySelectorAll<HTMLElement>(".row")) {
        const text = row.textContent!.toLowerCase();
        row.hidden = !words.every((w) => text.includes(w));
        any ||= !row.hidden;
      }
      el.hidden = !any;
      if (this.before) this.fold(el, words.length ? any : this.before.has(group));
    }
    if (!words.length) this.before = null;
  }

  private text(id: "name" | "scene", placeholder: string): HTMLElement {
    return h("input", {
      type: "text",
      id,
      placeholder,
      value: this.draft[id],
      oninput: (e: Event) => {
        this.draft[id] = (e.target as HTMLInputElement).value;
        this.changed();
      },
    });
  }

  /** One of the fields that no preset overrides, with the texts that the service has for it. */
  private fieldRow(
    name: Preset["fields"][number]["name"],
    standard: string,
    control: HTMLElement,
    reset: (() => void) | false = false,
    id: string = name,
  ): HTMLElement {
    const { label, help } = this.draft.preset.fields.find((f) => f.name === name)!;
    return row(id, label, withDefault(help, standard), control, reset);
  }

  private runRows(): HTMLElement[] {
    const { draft } = this;
    const again = () => {
      this.renderSettings();
      this.changed();
    };
    const mode = segmented(
      "Where to run",
      [
        { key: "local" as const, label: "Local tools" },
        { key: "docker" as const, label: "Docker image" },
      ],
      draft.mode,
      (key) => {
        draft.mode = key;
        mode.set(key);
        this.changed();
      },
    );
    const steps = h("input", {
      type: "number",
      id: "steps",
      min: "1",
      step: "1",
      placeholder: String(draft.preset.steps),
      value: draft.steps ?? "",
      onchange: () => {
        const value = steps.valueAsNumber;
        draft.steps = Number.isNaN(value) || value === draft.preset.steps ? null : value;
        this.keepFocus(again);
      },
    });
    const resetSteps = () => {
      draft.steps = null;
      again();
    };
    const usual = this.api.session.mode === "local" ? "Local tools" : "Docker image";
    return [
      this.fieldRow("steps", count(draft.preset.steps), steps, draft.steps !== null && resetSteps),
      this.fieldRow("mode", usual, mode.el),
      this.fieldRow("scene", "none", this.text("scene", "none")),
    ];
  }

  private overrideRow(o: Override): HTMLElement {
    const key = overrideKey(o);
    const blocked = blockedBy(this.draft, o);
    const fixed = o.type === "bool" && o.default === true && !o.off_flag; // the preset's flag has no opposite
    const set = (value: Value | null) => {
      if (value === null || String(value) === String(defaultOf(this.draft, o))) this.draft.values.delete(key);
      else this.draft.values.set(key, value);
      this.keepFocus(() => this.renderSettings());
      this.changed();
    };
    const field = this.field(o, key, currentValue(this.draft, o), blocked !== null || fixed, set);
    const usual = defaultOf(this.draft, o);
    const standard = usual === null ? "not set" : settingText(usual);
    return row(
      key,
      o.label,
      withDefault(o.help, standard, o.flag),
      field,
      this.draft.values.has(key) && (() => set(null)),
      fixed ? "Always on with this preset" : blocked,
    );
  }

  /** CHANGE replaces the settings; the field that had the focus gets it again. */
  private keepFocus(change: () => void): void {
    const focused = document.activeElement?.id;
    change();
    if (focused) document.getElementById(focused)?.focus();
  }

  private field(
    o: Override,
    id: string,
    value: Value | null,
    disabled: boolean,
    set: (value: Value | null) => void,
  ): HTMLElement {
    switch (o.type) {
      case "bool":
        return h("input", {
          type: "checkbox",
          id,
          disabled,
          checked: value === true,
          onchange: (e: Event) => set((e.target as HTMLInputElement).checked),
        });
      case "choice":
        return h(
          "select",
          { id, disabled, onchange: (e: Event) => set((e.target as HTMLSelectElement).value || null) },
          o.default === null && h("option", { value: "" }, "not set"),
          o.choices?.map((c) =>
            h("option", { value: c, selected: c === value }, (o.name === "mask" && MASKS[c]) || c),
          ),
        );
      case "int":
      case "float":
        return h("input", {
          type: "number",
          id,
          disabled,
          min: o.min === null ? undefined : String(o.min),
          max: o.max === null ? undefined : String(o.max),
          step: o.type === "int" ? "1" : "any",
          value: value === null ? "" : String(value),
          onchange: (e: Event) => {
            const text = (e.target as HTMLInputElement).value;
            set(text === "" ? null : Number(text));
          },
        });
      case "string_list":
        return h("input", {
          type: "text",
          id,
          disabled,
          value: Array.isArray(value) ? value.join(", ") : (value ?? ""),
          placeholder: o.name === "mask_prompt" ? "such as coffee pot" : "separated by commas",
          onchange: (e: Event) => {
            const items = (e.target as HTMLInputElement).value
              .split(",")
              .map((s) => s.trim())
              .filter(Boolean);
            set(items.length ? items : null);
          },
        });
    }
  }

  /** Repeating a run uses its finished steps again, so a change there needs the step to run anew. */
  private reuse(stage: Stage): HTMLElement | null {
    const before = this.from?.spec.overrides[stage] ?? {};
    const after = specOf(this.draft).overrides[stage] ?? {};
    const same =
      JSON.stringify(Object.entries(before).sort()) === JSON.stringify(Object.entries(after).sort());
    if (!this.from || same || !["video", "sfm", "process"].includes(stage) || this.draft.stages.has(stage))
      return null;
    return h(
      "p",
      { class: "warn" },
      "This step is done, so the change has no effect. Set “When to run” to always to run it again.",
    );
  }

  private stageRow(stage: Stage): HTMLElement {
    const { stages } = this.draft;
    const set = (action: string) => {
      if (action) stages.set(stage, action as "skip" | "overwrite");
      else stages.delete(stage);
      this.keepFocus(() => this.renderSettings());
      this.changed();
    };
    return this.fieldRow(
      "stage",
      WHEN[""],
      h(
        "select",
        { id: `stage-${stage}`, onchange: (e: Event) => set((e.target as HTMLSelectElement).value) },
        Object.entries(WHEN).map(([value, label]) =>
          h("option", { value, selected: value === (stages.get(stage) ?? "") }, label),
        ),
      ),
      stages.has(stage) && (() => set("")),
      `stage-${stage}`,
    );
  }

  // ---- command ----

  /** Ask the service what the form would execute; it validates the spec on the way. */
  private changed(): void {
    clearTimeout(this.timer);
    this.pending.abort();
    this.main.disabled = true;
    this.checking = this.eager = false;
    if (!this.draft.input) {
      this.explain(null);
      this.command.textContent = "Choose a video or photos first.";
      return;
    }
    this.pending = new AbortController();
    const { signal } = this.pending;
    this.checking = true;
    this.timer = window.setTimeout(async () => {
      try {
        const { own } = await this.api.ownMasks(specOf(this.draft), signal);
        if (signal.aborted) return;
        if (own !== this.draft.ownMasks) {
          this.draft.ownMasks = own;
          this.keepFocus(() => this.renderSettings());
        }
        const { command } = await this.api.preview(specOf(this.draft), signal);
        if (signal.aborted) return;
        this.explain(null); // not before, or the page would jump at every letter of a name that is refused
        this.command.textContent = command;
        this.main.disabled = false;
        this.checking = false;
        if (this.eager) void this.submit();
      } catch (error) {
        if (signal.aborted) return;
        this.checking = false;
        this.explain(error as Error);
      }
    }, 200);
  }

  private explain(error: Error | null): void {
    const parts = [this.details, this.stage];
    for (const part of parts)
      for (const e of part.querySelectorAll(".invalid")) e.classList.remove("invalid");
    this.say(error?.message ?? "");
    if (!error) return;
    this.command.textContent = "No command until the problem above is solved.";
    const field = error instanceof Refused ? error.field?.replace(/^overrides\./, "") : null;
    if (!field) return;
    const at = parts.map((p) => p.querySelector(`[data-field="${CSS.escape(field)}"]`)).find(Boolean);
    if (!at) return;
    at.classList.add("invalid");
    const part = at.closest("details");
    if (part) this.fold(part, true);
    const label = at.querySelector("label")?.textContent;
    if (field === "name" && error.message.startsWith("String should match"))
      this.say(
        "A name takes letters, digits, dots, dashes and underscores, and starts with a letter or digit.",
      );
    else if (field !== "input" && field !== "name" && label) this.say(`${label}: ${error.message}`);
    const { suggestion } = error as Refused;
    if (field !== "name" || !suggestion) return;
    const take = () => {
      this.draft.name = suggestion;
      this.called.querySelector("input")!.value = suggestion;
      this.changed();
    };
    this.problem.append(" ", textButton(null, `Use ${suggestion}`, take));
  }

  /** Say what is wrong, above the viewport and above the settings. */
  private say(problem: string): void {
    this.problem.textContent = this.said.textContent = problem;
    this.banner.hidden = !problem;
  }

  /** What the video shows now, if it is one that was uploaded and can be played. */
  private film(): HTMLCanvasElement | null {
    const video = this.stage.querySelector("video");
    if (!video || video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA) return null;
    const picture = h("canvas", { width: video.videoWidth, height: video.videoHeight });
    picture.getContext("2d")!.drawImage(video, 0, 0);
    return picture;
  }

  private async submit(): Promise<void> {
    if (this.main.disabled) return;
    this.main.disabled = true;
    try {
      const { run } = await this.api.start(specOf(this.draft));
      this.started(run, this.film());
    } catch (error) {
      this.explain(error as Error);
      this.main.disabled = false;
    }
  }
}

/** One setting: its name with what it does in HELP, its CONTROL, RESET while it differs from the preset, and why it
 * cannot be set now if something is in the WAY. */
function row(
  id: string,
  label: string,
  help: string,
  control: HTMLElement,
  reset: (() => void) | false = false,
  way: string | null = null,
): HTMLElement {
  const more = `about-${id}`;
  control.setAttribute("aria-describedby", more);
  return h(
    "div",
    { class: `row${reset ? " set" : ""}`, "data-field": id },
    h("div", { class: "title" }, h("label", { for: id }, label), why(label, help)),
    reset && h("button", { type: "button", class: "quiet reset", onclick: reset }, "Reset"),
    h("div", { class: "value" }, control),
    way && h("p", { class: "hint" }, way),
    h("span", { class: "more", id: more, hidden: true }, help), // for screen readers and the search
  );
}
