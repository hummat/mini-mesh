import { type Api, Refused } from "../net/api";
import type { Override, Preset, RunSpec } from "../protocol.gen";
import { STAGES, type Stage } from "../state/reduce";
import {
  blockedBy,
  currentValue,
  type Draft,
  draftOf,
  freeName,
  overrideKey,
  specOf,
  type Value,
} from "../state/spec";
import { fill, h, segmented } from "../ui/dom";
import { bytes, count, settingName } from "../ui/format";
import { icon, iconButton } from "../ui/icons";
import type { Command } from "../ui/palette";
import { topBar } from "../ui/top";
import { notice, STAGE_LABEL } from "./view";

/** What someone wants to make, and the presets for it: the first one is taken, the others are finer choices. */
const GOALS: {
  key: string;
  icon: string;
  label: string;
  text: string;
  kinds: [preset: string, label: string][];
}[] = [
  {
    key: "object",
    icon: "box",
    label: "An object",
    text: "A 3D model of one thing, cut out from what is around it",
    kinds: [
      ["object", "Standard"],
      ["object-best", "Finest detail"],
      ["glossy", "Shiny or partly metal"],
      ["asset-pbr", "With material maps"],
    ],
  },
  {
    key: "place",
    icon: "image",
    label: "A place",
    text: "Everything the camera saw, to look around in",
    kinds: [
      ["splat", "Splats"],
      ["splat-web", "Splats for a web page"],
      ["unmasked", "A mesh with its background"],
      ["nerf", "A film through the scene"],
    ],
  },
  {
    key: "preview",
    icon: "eye",
    label: "A quick look",
    text: "An object at half the training, to check the photos first",
    kinds: [["preview", "Preview"]],
  },
];
const goalOf = (preset: string) => GOALS.find((g) => g.kinds.some(([name]) => name === preset));
const OPEN = "mm-settings-open";
const TIPS = [
  "Walk all the way round, once level and once from above.",
  "Keep the object in the middle and in focus.",
  "Move slowly, in even light.",
];

/** Start a scan: an input, what to make of it, and every setting of the preset for that. */
export class LauncherView {
  readonly el: HTMLElement;
  private readonly api: Api;
  private readonly started: (run: string) => void;
  private draft!: Draft;
  private presets: Preset[] = [];
  /** The run this one repeats with changes. */
  private from: { title: string; spec: RunSpec } | null = null;
  private readonly body = h("div", { class: "body" }, notice("busy", "Loading the presets"));
  private readonly source = h("section", { "data-field": "input" });
  private readonly goals = h("section");
  private readonly browser = h("div", { class: "browser" });
  private readonly film = h("div", { class: "film" });
  private readonly about = h("div");
  private readonly settings = h("div", { class: "settings" });
  private readonly tally = h("div", { class: "side-head" });
  private readonly find = h("input", {
    type: "search",
    placeholder: "Search settings",
    "aria-label": "Search settings",
    oninput: () => this.filter(),
  });
  private readonly drawer: HTMLElement;
  private readonly all: HTMLButtonElement;
  private readonly command = h("pre", { class: "command", tabIndex: 0, "aria-label": "Command" });
  private readonly problem = h("p", { class: "problem", role: "alert" });
  private readonly start = h("button", { type: "submit", class: "primary" }, icon("play"), "Start");
  private pending = new AbortController();
  private timer = 0;
  private playing = "";

  /** AGAIN is the run to take the settings from, FILM a video to begin with. */
  constructor(api: Api, again: string | null, film: File | null, started: (run: string) => void) {
    this.api = api;
    this.started = started;
    this.all = h(
      "button",
      {
        type: "button",
        "aria-pressed": "false",
        onclick: () => this.showSettings(this.drawer.hidden === true),
      },
      icon("sliders-horizontal"),
      "All settings",
    );
    this.drawer = h(
      "aside",
      { class: "drawer", "aria-label": "All settings", hidden: true },
      h(
        "header",
        null,
        h("h2", null, "All settings"),
        iconButton("x", "Close All settings", () => {
          this.showSettings(false);
          this.all.focus();
        }),
      ),
      h("div", { class: "body" }, h("section", null, this.find, this.tally, this.settings)),
    );
    this.el = h(
      "form",
      {
        class: "workspace starting",
        noValidate: true,
        onsubmit: (e: Event) => {
          e.preventDefault();
          void this.submit();
        },
        ondragover: (e: DragEvent) => e.preventDefault(),
        ondrop: (e: DragEvent) => {
          e.preventDefault();
          const file = e.dataTransfer?.files[0];
          if (file) void this.upload(file);
        },
      },
      topBar(true, h("div", { class: "name" }, h("h1", null, again ? "Run again" : "New scan")), null),
      h(
        "section",
        { class: "task", "aria-label": "New scan" },
        this.body,
        h(
          "footer",
          { class: "next" },
          this.problem,
          this.start,
          h("p", { class: "hint" }, "The run goes on when this page is closed."),
        ),
      ),
      h(
        "div",
        { class: "beside" },
        this.film,
        h("section", { class: "sheet" }, h("h2", null, "What Start will run"), this.command),
      ),
      h("div", { class: "drawers" }, this.drawer),
    );
    void this.load(again).then(() => film && this.draft && this.upload(film));
  }

  dispose(): void {
    clearTimeout(this.timer);
    this.pending.abort();
    if (this.playing) URL.revokeObjectURL(this.playing);
  }

  private async load(again: string | null): Promise<void> {
    const { session } = this.api;
    try {
      const [presets, index, earlier] = await Promise.all([
        this.api.presets(),
        again ? this.api.index() : null,
        again ? this.api.run(again) : null,
      ]);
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
      };
      if (earlier) {
        const { spec, title } = earlier.run;
        this.from = { title, spec };
        this.draft = draftOf(spec, presets, this.draft);
        const names = index!.runs
          .filter((r) => r.dataset_id === earlier.run.dataset_id)
          .map((r) => r.spec.name);
        this.draft.name = freeName(spec.name ?? title, names);
      }
    } catch (error) {
      const failed = notice("failed", "The settings did not load", h("p", null, (error as Error).message));
      return fill(this.body, failed);
    }
    fill(this.body, this.source, this.goals, this.about, this.all);
    this.play(null);
    this.renderSource();
    this.renderPreset();
    for (const mark of this.settings.querySelectorAll(".changed")) mark.closest("details")!.open = true;
    this.showSettings(again !== null || localStorage.getItem(OPEN) === "true");
  }

  /** What the search over everything finds here. */
  commands(): Command[] {
    if (!this.draft) return [];
    return [
      { label: "Start", hint: "run what is set here", run: () => void this.submit() },
      ...GOALS.flatMap((g) =>
        g.kinds.flatMap(([name, label]) => {
          const preset = this.presets.find((p) => p.name === name);
          return preset
            ? { label: `${g.label}: ${label}`, hint: `preset ${name}`, run: () => this.pickPreset(preset) }
            : [];
        }),
      ),
      ...[...this.settings.querySelectorAll<HTMLElement>(".row")].map((row) => ({
        label: row.querySelector("label")!.textContent!,
        hint: row.querySelector(".hint")?.textContent ?? undefined,
        run: () => this.focus(row.dataset.field!),
      })),
    ];
  }

  // ---- input ----

  private renderSource(): void {
    const { input } = this.draft;
    if (input) {
      const other = h("button", { type: "button", onclick: () => this.pickInput("") }, "Choose another");
      return fill(
        this.source,
        h("h2", null, this.from ? `${this.from.title}, again` : "Your video"),
        h("div", { class: "picked" }, icon("film"), h("b", null, input), other),
        this.from &&
          h(
            "p",
            { class: "hint" },
            "Everything is set as in that run. Change what you like; its result stays, and steps that are done are used again.",
          ),
      );
    }
    const { roots, upload_limit } = this.api.session;
    const file = h("input", {
      type: "file",
      id: "upload",
      accept: "video/*",
      class: "unseen",
      onchange: () => file.files?.[0] && void this.upload(file.files[0]),
    });
    fill(
      this.source,
      h("h2", null, "Choose your video"),
      h(
        "div",
        { class: "drop" },
        icon("film"),
        h("p", null, "Drop a video here"),
        h("label", { class: "button" }, file, "Choose a file"),
        h("small", { class: "hint", role: "status" }, `up to ${bytes(upload_limit)}`),
      ),
      h("h3", null, "Or take one from this computer"),
      roots.length > 1 &&
        h(
          "select",
          {
            id: "root",
            "aria-label": "Folder the viewer was opened on",
            onchange: (e: Event) => {
              this.draft.root = (e.target as HTMLSelectElement).value;
              void this.browse("");
            },
          },
          roots.map((r) => h("option", { value: r.label, selected: r.label === this.draft.root }, r.name)),
        ),
      this.browser,
    );
    void this.browse("");
  }

  private pickInput(path: string): void {
    this.draft.input = path;
    if (!path || !this.playing) this.play(null);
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
          return entry(e.kind === "images" ? "images" : "film", e.name, extra, () => this.pickInput(e.path));
        }),
        path && entry("check", "Use this folder", "", () => this.pickInput(path)),
        !listing.entries.length && h("p", { class: "hint" }, "No videos or folders here."),
      );
    } catch (error) {
      fill(this.browser, h("p", { class: "problem" }, (error as Error).message));
    }
  }

  private async upload(file: File): Promise<void> {
    if (!this.draft) return;
    if (this.draft.input) this.pickInput("");
    const drop = this.source.querySelector(".drop")!;
    const state = drop.querySelector("small")!;
    const limit = this.api.session.upload_limit;
    if (file.size > limit) {
      state.textContent = `${file.name} is ${bytes(file.size)}; the limit is ${bytes(limit)}.`;
      return;
    }
    const bar = h("progress", { max: 1, value: 0, "aria-label": `Uploading ${file.name}` });
    drop.append(bar);
    this.play(file);
    try {
      const done = await this.api.upload(this.draft.root, file, (share) => {
        bar.value = share;
        state.textContent = `Uploading ${Math.round(100 * share)}%`;
      });
      this.draft.root = done.root;
      this.pickInput(done.input);
    } catch (error) {
      bar.remove();
      state.textContent = (error as Error).message;
    }
  }

  /** Show FILE beside the card, or else how to film. */
  private play(file: File | null): void {
    if (this.playing) URL.revokeObjectURL(this.playing);
    this.playing = file ? URL.createObjectURL(file) : "";
    fill(
      this.film,
      file
        ? h("video", { src: this.playing, muted: true, controls: true, "aria-label": file.name })
        : !this.draft.input &&
            h(
              "section",
              { class: "sheet" },
              h("h2", null, "For a good result"),
              h(
                "ul",
                null,
                TIPS.map((tip) => h("li", null, tip)),
              ),
            ),
    );
  }

  // ---- what to make ----

  private renderGoals(): void {
    const { preset } = this.draft;
    const goal = goalOf(preset.name);
    const known = new Set(this.presets.map((p) => p.name));
    const pick = (name: string) => this.pickPreset(this.presets.find((p) => p.name === name)!);
    const kinds = goal?.kinds.filter(([name]) => known.has(name)) ?? [];
    const focused = (document.activeElement as HTMLInputElement | null)?.id;
    const radio = (group: string, name: string, on: boolean, ...content: (Node | string)[]) =>
      h(
        "label",
        { class: "option" },
        h("input", {
          type: "radio",
          name: group,
          id: `${group}-${name}`,
          checked: on,
          onchange: () => pick(name),
        }),
        ...content,
      );
    fill(
      this.goals,
      h("h3", null, "What do you want to make?"),
      h(
        "div",
        { class: "options", role: "radiogroup", "aria-label": "What to make" },
        GOALS.filter((g) => known.has(g.kinds[0][0])).map((g) =>
          radio(
            "goal",
            g.kinds[0][0],
            g === goal,
            icon(g.icon),
            h("span", null, h("b", null, g.label), h("small", null, g.text)),
          ),
        ),
      ),
      kinds.length > 1 && h("h3", null, "Which kind?"),
      kinds.length > 1 &&
        h(
          "div",
          { class: "options kinds", role: "radiogroup", "aria-label": "Which kind" },
          kinds.map(([name, label]) => radio("kind", name, name === preset.name, h("span", null, label))),
        ),
    );
    if (focused) document.getElementById(focused)?.focus();
  }

  private pickPreset(preset: Preset): void {
    this.draft.preset = preset;
    const allowed = new Set(preset.overrides.map(overrideKey));
    for (const key of this.draft.values.keys()) if (!allowed.has(key)) this.draft.values.delete(key);
    this.renderPreset();
  }

  private renderPreset(): void {
    const { preset } = this.draft;
    this.renderGoals();
    fill(
      this.about,
      h(
        "details",
        null,
        h("summary", null, `Preset ${preset.name}, ${count(preset.steps)} steps`),
        h("p", { class: "hint" }, `${preset.purpose}. ${preset.evidence.replace(/\.$/, "")}.`),
      ),
    );
    this.renderSettings();
    this.changed();
  }

  // ---- all settings ----

  private showSettings(on: boolean): void {
    this.drawer.hidden = !on;
    this.all.setAttribute("aria-pressed", String(on));
    localStorage.setItem(OPEN, String(on));
  }

  private focus(field: string): void {
    this.showSettings(true);
    this.find.value = "";
    this.filter();
    const row = this.settings.querySelector<HTMLElement>(`[data-field="${CSS.escape(field)}"]`);
    if (!row) return;
    row.closest("details")!.open = true;
    row.scrollIntoView({ block: "center" });
    row.querySelector<HTMLElement>("input, select, button")?.focus();
  }

  private renderSettings(): void {
    const { draft } = this;
    const open = new Set(
      [...this.settings.querySelectorAll("details[open]")].map((d) => (d as HTMLElement).dataset.group),
    );
    const group = (key: string, label: string, changed: number, ...rows: (Node | null)[]) =>
      h(
        "details",
        { open: open.has(key), "data-group": key },
        h("summary", null, label, changed > 0 && h("span", { class: "changed" }, `${changed} changed`)),
        rows,
      );
    fill(
      this.settings,
      group("run", "Run", [draft.steps, draft.name, draft.scene].filter(Boolean).length, ...this.runRows()),
      STAGES.filter((s) => s !== "score").map((stage) => {
        const flags = draft.preset.overrides.filter((o) => o.context === stage);
        const changed = flags.filter((o) => draft.values.has(overrideKey(o))).length;
        const policy = draft.stages.has(stage) ? 1 : 0;
        return group(
          stage,
          STAGE_LABEL[stage],
          changed + policy,
          ...flags.map((o) => this.overrideRow(o)),
          this.reuse(stage),
          this.stageRow(stage),
        );
      }),
    );
    this.filter();
    this.renderTally();
  }

  private renderTally(): void {
    const { values, stages, steps } = this.draft;
    const n = values.size + stages.size + (steps === null ? 0 : 1);
    fill(
      this.tally,
      h("span", { class: "hint" }, n ? `${n} not as in the preset` : "All as in the preset"),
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
    for (const group of this.settings.querySelectorAll("details")) {
      let any = false;
      for (const row of group.querySelectorAll<HTMLElement>(".row")) {
        const text = row.textContent!.toLowerCase();
        row.hidden = !words.every((w) => text.includes(w));
        any ||= !row.hidden;
      }
      group.hidden = !any;
      if (words.length) group.open = any;
    }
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
    const text = (id: "name" | "scene", placeholder: string) =>
      h("input", {
        type: "text",
        id,
        placeholder,
        value: draft[id],
        oninput: (e: Event) => {
          draft[id] = (e.target as HTMLInputElement).value;
          this.changed();
        },
      });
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
    return [
      row(
        "steps",
        "Training steps",
        "More steps take longer and show finer detail.",
        steps,
        draft.steps !== null && resetSteps,
      ),
      row(
        "name",
        "Name of the result",
        "Results of one capture are told apart by it.",
        text("name", "chosen from the input"),
      ),
      row("mode", "Where", "The tools installed here, or the ones in the Docker image.", mode.el),
      row("scene", "Benchmark scene", "Compares the result with an exact scan.", text("scene", "none")),
    ];
  }

  private overrideRow(o: Override): HTMLElement {
    const key = overrideKey(o);
    const blocked = blockedBy(this.draft, o);
    const fixed = o.type === "bool" && o.default === true; // the preset's flag has no opposite
    const set = (value: Value | null) => {
      if (value === null || String(value) === String(o.default)) this.draft.values.delete(key);
      else this.draft.values.set(key, value);
      this.keepFocus(() => this.renderSettings());
      this.changed();
    };
    const field = this.field(o, key, currentValue(this.draft, o), blocked !== null || fixed, set);
    const why = fixed ? "always on with this preset" : blocked;
    return row(
      key,
      settingName(o.flag),
      [h("span", null, o.help), " ", h("code", null, o.flag), why && h("b", null, ` ${why}`)],
      field,
      this.draft.values.has(key) && (() => set(null)),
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
          o.choices?.map((c) => h("option", { value: c, selected: c === value }, c)),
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
          placeholder: "separate several with commas",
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
      "This step is done already and will be used as it is. Choose “run again” below for the change to count.",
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
    const options = [
      ["", "if its result is missing"],
      ["overwrite", "run again and replace the result"],
      ["skip", "never"],
    ];
    return row(
      `stage-${stage}`,
      "When to run this step",
      null,
      h(
        "select",
        { id: `stage-${stage}`, onchange: (e: Event) => set((e.target as HTMLSelectElement).value) },
        options.map(([value, label]) =>
          h("option", { value, selected: value === (stages.get(stage) ?? "") }, label),
        ),
      ),
      stages.has(stage) && (() => set("")),
    );
  }

  // ---- command ----

  /** Ask the service what the form would execute; it validates the spec on the way. */
  private changed(): void {
    clearTimeout(this.timer);
    this.pending.abort();
    this.start.disabled = true;
    this.explain(null);
    if (!this.draft.input) {
      this.command.textContent = "Choose a video or photos to see the command.";
      return;
    }
    this.pending = new AbortController();
    const { signal } = this.pending;
    this.timer = window.setTimeout(async () => {
      try {
        const { command } = await this.api.preview(specOf(this.draft), signal);
        this.command.textContent = command;
        this.start.disabled = false;
      } catch (error) {
        if (!signal.aborted) this.explain(error as Error);
      }
    }, 200);
  }

  private explain(error: Error | null): void {
    for (const e of this.el.querySelectorAll(".invalid")) e.classList.remove("invalid");
    this.problem.textContent = error?.message ?? "";
    if (!error) return;
    this.command.textContent = "The command appears once the problem is solved.";
    const field = error instanceof Refused ? error.field?.replace(/^overrides\./, "") : null;
    const at = field && this.el.querySelector(`[data-field="${CSS.escape(field)}"]`);
    if (!at) return;
    at.classList.add("invalid");
    const section = at.closest("details");
    if (section) {
      section.open = true;
      this.showSettings(true);
    }
    const label = at.querySelector("label")?.textContent;
    this.problem.textContent =
      field === "name"
        ? "A name takes letters, digits, dots, dashes and underscores, and starts with a letter or digit."
        : field === "input" || !label
          ? error.message
          : `${label}: ${error.message}`;
  }

  private async submit(): Promise<void> {
    if (this.start.disabled) return;
    this.start.disabled = true;
    try {
      this.started((await this.api.start(specOf(this.draft))).run);
    } catch (error) {
      this.explain(error as Error);
      this.start.disabled = false;
    }
  }
}

/** One setting: its name, what it does, its FIELD, and RESET while it differs from the preset. */
function row(
  id: string,
  label: string,
  help: string | (Node | string | null)[] | null,
  field: Node,
  reset: (() => void) | false = false,
): HTMLElement {
  return h(
    "div",
    { class: `row${reset ? " set" : ""}`, "data-field": id },
    h("label", { for: id }, label),
    reset && h("button", { type: "button", class: "quiet reset", onclick: reset }, "Reset"),
    h("div", { class: "value" }, field),
    help && h("p", { class: "hint" }, help),
  );
}
