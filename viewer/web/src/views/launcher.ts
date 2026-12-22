import { type Api, Refused } from "../net/api";
import type { Override, Preset } from "../protocol.gen";
import { STAGES, type Stage } from "../state/reduce";
import { blockedBy, currentValue, type Draft, overrideKey, specOf, type Value } from "../state/spec";
import { fill, h, segmented } from "../ui/dom";
import { bytes, count } from "../ui/format";
import { notice, STAGE_LABEL } from "./view";

const TRAINERS: Record<Preset["trainer"], string> = {
  sdf: "Surface (SDF)",
  splat: "Gaussian splats",
  nerf: "Radiance field",
};
/** Within a trainer, most often wanted first; presets not listed here follow. */
const ORDER = ["object", "unmasked", "preview", "object-best", "glossy", "asset-pbr", "splat", "splat-web"];
const rank = (name: string) => (ORDER.includes(name) ? ORDER.indexOf(name) : ORDER.length);
const byLikelyUse = (a: Preset, b: Preset) => rank(a.name) - rank(b.name);
const CONTEXTS: Record<Override["context"], string> = {
  video: "Capture",
  sfm: "SfM",
  process: "Prep",
  train: "Train",
  export: "Export",
};

/** Start a run: an input, a preset, and the overrides the preset's catalogue allows. */
export class LauncherView {
  readonly el = h("div", { class: "page launcher" }, notice("busy", "Loading the presets"));
  private readonly api: Api;
  private readonly started: (run: string) => void;
  private draft!: Draft;
  private presets: Preset[] = [];
  private readonly input = h("input", {
    type: "text",
    id: "input",
    placeholder: "video file, image folder or dataset",
    onchange: () => this.pickInput(this.input.value.trim()),
  });
  private readonly browser = h("div", { class: "browser" });
  private readonly about = h("div", { class: "about" });
  private readonly overrides = h("div");
  private readonly command = h("pre", { class: "command", tabIndex: 0, "aria-label": "Command" });
  private readonly problem = h("p", { class: "problem", role: "alert" });
  private readonly start = h("button", { type: "submit", class: "primary" }, "Start run");
  private readonly steps = h("input", { type: "number", id: "steps", min: "1", step: "1" });
  private pending = new AbortController();
  private timer = 0;

  constructor(api: Api, started: (run: string) => void) {
    this.api = api;
    this.started = started;
    void this.load();
  }

  private async load(): Promise<void> {
    try {
      this.presets = await this.api.presets();
    } catch (error) {
      return fill(
        this.el,
        notice("failed", "The presets did not load", h("p", null, (error as Error).message)),
      );
    }
    const preset = this.presets.find((p) => p.default_for === "masked") ?? this.presets[0];
    const root = this.api.session.roots[0]?.label ?? "";
    this.draft = {
      root,
      input: "",
      preset,
      mode: this.api.session.mode,
      steps: null,
      name: "",
      values: new Map(),
      stages: new Map(),
      scene: "",
    };
    this.render();
    void this.browse("");
  }

  private render(): void {
    const { roots } = this.api.session;
    const rootSelect = h(
      "select",
      {
        id: "root",
        onchange: (e: Event) => {
          this.draft.root = (e.target as HTMLSelectElement).value;
          this.pickInput("");
          void this.browse("");
        },
      },
      roots.map((r) => h("option", { value: r.label }, r.name)),
    );
    const mode = segmented(
      "Where to run",
      [
        { key: "local" as const, label: "Local tools" },
        { key: "docker" as const, label: "Docker image" },
      ],
      this.draft.mode,
      (key) => {
        this.draft.mode = key;
        mode.set(key);
        this.changed();
      },
    );
    this.steps.oninput = () => {
      this.draft.steps = this.steps.value ? Number(this.steps.value) : null;
      this.changed();
    };
    const text = (id: string, set: (value: string) => void, placeholder: string) =>
      h("input", {
        type: "text",
        id,
        placeholder,
        oninput: (e: Event) => {
          set((e.target as HTMLInputElement).value);
          this.changed();
        },
      });
    const form = h(
      "form",
      {
        onsubmit: (e: Event) => {
          e.preventDefault();
          void this.submit();
        },
      },
      h(
        "div",
        { class: "form" },
        h(
          "fieldset",
          null,
          h("legend", null, "Input"),
          roots.length > 1 && row("root", "Root", rootSelect),
          row("input", "Path in the root", this.input),
          this.browser,
          this.upload(),
        ),
        h("fieldset", null, h("legend", null, "Preset"), this.presetList(), this.about),
        h(
          "fieldset",
          null,
          h("legend", null, "Run"),
          h("div", { class: "row" }, h("span", { class: "label" }, "Where"), mode.el),
          row("steps", "Training steps", this.steps),
          row(
            "name",
            "Experiment name",
            text(
              "name",
              (v) => {
                this.draft.name = v;
              },
              "chosen from the input",
            ),
          ),
          row(
            "scene",
            "Benchmark scene",
            text(
              "scene",
              (v) => {
                this.draft.scene = v;
              },
              "none; name one to score the result",
            ),
          ),
        ),
        h(
          "details",
          { class: "stages" },
          h("summary", null, "Stages to skip or run again"),
          STAGES.filter((s) => s !== "score").map((stage) => this.stageRow(stage)),
        ),
        this.overrides,
      ),
      h(
        "aside",
        { class: "launch" },
        h("h2", null, "Command"),
        this.command,
        this.problem,
        this.start,
        h("p", { class: "hint" }, "The run goes on when this page is closed."),
      ),
    );
    fill(
      this.el,
      h("div", { class: "page-head" }, h("h1", null, "New run"), h("a", { href: "#/" }, "Back to all runs")),
      form,
    );
    this.renderPreset();
  }

  // ---- input ----

  private pickInput(path: string): void {
    this.draft.input = path;
    this.input.value = path;
    for (const b of this.browser.querySelectorAll("button"))
      b.setAttribute("aria-current", String(b.title === path));
    this.changed();
  }

  private async browse(path: string): Promise<void> {
    try {
      const listing = await this.api.browse(this.draft.root, path);
      const parent = path.includes("/") ? path.slice(0, path.lastIndexOf("/")) : "";
      fill(
        this.browser,
        h("p", { class: "where" }, path || "(top of the root)"),
        path && h("button", { type: "button", onclick: () => this.browse(parent) }, "↑ up"),
        listing.entries.map((e) => {
          const extra =
            e.kind === "video"
              ? e.size === null
                ? "video"
                : bytes(e.size)
              : e.kind === "images"
                ? `${count(e.count ?? 0)} images`
                : "folder";
          const open = () => {
            this.pickInput(e.path);
            if (e.kind === "directory") void this.browse(e.path);
          };
          return h(
            "button",
            { type: "button", title: e.path, onclick: open },
            h("span", null, e.name),
            h("span", { class: "num" }, extra),
          );
        }),
        !listing.entries.length && h("p", { class: "hint" }, "No videos or folders here."),
      );
    } catch (error) {
      fill(this.browser, h("p", { class: "problem" }, (error as Error).message));
    }
  }

  private upload(): HTMLElement {
    const limit = this.api.session.upload_limit;
    const state = h("span", { class: "hint", role: "status" }, `up to ${bytes(limit)}`);
    const onchange = async (e: Event) => {
      const field = e.target as HTMLInputElement;
      const file = field.files?.[0];
      if (!file) return;
      if (file.size > limit) {
        state.textContent = `${file.name} is ${bytes(file.size)}; the limit is ${bytes(limit)}.`;
        return;
      }
      field.disabled = true;
      try {
        const done = await this.api.upload(this.draft.root, file, (share) => {
          state.textContent = `Uploading ${Math.round(100 * share)}%`;
        });
        state.textContent = `Uploaded ${file.name}`;
        this.draft.root = done.root;
        const root = document.getElementById("root") as HTMLSelectElement | null;
        if (root) root.value = done.root;
        this.pickInput(done.input);
      } catch (error) {
        state.textContent = (error as Error).message;
      }
      field.disabled = false;
    };
    return row(
      "upload",
      "Or upload a video",
      h("input", { type: "file", id: "upload", accept: "video/*", onchange }),
      state,
    );
  }

  // ---- preset ----

  private presetList(): HTMLElement {
    return h(
      "div",
      { class: "presets" },
      Object.entries(TRAINERS).map(([trainer, label]) => {
        const presets = this.presets.filter((p) => p.trainer === trainer).sort(byLikelyUse);
        if (!presets.length) return null;
        return h(
          "div",
          null,
          h("h3", null, label),
          presets.map((p) =>
            h(
              "label",
              null,
              h("input", {
                type: "radio",
                name: "preset",
                value: p.name,
                checked: p === this.draft.preset,
                onchange: () => this.pickPreset(p),
              }),
              h(
                "span",
                null,
                h("b", null, p.name),
                p.default_for && h("small", null, `default for ${p.default_for} captures`),
                h("span", null, p.purpose),
              ),
            ),
          ),
        );
      }),
    );
  }

  private pickPreset(preset: Preset): void {
    this.draft.preset = preset;
    const allowed = new Set(preset.overrides.map(overrideKey));
    for (const key of this.draft.values.keys()) if (!allowed.has(key)) this.draft.values.delete(key);
    this.renderPreset();
  }

  private renderPreset(): void {
    const { preset } = this.draft;
    this.steps.placeholder = String(preset.steps);
    fill(
      this.about,
      h(
        "p",
        { class: "hint" },
        `${preset.model}. ${preset.evidence.replace(/\.$/, "")}.${preset.needs_masks ? " Needs object masks." : ""}`,
      ),
    );
    this.renderOverrides();
    this.changed();
  }

  // ---- overrides ----

  private renderOverrides(): void {
    const { preset, values } = this.draft;
    const open = new Set(
      [...this.overrides.querySelectorAll("details[open]")].map((d) => (d as HTMLElement).dataset.context),
    );
    fill(
      this.overrides,
      Object.entries(CONTEXTS).map(([context, label]) => {
        const flags = preset.overrides.filter((o) => o.context === context);
        if (!flags.length) return null;
        const changed = flags.filter((o) => values.has(overrideKey(o))).length;
        return h(
          "details",
          { open: open.has(context), "data-context": context },
          h(
            "summary",
            null,
            `${label} settings`,
            h("span", { class: "hint" }, changed ? ` ${changed} changed` : ""),
          ),
          flags.map((o) => this.overrideRow(o)),
        );
      }),
    );
  }

  private overrideRow(o: Override): HTMLElement {
    const key = overrideKey(o);
    const blocked = blockedBy(this.draft, o);
    const set = (value: Value | null) => {
      if (value === null || String(value) === String(o.default)) this.draft.values.delete(key);
      else this.draft.values.set(key, value);
      const focused = document.activeElement?.id;
      this.renderOverrides();
      if (focused) document.getElementById(focused)?.focus();
      this.changed();
    };
    const field = this.field(o, key, currentValue(this.draft, o), blocked !== null, set);
    const isSet = this.draft.values.has(key);
    return h(
      "div",
      { class: `row override${isSet ? " set" : ""}`, "data-field": key },
      h("label", { for: key }, h("code", null, o.flag)),
      h(
        "div",
        { class: "value" },
        field,
        isSet && h("button", { type: "button", class: "quiet", onclick: () => set(null) }, "Reset"),
      ),
      h("p", { class: "hint" }, o.help, blocked && h("b", null, ` (${blocked})`)),
    );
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

  private stageRow(stage: Stage): HTMLElement {
    const onchange = (e: Event) => {
      const action = (e.target as HTMLSelectElement).value;
      if (action) this.draft.stages.set(stage, action as "skip" | "overwrite");
      else this.draft.stages.delete(stage);
      this.changed();
    };
    return row(
      `stage-${stage}`,
      stage === "export" ? "Export" : STAGE_LABEL[stage],
      h(
        "select",
        { id: `stage-${stage}`, onchange },
        h("option", { value: "" }, "run if its result is missing"),
        h("option", { value: "overwrite" }, "run again and overwrite"),
        h("option", { value: "skip" }, "skip"),
      ),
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
      this.command.textContent = "Choose an input to see the command.";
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
    for (const e of this.el.querySelectorAll(".row.invalid")) e.classList.remove("invalid");
    this.problem.textContent = error?.message ?? "";
    if (!error) return;
    this.command.textContent = "The command appears once the problem below is solved.";
    const field = error instanceof Refused ? error.field : null;
    if (!field) return;
    const at = this.el.querySelector(`[data-field="${CSS.escape(field.replace(/^overrides\./, ""))}"]`);
    if (!at) return;
    at.classList.add("invalid");
    const section = at.closest("details");
    if (section) section.open = true;
    this.problem.textContent =
      field === "name"
        ? "An experiment name takes letters, digits, dots, dashes and underscores, and starts with a letter or digit."
        : `${at.querySelector("label")?.textContent}: ${error.message}`;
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

function row(id: string, label: string, ...fields: Node[]): HTMLElement {
  return h(
    "div",
    { class: "row", "data-field": id },
    h("label", { for: id }, label),
    h("div", { class: "value" }, fields),
  );
}
