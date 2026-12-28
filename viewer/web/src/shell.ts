import { dialog } from "./ui/dialog";
import { type Child, fill, h } from "./ui/dom";
import { icon, iconButton } from "./ui/icons";
import { type Command, palette } from "./ui/palette";
import { theme, toggleTheme } from "./ui/theme";

/** What fills the frame: a run, the scans, a new scan or two results beside each other. */
export interface Page {
  /** Beside the program's name. */
  readonly name: HTMLElement;
  /** In the middle of the top bar. */
  readonly middle?: HTMLElement;
  /** The one main button. */
  readonly main?: HTMLElement;
  /** What went wrong, above the viewport. */
  readonly banner?: HTMLElement;
  readonly tools: HTMLElement;
  /** Fills the viewport. */
  readonly stage: HTMLElement;
  /** Below the viewport. */
  readonly strip?: HTMLElement;
  readonly details: HTMLElement;
  /** What the open run does now, in the status bar in place of what any run does. */
  readonly now?: HTMLElement;
  /** Makes the text that the programs write; absent when nothing wrote any. */
  readonly log?: () => { el: HTMLElement; dispose: () => void };
  /** The page shows the scans itself. */
  readonly scans?: boolean;
  readonly keys?: [key: string, what: string][];
  commands(): Command[];
  /** Returns true when the page used the key. */
  key?(event: KeyboardEvent): boolean;
  dispose(): void;
}

/** What stays while pages change; an export has none of it. */
export interface Around {
  /** The scans, in a panel on the left. */
  panel: HTMLElement;
  /** What runs now, in the status bar. */
  now: HTMLElement;
  /** Open or close the panel with the names of the scans. */
  size: (names: boolean) => void;
  commands: () => Command[];
}

const PANELS = "mm-panels";
const GUIDE = "https://github.com/hummat/mini-mesh#readme";
type Panel = "scans" | "details" | "strip";
const narrow = matchMedia("(max-width: 1000px)");
const small = matchMedia("(max-width: 1600px)");

/** The frame of the program: bars and panels around one viewport, which every page shares. */
export class Shell {
  readonly el: HTMLElement;
  private readonly around: Around | null;
  private page: Page | null = null;
  private readonly shown: Record<Panel, boolean>;
  private only = false;
  private log: { el: HTMLElement; dispose: () => void } | null = null;
  private readonly name = h("div", { class: "name" });
  private readonly middle = h("div");
  private readonly main = h("div", { class: "main" });
  private readonly banner = h("div");
  private readonly tools = h("div");
  private readonly view = h("div", { class: "view" });
  private readonly strip = h("div");
  private readonly logs = h("div", { class: "log" });
  private readonly insp = h("aside", { class: "insp", "aria-label": "Details" });
  private readonly now = h("div", { class: "now" });
  private readonly buttons: Record<"scans" | "details" | "strip" | "log" | "theme", HTMLButtonElement>;

  constructor(around: Around | null) {
    this.around = around;
    const stored = JSON.parse(localStorage.getItem(PANELS) ?? "{}") as Partial<Record<Panel, boolean>>;
    this.shown = { scans: true, details: true, strip: true, ...stored };
    if (narrow.matches) this.shown.scans = this.shown.details = false;
    around?.size(!small.matches);
    this.buttons = {
      scans: iconButton("panel-left", "Scans", () => this.toggle("scans"), { key: "L" }),
      details: iconButton("panel-right", "Details", () => this.toggle("details"), { key: "I" }),
      theme: iconButton("sun", "Light or dark", () => this.switchTheme(), { class: "quiet square wide" }),
      strip: h(
        "button",
        {
          type: "button",
          class: "quiet small",
          "data-tip": "Photos or training steps",
          "data-hotkey": "F",
          onclick: () => this.toggle("strip"),
        },
        icon("film"),
        h("span", { class: "wide" }, "Photo strip"),
      ),
      log: h(
        "button",
        {
          type: "button",
          class: "quiet small",
          "data-tip": "Output of the run",
          "data-hotkey": "J",
          onclick: () => this.showLog(this.log === null),
        },
        icon("terminal"),
        h("span", { class: "wide" }, "Log"),
      ),
    };
    this.el = h(
      "div",
      { class: "shell" },
      h(
        "header",
        { class: "top" },
        h(
          "div",
          null,
          around && this.buttons.scans,
          around &&
            h(
              "a",
              { href: "#/", class: "brand wide", "data-tip": "All scans", "data-hotkey": "G" },
              "mini-mesh",
            ),
          around && h("span", { class: "sep wide" }),
          this.name,
        ),
        this.middle,
        h(
          "div",
          null,
          iconButton("search", "Find a setting or an action", () => this.search(), { key: "Ctrl K" }),
          this.buttons.theme,
          iconButton("circle-help", "Keys and guide", () => this.help(), {
            key: "?",
            class: "quiet square wide",
          }),
          this.main,
          this.buttons.details,
        ),
      ),
      h(
        "div",
        { class: "body" },
        around?.panel,
        h("main", { class: "middle" }, this.tools, this.banner, this.view, this.strip, this.logs),
        this.insp,
      ),
      h(
        "footer",
        { class: "status" },
        this.now,
        h("span", { class: "grow" }),
        h(
          "span",
          { class: "hints" },
          ["Drag: turn", "Right drag: move", "Wheel: zoom", "Double click: go closer"].map((t) =>
            h("span", null, t),
          ),
        ),
        this.buttons.strip,
        this.buttons.log,
      ),
    );
    this.renderTheme();
    this.refresh();
  }

  /** Show PAGE in place of the last one. */
  open(page: Page): void {
    this.close();
    this.page = page;
    fill(this.name, page.name);
    fill(this.middle, page.middle);
    fill(this.main, page.main);
    fill(this.banner, page.banner);
    fill(this.tools, page.tools);
    fill(this.view, page.stage);
    fill(this.strip, page.strip);
    fill(this.insp, page.details);
    fill(this.now, page.now ?? this.around?.now);
    this.insp.scrollTop = 0;
    if (narrow.matches) this.shown.scans = this.shown.details = false;
    this.refresh();
  }

  close(): void {
    for (const box of document.querySelectorAll("dialog")) box.close(); // it was about the page that is left
    this.showLog(false);
    this.page?.dispose();
    this.page = null;
    for (const part of [
      this.name,
      this.middle,
      this.main,
      this.banner,
      this.tools,
      this.view,
      this.strip,
      this.insp,
    ])
      fill(part);
  }

  /** Open the details, as after a choice that they answer. */
  showDetails(): void {
    if (this.shown.details && !this.only) return;
    this.only = false;
    this.shown.details = true;
    this.refresh();
  }

  showLog(on: boolean): void {
    if (on === (this.log !== null)) return;
    this.log?.dispose();
    this.log = on ? (this.page?.log?.() ?? null) : null;
    fill(this.logs, this.log?.el);
    this.refresh();
  }

  private toggle(panel: Panel): void {
    this.shown[panel] = !this.shown[panel];
    if (narrow.matches && panel !== "strip" && this.shown[panel])
      this.shown[panel === "scans" ? "details" : "scans"] = false;
    if (!narrow.matches) localStorage.setItem(PANELS, JSON.stringify(this.shown));
    this.refresh();
  }

  /** What the page offers changed. */
  refresh(): void {
    const { page, shown, around, buttons } = this;
    this.el.classList.toggle("only", this.only);
    if (around) around.panel.hidden = !shown.scans || page?.scans === true;
    buttons.scans.hidden = page?.scans === true;
    this.insp.hidden = !shown.details;
    this.strip.hidden = !shown.strip;
    this.logs.hidden = this.log === null;
    buttons.strip.hidden = !page?.strip || page.strip.hidden;
    buttons.log.hidden = !page?.log;
    buttons.scans.setAttribute("aria-pressed", String(shown.scans));
    buttons.details.setAttribute("aria-pressed", String(shown.details));
    buttons.strip.setAttribute("aria-pressed", String(shown.strip));
    buttons.log.setAttribute("aria-pressed", String(this.log !== null));
  }

  private switchTheme(): void {
    toggleTheme();
    this.renderTheme();
  }

  private renderTheme(): void {
    fill(this.buttons.theme, icon(theme() === "dark" ? "sun" : "moon"));
  }

  /** Everything but the viewport goes, or comes back. */
  toggleOnly(): void {
    this.only = !this.only;
    this.refresh();
  }

  // ---- keys ----

  private commands(): Command[] {
    return [
      ...(this.page?.commands() ?? []),
      ...(this.around?.commands() ?? []),
      { label: "Hide or show the panels", hint: "H", run: () => this.toggleOnly() },
      { label: "Light or dark", run: () => this.switchTheme() },
      ...(this.page?.log ? [{ label: "Log", hint: "J", run: () => this.showLog(true) }] : []),
      { label: "Keys and guide", hint: "?", run: () => this.help() },
    ];
  }

  private search(): void {
    palette(this.commands());
  }

  key(event: KeyboardEvent): void {
    if (document.querySelector("dialog[open]")) return;
    if (event.key === "k" && (event.ctrlKey || event.metaKey)) {
      event.preventDefault();
      return this.search();
    }
    if (event.ctrlKey || event.metaKey || event.altKey || event.defaultPrevented) return;
    const target = event.target as HTMLElement;
    if (target.matches("input:not([type=checkbox], [type=radio], [type=range]), select, textarea, pre"))
      return;
    if (event.key === "?") this.help();
    else if (event.key === "h") this.toggleOnly();
    else if (event.key === "l" && this.around && !this.page?.scans) this.toggle("scans");
    else if (event.key === "i") this.toggle("details");
    else if (event.key === "f" && this.page?.strip) this.toggle("strip");
    else if (event.key === "j" && this.page?.log) this.showLog(this.log === null);
    else if (event.key === "g" && this.around) {
      if (this.page?.scans) history.back();
      else location.hash = "#/";
    } else if (!this.page?.key?.(event)) return;
    event.preventDefault();
  }

  private help(): void {
    const rows: [string, string][] = [
      ...(this.page?.keys ?? []),
      ["H", "Hide or show the panels"],
      ["I", "Details"],
      ...(this.around
        ? ([
            ["L", "Scans"],
            ["G", "All scans, and back"],
          ] as [string, string][])
        : []),
      ["F", "Photo strip"],
      ["J", "Log"],
      ["Ctrl K", "Find a setting or an action"],
      ["?", "Keys and guide"],
    ];
    dialog(
      "Keys and guide",
      h("p", null, h("a", { href: GUIDE, target: "_blank", rel: "noreferrer" }, "Read the guide")),
      h(
        "table",
        { class: "facts-table keys" },
        rows.map(
          ([k, v]): Child =>
            h(
              "tr",
              null,
              h(
                "th",
                { scope: "row" },
                k.split(" ").map((key) => h("kbd", null, key)),
              ),
              h("td", null, v),
            ),
        ),
      ),
    );
  }
}
