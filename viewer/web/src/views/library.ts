import type { Api } from "../net/api";
import type { Capture, Card, Removal, Settings, SettingValue } from "../protocol.gen";
import type { Page } from "../shell";
import { bestOf, formOf, type Item, type Scans } from "../state/scans";
import { OUTDATED } from "../state/work";
import { dialog } from "../ui/dialog";
import { fill, h, redraw, segmented } from "../ui/dom";
import { type Chosen, dropped } from "../ui/drop";
import { bytes, date, duration, score } from "../ui/format";
import { FORMS } from "../ui/forms";
import { formLabel, icon, iconButton } from "../ui/icons";
import type { Command } from "../ui/palette";
import { scoreHelp } from "../ui/scores";
import { section } from "../ui/section";
import { term } from "../ui/tip";
import { factsTable, notice, STAGE_LABEL } from "./view";

const LAYOUT = "mm-gallery";
const NAMES = "mm-scan-names";
/** Where the panel lies over the page, and has the room for names. */
const narrow = matchMedia("(max-width: 1000px)");
const STATUS = {
  queued: "Waiting",
  running: "Running",
  done: "Finished",
  failed: "Failed",
  stopped: "Stopped",
};
/** What came out, in a word. */
const kindOf = (card: Card): string | null => {
  const form = formOf(card);
  return form ? FORMS[form].name : card.kind && "Trained, not exported";
};

type Filter =
  "all" | "mesh" | "splats" | "nerf" | "generated" | "running" | "unfinished" | "unscanned" | "comparison";
const FILTERS: Record<Filter, { label: string; test: (item: Item) => boolean }> = {
  all: { label: "All", test: () => true },
  mesh: { label: FORMS.mesh.many, test: ({ card }) => formOf(card) === "mesh" },
  splats: { label: FORMS.splats.many, test: ({ card }) => formOf(card) === "splats" },
  nerf: { label: FORMS.nerf.many, test: ({ card }) => formOf(card) === "nerf" },
  generated: { label: FORMS.generated.many, test: ({ card }) => formOf(card) === "generated" },
  running: { label: "Running", test: ({ card }) => card?.status === "running" || card?.status === "queued" },
  unfinished: {
    label: "Unfinished",
    test: ({ card }) => card?.status === "failed" || card?.status === "stopped",
  },
  unscanned: {
    label: "Not scanned yet",
    test: ({ capture, card }) => !card && capture.kind === "dataset",
  },
  comparison: { label: "Comparisons", test: ({ capture }) => capture.kind === "comparison" },
};

/** The address that opens a result, a capture without one, or a saved comparison. */
export const hrefOf = (dataset: string, card: Card | null): string =>
  card?.run
    ? `#/run/${encodeURIComponent(card.run)}`
    : `#/dataset/${encodeURIComponent(card?.dataset ?? dataset)}${card?.artifact ? `/result/${encodeURIComponent(card.artifact)}` : ""}`;

/** Whether the result of CARD can stand beside another; a NeRF has no file for that. */
export const comparable = (card: Card | null): card is Card => card?.artifact != null && card.kind !== "nerf";

/** A setting as text; what the pipeline decided itself is not recorded as a value. */
export const settingText = (value: SettingValue["value"]): string => {
  if (value === null) return "automatic";
  if (typeof value === "boolean") return value ? "on" : "off";
  return Array.isArray(value) ? value.join(", ") : String(value);
};

const UNIT = /_(mm|cm|m)$/;
/** A score's name in a score file as words, with its unit unless BARE. */
export const scoreName = (key: string, bare = false): string => {
  if (/^(psnr|ssim|lpips)$/.test(key)) return key.toUpperCase();
  return key.replace(UNIT, bare ? "" : " in $1").replaceAll("_", " ");
};
const valueText = (key: string, value: number): string =>
  [score(value), UNIT.exec(key)?.[1]].filter(Boolean).join(" ");

// ---- what is said about a scan ----

const keyOf = ({ capture, card }: Item): string => card?.result ?? capture.dataset;

/** The name of ITEM; runs of one capture that share a name, as they do unless one is given, also get their date. */
function nameOf({ capture, card }: Item): string {
  if (!card) return capture.name;
  if (capture.runs.filter((other) => other.name === card.name).length < 2) return card.name;
  const made = new Date(card.created).toLocaleString(undefined, {
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
  return `${card.name}, ${made}`;
}

function stateOf({ status, stage }: Card): string {
  if (!stage) return STATUS[status];
  return `${STATUS[status]}${status === "failed" || status === "stopped" ? " at" : ","} ${STAGE_LABEL[stage]}`;
}

/** What there is to say about ITEM in one line, without the preset and score when BRIEF. */
function lineOf({ capture, card }: Item, brief = false): string {
  if (!card) return capture.kind === "comparison" ? "Comparison" : "Not scanned yet";
  if (card.status !== "done") return stateOf(card);
  if (card.outdated) return `${kindOf(card)}, ${OUTDATED}`;
  const scores = Object.entries(card.scores).slice(0, 1);
  const more = brief
    ? []
    : [card.preset, ...scores.map(([k, v]) => `${scoreName(k, true)} ${valueText(k, v)}`)];
  // The preset of a splat is called as its kind is
  return [...new Set([kindOf(card), ...more])].filter(Boolean).join(", ") || STATUS.done;
}

/** A point in the colour of the state, for what is not simply finished. */
const dot = (card: Card | null): HTMLElement | null =>
  card && card.status !== "done" ? h("span", { class: `dot ${card.status}` }) : null;

const mentions = ({ capture, card }: Item, query: string): boolean =>
  `${capture.name} ${card?.name ?? ""} ${card?.preset ?? ""}`.toLowerCase().includes(query);

/** The picture of a result, which TURNS with the pointer, or else the photo of what was filmed. */
function face({ capture, card }: Item, turns: boolean): HTMLElement {
  if (card?.picture) {
    const { frames } = card;
    const style = `background-image: url("${encodeURI(card.picture)}"); background-size: ${100 * frames}% auto`;
    if (!turns) return h("span", { class: "face", style });
    const strip = h("span", {
      class: "strip face",
      style,
      onpointermove: (e: PointerEvent) => {
        const box = strip.getBoundingClientRect();
        const at = Math.min(frames - 1, Math.max(0, Math.floor(((e.clientX - box.x) / box.width) * frames)));
        strip.style.backgroundPositionX = `${(100 * at) / Math.max(1, frames - 1)}%`;
      },
      onpointerleave: () => {
        strip.style.backgroundPositionX = "0";
      },
    });
    return strip;
  }
  if (capture.photo) return h("img", { class: "face", src: capture.photo, alt: "", loading: "lazy" });
  return h("span", { class: "blank face" }, icon(capture.kind === "comparison" ? "columns-2" : "image"));
}

/**
 * The elements of the scans, each made again only when something about its scan changed. The picture is kept even
 * then, so that it does not flash, and the progress moves in place.
 */
class Made {
  private readonly turns: boolean;
  private readonly known = new Map<
    string,
    { state: string; el: HTMLElement; look: string; face: HTMLElement }
  >();

  constructor(turns: boolean) {
    this.turns = turns;
  }

  /** The element of ITEM; MAKE makes it around the picture from the card and MORE. */
  of(item: Item, more: unknown[], make: (face: HTMLElement) => HTMLElement): HTMLElement {
    const { capture, card } = item;
    const look = JSON.stringify([card?.picture, card?.frames, capture.photo, capture.kind]);
    const state = JSON.stringify([look, card && { ...card, progress: card.progress !== null }, more]);
    let known = this.known.get(keyOf(item));
    if (known?.state !== state) {
      const picture = known?.look === look ? known.face : face(item, this.turns);
      known = { state, el: make(picture), look, face: picture };
      this.known.set(keyOf(item), known);
    }
    const bar = known.el.querySelector("progress");
    if (bar && card?.progress != null) bar.value = card.progress;
    return known.el;
  }
}

const progressOf = ({ card }: Item, name: string): HTMLElement | null =>
  card?.progress == null ? null : h("progress", { max: 1, "aria-label": `${name} progress` });

/** Make WANTED the children of BOX, and leave alone what is in its place: moving it would lose a press or the focus. */
function arrange(box: Element, wanted: Element[]): void {
  const keep = new Set(wanted);
  for (const el of [...box.children]) if (!keep.has(el)) el.remove();
  wanted.forEach((el, i) => {
    if (box.children[i] !== el) box.insertBefore(el, box.children[i] ?? null);
  });
}

const markOf = (el: HTMLElement): string =>
  `${el.tagName} ${el.dataset.of ?? el.getAttribute("href") ?? el.getAttribute("aria-label")}`;

/** Run CHANGE, then give the focus back to the control in BOX that had it, or to the one made in its place. */
function keepFocus(box: Element, change: () => void): void {
  const held = document.activeElement;
  if (!(held instanceof HTMLElement) || !box.contains(held)) return change();
  const mark = markOf(held);
  change();
  if (document.activeElement === held) return;
  const next = box.contains(held)
    ? held
    : [...box.querySelectorAll<HTMLElement>("a, button, input")].find((el) => markOf(el) === mark);
  next?.focus({ preventScroll: true });
}

const searchField = (oninput: (query: string) => void): HTMLInputElement => {
  const input = h("input", {
    type: "search",
    placeholder: "Search scans",
    "aria-label": "Search scans",
    oninput: () => oninput(input.value.trim().toLowerCase()),
  });
  return input;
};

// ---- beside every viewport ----

/** The scans in a panel on the left: with their names, or as a rail of pictures. */
export class LibraryPanel {
  readonly el: HTMLElement;
  private readonly scans: Scans;
  private readonly launcher: boolean;
  private names = true;
  private query = "";
  /** The address of the open scan. */
  private href: string | null = null;
  /** The open scan was not brought into sight yet. */
  private seek = false;
  private readonly head = h("div", { class: "lib-head" });
  private readonly list = h("nav", { "aria-label": "Open a scan" });
  private readonly rows = h("div");
  private readonly made = new Made(false);

  /** LAUNCHER says whether the service can start a scan. */
  constructor(scans: Scans, launcher: boolean) {
    this.scans = scans;
    this.launcher = launcher;
    const search = searchField((query) => {
      this.query = query;
      this.render();
    });
    this.el = h(
      "aside",
      { class: "lib", "aria-label": "Scans" },
      this.head,
      h("div", { class: "find" }, icon("search"), search),
      this.list,
    );
    narrow.addEventListener("change", () => this.render());
    scans.watch(() => this.render());
    this.render();
  }

  /** Show the NAMES, or only pictures; what was chosen with the panel's own button counts more. */
  size(names: boolean): void {
    const chosen = localStorage.getItem(NAMES);
    this.names = chosen === null ? names : chosen === "true";
    this.render();
  }

  /** Mark the scan at the address HREF, as `hrefOf` makes it, as the open one. */
  open(href: string | null): void {
    this.href = href;
    this.seek = href !== null;
    this.render();
  }

  private render(): void {
    const rail = !this.names && !narrow.matches;
    this.el.classList.toggle("rail", rail);
    keepFocus(this.el, () => {
      redraw(this.head, String(rail), () => this.controls(rail));
      this.renderList(rail);
    });
  }

  private controls(rail: boolean): (HTMLElement | false)[] {
    return [
      this.launcher &&
        h(
          "a",
          {
            class: `button${rail ? " square" : ""}`,
            href: "#/new",
            "aria-label": "New scan",
            "data-tip": rail ? "New scan" : undefined,
          },
          icon("plus"),
          !rail && "New scan",
        ),
      this.launcher &&
        h(
          "a",
          {
            class: "button quiet square",
            href: "#/one",
            "aria-label": "Model from one photo",
            "data-tip": "Model from one photo",
          },
          icon("image"),
        ),
      h("span", { class: "grow" }),
      h(
        "a",
        {
          class: "button quiet square",
          href: "#/",
          "aria-label": "All scans as pictures",
          "data-tip": "All scans as pictures",
          "data-hotkey": "G",
        },
        icon("layout-grid"),
      ),
      iconButton(
        rail ? "chevron-right" : "chevron-left",
        rail ? "Show names" : "Pictures only",
        () => {
          this.names = !this.names;
          localStorage.setItem(NAMES, String(this.names));
          this.render();
        },
        { class: "quiet square wide", "data-of": "size" },
      ),
    ];
  }

  private renderList(rail: boolean): void {
    const { captures, problem, items } = this.scans;
    // The rail has no search field, so nothing would say why scans are missing.
    const shown = items.filter((item) => rail || mentions(item, this.query));
    const said =
      captures === null
        ? problem === null
          ? "Loading scans"
          : `The scans did not load. ${problem}`
        : items.length
          ? "No scan matches"
          : "No scans yet";
    redraw(this.list, shown.length ? "rows" : `${rail} ${said}`, () => {
      if (shown.length) return this.rows;
      return rail ? null : h("p", { class: "hint", role: "status" }, said);
    });
    arrange(
      this.rows,
      shown.map((item) => this.row(item, rail)),
    );
    let open: HTMLElement | null = null;
    for (const row of this.rows.children) {
      if (row.getAttribute("href") !== this.href) row.removeAttribute("aria-current");
      else {
        row.setAttribute("aria-current", "page");
        open = row as HTMLElement;
      }
    }
    if (!open || !this.seek) return;
    this.seek = false;
    open.scrollIntoView({ block: "nearest" });
  }

  private row(item: Item, rail: boolean): HTMLElement {
    const { capture, card } = item;
    // A found file such as mesh.glb is named after its capture while it is the only one there.
    const name = card?.run || capture.runs.length > 1 ? nameOf(item) : capture.name;
    const line = [name !== capture.name && capture.name, lineOf(item, true)].filter(Boolean).join(", ");
    return this.made.of(item, [name, line, rail], (picture) =>
      h(
        "a",
        {
          class: "scan",
          href: hrefOf(capture.dataset, card),
          "data-of": keyOf(item),
          "aria-label": `${name}, ${line}`,
          "data-tip": rail ? `${name}, ${line}` : undefined,
        },
        picture,
        card?.status === "failed" && icon("circle-alert"),
        h(
          "div",
          null,
          h("b", { class: "cut" }, name),
          h("small", null, dot(card), h("span", { class: "cut" }, line)),
        ),
        progressOf(item, name),
      ),
    );
  }
}

// ---- in the status bar ----

/** What runs now, with the way to it. */
export class NowRunning {
  readonly el = h("div", { class: "now" });
  private readonly scans: Scans;
  private readonly name = h("b", { class: "cut" });
  private readonly stage = h("span");
  private readonly bar = h("progress", { max: 1 });
  private readonly percent = h("span", { class: "amount" });
  private readonly link: HTMLAnchorElement;

  constructor(scans: Scans) {
    this.scans = scans;
    const turning = icon("loader-circle");
    turning.classList.add("spin");
    this.link = h("a", { "data-tip": "Go to this run" }, turning, this.name, this.stage);
    scans.watch(() => this.render());
    this.render();
  }

  private render(): void {
    const { captures, running } = this.scans;
    const card = running?.card;
    if (running && card) {
      const name = nameOf(running);
      this.link.href = hrefOf(running.capture.dataset, card);
      this.name.textContent = name;
      this.stage.textContent = card.stage ? STAGE_LABEL[card.stage] : "";
      this.bar.setAttribute("aria-label", `${name} progress`);
      if (card.progress === null) this.bar.removeAttribute("value");
      else this.bar.value = card.progress;
      this.percent.textContent = card.progress === null ? "" : `${Math.round(100 * card.progress)}%`;
    }
    redraw(this.el, card ? "running" : captures ? "nothing" : "not known", () => {
      if (card) return [this.link, this.bar, this.percent];
      return captures && [icon("check"), h("span", null, "Nothing is running.")];
    });
  }
}

// ---- the page ----

/** Everything made so far, grouped by what was filmed. */
export class LibraryPage implements Page {
  readonly scans = true;
  readonly name = h("h1", null, "All scans");
  readonly main = h("div", { class: "main" });
  readonly tools: HTMLElement;
  readonly stage: HTMLElement;
  readonly details = h("div");
  private readonly api: Api;
  private readonly source: Scans;
  private readonly showDetails: () => void;
  private filter: Filter = "all";
  private query = "";
  private asTable = localStorage.getItem(LAYOUT) === "table";
  /** The results picked to compare, at most two. */
  private picked: string[] = [];
  /** The result whose details are shown. */
  private open: string | null = null;
  /** The captures, by dataset, that show all their results and not only the best. */
  private readonly unfolded = new Set<string>();
  private readonly filters = h("div");
  private readonly tray = h("div", { role: "status" });
  private readonly layouts: { table: boolean; button: HTMLButtonElement }[];
  private readonly search: HTMLInputElement;
  private readonly find: HTMLElement;
  private readonly list = h("div");
  private readonly tiles = h("div", { class: "tiles" });
  private readonly table = h("div", { class: "table-scroll" });
  /** One line per scan that was removed here, to undo it. */
  private readonly removed = h("div", { class: "removed", role: "status" });
  private readonly fresh: HTMLElement;
  private readonly single = h(
    "a",
    { class: "tile new", href: "#/one", "data-tip": "Drawings and model cost money, with your own key" },
    icon("image"),
    h("span", null, "Model from one photo"),
    h("small", null, "when you have no video"),
  );
  private readonly made = new Made(true);
  /** The captures with several results, by dataset. */
  private readonly groups = new Map<string, { el: HTMLElement; title: HTMLElement; tiles: HTMLElement }>();
  private readonly unwatch: () => void;
  private readonly abort = new AbortController();

  /** CHOSEN gets what someone dropped here to scan it; SHOW_DETAILS opens the panel that has them. */
  constructor(api: Api, scans: Scans, chosen: (what: Chosen) => void, showDetails: () => void) {
    this.api = api;
    this.source = scans;
    this.showDetails = showDetails;
    const layout = (table: boolean, image: string, label: string, tip: string) => ({
      table,
      button: iconButton(image, label, () => this.layOut(table), { class: undefined, "data-tip": tip }),
    });
    this.layouts = [
      layout(false, "layout-grid", "Cards", "As pictures"),
      layout(true, "table-2", "Table", "As a table"),
    ];
    this.tools = h(
      "div",
      { class: "tools" },
      this.filters,
      h("span", { class: "grow" }),
      this.tray,
      h(
        "div",
        { class: "segmented", role: "group", "aria-label": "Layout" },
        this.layouts.map(({ button }) => button),
      ),
    );
    this.search = searchField((query) => {
      this.query = query;
      this.render();
    });
    this.find = h("div", { class: "find" }, icon("search"), this.search);
    this.stage = h("div", { class: "page" }, this.find, this.list, this.removed);
    const { launcher, upload_limit } = api.session;
    this.fresh = h(
      "a",
      { class: "tile new", href: "#/new", "data-tip": `A video of up to ${bytes(upload_limit)}` },
      icon("plus"),
      h("span", null, "New scan"),
      h("small", null, "or drop a video or photos here"),
    );
    if (launcher) {
      // On the whole window: beside the pictures the browser would open the video in place of this page.
      const { signal } = this.abort;
      document.addEventListener("dragover", (e) => e.preventDefault(), { signal });
      document.addEventListener(
        "drop",
        (e) => {
          if (!e.dataTransfer?.types.includes("Files")) return;
          e.preventDefault();
          void dropped(e.dataTransfer).then(chosen);
        },
        { signal },
      );
    }
    this.unwatch = scans.watch(() => this.update());
    this.update();
    void scans.refresh();
  }

  dispose(): void {
    this.unwatch();
    this.abort.abort();
    this.source.picture(false);
  }

  /** What the search over everything finds here. */
  commands(): Command[] {
    return this.source.items.map((item) => ({
      label: nameOf(item),
      hint: [item.card && kindOf(item.card), item.card && item.capture.name].filter(Boolean).join(", "),
      run: () => {
        location.hash = hrefOf(item.capture.dataset, item.card);
      },
    }));
  }

  private update(): void {
    this.render();
    this.source.picture(true);
  }

  private layOut(table: boolean): void {
    this.asTable = table;
    localStorage.setItem(LAYOUT, table ? "table" : "cards");
    this.render();
  }

  private render(): void {
    const { items } = this.source;
    // What was picked may be gone.
    this.picked = this.picked.filter((id) => items.some((i) => i.card?.result === id));
    this.renderFilters(items);
    for (const { table, button } of this.layouts)
      button.setAttribute("aria-pressed", String(table === this.asTable));
    this.find.hidden = !items.length;
    keepFocus(this.list, () => this.renderList(items));
    this.renderPicked(items);
    keepFocus(this.details, () => this.renderDetails(items));
  }

  private renderFilters(items: Item[]): void {
    const counts = (Object.keys(FILTERS) as Filter[])
      .map((key) => ({ key, n: items.filter(FILTERS[key].test).length }))
      .filter(({ n }) => n > 0);
    if (!counts.some(({ key }) => key === this.filter)) this.filter = "all";
    redraw(this.filters, JSON.stringify([counts, this.filter]), () => {
      if (counts.length < 3) return null; // everything is of one kind
      const options = counts.map(({ key, n }) => ({ key, label: `${FILTERS[key].label} ${n}` }));
      return segmented("Show", options, this.filter, (key) => {
        this.filter = key;
        this.render();
        this.filters.querySelector<HTMLElement>(`[data-key=${key}]`)?.focus();
      }).el;
    });
  }

  // ---- the list ----

  private renderList(items: Item[]): void {
    const { captures, problem } = this.source;
    if (!captures)
      return redraw(this.list, `none ${problem}`, () =>
        problem === null
          ? notice("busy", "Loading scans")
          : notice("failed", "The scans did not load", h("p", null, problem)),
      );
    if (!items.length) return redraw(this.list, "nothing", () => this.nothing());
    const shown = items.filter((item) => FILTERS[this.filter].test(item) && mentions(item, this.query));
    if (!shown.length)
      return redraw(this.list, "no match", () =>
        notice(
          "empty",
          "No scan matches",
          h("button", { type: "button", onclick: () => this.showAll() }, "Show all scans"),
        ),
      );
    if (this.asTable) this.renderTable(shown);
    else this.renderTiles(shown);
    redraw(this.list, this.asTable ? "table" : "tiles", () => (this.asTable ? this.table : this.tiles));
  }

  private nothing(): (HTMLElement | false)[] {
    const { launcher } = this.api.session;
    // Where one can be started, the tiles that do so say enough.
    if (launcher) return [h("div", { class: "tiles" }, this.fresh, this.single)];
    return [
      notice(
        "empty",
        "No scans yet",
        h("p", null, "Start the app with --root on a folder that holds scans."),
      ),
    ];
  }

  private showAll(): void {
    this.filter = "all";
    this.query = this.search.value = "";
    this.render();
    this.search.focus();
  }

  private renderTiles(shown: Item[]): void {
    const wall = [...Map.groupBy(shown, (item) => item.capture)].map(([capture, items]) => {
      if (!this.unfolded.has(capture.dataset)) return this.tile(bestOf(items), items.length);
      const group = this.group(capture);
      arrange(
        group.tiles,
        items.map((item) => this.tile(item)),
      );
      return group.el;
    });
    const all = this.filter === "all" && !this.query;
    arrange(this.tiles, all && this.api.session.launcher ? [this.fresh, this.single, ...wall] : wall);
    this.tiles.classList.toggle("picking", this.picked.length > 0);
  }

  private group(capture: Capture): { el: HTMLElement; tiles: HTMLElement } {
    const { dataset, name, runs } = capture;
    let group = this.groups.get(dataset);
    if (!group) {
      const [title, tiles] = [h("h2"), h("div", { class: "tiles" })];
      const fold = h(
        "button",
        { type: "button", class: "quiet small", onclick: () => this.unfold(dataset, false) },
        "Show only the best",
      );
      const head = h("div", { class: "capture-head" }, title, fold, this.removeButton(capture));
      group = { el: h("section", { class: "capture" }, head, tiles), title, tiles };
      this.groups.set(dataset, group);
    }
    group.el.setAttribute("aria-label", name);
    redraw(group.title, JSON.stringify([name, runs.length]), () => [
      name,
      h("small", { class: "hint" }, `${runs.length} results`),
    ]);
    return group;
  }

  /** Show all results of the capture DATASET, or only its best. */
  private unfold(dataset: string, all: boolean): void {
    if (all) this.unfolded.add(dataset);
    else this.unfolded.delete(dataset);
    this.render();
    const box = all ? this.groups.get(dataset)!.el : this.tiles.querySelector(`[data-of="all-${dataset}"]`);
    (all ? box?.querySelector<HTMLElement>("button") : (box as HTMLElement | null))?.focus();
  }

  /** The card of ITEM, which stands for all STANDS_FOR results of its capture; 0: only for itself, below the
   * capture's heading. */
  private tile(item: Item, standsFor = 0): HTMLElement {
    const { capture, card } = item;
    const key = keyOf(item);
    const name = standsFor > 1 ? capture.name : nameOf(item);
    const open = this.open === key;
    const form = formOf(card);
    return this.made.of(item, [name, this.picked.includes(key), open, standsFor], (picture) =>
      h(
        "article",
        { class: `tile${open ? " open" : ""}` },
        h(
          "a",
          { href: hrefOf(capture.dataset, card), "data-of": key },
          picture,
          form && h("span", { class: "form" }, formLabel(form)),
          h(
            "div",
            { class: "text" },
            h("b", null, h("span", { class: "cut" }, name)),
            // What says that a mesh is outdated is read whole, so it wraps.
            h("small", null, dot(card), h("span", card?.outdated ? {} : { class: "cut" }, lineOf(item))),
          ),
        ),
        progressOf(item, name),
        standsFor > 1 &&
          h(
            "button",
            {
              type: "button",
              class: "quiet small all",
              "data-of": `all-${capture.dataset}`,
              onclick: () => this.unfold(capture.dataset, true),
            },
            `All ${standsFor} results`,
          ),
        card && this.pick(card, name),
        card && this.info(card, name),
        standsFor > 0 && this.removeButton(capture, key), // else the capture's heading has it
      ),
    );
  }

  /** The button that takes the scan of CAPTURE out of the gallery; a comparison is no scan. */
  private removeButton({ dataset, name, kind }: Capture, of = dataset): HTMLElement | null {
    if (kind !== "dataset") return null;
    return iconButton("folder-minus", `Remove ${name}`, () => this.askRemove(dataset), {
      class: "quiet square remove",
      "data-tip": "Remove from the gallery",
      "data-of": `remove-${of}`,
    });
  }

  /** The box that picks a result to compare; one without a finished file cannot be. */
  private pick(card: Card, name: string): HTMLElement | null {
    if (!comparable(card)) return null;
    const { result } = card;
    const checked = this.picked.includes(result);
    const onchange = () => {
      this.picked = checked ? this.picked.filter((r) => r !== result) : [...this.picked, result].slice(-2);
      this.render();
    };
    return h(
      "label",
      { class: "check pick" },
      h("input", { type: "checkbox", "data-of": result, "aria-label": `Compare ${name}`, checked, onchange }),
      "Compare",
    );
  }

  private info({ result }: Card, name: string): HTMLElement {
    const open = this.open === result;
    return iconButton("info", `How ${name} was made`, () => this.show(open ? null : result), {
      class: "quiet square about",
      "data-of": result,
      "aria-pressed": String(open),
    });
  }

  private renderTable(shown: Item[]): void {
    const state = shown.map((item) => [nameOf(item), item.capture.name, { ...item.card, progress: null }]);
    redraw(this.table, JSON.stringify([state, this.picked, this.open]), () => {
      const columns = ["Name", "Scan", "State", "Preset", "Created", "Time", "Scores", ""];
      return h(
        "table",
        { class: "list" },
        h(
          "thead",
          null,
          h(
            "tr",
            null,
            columns.map((c) =>
              h("th", { scope: "col", class: c === "Created" || c === "Time" ? "num" : null }, c),
            ),
          ),
        ),
        h(
          "tbody",
          null,
          shown.map((item) => this.tableRow(item)),
        ),
      );
    });
  }

  private tableRow(item: Item): HTMLElement {
    const { capture, card } = item;
    const key = keyOf(item);
    const name = nameOf(item);
    const scores = Object.entries(card?.scores ?? {}).flatMap(([k, v], i) => [
      i > 0 && ", ",
      term(scoreName(k, true), scoreHelp(k)),
      ` ${valueText(k, v)}`,
    ]);
    return h(
      "tr",
      { class: this.open === key ? "open" : undefined },
      h("th", { scope: "row" }, h("a", { href: hrefOf(capture.dataset, card), "data-of": key }, name)),
      h("td", null, capture.name),
      h("td", null, h("div", { class: "state" }, dot(card), lineOf(item, true))),
      h("td", null, card?.preset ?? (card ? "not known" : "")),
      h("td", { class: "num" }, card ? date(card.created) : ""),
      h("td", { class: "num" }, card?.duration_s ? duration(1000 * card.duration_s) : ""),
      h("td", null, scores),
      h(
        "td",
        null,
        h(
          "div",
          { class: "quick" },
          card && this.pick(card, name),
          card && this.info(card, name),
          this.removeButton(capture, key),
        ),
      ),
    );
  }

  // ---- remove ----

  private askRemove(dataset: string): void {
    const capture = this.source.captures?.find((c) => c.dataset === dataset);
    if (!capture) return;
    const own = capture.runs.filter((card) => card.dataset === dataset).length; // others are in projects of their own
    const root = this.api.session.roots.find((r) => r.label === capture.root)!.name;
    const problem = h("p", { class: "problem", role: "alert" });
    const remove = async () => {
      problem.textContent = "";
      go.disabled = true;
      try {
        const removal = await this.api.remove(dataset);
        await this.source.refresh();
        box.close();
        this.offerUndo(capture, removal);
      } catch (error) {
        problem.textContent = (error as Error).message;
        go.disabled = false;
      }
    };
    const go = h("button", { type: "button", class: "danger", onclick: () => remove() }, "Remove");
    const box = dialog(
      `Remove ${capture.name}?`,
      h(
        "p",
        null,
        `Moves the scan${own > 1 ? ` and its ${own} results` : ""} to the .removed folder in ${root}. Nothing is deleted.`,
      ),
      problem,
      h(
        "div",
        { class: "buttons" },
        go,
        h("button", { type: "button", onclick: () => box.close() }, "Cancel"),
      ),
    );
  }

  private offerUndo({ dataset, name }: Capture, { removal, folder }: Removal): void {
    const problem = h("p", { class: "problem", role: "alert" });
    const undo = h("button", { type: "button", onclick: () => back() }, "Undo");
    const line = h(
      "div",
      null,
      h("p", null, `Removed ${name}. Its files are in ${folder}.`),
      undo,
      iconButton("x", "Dismiss", () => {
        line.remove();
        this.search.focus();
      }),
      problem,
    );
    const back = async () => {
      problem.textContent = "";
      undo.disabled = true;
      try {
        await this.api.undoRemoval(removal);
      } catch (error) {
        problem.textContent = (error as Error).message;
        undo.disabled = false;
        return;
      }
      await this.source.refresh();
      line.remove();
      const item = this.source.items.find((i) => i.capture.dataset === dataset);
      const link = item && this.list.querySelector<HTMLElement>(`a[data-of="${CSS.escape(keyOf(item))}"]`);
      (link ?? this.search).focus(); // a filter may hide it
    };
    this.removed.append(line);
    undo.focus();
  }

  // ---- compare ----

  private renderPicked(items: Item[]): void {
    const [a, b] = this.picked.map((id) => nameOf(items.find((i) => i.card?.result === id)!));
    const { launcher } = this.api.session;
    redraw(this.main, b ? this.picked.join() : "new", () => {
      if (!b) return launcher && h("a", { class: "button primary", href: "#/new" }, icon("plus"), "New scan");
      const href = `#/compare/${this.picked.map(encodeURIComponent).join("/")}`;
      return h("a", { class: "button primary", href }, icon("columns-2"), "Compare");
    });
    const enough = items.filter((i) => comparable(i.card)).length > 1;
    redraw(this.tray, JSON.stringify([a, b, enough]), () => {
      if (!a) return enough && h("span", { class: "hint wide" }, "Tick two results to compare them");
      return [
        h("span", null, b ? `${a} and ${b}` : `${a}: tick another result`),
        iconButton("x", "Clear the selection", () => {
          this.picked = [];
          this.render();
        }),
      ];
    });
  }

  // ---- details ----

  private show(result: string | null): void {
    this.open = result;
    this.render();
    if (result) this.showDetails();
  }

  /** Close the details, and go back to the button that opened them. */
  private hide(): void {
    const before = this.open;
    this.show(null);
    if (before) this.list.querySelector<HTMLElement>(`button[data-of="${CSS.escape(before)}"]`)?.focus();
  }

  private renderDetails(items: Item[]): void {
    this.details.hidden = !items.length; // there is no result to ask about
    const item = items.find((i) => i.card?.result === this.open);
    const state = item && [
      nameOf(item),
      item.capture.name,
      item.capture.photo,
      { ...item.card, progress: null },
    ];
    redraw(this.details, JSON.stringify(state ?? null), () =>
      item?.card
        ? this.how(item, item.card)
        : h("p", { class: "about-scan hint" }, "A result's info button shows its settings here."),
    );
  }

  private how(item: Item, card: Card): HTMLElement {
    const name = nameOf(item);
    const facts: [string, string | null | undefined | false][] = [
      ["State", stateOf(card)],
      ["Kind", kindOf(card)],
      ["Scan", item.capture.name],
      [card.route === "created" ? "Generator" : "Preset", card.preset ?? "not known"],
      ["Created", date(card.created)],
      ["Time", !!card.duration_s && duration(1000 * card.duration_s)],
    ];
    const scores = Object.entries(card.scores).map(([k, v]): [Node | string, string] => [
      term(scoreName(k), scoreHelp(k)),
      score(v),
    ]);
    const used = h("div", null, h("p", { class: "hint" }, "Loading…"));
    const text = h("pre", { class: "command", tabIndex: 0, "aria-label": "Command" });
    const command = section("scan-command", "Command", text, false);
    command.el.hidden = true;
    this.api.settings(card.result).then(
      (found) => {
        fill(used, settingsList(card, found));
        text.textContent = found.command;
        command.el.hidden = found.command === null || card.settings !== "recorded";
      },
      (error: Error) => fill(used, h("p", { class: "problem" }, error.message)),
    );
    return h(
      "div",
      { role: "group", "aria-label": `How ${name} was made` },
      h(
        "div",
        { class: "about-scan" },
        face(item, true),
        h(
          "div",
          { class: "side-head" },
          h("h2", { class: "cut" }, name),
          iconButton("x", "Close", () => this.hide()),
        ),
        card.problem && h("p", { class: "problem" }, card.problem),
        h("a", { class: "button", href: hrefOf(item.capture.dataset, card) }, "Open"),
        card.run &&
          this.api.session.launcher &&
          h(
            "a",
            { class: "button", href: `#/new/${encodeURIComponent(card.run)}` },
            icon("refresh-cw"),
            "Run again with changes",
          ),
      ),
      section("scan-about", "About", factsTable(facts.filter((row): row is [string, string] => !!row[1]))).el,
      scores.length > 0 && section("scan-scores", "Scores", factsTable(scores)).el,
      section("scan-settings", "Settings used", used).el,
      command.el,
    );
  }
}

/** The settings of a result: what differs from its preset, then the rest, or what is not known. */
function settingsList(card: Card, { values, version }: Settings): (Node | false)[] {
  if (card.route === "created")
    return [h("p", null, "Generated by an AI model from pictures. Parts no picture shows are invented.")];
  if (card.settings === "unknown") return [h("p", null, "The settings of this result were not recorded.")];
  const table = (rows: SettingValue[]) =>
    h(
      "table",
      { class: "facts-table" },
      rows.map((r) =>
        h(
          "tr",
          null,
          h("th", { scope: "row" }, term(r.label, r.help)),
          h(
            "td",
            null,
            settingText(r.value),
            r.changed && h("small", null, ` preset: ${settingText(r.default)}`),
          ),
        ),
      ),
    );
  const changed = values.filter((v) => v.changed);
  const rest = values.filter((v) => !v.changed);
  if (card.settings === "partial") return [h("p", null, "Only these settings were recorded."), table(values)];
  return [
    h("h3", null, changed.length ? "Changed from the preset" : `All as in the preset “${card.preset}”`),
    changed.length > 0 && table(changed),
    h(
      "details",
      null,
      h("summary", null, `${changed.length ? "The rest" : "All settings"} (${rest.length})`),
      table(rest),
    ),
    version !== null && version !== "unknown" && h("p", { class: "hint" }, `Made with mini-mesh ${version}`),
  ];
}
