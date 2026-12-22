import type { Api } from "../net/api";
import type { Files } from "../net/files";
import type { Capture, Card, Settings, SettingValue } from "../protocol.gen";
import type { Gpu } from "../render/gpu";
import { fill, h, redraw, segmented } from "../ui/dom";
import { bytes, date, duration, score, settingName } from "../ui/format";
import { icon, iconButton } from "../ui/icons";
import type { Command } from "../ui/palette";
import { topBar } from "../ui/top";
import { Pictures } from "./pictures";
import { bigFacts, notice, STAGE_LABEL } from "./view";

const POLL_MS = 3000; // while a run goes on
const LAYOUT = "mm-gallery";
const STATUS = {
  queued: "waiting",
  running: "running",
  done: "finished",
  failed: "failed",
  stopped: "stopped",
};
const KIND = { mesh: "Mesh", splat: "Splats", field: "Radiance field" };

/** A result, or a capture without one, with where it belongs. */
interface Item {
  capture: Capture;
  card: Card | null;
}
type Filter = "all" | "mesh" | "splat" | "running" | "unfinished" | "unscanned" | "comparison";
const FILTERS: Record<Filter, { label: string; test: (item: Item) => boolean }> = {
  all: { label: "All", test: () => true },
  mesh: { label: "Meshes", test: ({ card }) => card?.kind === "mesh" },
  splat: { label: "Splats", test: ({ card }) => card?.kind === "splat" },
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
    : `#/dataset/${encodeURIComponent(dataset)}${card?.artifact ? `/result/${encodeURIComponent(card.artifact)}` : ""}`;

/** A setting as text; what the pipeline decided itself is not recorded as a value. */
export const settingText = (value: SettingValue["value"]): string => {
  if (value === null) return "automatic";
  if (typeof value === "boolean") return value ? "on" : "off";
  return Array.isArray(value) ? value.join(", ") : String(value);
};

/** Everything made so far, grouped by what was filmed. */
export class GalleryView {
  readonly el: HTMLElement;
  private readonly api: Api;
  private readonly chosen: (file: File) => void;
  private readonly pictures: Pictures;
  private captures: Capture[] | null = null;
  private filter: Filter = "all";
  private query = "";
  private table = localStorage.getItem(LAYOUT) === "table";
  /** The results picked to compare, at most two. */
  private picked: string[] = [];
  /** The result whose details are open. */
  private open: string | null = null;
  private readonly filters = h("div");
  private readonly list = h("div", { class: "made" }, notice("busy", "Looking for what is there"));
  private readonly drawer = h("div", { class: "drawers" });
  private readonly tray = h("div", { class: "tray", role: "status" });
  private readonly tiles = new Map<string, { state: string; el: HTMLElement }>();
  private timer = 0;
  private closed = false;

  /** CHOSEN gets a video that someone dropped here to scan it. */
  constructor(api: Api, files: Files, gpu: Gpu, chosen: (file: File) => void) {
    this.api = api;
    this.chosen = chosen;
    this.pictures = new Pictures(api, files, gpu, () => void this.load());
    const layout = segmented(
      "Layout",
      [
        { key: "cards", label: "Cards" },
        { key: "table", label: "Table" },
      ],
      this.table ? "table" : "cards",
      (key) => {
        this.table = key === "table";
        localStorage.setItem(LAYOUT, key);
        layout.set(key);
        this.render();
      },
    );
    const search = h("input", {
      type: "search",
      placeholder: "Search",
      "aria-label": "Search what is here",
      oninput: () => {
        this.query = search.value.trim().toLowerCase();
        this.render();
      },
    });
    const { launcher } = api.session;
    this.el = h(
      "div",
      {
        class: `workspace gallery${launcher ? "" : " alone"}`,
        ondragover: (e: DragEvent) => launcher && e.preventDefault(),
        ondrop: (e: DragEvent) => {
          const file = e.dataTransfer?.files[0];
          if (!launcher || !file) return;
          e.preventDefault();
          this.chosen(file);
        },
      },
      topBar(true, null, null),
      launcher && this.welcome(),
      h(
        "main",
        { class: "beside" },
        h("div", { class: "find" }, h("h1", null, "Made so far"), search, layout.el, this.filters),
        this.list,
        this.tray,
      ),
      this.drawer,
    );
    void this.load();
  }

  dispose(): void {
    this.closed = true;
    clearTimeout(this.timer);
    this.pictures.stop();
  }

  /** What the search over everything finds here. */
  commands(): Command[] {
    return this.items.map((item) => ({
      label: item.card?.name ?? item.capture.name,
      hint: [item.card?.kind && KIND[item.card.kind], item.card && item.capture.name]
        .filter(Boolean)
        .join(", "),
      run: () => {
        location.hash = hrefOf(item.capture.dataset, item.card);
      },
    }));
  }

  private welcome(): HTMLElement {
    const file = h("input", {
      type: "file",
      accept: "video/*",
      class: "unseen",
      onchange: () => file.files?.[0] && this.chosen(file.files[0]),
    });
    return h(
      "section",
      { class: "task", "aria-label": "Start here" },
      h(
        "div",
        { class: "body" },
        h("h2", null, "Film an object, get a 3D model"),
        h(
          "div",
          { class: "drop" },
          icon("film"),
          h("p", null, "Drop a video here"),
          h("label", { class: "button" }, file, "Choose a file"),
          h("small", { class: "hint" }, `up to ${bytes(this.api.session.upload_limit)}`),
        ),
        h(
          "p",
          { class: "hint" },
          "Walk all the way round it, slowly, in even light. The rest runs by itself.",
        ),
      ),
      h(
        "footer",
        { class: "next" },
        h("a", { class: "button primary", href: "#/new" }, icon("plus"), "New scan"),
      ),
    );
  }

  private async load(): Promise<void> {
    clearTimeout(this.timer);
    try {
      this.captures = (await this.api.gallery()).captures;
    } catch (error) {
      if (this.closed) return;
      if (!this.captures)
        fill(this.list, notice("failed", "The list did not load", h("p", null, (error as Error).message)));
      this.timer = window.setTimeout(() => void this.load(), POLL_MS);
      return;
    }
    if (this.closed) return;
    this.render();
    this.pictures.want(this.captures);
    if (this.items.some(FILTERS.running.test))
      this.timer = window.setTimeout(() => void this.load(), POLL_MS);
  }

  private get items(): Item[] {
    return (this.captures ?? []).flatMap((capture): Item[] =>
      capture.runs.length ? capture.runs.map((card) => ({ capture, card })) : [{ capture, card: null }],
    );
  }

  private matches(item: Item): boolean {
    const { capture, card } = item;
    const text = `${capture.name} ${card?.name ?? ""} ${card?.preset ?? ""}`.toLowerCase();
    return FILTERS[this.filter].test(item) && text.includes(this.query);
  }

  // ---- the list ----

  private render(): void {
    if (!this.captures) return;
    const { items } = this;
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
    const shown = items.filter((item) => this.matches(item));
    if (!shown.length) fill(this.list, this.nothing(items.length > 0));
    else if (this.table) this.renderTable(shown);
    else this.renderCards(shown);
    this.renderTray();
    this.renderDetails();
  }

  private nothing(filtered: boolean): HTMLElement {
    if (filtered) return notice("empty", "Nothing here matches");
    const { launcher } = this.api.session;
    return notice(
      "empty",
      "Nothing here yet",
      h(
        "p",
        null,
        launcher ? "Your first model appears here." : "Open the viewer on a folder that holds scans.",
      ),
    );
  }

  private renderCards(shown: Item[]): void {
    const groups = Map.groupBy(shown, (item) => item.capture);
    const wall = [...groups].map(([capture, items]) => {
      const tiles = items.map((item) => this.tile(item));
      if (capture.runs.length < 2) return tiles[0];
      return h(
        "section",
        { class: "capture", "aria-label": capture.name },
        h("h2", null, capture.name, h("small", { class: "hint" }, `${capture.runs.length} results`)),
        h("div", { class: "tiles" }, tiles),
      );
    });
    const focused = document.activeElement;
    fill(this.list, h("div", { class: "tiles" }, wall));
    if (focused instanceof HTMLElement && this.list.contains(focused)) focused.focus();
  }

  /** The tile of ITEM, made again only when something about it changed. */
  private tile(item: Item): HTMLElement {
    const { capture, card } = item;
    const key = card?.result ?? capture.dataset;
    const state = JSON.stringify([card, capture.photo, this.picked.includes(key), this.open === key]);
    const known = this.tiles.get(key);
    if (known?.state === state) return known.el;
    const name = card?.name ?? capture.name;
    const el = h(
      "article",
      { class: `tile${this.open === key ? " open" : ""}` },
      h(
        "a",
        { href: hrefOf(item.capture.dataset, item.card), class: "face" },
        this.face(item),
        h("b", null, name),
        h("small", { class: "hint" }, this.about(item)),
      ),
      card?.progress != null &&
        h("progress", { max: 1, value: card.progress, "aria-label": `${name} progress` }),
      card &&
        h(
          "div",
          { class: "quick" },
          this.pick(card),
          iconButton("info", `How ${name} was made`, () => this.show(this.open === key ? null : key), {
            "aria-expanded": String(this.open === key),
          }),
        ),
    );
    this.tiles.set(key, { state, el });
    return el;
  }

  /** The picture of a result, which turns with the pointer, or else the photo of what was filmed. */
  private face({ capture, card }: Item): HTMLElement {
    if (card?.picture) {
      const { frames } = card;
      const strip = h("span", {
        class: "strip",
        style: `background-image: url("${encodeURI(card.picture)}"); background-size: ${100 * frames}% 100%`,
        onpointermove: (e: PointerEvent) => {
          const box = strip.getBoundingClientRect();
          const at = Math.min(
            frames - 1,
            Math.max(0, Math.floor(((e.clientX - box.x) / box.width) * frames)),
          );
          strip.style.backgroundPositionX = `${(100 * at) / Math.max(1, frames - 1)}%`;
        },
        onpointerleave: () => {
          strip.style.backgroundPositionX = "0";
        },
      });
      return strip;
    }
    if (capture.photo) return h("img", { src: capture.photo, alt: "", loading: "lazy" });
    return h("span", { class: "blank" }, icon(capture.kind === "comparison" ? "columns-2" : "image"));
  }

  /** What there is to say about ITEM in one line. */
  private about({ capture, card }: Item): (Node | string | false)[] {
    if (!card) return [capture.kind === "comparison" ? "Comparison" : "Not scanned yet"];
    if (card.status === "done") {
      const scores = Object.entries(card.scores).slice(0, 1);
      return [
        [card.kind && KIND[card.kind], card.preset, ...scores.map(([k, v]) => scoreText(k, v))]
          .filter(Boolean)
          .join(" · "),
      ];
    }
    const at = card.stage ? `, ${STAGE_LABEL[card.stage]}` : "";
    return [h("span", { class: `status ${card.status}` }, `${STATUS[card.status]}${at}`)];
  }

  private pick({ result, name, status }: Card): HTMLElement | null {
    if (status !== "done") return h("span");
    const onchange = () => {
      if (this.picked.includes(result)) this.picked = this.picked.filter((r) => r !== result);
      else this.picked = [...this.picked, result].slice(-2);
      this.render();
      this.list.querySelector<HTMLElement>(`[data-pick="${CSS.escape(result)}"]`)?.focus();
    };
    const checked = this.picked.includes(result);
    return h(
      "label",
      { class: "check" },
      h("input", {
        type: "checkbox",
        "data-pick": result,
        "aria-label": `Compare ${name}`,
        checked,
        onchange,
      }),
      "Compare",
    );
  }

  private renderTable(shown: Item[]): void {
    const row = (item: Item) => {
      const { capture, card } = item;
      const key = card?.result ?? capture.dataset;
      const name = card?.name ?? capture.name;
      return h(
        "tr",
        { class: this.open === key ? "open" : undefined },
        h("th", { scope: "row" }, h("a", { href: hrefOf(item.capture.dataset, item.card) }, name)),
        h("td", null, capture.name),
        h("td", null, card?.status === "done" ? (card.kind ? KIND[card.kind] : "") : this.about(item)),
        h("td", null, card?.preset ?? (card ? "not known" : "")),
        h("td", { class: "num" }, card ? date(card.created) : ""),
        h("td", { class: "num" }, card?.duration_s ? duration(1000 * card.duration_s) : ""),
        h(
          "td",
          { class: "num" },
          Object.entries(card?.scores ?? {})
            .map(([k, v]) => scoreText(k, v))
            .join(", "),
        ),
        h(
          "td",
          null,
          card &&
            h(
              "div",
              { class: "quick" },
              this.pick(card),
              iconButton("info", `How ${name} was made`, () => this.show(this.open === key ? null : key), {
                "aria-expanded": String(this.open === key),
              }),
            ),
        ),
      );
    };
    const columns = ["Name", "Capture", "What", "Preset", "Made", "Took", "Scores", ""];
    fill(
      this.list,
      h(
        "div",
        { class: "paper table-scroll" },
        h(
          "table",
          { class: "list" },
          h(
            "thead",
            null,
            h(
              "tr",
              null,
              columns.map((c) => h("th", { scope: "col" }, c)),
            ),
          ),
          h("tbody", null, shown.map(row)),
        ),
      ),
    );
  }

  // ---- compare ----

  private renderTray(): void {
    const cards = this.picked.flatMap((id) => this.items.find((i) => i.card?.result === id)?.card ?? []);
    this.picked = cards.map((c) => c.result);
    redraw(this.tray, this.picked.join(), () => {
      if (!cards.length) return null;
      const [a, b] = cards;
      return [
        h("span", null, b ? `${a.name} and ${b.name}` : `${a.name}, and which other one?`),
        b &&
          h(
            "a",
            {
              class: "button primary",
              href: `#/compare/${encodeURIComponent(a.result)}/${encodeURIComponent(b.result)}`,
            },
            icon("columns-2"),
            "Compare them",
          ),
        iconButton("x", "Compare nothing", () => {
          this.picked = [];
          this.render();
        }),
      ];
    });
  }

  // ---- details ----

  private show(result: string | null): void {
    const before = this.open;
    this.open = result;
    this.render();
    if (result) this.drawer.querySelector<HTMLElement>("button")?.focus();
    else if (before) this.list.querySelector<HTMLElement>(`[data-pick="${CSS.escape(before)}"]`)?.focus();
  }

  private renderDetails(): void {
    const item = this.items.find((i) => i.card?.result === this.open);
    redraw(this.drawer, JSON.stringify(item?.card ?? null), () => {
      if (!item?.card) return null;
      const { card } = item;
      const settings = h("section", null, h("p", { class: "hint" }, "Reading the settings…"));
      this.api.settings(card.result).then(
        (found) => fill(settings, settingsList(card, found)),
        (error: Error) => fill(settings, h("p", { class: "problem" }, error.message)),
      );
      const facts: [string, string][] = Object.entries(card.scores).map(([k, v]) => [scoreName(k), score(v)]);
      return h(
        "aside",
        { class: "drawer", "aria-label": `How ${card.name} was made` },
        h(
          "header",
          null,
          h("h2", null, card.name),
          iconButton("x", "Close", () => this.show(null)),
        ),
        h(
          "div",
          { class: "body" },
          h(
            "section",
            null,
            this.face(item),
            h(
              "p",
              { class: "hint" },
              [
                card.kind && KIND[card.kind],
                STATUS[card.status],
                date(card.created),
                card.duration_s && `took ${duration(1000 * card.duration_s)}`,
              ]
                .filter(Boolean)
                .join(" · "),
            ),
            card.problem && h("p", { class: "problem" }, card.problem),
            facts.length > 0 && bigFacts(facts),
            h(
              "div",
              { class: "buttons" },
              h("a", { class: "button primary", href: hrefOf(item.capture.dataset, item.card) }, "Open"),
              card.run &&
                this.api.session.launcher &&
                h(
                  "a",
                  { class: "button", href: `#/new/${encodeURIComponent(card.run)}` },
                  icon("refresh-cw"),
                  "Run again with changes",
                ),
            ),
            settings,
          ),
        ),
      );
    });
  }
}

const UNIT = /_(mm|cm|m)$/;
/** A score's name in a score file as words, with its unit unless BARE. */
export const scoreName = (key: string, bare = false): string => {
  if (/^(psnr|ssim|lpips)$/.test(key)) return key.toUpperCase();
  return key.replace(UNIT, bare ? "" : " in $1").replaceAll("_", " ");
};
const scoreText = (key: string, value: number): string =>
  [scoreName(key, true), score(value), UNIT.exec(key)?.[1]].filter(Boolean).join(" ");

/** The settings of a result: what differs from its preset, then the rest, or what is not known. */
function settingsList(card: Card, { values, command, version }: Settings): (Node | false | null)[] {
  if (card.settings === "unknown")
    return [h("p", null, "The settings of this result were never recorded, so they are not known.")];
  const table = (rows: SettingValue[]) =>
    h(
      "table",
      { class: "facts-table" },
      rows.map((r) =>
        h(
          "tr",
          { title: `${r.label} (${r.flag})` },
          h("th", { scope: "row" }, settingName(r.flag)),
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
  if (card.settings === "partial")
    return [
      h("p", null, "Only part of the settings can be read from its files. The rest was never recorded."),
      table(values),
    ];
  return [
    h("h3", null, changed.length ? "Changed from the preset" : `As preset ${card.preset} sets it`),
    changed.length > 0 && table(changed),
    h(
      "details",
      null,
      h("summary", null, `${changed.length ? "The rest" : "All settings"} (${rest.length})`),
      table(rest),
    ),
    command !== null &&
      h(
        "details",
        null,
        h("summary", null, "Command"),
        h("pre", { class: "command", tabIndex: 0, "aria-label": "Command" }, command),
      ),
    version !== null && h("p", { class: "hint" }, `Made with mini-mesh ${version}`),
  ];
}
