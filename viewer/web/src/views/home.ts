import type { DatasetSummary, RunIndex, RunSummary } from "../protocol.gen";
import { fill, h } from "../ui/dom";
import { date } from "../ui/format";
import { notice } from "./view";

/** Every run started from the viewer and every dataset found under the roots. */
export class HomeView {
  readonly el = h("div", { class: "page home" });
  private readonly lists = h("div");
  private readonly launcher: boolean;
  private index: RunIndex | null = null;
  private query = "";

  constructor(launcher: boolean) {
    this.launcher = launcher;
    const oninput = (e: Event) => {
      this.query = (e.target as HTMLInputElement).value.trim().toLowerCase();
      this.render();
    };
    this.el.append(
      h(
        "div",
        { class: "page-head" },
        h("h1", null, "Runs and datasets"),
        h("input", {
          type: "search",
          placeholder: "Filter by name or path",
          "aria-label": "Filter by name or path",
          oninput,
        }),
        launcher && h("a", { class: "button primary", href: "#/new" }, "New run"),
      ),
      this.lists,
    );
    fill(this.lists, notice("busy", "Reading the roots"));
  }

  show(index: RunIndex): void {
    this.index = index;
    this.render();
  }

  fail(message: string): void {
    fill(this.lists, notice("failed", "The list did not load", h("p", null, message)));
  }

  private matches(item: RunSummary | DatasetSummary): boolean {
    return `${item.title} ${item.root}/${item.path}`.toLowerCase().includes(this.query);
  }

  private render(): void {
    if (!this.index) return;
    const runs = this.index.runs.filter((r) => this.matches(r)).sort((a, b) => b.created - a.created);
    const found = this.index.datasets.filter((d) => this.matches(d)).sort((a, b) => b.modified - a.modified);
    const comparisons = found.filter((d) => d.kind === "benchmark");
    const datasets = found.filter((d) => d.kind === "dataset");
    if (!this.index.runs.length && !this.index.datasets.length)
      return fill(
        this.lists,
        notice(
          "empty",
          "Nothing here yet",
          h(
            "p",
            null,
            this.launcher
              ? "Start a run, or open the viewer on a directory that holds datasets."
              : "Open the viewer on a directory that holds datasets.",
          ),
        ),
      );
    if (!runs.length && !found.length)
      return fill(this.lists, notice("empty", `Nothing matches “${this.query}”`));
    fill(
      this.lists,
      runs.length > 0 &&
        table(
          "Runs",
          ["Name", "Preset", "Status", "Started"],
          runs.map((r) => [
            h("a", { href: `#/run/${r.id}` }, r.title),
            r.spec.preset,
            h("span", { class: `status ${r.status}` }, r.status === "cancelled" ? "stopped" : r.status),
            date(r.created),
          ]),
        ),
      comparisons.length > 0 && this.datasetTable("Comparisons", comparisons),
      datasets.length > 0 && this.datasetTable("Datasets", datasets),
    );
  }

  private datasetTable(title: string, items: DatasetSummary[]): HTMLElement {
    return table(
      title,
      ["Name", "Root", "Changed"],
      items.map((d) => [h("a", { href: `#/dataset/${d.id}` }, d.title), d.root, date(d.modified)]),
    );
  }
}

function table(title: string, columns: string[], rows: (Node | string)[][]): HTMLElement {
  return h(
    "section",
    null,
    h("h2", null, title, h("span", { class: "tally" }, rows.length)),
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
            columns.map((c) => h("th", { scope: "col" }, c)),
          ),
        ),
        h(
          "tbody",
          null,
          rows.map((cells) =>
            h(
              "tr",
              null,
              cells.map((c, i) => (i ? h("td", null, c) : h("th", { scope: "row" }, c))),
            ),
          ),
        ),
      ),
    ),
  );
}
