import uPlot from "uplot";
import type { Series } from "../protocol.gen";
import { css, h } from "../ui/dom";
import { scoreHelp } from "../ui/scores";
import { term } from "../ui/tip";

const HEIGHT = 120;
const FEW = 15; // values, below which they are marked
const COLOURS = ["--fg", "--pick", "--flag-hull", "--ok", "--flag-border", "--extra", "--muted"];
/** What the trainer logs beside its results. */
const UNUSED = /\/(image_idx|num_rays)$|^(Train Iter|ETA) \(time\)$/;
const LOSS = "Loss";
const EVAL_LOSS = "Loss on test photos";
const HELP: Record<string, string> = {
  [LOSS]: "The error that the training makes smaller, in total and by part. Lower is better.",
  [EVAL_LOSS]: "The same error on photos that are not trained on. Lower is better.",
  "Learning rate": "How much one step may change the model.",
  "Rays per second": "Speed of the training: how many pixels it works through in a second.",
};

interface Line {
  label: string;
  series: Series;
}
interface Group {
  title: string;
  lines: Line[];
  log: boolean;
  /** Among the curves that are always shown. */
  main: boolean;
}

/** The chart and the line that the trainer's scalar NAME belongs to; which there are depends on the method. */
function place(name: string): [title: string, label: string] {
  const [head, ...rest] = name.split("/");
  const tail = rest.join("/").replaceAll("_", " ");
  if (head === "Train Loss" || head === "Eval Loss") return [head[0] === "T" ? LOSS : EVAL_LOSS, "total"];
  if (head === "Train Loss Dict") return [LOSS, tail.replace(/ loss$/, "")];
  if (head === "Eval Loss Dict") return [EVAL_LOSS, tail.replace(/ loss$/, "")];
  if (/Rays \/ Sec/.test(name)) return ["Rays per second", head.startsWith("Test") ? "test" : "training"];
  if (head === "learning_rate") return ["Learning rate", tail];
  const from = {
    "Train Metrics Dict": "training pixels",
    "Eval Metrics Dict": "test pixels",
    "Eval Images Metrics": "test photo",
    "Eval Images Metrics Dict (all images)": "all test photos",
  }[head];
  const metric = ["psnr", "ssim", "lpips"].includes(tail) ? tail.toUpperCase() : tail;
  return from && tail ? [metric, from] : [head, tail || head];
}

export function groups(scalars: Series[]): Group[] {
  const found = new Map<string, Group>();
  for (const series of scalars) {
    if (UNUSED.test(series.name)) continue;
    const [title, label] = place(series.name);
    const log = title === LOSS || title === EVAL_LOSS;
    const group = found.get(title) ?? { title, lines: [], log, main: title === "PSNR" || title === LOSS };
    group.lines.push({ label, series });
    found.set(title, group);
  }
  const last = ["Learning rate", "Rays per second"];
  const rank = ({ title }: Group) =>
    ["PSNR", LOSS, EVAL_LOSS].indexOf(title) + 1 || 4 + last.indexOf(title) + 1;
  return [...found.values()].sort((a, b) => rank(a) - rank(b) || a.title.localeCompare(b.title, "en"));
}

const round = (v: number) =>
  Math.abs(v) >= 1000 ? Math.round(v).toLocaleString("en") : String(+v.toPrecision(4));

const isDecade = (v: number) => Math.abs(Math.log10(v) - Math.round(Math.log10(v))) < 1e-6;

/** One chart over the training steps, with the values under the pointer or else the last ones beside its key. */
class Chart {
  readonly el: HTMLElement;
  private readonly box = h("div");
  private readonly values: HTMLElement[];
  private readonly plot: uPlot;
  private readonly labels: string[];
  private readonly log: boolean;

  constructor({ title, lines, log }: Group, width: number) {
    this.log = log;
    this.labels = lines.map((l) => l.label);
    this.values = lines.map(() => h("span", { class: "num" }));
    const colour = (i: number) => COLOURS[(lines.length > 1 ? i : i + 1) % COLOURS.length];
    const axis = {
      stroke: css("--muted"),
      grid: { stroke: css("--line"), width: 1 },
      ticks: { show: false },
      font: "11px Inter",
    };
    const options: uPlot.Options = {
      width,
      height: HEIGHT,
      legend: { show: false },
      cursor: { y: false, drag: { x: true, y: false }, sync: { key: "curves" } },
      scales: { x: { time: false }, y: log ? { distr: 3 } : {} },
      axes: [
        { ...axis, size: 24 },
        {
          ...axis,
          size: 48,
          space: 24,
          values: (_, ticks) => ticks.map((v) => (v == null ? "" : round(v))),
          grid: { ...axis.grid, filter: (_, lines) => lines.map((v) => (log && !isDecade(v) ? null : v)) },
        },
      ],
      series: [
        {},
        ...lines.map(({ series }, i) => ({
          stroke: css(colour(i)),
          width: 1.5,
          // Few values, as from evaluations, show better as points.
          points: { show: series.steps.length < FEW, size: 5, fill: css(colour(i)) },
        })),
      ],
      hooks: { setCursor: [() => this.describe()] },
    };
    this.plot = new uPlot(options, this.table(lines), this.box);
    this.el = h(
      "div",
      { class: "curve", role: "group", "aria-label": title },
      h(
        "header",
        null,
        h("h3", null, term(title, HELP[title] ?? scoreHelp(title))),
        lines.map(({ label }, i) =>
          h(
            "span",
            null,
            h("i", { class: "swatch", style: `background: var(${colour(i)})` }),
            lines.length > 1 || label !== title ? `${label} ` : "",
            this.values[i],
          ),
        ),
      ),
      this.box,
    );
    this.describe();
  }

  /** The same lines with new values; false when the chart has to be made again. */
  update({ lines }: Group): boolean {
    if (lines.length !== this.labels.length || lines.some((l, i) => l.label !== this.labels[i])) return false;
    const sparse = lines.map((l) => l.series.steps.length < FEW);
    if (sparse.some((s, i) => s !== this.plot.series[i + 1].points?.show)) return false;
    this.plot.setData(this.table(lines));
    this.describe();
    return true;
  }

  resize(width: number): void {
    this.plot.setSize({ width, height: HEIGHT });
  }

  dispose(): void {
    this.plot.destroy();
  }

  private table(lines: Line[]): uPlot.AlignedData {
    // A logarithmic axis has no place for zero.
    const shown = (v: number | null) => (this.log && v !== null && v <= 0 ? null : v);
    return uPlot.join(lines.map(({ series }) => [series.steps, series.values.map(shown)]));
  }

  private describe(): void {
    if (!this.plot) return; // uPlot reports a cursor while it is made
    const at = this.plot.cursor.idx;
    this.values.forEach((el, i) => {
      const values = this.plot.data[i + 1];
      // A line has values at its own steps only: take the nearest before the pointer.
      let k = at ?? values.length - 1;
      while (k > 0 && values[k] === undefined) k--;
      const value = values[k];
      el.textContent = value == null ? "–" : round(value);
    });
  }
}

/** The training's scalars, grouped by what they measure. */
export class Curves {
  readonly el: HTMLElement;
  private readonly main = h("div", { class: "curves" });
  private readonly rest = h("div", { class: "curves" });
  private readonly more = h("details", null, h("summary", null, "More curves"), this.rest);
  private readonly charts = new Map<string, Chart>();
  private readonly observer = new ResizeObserver(() => this.resize());
  private scalars: Series[] = [];
  private drawn = "";

  constructor() {
    this.el = h("section", { "aria-label": "Curves" }, this.main, this.more);
    this.more.addEventListener("toggle", () => this.draw(true));
    this.observer.observe(this.main);
  }

  update(scalars: Series[]): void {
    this.scalars = scalars;
    this.draw();
  }

  /** Draw every chart again, as after a change of the theme. */
  redraw(): void {
    for (const chart of this.charts.values()) chart.dispose();
    this.charts.clear();
    this.draw(true);
  }

  private draw(always = false): void {
    const state = this.scalars.map((s) => `${s.steps.length}:${s.steps.at(-1)}`).join();
    if (!this.main.clientWidth || (state === this.drawn && !always)) return;
    this.drawn = state;
    const all = groups(this.scalars);
    // Without PSNR or a loss the first charts take their place.
    const front = all.some((g) => g.main) ? all.filter((g) => g.main) : all.slice(0, 2);
    const back = all.filter((g) => !front.includes(g));
    this.more.hidden = !back.length;
    this.place(this.main, front);
    if (this.more.open) this.place(this.rest, back);
  }

  private place(box: HTMLElement, shown: Group[]): void {
    const width = box.clientWidth;
    const charts = shown.map((group) => {
      let chart = this.charts.get(group.title);
      if (!chart?.update(group)) {
        chart?.dispose();
        chart = new Chart(group, width);
        this.charts.set(group.title, chart);
      }
      return chart.el;
    });
    if (charts.length !== box.children.length || charts.some((el, i) => el !== box.children[i]))
      box.replaceChildren(...charts);
  }

  private resize(): void {
    const width = this.main.clientWidth;
    if (!width) return;
    for (const chart of this.charts.values()) chart.resize(width);
    this.draw(true);
  }

  dispose(): void {
    this.observer.disconnect();
    for (const chart of this.charts.values()) chart.dispose();
  }
}
