import uPlot from "uplot";
import { json } from "../net/files";
import type { Sharpness } from "../protocol.gen";
import { css, fill, h, redraw } from "../ui/dom";
import { count } from "../ui/format";
import { iconButton, textButton } from "../ui/icons";
import { PhotoPane } from "./photo";
import { emptyNotice, factsTable, notice, stageState, type View, type ViewContext } from "./view";

/** The frames that go into the reconstruction, and how sharp the video was around each. */
export class CaptureView implements View {
  private readonly ctx: ViewContext;
  private readonly pane: PhotoPane;
  readonly scene: HTMLElement;
  readonly over = h("div", { class: "cover" });
  readonly tools = h("div");
  readonly label = h("div");
  private readonly facts = h("div");
  private readonly chart = h("div", { hidden: true });
  readonly sections = { facts: this.facts, numbers: this.chart };
  readonly titles = { facts: "Video", numbers: "Sharpness" };
  private sharpness: Sharpness | null = null;
  private plotted = "";
  private plot: uPlot | null = null;
  private readonly observer = new ResizeObserver(() => this.sizePlot());

  constructor(ctx: ViewContext) {
    this.ctx = ctx;
    this.pane = new PhotoPane(ctx.photos);
    this.scene = this.pane.el;
    this.observer.observe(this.chart);
    this.update();
    ctx.ready();
  }

  private get frames(): string[] {
    return this.ctx.photos.all.map((p) => p.frame);
  }

  get photo(): string | null {
    const { frames } = this;
    const chosen = this.ctx.selection.frame;
    if (chosen !== null && frames.includes(chosen)) return chosen;
    return (stageState(this.ctx.work, "video") === "running" ? frames.at(-1) : frames[0]) ?? null;
  }

  update(): void {
    const { photo, frames, chart } = this;
    const { work, first } = this.ctx;
    this.facts.hidden = photo === null;
    const state = stageState(work, "video");
    const waiting = photo === null && work.live && (state === "pending" || state === "running");
    redraw(this.over, String(photo === null) + state, () => {
      if (photo !== null || (waiting && first)) return null;
      if (waiting && state === "pending") return notice("busy", "Starting");
      return emptyNotice(work, "video", "No photos found");
    });
    if (photo === null) {
      if (!waiting || !first) return;
      this.pane.showOther(first);
      return redraw(this.label, state, () => [
        h("b", null, "Video"),
        h("span", { class: "hint" }, "No photos taken yet"),
      ]);
    }
    this.pane.show(photo);
    const at = frames.indexOf(photo);
    redraw(this.label, `${photo}|${frames.length}`, () => [
      h("b", null, `Photo ${photo.replace("frame_", "")}`),
      h("span", { class: "hint" }, `${at + 1} of ${count(frames.length)}`),
    ]);
    const dull = this.leastSharp;
    redraw(this.tools, `${at}|${frames.length}|${this.pane.near}|${this.pane.canGoNear}|${dull}`, () => [
      iconButton("chevron-left", "Previous photo", () => this.step(-1), { key: "←", disabled: at === 0 }),
      iconButton("chevron-right", "Next photo", () => this.step(1), {
        key: "→",
        disabled: at === frames.length - 1,
      }),
      h("span", { class: "grow" }),
      this.pane.canGoNear &&
        textButton("scan", "Object only", () => this.toggleNear(), {
          tip: "Fill the view with the object",
          key: "Z",
          "aria-pressed": String(this.pane.near),
        }),
      dull !== null && textButton(null, "Go to the least sharp", () => this.ctx.pick(dull)),
    ]);
    this.describe();
    void this.updateChart();
    if (!chart.hidden) this.plot?.redraw();
  }

  /** The taken photo with the lowest score. */
  private get leastSharp(): string | null {
    const { sharpness: s, frames } = this;
    if (!s || s.picks.length !== frames.length) return null;
    return frames[s.picks.reduce((a, pick, i) => (s.scores[pick] < s.scores[s.picks[a]] ? i : a), 0)];
  }

  private describe(): void {
    const { probe } = this.ctx.work.run?.state ?? {};
    const rows: [string, string][] = [["Photos", count(this.frames.length)]];
    if (probe?.duration) rows.push(["Length", `${probe.duration.toFixed(1)} s`]);
    if (probe?.width && probe.height) rows.push(["Size", `${probe.width} × ${probe.height}`]);
    if (probe?.fps) rows.push(["Frames per second", probe.fps.toFixed(2).replace(/\.?0+$/, "")]);
    redraw(this.facts, JSON.stringify(rows), () => factsTable(rows));
  }

  private async updateChart(): Promise<void> {
    const artifact = this.ctx.work.having("sharpness").at(-1);
    this.chart.hidden = !artifact;
    if (!artifact || this.plotted === `${artifact.id}:${artifact.rev}`) return;
    this.plotted = `${artifact.id}:${artifact.rev}`;
    try {
      this.sharpness = await json<Sharpness>(this.ctx.files, artifact);
      this.draw();
      this.update();
    } catch (error) {
      fill(
        this.chart,
        notice("failed", "The sharpness did not load", h("p", null, (error as Error).message)),
      );
    }
  }

  /** Sharpness of every video frame, the windows one frame was picked from, and the picks. */
  private draw(): void {
    const data = this.sharpness;
    if (!data) return;
    this.plot?.destroy();
    const place = h("div");
    this.chart.replaceChildren(
      h(
        "p",
        { class: "hint" },
        "Sharpness over the video. Dots are the photos taken.",
        data.dropped?.length ? ` ${count(data.dropped.length)} left out as blurred.` : "",
      ),
      place,
    );
    const picked = new Set(data.picks);
    const x = data.scores.map((_, i) => i);
    const axis = {
      stroke: css("--muted"),
      grid: { stroke: css("--line"), width: 1 },
      ticks: { show: false },
      font: "11px Inter",
    };
    const options: uPlot.Options = {
      width: this.chart.clientWidth || 260,
      height: 110,
      legend: { show: false },
      cursor: { y: false, drag: { x: true, y: false } },
      scales: { x: { time: false } },
      axes: [
        { ...axis, size: 24 },
        { ...axis, size: 34 },
      ],
      series: [
        {},
        { stroke: css("--muted"), width: 1, points: { show: false } },
        {
          paths: () => null,
          points: { show: true, size: 5, fill: css("--pick"), stroke: css("--pick") },
        },
      ],
      hooks: {
        drawClear: [(u) => this.shadeWindows(u, data)],
        ready: [
          (u) =>
            u.over.addEventListener("click", () => {
              const at = u.cursor.idx;
              if (at == null) return;
              const nearest = data.picks.reduce(
                (a, b, i) => (Math.abs(b - at) < Math.abs(data.picks[a] - at) ? i : a),
                0,
              );
              const frame = this.frames[nearest];
              if (frame) this.ctx.pick(frame);
            }),
        ],
      },
    };
    const picks = data.scores.map((s, i) => (picked.has(i) ? s : null));
    this.plot = new uPlot(options, [x, data.scores, picks], place);
  }

  private shadeWindows(u: uPlot, data: Sharpness): void {
    const { ctx, bbox } = u;
    // Not the chosen photo's index: blurred windows have no photo.
    const pick = data.picks[this.frames.indexOf(this.photo ?? "")];
    ctx.save();
    ctx.beginPath();
    ctx.rect(bbox.left, bbox.top, bbox.width, bbox.height);
    ctx.clip();
    data.windows.forEach(([from, to], i) => {
      const [a, b] = [u.valToPos(from, "x", true), u.valToPos(to, "x", true)];
      const chosen = from <= pick && pick < to;
      ctx.fillStyle = css(chosen ? "--pick-back" : "--field");
      if (chosen || i % 2 === 0) ctx.fillRect(a, bbox.top, b - a, bbox.height);
    });
    ctx.restore();
  }

  private sizePlot(): void {
    if (this.plot && this.chart.clientWidth)
      this.plot.setSize({ width: this.chart.clientWidth, height: 110 });
  }

  private step(by: number): void {
    const next = this.frames[this.frames.indexOf(this.photo ?? "") + by];
    if (next) this.ctx.pick(next);
  }

  private toggleNear(): void {
    this.pane.near = !this.pane.near;
    this.update();
  }

  key(event: KeyboardEvent): boolean {
    if (event.key === "ArrowRight") this.step(1);
    else if (event.key === "ArrowLeft") this.step(-1);
    else if (event.key === "z" && this.pane.canGoNear) this.toggleNear();
    else return false;
    return true;
  }

  recolour(): void {
    this.draw();
  }

  dispose(): void {
    this.observer.disconnect();
    this.plot?.destroy();
  }
}
