import uPlot from "uplot";
import { json } from "../net/files";
import type { Artifact, Sharpness } from "../protocol.gen";
import { css, fill, h } from "../ui/dom";
import { count, stem } from "../ui/format";
import { notice, progressBars, stageNotice, stageState, type View, type ViewContext } from "./view";

interface Frame {
  name: string;
  artifact: Artifact;
  file: string;
}

/** The frames that go into the reconstruction, and how sharp the video was around each. */
export class CaptureView implements View {
  readonly el = h("div", { class: "view-body" });
  private readonly ctx: ViewContext;
  private readonly facts = h("div", { class: "facts" });
  private readonly photo = h("figure", { class: "big-photo" });
  private readonly chart = h("div", { class: "chart" });
  private readonly cards = h("div", { class: "cards" });
  private readonly body: HTMLElement;
  private frames: Frame[] = [];
  private sharpness: Sharpness | null = null;
  private plotted = "";
  private plot: uPlot | null = null;
  private readonly observer = new ResizeObserver(() => this.sizePlot());

  constructor(ctx: ViewContext) {
    this.ctx = ctx;
    this.body = h(
      "div",
      { class: "split" },
      h("div", { class: "main" }, this.facts, this.photo, this.chart),
      h("aside", { class: "side", "aria-label": "Frames" }, this.cards),
    );
    this.observer.observe(this.chart);
    this.update();
  }

  update(): void {
    const { work, files } = this.ctx;
    const frames = work
      .newest("frames")
      .filter((a) => a.status === "ok")
      .flatMap((artifact) => artifact.resources.map((r) => ({ name: stem(r.name), artifact, file: r.name })))
      .sort((a, b) => a.name.localeCompare(b.name, "en", { numeric: true }));
    if (!frames.length) return fill(this.el, stageNotice(this.ctx, "video", "No input frames found"));
    if (!this.body.isConnected) fill(this.el, this.body);
    const known = new Set(this.frames.map((f) => f.name));
    this.frames = frames;
    if (known.size !== frames.length || frames.some((f) => !known.has(f.name)))
      fill(
        this.cards,
        frames.map((f) =>
          h(
            "button",
            {
              type: "button",
              class: "card plain",
              "data-frame": f.name,
              onclick: () => this.select(f.name, false),
            },
            h("img", { src: files.url(f.artifact, f.file, 256), alt: "", loading: "lazy" }),
            h("span", { class: "name" }, f.name.replace("frame_", "#")),
          ),
        ),
      );
    this.describe();
    const chosen = this.ctx.selection.frame;
    this.select(frames.some((f) => f.name === chosen) ? chosen! : frames[0].name, false);
    void this.updateChart();
  }

  private describe(): void {
    const { probe } = this.ctx.work.run?.state ?? {};
    const parts: [string, string][] = [[count(this.frames.length), "frames"]];
    if (probe?.width && probe.height) parts.push([`${probe.width} × ${probe.height}`, "video"]);
    if (probe?.fps) parts.push([probe.fps.toFixed(2).replace(/\.?0+$/, ""), "frames per second"]);
    if (probe?.duration) parts.push([`${probe.duration.toFixed(1)} s`, "long"]);
    fill(
      this.facts,
      h(
        "p",
        null,
        parts.map(([v, k]) => h("span", null, h("b", null, v), ` ${k}`)),
      ),
      stageState(this.ctx.work, "video") === "running" && progressBars(this.ctx.work, "video"),
    );
  }

  private select(name: string, scroll = true): void {
    const frame = this.frames.find((f) => f.name === name);
    if (!frame) return;
    this.ctx.selection.frame = name;
    for (const card of this.cards.children) {
      const current = (card as HTMLElement).dataset.frame === name;
      if (current) card.setAttribute("aria-current", "true");
      else card.removeAttribute("aria-current");
      if (current && scroll) card.scrollIntoView({ block: "nearest" });
    }
    const url = this.ctx.files.url(frame.artifact, frame.file, 1600);
    const img = this.photo.querySelector("img");
    if (img?.getAttribute("src") !== url)
      fill(this.photo, h("img", { src: url, alt: `Frame ${name}` }), h("figcaption", null, frame.file));
    this.plot?.redraw();
  }

  private async updateChart(): Promise<void> {
    const artifact = this.ctx.work.newest("sharpness").at(-1);
    this.chart.hidden = !artifact;
    if (!artifact || this.plotted === `${artifact.id}:${artifact.rev}`) return;
    this.plotted = `${artifact.id}:${artifact.rev}`;
    try {
      this.sharpness = await json<Sharpness>(this.ctx.files, artifact);
      this.draw();
    } catch (error) {
      fill(
        this.chart,
        notice("failed", "The sharpness scores did not load", h("p", null, (error as Error).message)),
      );
    }
  }

  /** Sharpness of every video frame, the windows one frame was picked from, and the picks. */
  private draw(): void {
    const data = this.sharpness;
    if (!data) return;
    this.plot?.destroy();
    this.chart.replaceChildren(h("h3", null, "Sharpness of every video frame; one pick per window"));
    const picked = new Set(data.picks);
    const x = data.scores.map((_, i) => i);
    const axis = {
      stroke: css("--muted"),
      grid: { stroke: css("--line"), width: 1 },
      ticks: { show: false },
      font: "11px system-ui",
    };
    const options: uPlot.Options = {
      width: this.chart.clientWidth || 600,
      height: 130,
      legend: { show: false },
      cursor: { y: false, drag: { x: true, y: false } },
      scales: { x: { time: false } },
      axes: [axis, { ...axis, size: 56 }],
      series: [
        {},
        { stroke: css("--muted"), width: 1, points: { show: false } },
        {
          paths: () => null,
          points: { show: true, size: 6, fill: css("--accent"), stroke: css("--accent") },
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
              if (this.frames[nearest]) this.select(this.frames[nearest].name);
            }),
        ],
      },
    };
    const picks = data.scores.map((s, i) => (picked.has(i) ? s : null));
    this.plot = new uPlot(options, [x, data.scores, picks], this.chart);
  }

  private shadeWindows(u: uPlot, data: Sharpness): void {
    const { ctx, bbox } = u;
    const chosen = this.frames.findIndex((f) => f.name === this.ctx.selection.frame);
    ctx.save();
    ctx.beginPath();
    ctx.rect(bbox.left, bbox.top, bbox.width, bbox.height);
    ctx.clip();
    data.windows.forEach(([from, to], i) => {
      const [a, b] = [u.valToPos(from, "x", true), u.valToPos(to, "x", true)];
      ctx.fillStyle = css(i === chosen ? "--select" : "--raised");
      if (i === chosen || i % 2 === 0) ctx.fillRect(a, bbox.top, b - a, bbox.height);
    });
    ctx.restore();
  }

  private sizePlot(): void {
    if (this.plot && this.chart.clientWidth)
      this.plot.setSize({ width: this.chart.clientWidth, height: 130 });
  }

  key(event: KeyboardEvent): boolean {
    if (event.key !== "ArrowRight" && event.key !== "ArrowLeft") return false;
    const at = this.frames.findIndex((f) => f.name === this.ctx.selection.frame);
    const next = this.frames[at + (event.key === "ArrowRight" ? 1 : -1)];
    if (next) this.select(next.name);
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
