import type { Series } from "../protocol.gen";
import { h } from "../ui/dom";
import { count } from "../ui/format";

const TOP = 8;
const BASE = 48; // of the curve, in pixels from the top
const HEIGHT = 72;
const ENDS = 8; // room for a marker at the first and the last step
const LABEL = 90; // pixels between two step numbers, at least

export interface Course {
  /** All steps of the training, and how many are done. */
  steps: number;
  done: number;
  /** How well the model matches the photos, or another value that tells how the training goes. */
  curve: Series | null;
  /** The steps that something was kept of. */
  stops: number[];
  /** The stop on show, or null for the newest state. */
  at: number | null;
}

/** The training as a line from its first step to its last, with the kept steps to look at. */
export class Timeline {
  readonly el: HTMLElement;
  private readonly svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  private readonly slider: HTMLInputElement;
  private course: Course = { steps: 1, done: 0, curve: null, stops: [], at: null };
  private readonly observer = new ResizeObserver(() => this.draw());

  /** GO is called with the index of the stop that the user wants to see. */
  constructor(go: (index: number) => void) {
    this.slider = h("input", {
      type: "range",
      min: 0,
      step: 1,
      "aria-label": "Step",
      style: "pointer-events: none",
      oninput: () => go(Number(this.slider.value)),
    });
    this.el = h("div", { class: "timeline" }, this.svg, this.slider);
    const pick = (event: PointerEvent) => {
      const { stops } = this.course;
      if (!stops.length) return;
      const at = event.clientX - this.svg.getBoundingClientRect().x;
      const far = (i: number) => Math.abs(this.x(stops[i]) - at);
      go(stops.reduce((best, _, i) => (far(i) < far(best) ? i : best), 0));
    };
    this.el.addEventListener("pointerdown", (event) => {
      if (event.button !== 0) return;
      this.el.setPointerCapture(event.pointerId);
      pick(event);
    });
    this.el.addEventListener("pointermove", (event) => {
      if (this.el.hasPointerCapture(event.pointerId)) pick(event);
    });
    this.observer.observe(this.el);
  }

  update(course: Course): void {
    this.course = course;
    const { stops, at } = course;
    this.slider.disabled = !stops.length;
    this.slider.max = String(Math.max(0, stops.length - 1));
    this.slider.value = String(at ?? stops.length - 1);
    const shown = stops[at ?? stops.length - 1];
    if (shown !== undefined) this.slider.setAttribute("aria-valuetext", `step ${count(shown)}`);
    this.draw();
  }

  dispose(): void {
    this.observer.disconnect();
  }

  private get width(): number {
    return Math.max(1, this.el.clientWidth - 28);
  }

  private x(step: number): number {
    return ENDS + (step / Math.max(1, this.course.steps)) * (this.width - 2 * ENDS);
  }

  private draw(): void {
    if (!this.el.clientWidth) return;
    const { steps, done, curve, stops, at } = this.course;
    const { width } = this;
    this.svg.setAttribute("viewBox", `0 0 ${width} ${HEIGHT}`);
    const points = (curve?.steps ?? []).flatMap((step, i): [number, number][] => {
      const value = curve!.values[i];
      return value === null ? [] : [[step, value]];
    });
    // The first values are far below the rest and would press the line flat.
    const values = points.map(([, v]) => v).sort((a, b) => a - b);
    const low = values[Math.floor(values.length / 20)] ?? 0;
    const high = Math.max(values.at(-1) ?? 1, low + 1e-9);
    const y = (v: number) => BASE - 4 - (BASE - 4 - TOP) * Math.max(0, (v - low) / (high - low));
    const line = points
      .map(([s, v], i) => `${i ? "L" : "M"}${this.x(s).toFixed(1)} ${y(v).toFixed(1)}`)
      .join("");
    const first = points[0];
    const last = points.at(-1);
    const area = first && last ? `${line}L${this.x(last[0])} ${BASE}L${this.x(first[0])} ${BASE}Z` : "";
    const now = this.x(at === null ? done : stops[at]);
    const most = Math.max(1, Math.floor(width / LABEL));
    const unit = [1, 2, 2.5, 5, 10]
      .map((k) => k * 10 ** Math.floor(Math.log10(Math.max(1, steps / most))))
      .find((k) => steps / k <= most)!;
    const marks = Array.from({ length: Math.floor(steps / unit) + 1 }, (_, i) => i * unit);
    this.svg.innerHTML = `
      <path d="M${this.x(0)} ${BASE}H${this.x(steps)}" stroke="var(--edge)"/>
      ${area && `<path d="${area}" fill="var(--pick)" opacity=".22"/><path d="${line}" fill="none" stroke="var(--pick)" stroke-width="1.5"/>`}
      ${marks.map((s, i) => `<path d="M${this.x(s)} ${BASE}v4" stroke="var(--edge)"/><text x="${this.x(s)}" y="${BASE + 16}" text-anchor="${i ? (s === steps ? "end" : "middle") : "start"}">${count(s)}</text>`).join("")}
      ${stops.map((s, i) => `<circle cx="${this.x(s)}" cy="${BASE}" r="${i === at ? 4.5 : 3}" fill="var(--fg)" stroke="var(--panel)"/>`).join("")}
      <path d="M${now} 2V${BASE}" stroke="var(--fg)" stroke-width="1.5"/><path d="M${now - 5} 0h10v6l-5 5-5-5z" fill="var(--fg)"/>`;
  }
}
