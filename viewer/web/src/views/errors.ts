import { errorScale } from "../render/channels";
import { fill, h } from "../ui/dom";
import { ERROR_COLOURS } from "../ui/ramp";
import { field, withDefault } from "../ui/tip";

/** The scale of the GT error channel, one for all panes, or why there is no such channel. */
export class ErrorLegend {
  readonly el = h("section", { class: "errors" });
  private readonly redraw: () => void;
  private readonly most = h("input", {
    type: "number",
    min: "0",
    step: "any",
    onchange: () => {
      this.chosen = this.most.valueAsNumber > 0;
      this.scale();
    },
  });
  private readonly ends = h("div", { class: "ends num" });
  private values: Float32Array[] = [];
  private units = "";
  private chosen = false;
  /** Why there is nothing to show, or null. */
  reason: string | null = null;

  constructor(redraw: () => void) {
    this.redraw = redraw;
  }

  /** For a new scene, whose distances are in UNITS. REASON says why it has none. */
  start(units: string, reason: string | null): void {
    this.reason = reason;
    this.values = [];
    this.units = units;
    this.chosen = false;
    fill(
      this.el,
      h("h3", null, "Distance to the exact mesh"),
      reason
        ? h("p", { class: "hint" }, reason)
        : [
            h("div", {
              class: "ramp",
              style: `background: linear-gradient(to right, ${ERROR_COLOURS.join(", ")})`,
            }),
            this.ends,
            field(
              "Full scale",
              withDefault(
                `The distance${units && ` in ${units}`} that gets the last colour. Lower it to see small errors. It is measured at each vertex, so the scores can differ.`,
                "three in four vertices lie below it",
              ),
              this.most,
            ),
          ],
    );
  }

  add(values: Float32Array): void {
    this.values.push(values);
    this.scale();
  }

  private scale(): void {
    if (!this.chosen) this.most.value = String(fullScale(this.values));
    const most = this.most.valueAsNumber;
    errorScale.value = most;
    const end = (value: number, more = "") =>
      h("span", null, `${more}${Number(value.toPrecision(3))} ${this.units}`);
    fill(this.ends, end(0), end(most / 2), end(most, "≥ "));
    this.redraw();
  }
}

/** The distance that three in four vertices stay below, rounded up to 1, 2 or 5 times a power of ten. */
export function fullScale(values: Float32Array[]): number {
  const all = new Float32Array(values.reduce((sum, v) => sum + v.length, 0));
  let at = 0;
  for (const v of values) {
    all.set(v, at);
    at += v.length;
  }
  const high = all.sort()[Math.floor(0.75 * all.length)];
  if (!(high > 0)) return 1;
  const power = 10 ** Math.floor(Math.log10(high));
  const step = [1, 2, 5, 10].find((s) => s * power >= high * 0.999) ?? 10;
  return Number((step * power).toPrecision(1));
}
