import * as THREE from "three";
import type { OrbitView } from "../render/orbit";

const AXES: [name: string, axis: THREE.Vector3, colour: string][] = [
  ["X", new THREE.Vector3(1, 0, 0), "#e2606a"],
  ["Y", new THREE.Vector3(0, 1, 0), "#8cc152"],
  ["Z", new THREE.Vector3(0, 0, 1), "#5b9bff"],
];
const LONG = 27; // of 38 units from the middle to the edge
const svg = (tag: string, attributes: Record<string, unknown>, text = ""): SVGElement => {
  const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [name, value] of Object.entries(attributes)) el.setAttribute(name, String(value));
  el.textContent = text;
  return el;
};

/** The three axes as the camera sees them; a click on an end looks from there. */
export class Gizmo {
  readonly el = svg("svg", { class: "gizmo", viewBox: "-38 -38 76 76", "aria-hidden": "true" });
  private view: OrbitView | null = null;
  private readonly turn = () => this.draw();

  /** Follow the camera of VIEW; null shows nothing. */
  follow(view: OrbitView | null): void {
    if (view === this.view) return;
    this.view?.drawn.delete(this.turn);
    this.view = view;
    view?.drawn.add(this.turn);
    this.el.toggleAttribute("hidden", view === null);
    this.draw();
  }

  private draw(): void {
    const { view } = this;
    if (!view) return;
    const seen = view.camera.quaternion.clone().invert();
    const ends = AXES.flatMap(([name, axis, colour]) =>
      [1, -1].map((side) => {
        const from = axis.clone().multiplyScalar(side);
        return { name, side, colour, from, at: from.clone().applyQuaternion(seen) };
      }),
    ).sort((a, b) => a.at.z - b.at.z);
    this.el.replaceChildren(
      ...ends.flatMap(({ name, side, colour, from, at }) => {
        const [x, y] = [at.x * LONG, -at.y * LONG];
        const front = side > 0;
        const end = svg("circle", { cx: x, cy: y, r: front ? 8 : 6, fill: colour, opacity: front ? 1 : 0.4 });
        end.addEventListener("click", () => view.look(from));
        if (!front) return [end];
        return [
          svg("line", { x1: 0, y1: 0, x2: x, y2: y, stroke: colour, "stroke-width": 2 }),
          end,
          svg("text", { x, y }, name),
        ];
      }),
    );
  }
}
