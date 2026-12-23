import * as THREE from "three/webgpu";
import { floats, json, octets } from "../net/files";
import type { Artifact, Camera, SfmScene } from "../protocol.gen";
import { disposeTree } from "../render/channels";
import type { Home } from "../render/orbit";
import { Rig } from "../render/rig";
import { matrix4, spritePoints } from "../render/shapes";
import { css, fill, h, redraw } from "../ui/dom";
import { count, stem } from "../ui/format";
import { CaptureScene } from "./canvas";
import {
  type Basis,
  emptyNotice,
  factsTable,
  notice,
  problemOf,
  stageState,
  type View,
  type ViewContext,
} from "./view";

const Y = new THREE.Vector3(0, 1, 0);

/** Where SCENE, in FRAME, goes in the display: along the known transforms, or else just upright. */
export function placeOf(
  { work }: ViewContext,
  frame: string | null,
  up: [number, number, number],
): Basis & { place: THREE.Matrix4 } {
  const known = work.toDisplay(frame);
  if (known) return { frame, matrix: known, place: matrix4(known) };
  const turn = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(...up).normalize(), Y);
  const place = new THREE.Matrix4().makeRotationFromQuaternion(turn);
  return { frame, matrix: place.clone().transpose().toArray(), place };
}

/** A first look at CENTRE from the side of the first photo, slightly above, from DISTANCE. */
export function homeAt(centre: THREE.Vector3, first: THREE.Vector3 | undefined, distance: number): Home {
  const from = (first ?? new THREE.Vector3(0.35, 0, 1).add(centre)).clone().sub(centre).setY(0);
  if (from.lengthSq() < 1e-12) from.set(0.35, 0, 1);
  const eye = from.normalize().setY(0.45).setLength(distance).add(centre);
  return { centre, eye, up: Y, near: distance / 300, far: distance * 100 };
}

/** Camera poses and points; while SfM runs, each new revision replaces the last. */
export class SfmView implements View {
  private readonly ctx: ViewContext;
  private readonly panel: CaptureScene;
  readonly scene: HTMLElement;
  readonly over = h("div", { class: "cover" });
  readonly tools: HTMLElement;
  readonly label = h("div");
  private readonly near = h("div");
  private readonly facts = h("div", { hidden: true });
  private readonly chosen = h("div", { hidden: true });
  readonly sections = { facts: this.facts, photo: this.chosen };
  private shown: Artifact | null = null;
  private request = 0;
  private model: SfmScene | null = null;
  private where: Basis | null = null;
  private readonly small = new Map<string, ImageBitmap>();
  private attached: Promise<boolean> | null = null;

  constructor(ctx: ViewContext) {
    this.ctx = ctx;
    this.panel = new CaptureScene(ctx, "Cameras and points", "scene", () => this.describe());
    this.scene = this.panel.el;
    this.tools = h("div", null, this.panel.modes, this.panel.buttons, this.near);
    this.update();
  }

  get orbit() {
    return this.panel.orbit;
  }

  get basis() {
    return this.where;
  }

  get titles() {
    return { facts: "Cameras", photo: `Photo ${this.photo?.replace("frame_", "") ?? ""}` };
  }

  /** The chosen photo, or while cameras are being found the one placed last. */
  get photo(): string | null {
    const last = stageState(this.ctx.work, "sfm") === "running" ? this.model?.cameras.at(-1) : undefined;
    return this.ctx.selection.frame ?? (last && stem(last.name)) ?? this.ctx.photos.all[0]?.frame ?? null;
  }

  update(): void {
    const artifact = this.ctx.work.having("sfm_model").at(-1);
    if (!artifact) {
      this.panel.choose(this.photo);
      this.ctx.ready();
      return fill(this.over, emptyNotice(this.ctx.work, "sfm", "No cameras found"));
    }
    if (this.shown && key(this.shown) === key(artifact) && this.shown.status === artifact.status)
      return this.describe();
    this.shown = artifact;
    void this.show(artifact);
  }

  overlays() {
    return this.panel.switches();
  }

  private async show(artifact: Artifact): Promise<void> {
    const request = ++this.request;
    const problem = problemOf(artifact);
    if (problem) {
      this.ctx.ready();
      return fill(this.over, problem);
    }
    if (!this.model) fill(this.over, notice("busy", "Loading the cameras"));
    const { files } = this.ctx;
    try {
      const scene = await json<SfmScene>(files, artifact);
      const [points, colours] = await Promise.all([
        floats(files, artifact, scene.points),
        octets(files, artifact, scene.colours),
      ]);
      if (request !== this.request) return; // a newer revision arrived meanwhile
      this.attached ??= this.panel.attach();
      if (!(await this.attached) || request !== this.request) return;
      this.build(artifact, scene, points, colours);
      fill(this.over);
      this.describe();
      this.ctx.ready();
      this.ctx.changed();
    } catch (error) {
      if (request !== this.request) return;
      this.ctx.ready();
      fill(this.over, notice("failed", "The cameras did not load", h("p", null, (error as Error).message)));
    }
  }

  private build(artifact: Artifact, scene: SfmScene, positions: Float32Array, colours: Uint8Array): void {
    const before = this.model;
    this.model = scene;
    this.clear();
    const { place, ...basis } = placeOf(this.ctx, artifact.frame, scene.up);
    this.where = basis;
    const { photos } = this.ctx;
    const scale = new THREE.Vector3().setFromMatrixScale(place).x;
    const distance = scene.distance * scale;
    const shots = scene.cameras.map((camera) => {
      const frame = stem(camera.name);
      return { frame, camera, thumb: photos.of(frame) ? (side: number) => photos.url(frame, side)! : null };
    });
    const rig = new Rig(shots, place, 0.12 * distance, this.small);
    const points = spritePoints({ positions, colours, size: 0.0025 * scene.distance });
    points.applyMatrix4(place);
    const centre = new THREE.Vector3(...scene.centre).applyMatrix4(place);
    this.panel.fill(
      [
        { key: "points", label: "Points", object: points },
        { key: "cameras", label: "Cameras", object: rig },
      ],
      rig,
      centre,
    );
    this.recolour();
    const home = homeAt(centre, rig.frustums[0]?.apex, 1.9 * distance);
    if (!before) this.panel.start(home, basis);
    // Solving can start over with another size and place, which would leave the camera looking at nothing.
    else if (Math.abs(Math.log(scene.distance / before.distance)) > 1) this.panel.viewport!.setHome(home);
    else this.panel.viewport!.follow(home);
  }

  private clear(): void {
    for (const child of [...this.panel.scene.children]) if (!(child instanceof Rig)) disposeTree(child);
    for (const child of [...this.panel.scene.children]) if (child instanceof Rig) child.dispose();
  }

  key(event: KeyboardEvent): boolean {
    if (event.key !== "ArrowRight" && event.key !== "ArrowLeft") return this.panel.key(event);
    const { frustums } = this.panel;
    const at = frustums.findIndex((f) => f.frame === this.photo);
    const next = frustums[at < 0 ? 0 : at + (event.key === "ArrowRight" ? 1 : -1)];
    if (next) this.ctx.pick(next.frame);
    return true;
  }

  recolour(): void {
    for (const rig of this.panel.scene.children)
      if (rig instanceof Rig) rig.colour(() => new THREE.Color(css("--muted")));
    this.panel.choose(this.photo);
  }

  private describe(): void {
    const { model, photo } = this;
    this.panel.choose(photo);
    redraw(this.near, `${this.panel.mode}|${this.panel.photo.near}|${this.panel.photo.canGoNear}`, () =>
      this.panel.nearButton(),
    );
    if (!model) return;
    const live = stageState(this.ctx.work, "sfm") === "running";
    const { registered, total } = model;
    const placed = total === null ? count(registered) : `${count(registered)} of ${count(total)}`;
    redraw(this.label, `${placed}|${model.points_total}`, () => [
      h("b", null, `${placed} cameras`),
      h("span", { class: "hint" }, `${count(model.points_total)} points`),
    ]);
    this.facts.hidden = this.chosen.hidden = false;
    redraw(this.facts, `${placed}|${model.points_total}|${live}`, () => [
      factsTable([
        ["Photos with a camera", placed],
        ["Points", count(model.points_total)],
      ]),
      total !== null &&
        registered < total &&
        !live &&
        h(
          "p",
          { class: "warn" },
          `${total - registered === 1 ? "One photo has" : `${total - registered} photos have`} no camera. Training leaves ${total - registered === 1 ? "it" : "them"} out.`,
        ),
    ]);
    const camera = model.cameras.find((c) => stem(c.name) === photo);
    redraw(this.chosen, `${photo}|${camera !== undefined}|${camera?.fx}`, () =>
      camera
        ? factsTable(cameraFacts(camera))
        : h("p", null, photo ? "This photo has no camera." : "Click a camera to see its photo."),
    );
  }

  dispose(): void {
    this.request++;
    this.clear();
    this.panel.dispose();
  }
}

const cameraFacts = ({ width, height, fx, fy, cx, cy, distortion: d }: Camera): [string, string][] => [
  ["Size", `${width} × ${height}`],
  ["Focal length", `${fx.toFixed(1)}, ${fy.toFixed(1)}`],
  ["Principal point", `${cx.toFixed(1)}, ${cy.toFixed(1)}`],
  ["Distortion", d ? `${d.model} ${d.params.map((p) => p.toFixed(4)).join(", ")}` : "none"],
];

const key = (a: Artifact) => `${a.id}:${a.rev}`;
