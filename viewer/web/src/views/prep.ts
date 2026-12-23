import * as THREE from "three/webgpu";
import { type Files, floats, json, octets } from "../net/files";
import type { Artifact, PrepFrame, PrepScene } from "../protocol.gen";
import { disposeTree } from "../render/channels";
import { Rig } from "../render/rig";
import { spritePoints } from "../render/shapes";
import { css, fill, h, redraw, segmented } from "../ui/dom";
import { count, fixed, percent, stem } from "../ui/format";
import { textButton } from "../ui/icons";
import { term } from "../ui/tip";
import { CaptureScene } from "./canvas";
import type { Cut } from "./photo";
import { homeAt, placeOf } from "./sfm";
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

type Flag = PrepFrame["flags"][number];
const FLAGS: Record<Flag, { label: string; colour: string }> = {
  empty: { label: "empty mask", colour: "--flag-empty" },
  hull: { label: "does not fit the other masks", colour: "--flag-hull" },
  border: { label: "touches the border", colour: "--flag-border" },
  unposed: { label: "no camera", colour: "--flag-unposed" },
};
const HULL = "The shape that all masks agree on: whatever one photo shows as background is cut away.";
const worst = (frame: PrepFrame) => (frame.flags.length ? FLAGS[frame.flags[0]].colour : "--ok");

/** The input image a frame was made from, where its name says more than the frame's own. */
const sourceOf = (frame: PrepFrame) =>
  frame.source && stem(frame.source) !== frame.name ? `from ${frame.source}` : "";

const flagBadges = (frame: PrepFrame) =>
  frame.flags.map((f) => h("span", { class: "flag", style: `--c: var(${FLAGS[f].colour})` }, FLAGS[f].label));

interface Data {
  artifact: Artifact;
  scene: PrepScene;
  points: Float32Array | null;
  colours: Uint8Array | null;
  voxels: Float32Array | null;
}

async function read(files: Files, artifact: Artifact): Promise<Data> {
  const scene = await json<PrepScene>(files, artifact);
  const [points, colours, voxels] = await Promise.all([
    scene.points && floats(files, artifact, scene.points),
    scene.colours && octets(files, artifact, scene.colours),
    scene.voxels && floats(files, artifact, scene.voxels),
  ]);
  return { artifact, scene, points, colours, voxels };
}

const CUTS: { key: Cut; label: string; title: string }[] = [
  { key: "tint", label: "Tint", title: "The mask as a colour over the photo" },
  { key: "out", label: "Masked", title: "Only what the mask keeps" },
  { key: "off", label: "Photo only", title: "The photo as it is" },
];

/** Is the processed data fit for training? Every photo with its mask beside the poses, points and hull. */
export class PrepView implements View {
  private readonly ctx: ViewContext;
  private readonly panel: CaptureScene;
  readonly scene: HTMLElement;
  readonly over = h("div", { class: "cover" });
  private readonly extra = h("div");
  private readonly end = h("div");
  readonly tools: HTMLElement;
  readonly label = h("div");
  private readonly check = h("div", { hidden: true });
  private readonly detail = h("div", { hidden: true });
  private readonly facts = h("div", { hidden: true });
  private readonly layerKey = h("div", { hidden: true });
  readonly sections = { check: this.check, photo: this.detail, facts: this.facts, layers: this.layerKey };
  private shown = "";
  private data: Data | null = null;
  private where: Basis | null = null;
  private attached: Promise<boolean> | null = null;
  private readonly small = new Map<string, ImageBitmap>();
  private readonly tinted: [THREE.Color, string][] = [];
  private disposed = false;

  constructor(ctx: ViewContext) {
    this.ctx = ctx;
    this.panel = new CaptureScene(ctx, "Cameras, points and hull", "both", () => this.describe());
    this.panel.photo.cut = "tint";
    this.scene = this.panel.el;
    this.tools = h(
      "div",
      null,
      this.panel.modes,
      this.extra,
      h("span", { class: "grow" }),
      this.panel.buttons,
      this.end,
    );
    this.update();
  }

  get orbit() {
    return this.panel.orbit;
  }

  get basis() {
    return this.where;
  }

  get titles() {
    return {
      photo: `Photo ${this.photo?.replace("frame_", "") ?? ""}`,
      facts: "Hull",
      layers: "Colours",
    };
  }

  /** The chosen photo, or else the one whose mask is the most doubtful. */
  get photo(): string | null {
    const { frame } = this.ctx.selection;
    return frame ?? this.data?.scene.frames[0]?.name ?? this.ctx.photos.all[0]?.frame ?? null;
  }

  overlays() {
    return this.panel.switches();
  }

  update(): void {
    const { work } = this.ctx;
    const artifact = work.having("prep").at(-1);
    const id = artifact ? `${artifact.id}:${artifact.rev}:${artifact.status}` : "";
    if (artifact && id === this.shown) return this.describe();
    this.shown = id;
    if (artifact) return void this.show(artifact);
    this.describe();
    this.ctx.ready();
    const { prep } = work;
    const inspect = !work.run || stageState(work, "process") === "skipped"; // a run makes its own preview
    if (inspect && prep?.state === "missing") this.ctx.buildPrep?.();
    if (inspect && (prep?.state === "building" || (prep?.state === "missing" && this.ctx.buildPrep)))
      fill(this.over, notice("busy", "Checking the masks"));
    else if (inspect && prep?.state === "failed")
      fill(this.over, notice("failed", "The masks could not be checked", h("p", null, prep.problem ?? "")));
    else fill(this.over, emptyNotice(work, "process", "This scan is not prepared for training"));
  }

  private async show(artifact: Artifact): Promise<void> {
    const problem = problemOf(artifact);
    if (problem) {
      this.ctx.ready();
      return fill(this.over, problem);
    }
    if (!this.data) fill(this.over, notice("busy", "Loading the photos"));
    try {
      const data = await read(this.ctx.files, artifact);
      const current = () => !this.disposed && this.shown.startsWith(`${artifact.id}:${artifact.rev}:`);
      if (!current()) return;
      this.attached ??= this.panel.attach();
      if (!(await this.attached) || !current()) return;
      this.build(data);
      fill(this.over);
      this.describe();
      this.ctx.ready();
      this.ctx.changed();
    } catch (error) {
      if (this.disposed) return;
      this.ctx.ready();
      fill(this.over, notice("failed", "The photos did not load", h("p", null, (error as Error).message)));
    }
  }

  private build(data: Data): void {
    const first = !this.data;
    this.data = data;
    this.clear();
    const { scene, artifact } = data;
    const { place, ...basis } = placeOf(this.ctx, artifact.frame, scene.up);
    this.where = basis;
    const { photos, files } = this.ctx;
    const scale = new THREE.Vector3().setFromMatrixScale(place).x;
    const shots = scene.frames.flatMap(({ name: frame, camera, thumb }) => {
      if (!camera) return [];
      const picture = photos.of(frame)
        ? (side: number) => photos.url(frame, side)!
        : thumb && (() => files.url(artifact, thumb));
      return [{ frame, camera, thumb: picture || null }];
    });
    const rig = new Rig(shots, place, scene.frustum_depth * scale, this.small);
    const centre = new THREE.Vector3(...scene.centre).applyMatrix4(place);
    this.panel.fill(this.layers(place, rig), rig, centre);
    this.colour(rig);
    if (first) this.panel.start(homeAt(centre, rig.frustums[0]?.apex, 1.25 * scene.distance * scale), basis);
    fill(this.layerKey, this.meanings());
    fill(this.facts, this.numbers());
    fill(this.check, this.doubts());
    this.layerKey.hidden = this.facts.hidden = this.check.hidden = false;
  }

  private clear(): void {
    this.tinted.length = 0;
    for (const child of [...this.panel.scene.children])
      if (child instanceof Rig) child.dispose();
      else disposeTree(child);
  }

  key(event: KeyboardEvent): boolean {
    if (event.key !== "ArrowRight" && event.key !== "ArrowLeft") return this.panel.key(event);
    const all = this.ctx.photos.all.map((p) => p.frame);
    const next = all[all.indexOf(this.photo ?? "") + (event.key === "ArrowRight" ? 1 : -1)];
    if (next) this.ctx.pick(next);
    return true;
  }

  recolour(): void {
    for (const [colour, name] of this.tinted) colour.set(css(name));
    for (const child of this.panel.scene.children) if (child instanceof Rig) this.colour(child);
    this.panel.choose(this.photo);
  }

  dispose(): void {
    this.disposed = true;
    this.clear();
    this.panel.dispose();
  }

  private get flagged(): PrepFrame[] {
    return this.data?.scene.frames.filter((f) => f.flags.length && !f.flags.includes("unposed")) ?? [];
  }

  /** The numbers of the whole dataset. */
  private numbers(): HTMLElement {
    const { summary: s } = this.data!.scene;
    const rows: [Node | string, string][] = [["Photos with a camera", count(s.posed)]];
    if (s.posed < s.inputs) rows.push(["Photos without a camera", count(s.inputs - s.posed)]);
    if (s.masked !== null) rows.push(["Photos with a mask", count(s.masked)]);
    if (s.voxels !== null)
      rows.push([term("Hull blocks", HULL), count(s.voxels)], ["Hull radius", fixed(s.radius, 4)]);
    return factsTable(rows);
  }

  /** The photos whose mask may be wrong, and what else is odd about the data. */
  private doubts(): (Node | null)[] {
    const { warnings } = this.data!.scene;
    const { flagged } = this;
    return [
      h(
        "p",
        null,
        flagged.length
          ? `${flagged.length === 1 ? "One photo" : `${count(flagged.length)} photos`} may have a wrong mask. What a mask leaves out can be missing from the model.`
          : "No mask to check.",
      ),
      flagged.length ? textButton("triangle-alert", "Next mask to check", () => this.nextFlagged()) : null,
      warnings.length
        ? h(
            "ul",
            { class: "warnings" },
            warnings.map((w) => h("li", null, w)),
          )
        : null,
    ];
  }

  private nextFlagged(): void {
    const { flagged } = this;
    const next = flagged[(flagged.findIndex((f) => f.name === this.photo) + 1) % flagged.length];
    if (next) this.ctx.pick(next.name);
  }

  private layers(place: THREE.Matrix4, rig: Rig) {
    const { scene, points, colours, voxels } = this.data!;
    const layers: { key: string; label: string; object: THREE.Object3D }[] = [];
    // PointsMaterial's size in the old page was tan(20 degrees) of a world unit at this field of view.
    const scale = Math.tan(THREE.MathUtils.degToRad(20));
    if (points?.length && colours) {
      const size = scale * (scene.bound ? scene.bound.radius * 0.012 : scene.distance * 0.004);
      layers.push({
        key: "points",
        label: "Points",
        object: spritePoints({ positions: points, colours, size }),
      });
    }
    if (voxels?.length) {
      const hull = spritePoints({
        positions: voxels,
        colours: css("--hull"),
        size: scale * scene.step * 1.6,
        opacity: 0.55,
      });
      this.tinted.push([hull.material.color, "--hull"]);
      layers.push({ key: "hull", label: "Hull", object: hull });
    }
    if (scene.bound) {
      const centre = new THREE.Vector3(...scene.bound.center);
      const half = new THREE.Vector3(...scene.bound.half_extents);
      const box = new THREE.Box3Helper(
        new THREE.Box3(centre.clone().sub(half), centre.clone().add(half)),
        new THREE.Color(css("--hull")),
      );
      this.tinted.push([(box.material as THREE.LineBasicMaterial).color, "--hull"]);
      layers.push({ key: "box", label: "Object box", object: box });
      if (scene.sphere) {
        const sphere = new THREE.LineSegments(
          new THREE.WireframeGeometry(new THREE.SphereGeometry(scene.sphere, 24, 12)),
          new THREE.LineBasicMaterial({ color: css("--pick"), transparent: true, opacity: 0.35 }),
        );
        sphere.position.copy(centre);
        sphere.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), new THREE.Vector3(...scene.up));
        this.tinted.push([sphere.material.color, "--pick"]);
        layers.push({ key: "sphere", label: "Training sphere", object: sphere });
      }
    }
    for (const layer of layers) {
      layer.object = new THREE.Group().add(layer.object); // a box helper places itself in its parent
      layer.object.applyMatrix4(place);
    }
    layers.push({ key: "cameras", label: "Cameras", object: rig });
    return layers;
  }

  /** What the colours in the scene and in the small pictures mean. */
  private meanings(): HTMLElement {
    const { scene } = this.data!;
    const flags = Object.entries(FLAGS)
      .filter(([key]) => scene.summary.masked !== null || key === "unposed") // unmasked data has no mask flags
      .map(([, { label, colour }]) => ({ label, colour }));
    const rows = [...flags, { label: "nothing to check", colour: "--ok" }];
    if (scene.voxels) {
      rows.push({ label: "hull", colour: "--hull" });
      rows.push({ label: "mask outside the hull", colour: "--extra" });
    }
    if (scene.sphere) rows.push({ label: "training sphere", colour: "--pick" });
    return h(
      "div",
      { class: "legend" },
      rows.map(({ colour, label }) =>
        h("div", null, h("span", { class: "swatch", style: `background: var(${colour})` }), label),
      ),
    );
  }

  /** Mark the chosen photo everywhere and say what is known about it. */
  private describe(): void {
    const { photo, panel, flagged } = this;
    panel.choose(photo);
    const masked = photo !== null && this.ctx.photos.masks.has(photo);
    redraw(this.extra, `${masked}|${panel.mode}|${panel.photo.cut}`, () => [
      masked &&
        panel.mode !== "scene" &&
        segmented("Mask", CUTS, panel.photo.cut, (cut) => {
          panel.photo.cut = cut;
          this.describe();
          this.extra.querySelector<HTMLElement>(`[data-key=${cut}]`)?.focus();
        }).el,
    ]);
    redraw(this.end, `${flagged.length}|${panel.mode}|${panel.photo.near}|${panel.photo.canGoNear}`, () => [
      panel.nearButton(),
      flagged.length > 0 &&
        textButton("triangle-alert", `${count(flagged.length)} to check`, () => this.nextFlagged(), {
          tip: "Next photo whose mask may be wrong",
        }),
    ]);
    const { data } = this;
    if (!photo) return;
    redraw(this.label, `${photo}|${data?.artifact.rev}`, () => [
      h("b", null, `Photo ${photo.replace("frame_", "")}`),
      data?.scene.summary.masked != null &&
        h(
          "span",
          { class: "hint" },
          `${count(data.scene.summary.masked)} of ${count(data.scene.summary.inputs)} masked`,
        ),
    ]);
    const frame = data?.scene.frames.find((f) => f.name === photo);
    this.detail.hidden = !frame;
    if (!frame || !data) return;
    redraw(this.detail, `${photo}|${data.artifact.rev}`, () => {
      const { iou, extra, border } = data.scene.thresholds;
      const rows: [Node | string, string][] = [
        [term("Mask", "Share of the photo that the mask keeps."), percent(frame.mask)],
        [
          term(
            "Fit with the hull",
            `How well this mask agrees with the other masks. 1 is best; below ${iou} the photo is marked.`,
          ),
          fixed(frame.iou),
        ],
        [
          term(
            "Mask outside the hull",
            `Share of this mask that other masks call background. Above ${percent(extra)} the photo is marked.`,
          ),
          percent(frame.extra),
        ],
        [
          term(
            "Hull outside the mask",
            "Share of the hull that this mask leaves out. A high value means that the mask misses a part.",
          ),
          percent(frame.lost),
        ],
        [
          term(
            "Mask on the border",
            `Share of the photo's border inside the mask. Above ${percent(border)} the photo is marked, since the object may be cut off.`,
          ),
          percent(frame.border),
        ],
      ];
      return [
        h(
          "div",
          { class: "flags" },
          frame.flags.length
            ? flagBadges(frame)
            : h("span", { class: "flag", style: "--c: var(--ok)" }, "nothing to check"),
          sourceOf(frame) && h("span", { class: "hint" }, sourceOf(frame)),
        ),
        frame.thumb &&
          h("img", {
            src: this.ctx.files.url(data.artifact, frame.thumb),
            alt: `Frame ${frame.name} with its mask and hull outline`,
            style: "width: 100%; border-radius: 4px",
          }),
        factsTable(rows.filter(([, value]) => value !== "–")),
      ];
    });
  }

  private colour(rig: Rig): void {
    const byName = new Map(this.data!.scene.frames.map((f) => [f.name, f]));
    rig.colour((name) => {
      const frame = byName.get(name)!;
      return new THREE.Color(css(frame.flags.length ? worst(frame) : "--muted"));
    });
  }
}
