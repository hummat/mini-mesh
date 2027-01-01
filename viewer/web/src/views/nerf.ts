import * as THREE from "three/webgpu";
import { json } from "../net/files";
import { type FieldState, LiveField } from "../net/live";
import type { FieldFrame, SfmScene } from "../protocol.gen";
import { FieldModel } from "../render/field";
import { type Home, homeOf, homeOfPhotos } from "../render/orbit";
import { matrix4 } from "../render/shapes";
import type { Viewport } from "../render/viewport";
import { fieldView } from "../scene/cameras";
import { IDENTITY, type Matrix } from "../scene/frames";
import { fill, h, redraw } from "../ui/dom";
import { textButton } from "../ui/icons";
import { decode } from "./training";
import { type Basis, carried, notice, type ViewContext } from "./view";

/** What the first photo shows, from where it was taken: away from the photos a NeRF of a place is fog. */
function homeOfFirst(photos: SfmScene, place: THREE.Matrix4): Home {
  const home = homeOfPhotos(photos, place);
  const { c2w } = photos.cameras[0];
  const ahead = new THREE.Vector3(c2w[2], c2w[6], c2w[10]).transformDirection(place);
  const eye = home.from.clone().add(home.centre);
  return { ...home, eye, centre: eye.clone().addScaledVector(ahead, home.from.length()) };
}

/**
 * A finished NeRF, rendered by the service wherever the camera goes: a small picture at once and sharper ones while
 * it rests. One picture is asked for at a time, so what comes is never far behind the camera.
 */
export class NerfView {
  viewport: Viewport | null = null;
  basis: Basis | null = null;
  /** How sharp the picture on show is. */
  readonly state = h("span", { class: "hint" });
  private readonly ctx: ViewContext;
  private readonly frame: string;
  private readonly host: HTMLElement;
  /** What is in the way of a picture. */
  private readonly notice = h("div");
  private readonly changed: () => void;
  private readonly live: LiveField;
  private readonly world = new THREE.Scene();
  private readonly model = new FieldModel();
  private readonly toDisplay: Matrix;
  /** The camera that the last picture was asked for, and what tells it from others. */
  private asked: { camera: THREE.PerspectiveCamera; key: string } | null = null;
  private waiting = false;
  private disposed = false;

  /** Shows it, which was trained in FRAME, in HOST and says in OVER what is in the way; CHANGED runs once the
   * camera can be moved. */
  constructor(ctx: ViewContext, frame: string, host: HTMLElement, over: HTMLElement, changed: () => void) {
    this.ctx = ctx;
    this.frame = frame;
    this.host = host;
    fill(over, this.notice);
    this.changed = changed;
    this.toDisplay = ctx.work.toDisplay(frame) ?? IDENTITY;
    this.model.placement = matrix4(this.toDisplay);
    this.world.add(this.model.group);
    this.live = new LiveField(
      ctx.work.id,
      {
        frame: (header, payload) => void this.show(header, payload),
        shape: () => this.live.shown(),
        changed: () => this.tell(),
      },
      true,
    );
    document.addEventListener("visibilitychange", this.sync);
    this.tell();
    this.start().catch((error: Error) => this.fail(error.message));
  }

  private async start(): Promise<void> {
    const { work, files, gpu } = this.ctx;
    const source = work.having("sfm_model").findLast((a) => a.status === "ok" && work.toDisplay(a.frame));
    const [{ viewport }, photos] = await Promise.all([gpu.get(), source && json<SfmScene>(files, source)]);
    if (this.disposed) return;
    this.viewport = viewport;
    viewport.beforeDraw = () => {
      if (this.model.tick(performance.now(), viewport.camera)) viewport.invalidate();
    };
    viewport.layout = null;
    viewport.setPanes([{ scene: this.world, rect: null }]);
    viewport.setToneMapping(false); // the colours hold the light already, like a photo
    viewport.mount(this.host, this.host);
    viewport.setHome(
      photos?.cameras.length && source
        ? homeOfFirst(photos, matrix4(work.toDisplay(source.frame)!))
        : homeOf(new THREE.Vector3(), 1, new THREE.Vector3(0.35, 0.3, 1), new THREE.Vector3(0, 1, 0), 40),
    );
    this.basis = work.toDisplay(this.frame) && { frame: this.frame, matrix: this.toDisplay };
    const stand = this.basis && carried(this.ctx, this.basis);
    if (stand) viewport.stand = stand;
    viewport.drawn.add(this.look);
    this.changed();
    this.sync();
  }

  /** Connect only while the page can be seen. */
  private readonly sync = (): void => {
    if (this.viewport) this.live.want(!document.hidden);
  };

  /** Ask for a picture from where the camera is now, unless one is on its way or this is what was asked for last. */
  private readonly look = (): void => {
    const { viewport } = this;
    if (!viewport || this.waiting) return;
    const { camera, free } = viewport;
    const density = window.devicePixelRatio;
    const [width, height] = [this.host.clientWidth, this.host.clientHeight].map((v) =>
      Math.max(1, Math.round(v * density)),
    );
    const part = {
      x: free.x * density,
      y: free.y * density,
      width: free.width * density,
      height: free.height * density,
    };
    const world = camera.matrixWorld.clone().transpose().toArray();
    const key = [...world.map((v) => v.toFixed(5)), width, height, ...Object.values(part)].join();
    if (key === this.asked?.key) return;
    this.asked = { camera: camera.clone(), key };
    this.waiting = true;
    this.live.look(fieldView(this.toDisplay, world, camera.fov, width, height, part));
  };

  private async show(header: FieldFrame, payload: Uint8Array<ArrayBuffer>): Promise<void> {
    try {
      const images = await decode(header, payload);
      const { viewport, asked } = this;
      if (this.disposed || !viewport || !asked || !this.live.current(header)) return images.colour.close();
      this.model.setPicture(header, images, asked.camera);
      viewport.invalidate();
      this.waiting = false;
      this.look(); // the camera may have moved on meanwhile
      const size = `${header.w} × ${header.h} pixels`;
      this.state.textContent = header.passes > 1 ? `${size}, ${header.passes} passes` : size;
      redraw(this.notice, "", () => null);
      this.ctx.ready();
    } catch (error) {
      this.fail((error as Error).message);
    } finally {
      this.live.shown();
    }
  }

  private fail(message: string): void {
    if (this.disposed) return;
    redraw(this.notice, `failed|${message}`, () =>
      notice("failed", "The NeRF does not show", h("p", null, message)),
    );
  }

  /** Say why there is no picture, or why it does not follow. */
  private tell(): void {
    if (this.disposed) return;
    const { live } = this;
    if (live.status?.problem) return this.fail(live.status.problem);
    const again = (label: string) =>
      textButton(null, label, () => {
        this.waiting = live.state !== "idle" && this.waiting;
        live.takeOver();
      });
    const said: Partial<Record<FieldState, () => HTMLElement>> = {
      off: () => notice("busy", "Loading the NeRF"),
      connecting: () => notice("busy", "Loading the NeRF", h("p", null, "This can take a minute.")),
      absent: () => notice("busy", "Loading the NeRF again"),
      lost: () => notice("busy", "The connection was lost", h("p", null, "Trying again.")),
      replaced: () => notice("empty", "Another window shows this NeRF now", again("Show it here")),
      refused: () =>
        notice("failed", "The NeRF does not show", h("p", null, live.reason), again("Try again")),
    };
    // At rest the last picture stays, and the next move of the camera asks for another.
    if (live.state !== "open" && live.state !== "idle")
      redraw(this.notice, `nerf|${live.state}|${live.reason}`, () => said[live.state]?.() ?? null);
    else if (this.model.pictured) redraw(this.notice, "", () => null);
  }

  dispose(): void {
    this.disposed = true;
    this.live.want(false);
    document.removeEventListener("visibilitychange", this.sync);
    this.model.dispose();
    this.notice.remove();
    if (!this.viewport) return;
    this.viewport.drawn.delete(this.look);
    this.viewport.beforeDraw = null;
    this.viewport.setPanes([]);
    this.viewport.unmount();
  }
}
