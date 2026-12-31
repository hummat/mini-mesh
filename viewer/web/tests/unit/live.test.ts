import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { type FieldState, HELD_IDLE_MS, IDLE_MS, LiveField } from "../../src/net/live";
import type { FieldFrame } from "../../src/protocol.gen";
import { fieldView } from "../../src/scene/cameras";

/** The trainer's end: what was sent to it, and what it answers. */
class Trainer {
  static all: Trainer[] = [];
  static readonly OPEN = 1;
  readyState = 0;
  binaryType = "";
  got: Record<string, unknown>[] = [];
  onopen = () => {};
  onmessage = (_: { data: ArrayBuffer }) => {};
  onclose = (_: { code: number; reason: string }) => {};

  constructor() {
    Trainer.all.push(this);
  }
  accept(): this {
    this.readyState = 1;
    this.onopen();
    this.say({ type: "field.status", state: "training", problem: null });
    return this;
  }
  send(text: string): void {
    this.got.push(JSON.parse(text));
  }
  close(): void {
    this.readyState = 3;
  }
  drop(code: number, reason = ""): void {
    this.readyState = 3;
    this.onclose({ code, reason });
  }
  say(header: object, payload = new Uint8Array(4)): void {
    const text = new TextEncoder().encode(JSON.stringify(header));
    const data = new Uint8Array(4 + text.length + payload.length);
    new DataView(data.buffer).setUint32(0, text.length, true);
    data.set(text, 4);
    data.set(payload, 4 + text.length);
    this.onmessage({ data: data.buffer });
  }
  /** Answer the camera and settings that came last. */
  show(): void {
    const rev = (type: string) => this.got.findLast((c) => c.type === type)!.rev;
    this.say({
      type: "field.frame",
      cam_rev: rev("field.camera"),
      settings_rev: rev("field.settings"),
      color: { format: "jpeg", offset: 0, length: 4 },
    });
  }
  count = (type: string) => this.got.filter((c) => c.type === type).length;
}

const VIEW = fieldView(
  [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
  [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
  40,
  400,
  300,
  { x: 0, y: 0, width: 400, height: 300 },
);
let frames: FieldFrame[];
let states: FieldState[];
let live: LiveField;
const last = () => Trainer.all.at(-1)!;

beforeEach(() => {
  vi.useFakeTimers();
  vi.stubGlobal("WebSocket", Trainer);
  vi.stubGlobal("location", { origin: "http://127.0.0.1:8008" });
  vi.stubGlobal("window", globalThis);
  Trainer.all = [];
  frames = [];
  states = [];
  live = new LiveField("run", {
    frame: (header) => frames.push(header),
    shape: () => {},
    changed: () => states.push(live.state),
  });
});
afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

describe("the live preview", () => {
  it("of a finished model holds from the start and asks again only when told to after a refusal", () => {
    const nerf = new LiveField("run", { frame: () => {}, shape: () => {}, changed: () => {} }, true);
    nerf.want(true);
    last().accept();
    expect(last().got.find((c) => c.type === "field.pause")?.ttl_s).toBeGreaterThan(0);
    last().drop(4409, "Another run is using the GPU.");
    expect([nerf.state, nerf.reason]).toEqual(["refused", "Another run is using the GPU."]);
    nerf.look(VIEW);
    vi.advanceTimersByTime(HELD_IDLE_MS);
    expect(Trainer.all).toHaveLength(1);
    nerf.takeOver();
    expect(Trainer.all).toHaveLength(2);
    nerf.want(false);
  });
  it("asks for the next frame only when the last one was shown, and drops frames of an old view", () => {
    live.want(true);
    live.look(VIEW);
    const trainer = last().accept();
    trainer.show();
    expect([frames.length, trainer.count("credit")]).toEqual([1, 1]);
    live.shown();
    expect(trainer.count("credit")).toBe(2);
    live.look(VIEW);
    trainer.say({ type: "field.frame", cam_rev: 1, settings_rev: 0, color: { offset: 0, length: 4 } });
    expect([frames.length, trainer.count("credit")]).toEqual([1, 3]);
  });

  it("hangs up when it is hidden or nobody moves the view, and comes back with the same view", () => {
    live.want(true);
    live.look(VIEW);
    const first = last().accept();
    live.want(false);
    expect(first.readyState).toBe(3);
    live.want(true);
    const second = last().accept();
    expect(second.got).toContainEqual(expect.objectContaining({ type: "field.camera", c2w: VIEW.c2w }));
    // Frames that come in are no use of it.
    for (let t = 0; t < IDLE_MS; t += IDLE_MS / 10) {
      second.show();
      live.shown();
      vi.advanceTimersByTime(IDLE_MS / 10);
    }
    expect([live.state, second.readyState]).toEqual(["idle", 3]);
    vi.advanceTimersByTime(10 * IDLE_MS);
    expect(Trainer.all.length).toBe(2);
    live.look(VIEW);
    expect(Trainer.all.length).toBe(3);
  });

  it("keeps training held while the view is studied, and no longer", () => {
    live.want(true);
    const trainer = last().accept();
    live.look(VIEW);
    live.hold(true);
    vi.advanceTimersByTime(HELD_IDLE_MS - 1);
    trainer.show(); // a pass of a large picture that takes minutes
    vi.advanceTimersByTime(HELD_IDLE_MS - 1);
    const leases = trainer.got.filter((c) => c.type === "field.pause" && c.ttl_s === 30).length;
    expect(leases).toBeGreaterThanOrEqual(HELD_IDLE_MS / 30_000);
    vi.advanceTimersByTime(1);
    expect([live.held, trainer.readyState]).toEqual([false, 3]);
  });

  it("tries again after a lost connection, with the hold it had", () => {
    live.want(true);
    last().accept();
    live.hold(true);
    last().drop(1006);
    expect(live.state).toBe("lost");
    vi.advanceTimersByTime(2000);
    last().drop(1006); // the service is still away
    vi.advanceTimersByTime(2000);
    expect(Trainer.all.length).toBe(3);
    last().accept();
    expect(live.state).toBe("open");
    expect(last().got).toContainEqual({ type: "field.pause", ttl_s: 30 });
  });

  it("leaves the preview to another window until it is taken back", () => {
    live.want(true);
    last().accept().say({ type: "field.bye", reason: "replaced" });
    live.look(VIEW);
    vi.advanceTimersByTime(10 * IDLE_MS);
    expect([live.state, Trainer.all.length]).toEqual(["replaced", 1]);
    live.takeOver();
    expect(Trainer.all.length).toBe(2);
  });
});

describe("fieldView", () => {
  it("places the camera in the training frame, without the scale between the frames", () => {
    // The display shows the training frame twice as large and turned from +Z up to +Y up.
    const toDisplay = [2, 0, 0, 0, 0, 0, 2, 0, 0, -2, 0, 0, 0, 0, 0, 1];
    // The camera is 4 in front of the origin and looks at it.
    const world = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 4, 0, 0, 0, 1];
    const { c2w, fx, cx } = fieldView(toDisplay, world, 90, 400, 200, {
      x: 100,
      y: 0,
      width: 300,
      height: 200,
    });
    const [right, down, forward, at] = [0, 1, 2, 3].map((k) =>
      [c2w[k], c2w[4 + k], c2w[8 + k]].map((v) => +v.toFixed(9) + 0),
    );
    expect({ right, down, forward, at }).toEqual({
      right: [1, 0, 0],
      down: [0, 0, -1],
      forward: [0, 1, 0],
      at: [0, -2, 0],
    });
    expect(fx).toBeCloseTo(100);
    expect(cx).toBe(250);
  });
});
