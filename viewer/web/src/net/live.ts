import type {
  FieldBudgetCommand,
  FieldBye,
  FieldCameraCommand,
  FieldCreditCommand,
  FieldFrame,
  FieldMoveCommand,
  FieldPauseCommand,
  FieldSettingsCommand,
  FieldShape,
  FieldSnapshotCommand,
  FieldStatus,
} from "../protocol.gen";

const RETRY_MS = 2000;
const HOLD_S = 30; // how long training waits after the last word from here
const RENEW_MS = 10_000;
const REFUSED = 4409; // the close code of live.py
/** Without anyone moving the view for this long, no more frames are asked for. */
export const IDLE_MS = 60_000;
/** The same while training is held, when someone may study a still. */
export const HELD_IDLE_MS = 300_000;

export type FieldView = Omit<FieldCameraCommand, "type" | "rev">;
export type FieldChannel = FieldSettingsCommand["channel"];
type Command =
  | FieldCameraCommand
  | FieldSettingsCommand
  | FieldMoveCommand
  | FieldBudgetCommand
  | FieldPauseCommand
  | FieldCreditCommand
  | FieldSnapshotCommand;

/**
 * - `off`: not on show, or training is over
 * - `idle`: nobody moved the view for a while
 * - `absent`: nothing answers yet
 * - `lost`: the connection broke
 * - `replaced`: another window took over
 * - `refused`: a finished model cannot be shown now, for the `reason`
 */
export type FieldState = "off" | "idle" | "connecting" | "open" | "absent" | "lost" | "replaced" | "refused";

interface Handlers {
  /** A frame of the current view and channel with its data; call `shown` once it is on screen or dropped. */
  frame: (header: FieldFrame, payload: Uint8Array<ArrayBuffer>) => void;
  /** The newest surface with its data, still deflated; call `shown` as for a frame. */
  shape: (header: FieldShape, payload: Uint8Array<ArrayBuffer>) => void;
  /** `state` or `status` changed. */
  changed: () => void;
}

/**
 * The browser's end of the live preview. It is connected only while the preview is on show: the trainer does nothing
 * for it without a connection, and sends no more than was shown. A trainer that sends shapes keeps to a share of the
 * time, so it is watched as long as it can be seen; an older one is left alone once nobody moves the view.
 */
export class LiveField {
  state: FieldState = "off";
  status: FieldStatus | null = null;
  /** Why a finished model was refused. */
  reason = "";
  /** Whether training is to wait for this view; nothing trains a finished model, which is always held. */
  held: boolean;
  /** Whether the trainer sends the surface and pictures with opacity; null before it has answered. */
  shapes: boolean | null = null;
  private readonly url: string;
  private readonly on: Handlers;
  private readonly finished: boolean;
  private socket: WebSocket | null = null;
  private wanted = false;
  private rev = 0;
  private camera: FieldCameraCommand | null = null;
  private settings: FieldSettingsCommand = {
    type: "field.settings",
    rev: 0,
    channel: "rgb",
    depth: false,
    shapes: true,
  };
  private share: number | null = null;
  private snapshotAsked = false;
  private retry = 0;
  private rest = 0;
  private renew = 0;

  /** The model that RUN trains, or with FINISHED the one it has trained. */
  constructor(run: string, on: Handlers, finished = false) {
    const base = `${location.origin.replace(/^http/, "ws")}/api/runs/${encodeURIComponent(run)}`;
    this.url = `${base}/${finished ? "nerf" : "live"}`;
    this.on = on;
    this.held = this.finished = finished;
  }

  /** Whether the preview is on show. */
  want(wanted: boolean): void {
    if (wanted === this.wanted) return;
    this.wanted = wanted;
    if (wanted) this.use();
    else this.leave("off");
  }

  /** Show the field from VIEW; replaces a view that waits. */
  look(view: FieldView): void {
    this.camera = { type: "field.camera", rev: ++this.rev, ...view };
    this.send(this.camera);
    this.use();
  }

  /** The view moves: what is made for the last one is no longer wanted. */
  move(): void {
    if (!this.shapes || !this.camera) return;
    this.camera = null;
    this.send({ type: "field.move" });
  }

  /** Let live work take SHARE of the time. */
  spend(share: number): void {
    this.share = share;
    if (this.shapes) this.send({ type: "field.budget", share });
  }

  /** Ask for frames of CHANNEL from a trainer that sends one at a time. */
  show(channel: FieldChannel): void {
    this.settings = { ...this.settings, rev: ++this.rev, channel };
    this.send(this.settings);
    this.use();
  }

  /** Hold training, so that the view can be refined, or let it go on. */
  hold(on: boolean): void {
    this.held = on;
    this.lease();
    this.use();
    this.on.changed();
  }

  /** Ask for a mesh of the field as it is now. */
  snapshot(): void {
    this.snapshotAsked = true;
    this.use();
    this.deliver();
  }

  /** The last frame is on screen: one more may come. */
  shown(): void {
    this.send({ type: "credit" });
  }

  /** Whether HEADER shows what was asked for last. */
  current(header: FieldFrame): boolean {
    return header.cam_rev === this.camera?.rev && header.settings_rev === this.settings.rev;
  }

  /** Take the preview back from another window, or ask again after a refusal. */
  takeOver(): void {
    this.state = "off";
    this.use();
  }

  /** Someone uses the preview: connect if need be, and rest only a while after this. */
  private use(): void {
    if (!this.wanted || this.state === "replaced" || this.state === "refused") return;
    clearTimeout(this.rest);
    if (!this.shapes)
      this.rest = window.setTimeout(() => this.leave("idle"), this.held ? HELD_IDLE_MS : IDLE_MS);
    if (this.state === "off" || this.state === "idle") this.connect();
  }

  private connect(): void {
    clearTimeout(this.retry);
    const socket = new WebSocket(this.url);
    socket.binaryType = "arraybuffer";
    this.socket = socket;
    socket.onopen = () => {
      this.send(this.settings);
      if (this.camera) this.send(this.camera);
      this.lease();
      this.send({ type: "credit" });
      this.deliver();
    };
    socket.onmessage = ({ data }: MessageEvent<ArrayBuffer>) => {
      if (this.socket !== socket) return;
      const { header, payload } = unpack(data);
      if (header.type === "field.bye") {
        if (header.reason === "replaced") this.leave("replaced");
      } else if (header.type === "field.status") {
        this.status = header;
        if (this.shapes === null) this.greet(header.shapes === true);
        this.enter("open");
      } else if (header.type === "field.shape") this.on.shape(header, payload);
      else if (!this.current(header)) this.shown();
      else {
        if (this.held) this.use(); // a large picture may take minutes; the rest begins when it is done
        this.on.frame(header, payload);
      }
    };
    socket.onclose = ({ code, reason }) => {
      if (this.socket !== socket) return;
      if (code === REFUSED) {
        this.reason = reason;
        return this.leave("refused");
      }
      this.leave(code === 1006 || code === 1011 ? "lost" : "absent");
      this.retry = window.setTimeout(() => this.connect(), RETRY_MS);
    };
    // While it tries again, the reason to do so stays on show.
    if (this.state !== "lost" && this.state !== "absent") this.enter("connecting");
  }

  /** The trainer answered for the first time and said whether it sends SHAPES. */
  private greet(shapes: boolean): void {
    this.shapes = shapes;
    if (!shapes) return;
    clearTimeout(this.rest);
    this.send({ type: "credit" }); // one message may wait here while the next is made
    if (this.share !== null) this.spend(this.share);
  }

  /** Hang up, which also lets training go on. */
  private leave(state: FieldState): void {
    clearTimeout(this.retry);
    clearInterval(this.renew);
    const { socket } = this;
    this.socket = null;
    socket?.close();
    this.status = null;
    this.shapes = null;
    if (state !== "lost" && state !== "absent") {
      clearTimeout(this.rest);
      this.held = this.finished;
    }
    this.enter(state);
  }

  private enter(state: FieldState): void {
    this.state = state;
    this.on.changed();
  }

  private lease(): void {
    clearInterval(this.renew);
    this.send({ type: "field.pause", ttl_s: this.held ? HOLD_S : 0 });
    if (this.held)
      this.renew = window.setInterval(() => this.send({ type: "field.pause", ttl_s: HOLD_S }), RENEW_MS);
  }

  private deliver(): void {
    if (this.snapshotAsked && this.send({ type: "field.snapshot" })) this.snapshotAsked = false;
  }

  private send(command: Command): boolean {
    if (this.socket?.readyState !== WebSocket.OPEN) return false;
    this.socket.send(JSON.stringify(command));
    return true;
  }
}

/** A message: the length of its header, the header, and what comes with it. */
function unpack(message: ArrayBuffer): {
  header: FieldFrame | FieldShape | FieldStatus | FieldBye;
  payload: Uint8Array<ArrayBuffer>;
} {
  const length = new DataView(message).getUint32(0, true);
  const text = new TextDecoder().decode(new Uint8Array(message, 4, length));
  return { header: JSON.parse(text), payload: new Uint8Array(message, 4 + length) };
}

/** What DATA, which is deflated without a header, unpacks to. */
export function inflate(data: Uint8Array<ArrayBuffer>): Promise<ArrayBuffer> {
  return new Response(
    new Blob([data]).stream().pipeThrough(new DecompressionStream("deflate-raw")),
  ).arrayBuffer();
}
