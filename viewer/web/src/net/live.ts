import type {
  FieldBye,
  FieldCameraCommand,
  FieldCreditCommand,
  FieldFrame,
  FieldPauseCommand,
  FieldSettingsCommand,
  FieldSnapshotCommand,
  FieldStatus,
} from "../protocol.gen";

const RETRY_MS = 2000;
const HOLD_S = 30; // how long training waits after the last word from here
const RENEW_MS = 10_000;
/** Without anyone moving the view for this long, no more frames are asked for. */
export const IDLE_MS = 60_000;
/** The same while training is held, when someone may study a still. */
export const HELD_IDLE_MS = 300_000;

export type FieldView = Omit<FieldCameraCommand, "type" | "rev">;
export type FieldChannel = FieldSettingsCommand["channel"];
type Command =
  FieldCameraCommand | FieldSettingsCommand | FieldPauseCommand | FieldCreditCommand | FieldSnapshotCommand;

/**
 * - `off`: not on show, or training is over
 * - `idle`: nobody moved the view for a while
 * - `absent`: nothing answers yet
 * - `lost`: the connection broke
 * - `replaced`: another window took over
 */
export type FieldState = "off" | "idle" | "connecting" | "open" | "absent" | "lost" | "replaced";

interface Handlers {
  /** A frame of the current view and channel; call `shown` once it is on screen or dropped. */
  frame: (header: FieldFrame, picture: Blob) => void;
  /** `state` or `status` changed. */
  changed: () => void;
}

/**
 * The browser's end of the live preview. It is connected only while the preview is on show and in use: the trainer
 * renders nothing without a connection, and one frame for each that was shown.
 */
export class LiveField {
  state: FieldState = "off";
  status: FieldStatus | null = null;
  /** Whether training is to wait for this view. */
  held = false;
  private readonly url: string;
  private readonly on: Handlers;
  private socket: WebSocket | null = null;
  private wanted = false;
  private rev = 0;
  private camera: FieldCameraCommand | null = null;
  private settings: FieldSettingsCommand = { type: "field.settings", rev: 0, channel: "rgb", depth: false };
  private snapshotAsked = false;
  private retry = 0;
  private rest = 0;
  private renew = 0;

  constructor(run: string, on: Handlers) {
    this.url = `${location.origin.replace(/^http/, "ws")}/api/runs/${encodeURIComponent(run)}/live`;
    this.on = on;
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

  /** Take the preview back from another window. */
  takeOver(): void {
    this.state = "off";
    this.use();
  }

  /** Someone uses the preview: connect if need be, and rest only a while after this. */
  private use(): void {
    if (!this.wanted || this.state === "replaced") return;
    clearTimeout(this.rest);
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
        this.enter("open");
      } else if (!this.current(header)) this.shown();
      else {
        if (this.held) this.use(); // a large picture may take minutes; the rest begins when it is done
        const { offset, length, format } = header.color;
        this.on.frame(
          header,
          new Blob([payload.subarray(offset, offset + length)], { type: `image/${format}` }),
        );
      }
    };
    socket.onclose = ({ code }) => {
      if (this.socket !== socket) return;
      this.leave(code === 1006 || code === 1011 ? "lost" : "absent");
      this.retry = window.setTimeout(() => this.connect(), RETRY_MS);
    };
    // While it tries again, the reason to do so stays on show.
    if (this.state !== "lost" && this.state !== "absent") this.enter("connecting");
  }

  /** Hang up, which also lets training go on. */
  private leave(state: FieldState): void {
    clearTimeout(this.retry);
    clearInterval(this.renew);
    const { socket } = this;
    this.socket = null;
    socket?.close();
    this.status = null;
    if (state !== "lost" && state !== "absent") {
      clearTimeout(this.rest);
      this.held = false;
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
  header: FieldFrame | FieldStatus | FieldBye;
  payload: Uint8Array<ArrayBuffer>;
} {
  const length = new DataView(message).getUint32(0, true);
  const text = new TextDecoder().decode(new Uint8Array(message, 4, length));
  return { header: JSON.parse(text), payload: new Uint8Array(message, 4 + length) };
}
