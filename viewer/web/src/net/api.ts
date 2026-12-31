import type {
  ApiError,
  BrowseListing,
  CommandPreview,
  DatasetDetail,
  Event,
  ExportRequest,
  ExportResult,
  Gallery,
  LogDelta,
  OwnMasks,
  PhotoIndex,
  PhotoProject,
  PhotoRef,
  Preset,
  Removal,
  ResumeRequest,
  RunDetail,
  RunIndex,
  RunRef,
  RunSpec,
  Session,
  Settings,
  SettingsDiff,
  StopRequest,
  UploadResult,
} from "../protocol.gen";

const RETRY_MS = 2000;

const photoUrl = (root: string, name: string) =>
  `/api/photo/${encodeURIComponent(root)}/${encodeURIComponent(name)}`;

/** A request the server refused, with its reason and the form field it concerns. */
export class Refused extends Error {
  readonly code: string;
  readonly field: string | null;
  readonly status: number;
  /** A value for the field that would do. */
  readonly suggestion: string | null;

  constructor(status: number, body: ApiError) {
    super(body.message);
    this.status = status;
    this.code = body.error;
    this.field = body.field;
    this.suggestion = body.suggestion;
  }
}

/** The web service: JSON requests and the two event streams. */
export class Api {
  session!: Session;

  /** Trade the start-up token in the address for a session, and take it out of the address bar. */
  async open(): Promise<Session> {
    const address = new URL(location.href);
    const token = address.searchParams.get("token");
    this.session = await this.get<Session>(
      `/api/session${token ? `?token=${encodeURIComponent(token)}` : ""}`,
    );
    if (token) {
      address.searchParams.delete("token");
      history.replaceState(null, "", address);
    }
    return this.session;
  }

  index = () => this.get<RunIndex>("/api/runs");
  gallery = () => this.get<Gallery>("/api/gallery");
  /** The settings that made a result, by the result's id. */
  settings = (result: string) => this.get<Settings>(`/api/results/${encodeURIComponent(result)}/settings`);
  settingsDiff = (a: string, b: string) =>
    this.get<SettingsDiff>(`/api/settings/diff?${new URLSearchParams({ a, b })}`);
  presets = () => this.get<Preset[]>("/api/presets");
  run = (id: string, attempt?: number) =>
    this.get<RunDetail>(`/api/runs/${encodeURIComponent(id)}${attempt ? `?attempt=${attempt}` : ""}`);
  dataset = (id: string) => this.get<DatasetDetail>(`/api/datasets/${encodeURIComponent(id)}`);
  browse = (root: string, path: string) =>
    this.get<BrowseListing>(`/api/browse?${new URLSearchParams({ root, path })}`);

  ownMasks = (spec: RunSpec, signal: AbortSignal) => this.post<OwnMasks>("/api/runs/own-masks", spec, signal);
  preview = (spec: RunSpec, signal: AbortSignal) =>
    this.post<CommandPreview>("/api/runs/preview", spec, signal);
  start = (spec: RunSpec) => this.post<RunRef>("/api/runs", spec);
  /** Stop ATTEMPT; refused when a later one runs by now. */
  stop = (id: string, attempt: number) =>
    this.post<RunRef>(`/api/runs/${encodeURIComponent(id)}/stop`, { attempt } satisfies StopRequest);
  resume = (id: string, request: ResumeRequest) =>
    this.post<RunRef>(`/api/runs/${encodeURIComponent(id)}/resume`, request);
  exportPage = (request: ExportRequest) => this.post<ExportResult>("/api/exports", request);

  /** Move a scan's folder into its root's `.removed` folder; nothing is deleted. */
  remove = (id: string) => this.post<Removal>(`/api/datasets/${encodeURIComponent(id)}/remove`, {});
  undoRemoval = (removal: string) =>
    this.post<Removal>(`/api/removals/${encodeURIComponent(removal)}/undo`, {});

  /** Ask for a dataset's preview to be built. */
  buildPrep = (id: string) => this.post<unknown>(`/api/datasets/${encodeURIComponent(id)}/prep`, {});

  /** Keep PICTURE, square views side by side, as the picture of a result. */
  async storePicture(result: string, picture: Blob): Promise<void> {
    const headers = { "Content-Type": picture.type, "X-CSRF-Token": this.session.csrf };
    const url = `/api/results/${encodeURIComponent(result)}/picture`;
    const response = await fetch(url, { method: "PUT", headers, body: picture });
    if (!response.ok) await this.read(response);
  }

  /** Send FILE as a new dataset's input: a video, or one photo of several, where the later ones name
   * the FOLDER that the first one made and the first one the SCAN it would like. A plain request,
   * since fetch reports no upload progress. */
  upload(
    root: string,
    file: File,
    onProgress: (share: number) => void,
    { folder = "", scan = "" } = {},
  ): Promise<UploadResult> {
    return new Promise((resolve, reject) => {
      const request = new XMLHttpRequest();
      request.open("POST", `/api/uploads?${new URLSearchParams({ root, name: file.name, folder, scan })}`);
      request.setRequestHeader("Content-Type", "application/octet-stream");
      request.setRequestHeader("X-CSRF-Token", this.session.csrf);
      request.upload.onprogress = (e) => onProgress(e.loaded / e.total);
      request.onerror = () => reject(new Error("The upload was interrupted."));
      request.onload = () =>
        this.read<UploadResult>(new Response(request.response, { status: request.status })).then(
          resolve,
          reject,
        );
      request.send(file);
    });
  }

  photos = () => this.get<PhotoIndex>("/api/photo");
  photo = (root: string, name: string) => this.get<PhotoProject>(photoUrl(root, name));
  drawPhoto = (root: string, name: string, max_usd: number, redraw_front: boolean) =>
    this.post<PhotoRef>(`${photoUrl(root, name)}/draw`, { max_usd, redraw_front });
  reviewPhoto = (
    root: string,
    name: string,
    side: string,
    decision: "accept" | "redo" | "skip",
    note: string | null,
  ) => this.post<PhotoRef>(`${photoUrl(root, name)}/review`, { side, decision, note });
  orderPhoto = (root: string, name: string, max_usd: number, base_diameter: number | null) =>
    this.post<PhotoRef>(`${photoUrl(root, name)}/order`, { max_usd, base_diameter });

  /** Start a model from one PHOTO: it is stored in a new folder of ROOT and the figure is masked. */
  async startPhoto(root: string, photo: File, shows: string, about: string): Promise<PhotoRef> {
    const query = new URLSearchParams({ root, name: photo.name, shows, about });
    const headers = {
      "Content-Type": photo.type || "application/octet-stream",
      "X-CSRF-Token": this.session.csrf,
    };
    return this.read<PhotoRef>(await fetch(`/api/photo?${query}`, { method: "POST", headers, body: photo }));
  }

  /** Follow a run's events after SINCE(). */
  events(id: string, attempt: number, since: () => number, on: StreamHandlers<Event>): () => void {
    return this.stream(
      () => `/api/runs/${encodeURIComponent(id)}/events?attempt=${attempt}&since=${since()}`,
      on,
    );
  }

  log(id: string, attempt: number, from: () => number, on: StreamHandlers<LogDelta>): () => void {
    return this.stream(() => `/api/runs/${encodeURIComponent(id)}/log?attempt=${attempt}&from=${from()}`, on);
  }

  /**
   * The browser reconnects by itself while the service is only out of reach. It gives up when the service
   * refuses it, as a restarted one does: that needs a new session, which opening the new start-up address in any
   * window gives to this one too.
   */
  private stream<T>(url: () => string, { message, connected }: StreamHandlers<T>): () => void {
    let source: EventSource;
    let timer = 0;
    let closed = false;
    const open = () => {
      source = new EventSource(url());
      source.onmessage = (e) => message(JSON.parse(e.data) as T);
      source.onopen = () => connected("on");
      source.onerror = () => {
        connected("lost");
        if (source.readyState === EventSource.CLOSED) timer = window.setTimeout(retry, RETRY_MS);
      };
    };
    const retry = async () => {
      try {
        this.session = await this.get<Session>("/api/session");
        if (!closed) open();
      } catch (error) {
        if (closed) return;
        connected(error instanceof Refused && error.status === 401 ? "signed out" : "lost");
        timer = window.setTimeout(retry, RETRY_MS);
      }
    };
    open();
    return () => {
      closed = true;
      clearTimeout(timer);
      source.close();
    };
  }

  private async get<T>(url: string): Promise<T> {
    return this.read<T>(await fetch(url));
  }

  private async post<T>(url: string, body: unknown, signal?: AbortSignal): Promise<T> {
    const headers = { "Content-Type": "application/json", "X-CSRF-Token": this.session.csrf };
    return this.read<T>(await fetch(url, { method: "POST", headers, body: JSON.stringify(body), signal }));
  }

  async read<T>(response: Response): Promise<T> {
    if (response.ok) return (await response.json()) as T;
    const body = await response.json().catch(() => null);
    const message = `The server answered ${response.status}.`;
    const plain = { error: "http", message, field: null, suggestion: null };
    throw new Refused(response.status, body?.message ? body : plain);
  }
}

/** `signed out`: the service was restarted and no longer knows this browser. */
export type Connection = "on" | "lost" | "signed out";

export interface StreamHandlers<T> {
  message: (data: T) => void;
  connected: (state: Connection) => void;
}
