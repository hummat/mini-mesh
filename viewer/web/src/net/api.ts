import type {
  ApiError,
  BrowseListing,
  CommandPreview,
  DatasetDetail,
  Event,
  ExportRequest,
  ExportResult,
  LogDelta,
  Preset,
  ResumeRequest,
  RunDetail,
  RunIndex,
  RunRef,
  RunSpec,
  Session,
  StopRequest,
  UploadResult,
} from "../protocol.gen";

/** A request the server refused, with its reason and the form field it concerns. */
export class Refused extends Error {
  readonly code: string;
  readonly field: string | null;
  readonly status: number;

  constructor(status: number, body: ApiError) {
    super(body.message);
    this.status = status;
    this.code = body.error;
    this.field = body.field;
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
  presets = () => this.get<Preset[]>("/api/presets");
  run = (id: string, attempt?: number) =>
    this.get<RunDetail>(`/api/runs/${encodeURIComponent(id)}${attempt ? `?attempt=${attempt}` : ""}`);
  dataset = (id: string) => this.get<DatasetDetail>(`/api/datasets/${encodeURIComponent(id)}`);
  browse = (root: string, path: string) =>
    this.get<BrowseListing>(`/api/browse?${new URLSearchParams({ root, path })}`);

  preview = (spec: RunSpec, signal: AbortSignal) =>
    this.post<CommandPreview>("/api/runs/preview", spec, signal);
  start = (spec: RunSpec) => this.post<RunRef>("/api/runs", spec);
  /** Stop ATTEMPT; refused when a later one runs by now. */
  stop = (id: string, attempt: number) =>
    this.post<RunRef>(`/api/runs/${encodeURIComponent(id)}/stop`, { attempt } satisfies StopRequest);
  resume = (id: string, request: ResumeRequest) =>
    this.post<RunRef>(`/api/runs/${encodeURIComponent(id)}/resume`, request);
  exportPage = (request: ExportRequest) => this.post<ExportResult>("/api/exports", request);

  /** Ask for a dataset's preview to be built. */
  buildPrep = (id: string) => this.post<unknown>(`/api/datasets/${encodeURIComponent(id)}/prep`, {});

  /** Send FILE as a new dataset's input; a plain request, since fetch reports no upload progress. */
  upload(root: string, file: File, onProgress: (share: number) => void): Promise<UploadResult> {
    return new Promise((resolve, reject) => {
      const request = new XMLHttpRequest();
      request.open("POST", `/api/uploads?${new URLSearchParams({ root, name: file.name })}`);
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

  /** Follow a run's events after SINCE; the browser reconnects and resumes by itself. */
  events(id: string, attempt: number, since: number, on: StreamHandlers<Event>): () => void {
    const query = new URLSearchParams({ attempt: String(attempt), since: String(since) });
    return this.stream(`/api/runs/${encodeURIComponent(id)}/events?${query}`, on);
  }

  log(id: string, attempt: number, from: number, on: StreamHandlers<LogDelta>): () => void {
    const query = new URLSearchParams({ attempt: String(attempt), from: String(from) });
    return this.stream(`/api/runs/${encodeURIComponent(id)}/log?${query}`, on);
  }

  private stream<T>(url: string, { message, connected }: StreamHandlers<T>): () => void {
    const source = new EventSource(url);
    source.onmessage = (e) => message(JSON.parse(e.data) as T);
    source.onopen = () => connected(true);
    source.onerror = () => connected(false);
    return () => source.close();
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
    const plain = { error: "http", message: `The server answered ${response.status}.`, field: null };
    throw new Refused(response.status, body?.message ? body : plain);
  }
}

export interface StreamHandlers<T> {
  message: (data: T) => void;
  connected: (on: boolean) => void;
}
