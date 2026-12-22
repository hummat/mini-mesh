// Generated from protocol.py by 'make protocol'. Do not edit.

export type Event =
  | StageEvent
  | ProgressEvent
  | VideoProbeEvent
  | ArtifactEvent
  | SupersededEvent
  | AttemptEvent
  | VersionsEvent
  | ErrorEvent;

/**
 * Everything the browser reads or writes; exists only to root the schema.
 */
export interface Viewer {
  api_error: ApiError;
  artifact_meta: ArtifactMeta;
  browse: BrowseListing;
  command_preview: CommandPreview;
  compare: CompareManifest;
  dataset_detail: DatasetDetail;
  event: Event;
  export_request: ExportRequest;
  export_result: ExportResult;
  log: LogDelta;
  prep: PrepScene;
  presets: Preset[];
  resume: ResumeRequest;
  run_detail: RunDetail;
  run_index: RunIndex;
  run_ref: RunRef;
  session: Session;
  sfm: SfmScene;
  sharpness: Sharpness;
  static_manifest: StaticManifest;
  stop: StopRequest;
  upload: UploadResult;
}
/**
 * The body of every response with a status of 400 or more.
 */
export interface ApiError {
  error: string;
  field: string | null;
  message: string;
}
/**
 * Keys of `Artifact.meta` the viewer reads; all optional, by role.
 */
export interface ArtifactMeta {
  experiment: string | null;
  final: boolean | null;
  label: string | null;
  maps: string[] | null;
  model: string | null;
  preferred: boolean | null;
  preview: boolean | null;
  radiance: boolean | null;
  registered: number | null;
  stage: ("video" | "sfm" | "process" | "train" | "export" | "score") | null;
  total: number | null;
}
/**
 * GET /api/browse
 */
export interface BrowseListing {
  entries: BrowseEntry[];
  path: string;
  root: string;
}
export interface BrowseEntry {
  count: number | null;
  kind: "directory" | "images" | "video";
  name: string;
  path: string;
  size: number | null;
}
/**
 * POST /api/runs/preview: what a RunSpec would execute; starts nothing.
 */
export interface CommandPreview {
  argv: string[];
  command: string;
}
/**
 * manifest.json, the primary file of a `scores` artifact.
 */
export interface CompareManifest {
  assets: CompareScene[];
}
export interface CompareScene {
  /**
   * @minItems 3
   * @maxItems 3
   */
  center: [number, number, number];
  /**
   * @minItems 3
   * @maxItems 3
   */
  eye: [number, number, number];
  panes: ComparePane[];
  radius: number;
  scene: string;
  units: string | null;
  views: string[];
}
export interface ComparePane {
  error: ArrayRef | null;
  gt: boolean;
  maps: string[];
  matrix: number[];
  mb: number;
  mesh: string;
  name: string;
  scores: {
    [k: string]: number;
  };
}
/**
 * A little-endian binary array in a resource of the same artifact.
 */
export interface ArrayRef {
  dtype: "f32" | "u8";
  name: string;
  shape: number[];
}
/**
 * A dataset processed from the command line, or a benchmark comparison. Lists what is
 * available; it does not say that a stage succeeded.
 */
export interface DatasetDetail {
  artifacts: Artifact[];
  dataset: DatasetSummary;
  experiments: Experiment[];
  kind: "dataset";
  prep: "ready" | "building" | "missing" | "failed" | "unavailable";
  prep_problem: string | null;
}
/**
 * A registered result. Roles: frames, sharpness, sfm_model, masks, object_bound, transforms,
 * prep, mesh, point_cloud, splat, orbit_frames, mesh_frame, scores, export, eval_image,
 * mesh_snapshot, splat_snapshot; readers skip the roles they do not know.
 */
export interface Artifact {
  attempt: number | null;
  edges: FrameEdge[];
  frame: string | null;
  id: string;
  meta: {
    [k: string]: unknown;
  };
  problem: string | null;
  resources: Resource[];
  rev: number;
  role: string;
  status: "ok" | "broken" | "superseded";
}
/**
 * The transform from frame `from` to frame `to`: x_to = matrix @ x_from.
 *
 * Frames: `sfm/<n>` and `sfm/final` (a COLMAP model revision), `data` (transforms.json),
 * `train/<experiment>/<model>` (the field, its meshes and splats), `display` (+Y up).
 */
export interface FrameEdge {
  from: string;
  matrix: number[];
  provisional: boolean;
  scale: number;
  to: string;
}
/**
 * One file of an artifact, served at /artifacts/<id>/<rev>/<name>.
 */
export interface Resource {
  identity: string;
  name: string;
  relpath: string | null;
  size: number;
  stat: string | null;
}
export interface DatasetSummary {
  id: string;
  kind: "dataset" | "benchmark";
  modified: number;
  path: string;
  root: string;
  title: string;
}
export interface Experiment {
  complete: boolean | null;
  last_checkpoint: number | null;
  model: string;
  name: string;
  steps: number | null;
}
export interface StageEvent {
  attempt: number;
  data: StageData;
  producer: string;
  run: string;
  seq: number;
  src: Source | null;
  t: number;
  type: "stage";
  v: 1;
}
export interface StageData {
  reason: string | null;
  stage: ("video" | "sfm" | "process" | "train" | "export" | "score") | null;
  state: "running" | "skipped" | "done" | "failed";
}
/**
 * Where an event came from, so that it commits together with the reader's position.
 */
export interface Source {
  end: number;
  file: string;
  pseq: number;
}
export interface ProgressEvent {
  attempt: number;
  data: ProgressData;
  producer: string;
  run: string;
  seq: number;
  src: Source | null;
  t: number;
  type: "progress";
  v: 1;
}
export interface ProgressData {
  done: number;
  stage: "video" | "sfm" | "process" | "train" | "export" | "score";
  task: string;
  total: number | null;
  unit: string;
}
export interface VideoProbeEvent {
  attempt: number;
  data: VideoProbe;
  producer: string;
  run: string;
  seq: number;
  src: Source | null;
  t: number;
  type: "video.probe";
  v: 1;
}
export interface VideoProbe {
  duration: number | null;
  fps: number | null;
  frames: number | null;
  height: number | null;
  width: number | null;
}
export interface ArtifactEvent {
  attempt: number;
  data: Artifact;
  producer: string;
  run: string;
  seq: number;
  src: Source | null;
  t: number;
  type: "artifact";
  v: 1;
}
export interface SupersededEvent {
  attempt: number;
  data: SupersededData;
  producer: string;
  run: string;
  seq: number;
  src: Source | null;
  t: number;
  type: "artifact.superseded";
  v: 1;
}
export interface SupersededData {
  id: string;
  rev: number;
}
export interface AttemptEvent {
  attempt: number;
  data: AttemptData;
  producer: string;
  run: string;
  seq: number;
  src: Source | null;
  t: number;
  type: "attempt";
  v: 1;
}
/**
 * `cleaning` is no outcome: the pipeline is over or stopped, but its container is not
 * confirmed gone, for the REASON given. The GPU stays taken; the supervisor keeps trying.
 */
export interface AttemptData {
  exit_code: number | null;
  reason: string | null;
  state: "started" | "cleaning" | "succeeded" | "failed" | "cancelled";
}
export interface VersionsEvent {
  attempt: number;
  data: {
    [k: string]: string | null;
  };
  producer: string;
  run: string;
  seq: number;
  src: Source | null;
  t: number;
  type: "versions";
  v: 1;
}
export interface ErrorEvent {
  attempt: number;
  data: ErrorData;
  producer: string;
  run: string;
  seq: number;
  src: Source | null;
  t: number;
  type: "producer.error";
  v: 1;
}
export interface ErrorData {
  message: string;
  producer: string;
}
export interface ExportRequest {
  attempt: number | null;
  max_mb: number | null;
  mode: "fidelity" | "preview";
  source: string;
  with_gt: boolean;
}
export interface ExportResult {
  artifact: Artifact;
  bytes: number;
  sections: ExportSection[];
}
export interface ExportSection {
  bytes: number;
  name: string;
}
/**
 * SSE data of /api/runs/{run}/log; its id is `to`.
 */
export interface LogDelta {
  from: number;
  text: string;
  to: number;
}
/**
 * prep.json, the primary file of a `prep` artifact, in the `data` frame.
 */
export interface PrepScene {
  bound: Bound | null;
  /**
   * @minItems 3
   * @maxItems 3
   */
  centre: [number, number, number];
  colours: ArrayRef | null;
  distance: number;
  frames: PrepFrame[];
  frustum_depth: number;
  points: ArrayRef | null;
  sphere: number | null;
  step: number;
  summary: PrepSummary;
  thresholds: PrepThresholds;
  /**
   * @minItems 3
   * @maxItems 3
   */
  up: [number, number, number];
  voxels: ArrayRef | null;
  warnings: string[];
}
export interface Bound {
  /**
   * @minItems 3
   * @maxItems 3
   */
  center: [number, number, number];
  /**
   * @minItems 3
   * @maxItems 3
   */
  half_extents: [number, number, number];
  radius: number;
}
export interface PrepFrame {
  border: number | null;
  camera: Camera | null;
  crop: number[] | null;
  extra: number | null;
  flags: ("empty" | "hull" | "border" | "unposed")[];
  iou: number | null;
  lost: number | null;
  mask: number | null;
  name: string;
  source: string | null;
  thumb: string | null;
}
/**
 * A pinhole camera, OpenCV axes (x right, y down, looking along +z).
 */
export interface Camera {
  c2w: number[];
  convention: "opencv";
  crop: number[] | null;
  cx: number;
  cy: number;
  distortion: Distortion | null;
  fx: number;
  fy: number;
  height: number;
  name: string;
  width: number;
}
export interface Distortion {
  model: string;
  params: number[];
}
export interface PrepSummary {
  inputs: number;
  masked: number | null;
  posed: number;
  radius: number | null;
  voxels: number | null;
}
export interface PrepThresholds {
  border: number;
  extra: number;
  iou: number;
}
export interface Preset {
  default_for: ("masked" | "unmasked") | null;
  evidence: string;
  model: string;
  name: string;
  needs_masks: boolean;
  overrides: Override[];
  purpose: string;
  steps: number;
  trainer: "sdf" | "splat" | "nerf";
}
/**
 * A flag the catalogue allows (`run.sh --list-presets --json`).
 */
export interface Override {
  choices: string[] | null;
  context: "video" | "sfm" | "process" | "train" | "export";
  default: boolean | number | string | null;
  excludes: string[];
  flag: string;
  help: string;
  max: number | null;
  min: number | null;
  name: string;
  requires: {
    [k: string]: string;
  };
  type: "bool" | "int" | "float" | "choice" | "string_list";
}
export interface ResumeRequest {
  step: number | null;
}
export interface RunDetail {
  attempts: AttemptSummary[];
  kind: "run";
  run: RunSummary;
  state: AttemptState;
}
export interface AttemptSummary {
  attempt: number;
  command: string;
  ended: number | null;
  exit_code: number | null;
  mode: "local" | "docker";
  parent_attempt: number | null;
  resumed_from_step: number | null;
  started: number | null;
  status: "starting" | "running" | "cleaning" | "succeeded" | "failed" | "cancelled" | "unfinished";
  versions: {
    [k: string]: string | null;
  };
}
export interface RunSummary {
  attempts: number;
  created: number;
  dataset_id: string;
  id: string;
  imported: boolean;
  path: string;
  resumable: boolean;
  root: string;
  spec: RunSpec;
  status: "starting" | "running" | "cleaning" | "succeeded" | "failed" | "cancelled" | "unfinished";
  title: string;
}
/**
 * A run as the browser asks for it. Unknown fields are refused: nothing may slip past.
 */
export interface RunSpec {
  benchmark: BenchmarkTarget | null;
  input: string;
  mode: "local" | "docker";
  name: string | null;
  overrides: {
    [k: string]: {
      [k: string]: boolean | number | string | string[];
    };
  };
  overwrite: ("video" | "sfm" | "process" | "train" | "export" | "score")[];
  preset: string;
  root: string;
  skip: ("video" | "sfm" | "process" | "train" | "export" | "score")[];
  steps: number | null;
}
export interface BenchmarkTarget {
  scene: string;
}
/**
 * An attempt's events up to `seq`, reduced. Continue it with the events after `seq`.
 */
export interface AttemptState {
  artifacts: Artifact[];
  attempt: number;
  errors: ErrorData[];
  exit_code: number | null;
  probe: VideoProbe | null;
  progress: ProgressEvent[];
  reason: string | null;
  run: string;
  seq: number;
  stages: StageStatus[];
  status: "starting" | "running" | "cleaning" | "succeeded" | "failed" | "cancelled" | "unfinished";
  versions: {
    [k: string]: string | null;
  };
}
export interface StageStatus {
  ended: number | null;
  reason: string | null;
  stage: "video" | "sfm" | "process" | "train" | "export" | "score";
  started: number | null;
  state: "pending" | "running" | "skipped" | "done" | "failed";
}
/**
 * GET /api/runs
 */
export interface RunIndex {
  datasets: DatasetSummary[];
  runs: RunSummary[];
}
/**
 * The response to starting, resuming or stopping a run.
 */
export interface RunRef {
  attempt: number;
  run: string;
}
/**
 * GET /api/session
 */
export interface Session {
  csrf: string;
  launcher: boolean;
  preview_export: boolean;
  roots: Root[];
  upload_limit: number;
  v: 1;
  version: string;
}
export interface Root {
  label: string;
  name: string;
}
/**
 * sfm.json, the primary file of an `sfm_model` artifact.
 */
export interface SfmScene {
  cameras: Camera[];
  /**
   * @minItems 3
   * @maxItems 3
   */
  centre: [number, number, number];
  colours: ArrayRef;
  distance: number;
  points: ArrayRef;
  points_total: number;
  registered: number;
  total: number | null;
  /**
   * @minItems 3
   * @maxItems 3
   */
  up: [number, number, number];
}
/**
 * The file of a `sharpness` artifact.
 */
export interface Sharpness {
  fps: number | null;
  picks: number[];
  scores: number[];
  windows: number[][];
}
/**
 * The data of a one-file export, in the page's #mm-manifest.
 */
export interface StaticManifest {
  created: number;
  dataset_artifacts: Artifact[];
  detail: RunDetail | DatasetDetail;
  mode: "fidelity" | "preview";
  sections: ExportSection[];
  v: 1;
  version: string;
}
/**
 * Stop the run, if ATTEMPT is still its last one; else 409 `stale`.
 */
export interface StopRequest {
  attempt: number;
}
export interface UploadResult {
  input: string;
  root: string;
}
