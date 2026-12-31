// Generated from protocol.py by 'make protocol'. Do not edit.

export type Event =
  | StageEvent
  | ProgressEvent
  | VideoProbeEvent
  | ArtifactEvent
  | SupersededEvent
  | AttemptEvent
  | VersionsEvent
  | TrainEvent
  | ScalarsEvent
  | CheckpointEvent
  | SnapshotSkippedEvent
  | NoticeEvent
  | ErrorEvent;
export type LiveCommand =
  | FieldCameraCommand
  | FieldSettingsCommand
  | FieldMoveCommand
  | FieldBudgetCommand
  | FieldPauseCommand
  | FieldCreditCommand
  | FieldSnapshotCommand;
export type LiveMessage = FieldFrame | FieldShape | FieldStatus | FieldBye;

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
  gallery: Gallery;
  live_command: LiveCommand;
  live_message: LiveMessage;
  log: LogDelta;
  own_masks: OwnMasks;
  photo_draw: PhotoDraw;
  photo_index: PhotoIndex;
  photo_order: PhotoOrder;
  photo_project: PhotoProject;
  photo_ref: PhotoRef;
  photo_review: PhotoReview;
  prep: PrepScene;
  presets: Preset[];
  removal: Removal;
  resume: ResumeRequest;
  run_detail: RunDetail;
  run_index: RunIndex;
  run_ref: RunRef;
  session: Session;
  settings: Settings;
  settings_diff: SettingsDiff;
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
  suggestion: string | null;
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
  outdated: boolean | null;
  preferred: boolean | null;
  preview: boolean | null;
  radiance: boolean | null;
  registered: number | null;
  stage: ("video" | "sfm" | "process" | "train" | "export" | "score") | null;
  step: number | null;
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
 * prep, mesh, point_cloud, splat, video, orbit_frames, mesh_frame, sheet, scores, export,
 * eval_image, mesh_snapshot, splat_snapshot; readers skip the roles they do not know.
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
export interface TrainEvent {
  attempt: number;
  data: TrainConfig;
  producer: string;
  run: string;
  seq: number;
  src: Source | null;
  t: number;
  type: "train.config";
  v: 1;
}
export interface TrainConfig {
  channels: ("rgb" | "depth" | "normal" | "accumulation" | "base_color" | "roughness" | "metallic")[];
  edge: FrameEdge | null;
  experiment: string;
  frame: string;
  model: string;
  snapshot_every: number;
  snapshots: "off" | "on-demand" | "periodic";
  start_step: number;
  steps: number;
  train_share: number;
}
export interface ScalarsEvent {
  attempt: number;
  data: ScalarsData;
  producer: string;
  run: string;
  seq: number;
  src: Source | null;
  t: number;
  type: "scalars";
  v: 1;
}
/**
 * The latest values of a training's scalars, at most twice a second.
 */
export interface ScalarsData {
  step: number;
  values: {
    [k: string]: number | null;
  };
}
export interface CheckpointEvent {
  attempt: number;
  data: Checkpoint;
  producer: string;
  run: string;
  seq: number;
  src: Source | null;
  t: number;
  type: "checkpoint";
  v: 1;
}
export interface Checkpoint {
  present: boolean;
  step: number;
}
export interface SnapshotSkippedEvent {
  attempt: number;
  data: SnapshotSkipped;
  producer: string;
  run: string;
  seq: number;
  src: Source | null;
  t: number;
  type: "snapshot.skipped";
  v: 1;
}
export interface SnapshotSkipped {
  reason: string;
  step: number;
}
export interface NoticeEvent {
  attempt: number;
  data: NoticeData;
  producer: string;
  run: string;
  seq: number;
  src: Source | null;
  t: number;
  type: "notice";
  v: 1;
}
/**
 * A warning about the result that the log would bury.
 */
export interface NoticeData {
  text: string;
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
  with_snapshots: boolean;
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
 * GET /api/gallery
 */
export interface Gallery {
  captures: Capture[];
}
export interface Capture {
  dataset: string;
  kind: "dataset" | "comparison";
  name: string;
  photo: string | null;
  root: string;
  runs: Card[];
}
/**
 * A run, or a result that no run record tells about, of one capture.
 */
export interface Card {
  artifact: string | null;
  created: number;
  dataset: string;
  duration_s: number | null;
  frames: number;
  kind: ("mesh" | "splat" | "nerf" | "field") | null;
  name: string;
  outdated: boolean;
  picture: string | null;
  preset: string | null;
  problem: string | null;
  progress: number | null;
  result: string;
  route: "scan" | "created";
  run: string | null;
  scores: {
    [k: string]: number;
  };
  settings: "recorded" | "partial" | "unknown";
  stage: ("video" | "sfm" | "process" | "train" | "export" | "score") | null;
  status: "queued" | "running" | "done" | "failed" | "stopped";
  upload: boolean;
}
/**
 * Show the field from here; replaces a camera that waits.
 */
export interface FieldCameraCommand {
  c2w: number[];
  cx: number;
  cy: number;
  fx: number;
  fy: number;
  height: number;
  rev: number;
  type: "field.camera";
  width: number;
}
export interface FieldSettingsCommand {
  channel: "rgb" | "depth" | "normal" | "accumulation" | "base_color" | "roughness" | "metallic";
  depth: boolean;
  rev: number;
  shapes: boolean;
  type: "field.settings";
}
/**
 * The view moves: no more frames until the next camera.
 */
export interface FieldMoveCommand {
  type: "field.move";
}
/**
 * How much of the time live work may take from now on, until this browser leaves.
 */
export interface FieldBudgetCommand {
  share: number;
  type: "field.budget";
}
/**
 * Hold training for TTL_S seconds from now, or go on with 0. Leaving also ends the hold.
 */
export interface FieldPauseCommand {
  ttl_s: number;
  type: "field.pause";
}
/**
 * The browser has shown a frame or a shape, or is ready for the first: one more may come.
 */
export interface FieldCreditCommand {
  type: "credit";
}
/**
 * Take a mesh snapshot now, in a run whose snapshots are not off.
 */
export interface FieldSnapshotCommand {
  type: "field.snapshot";
}
export interface FieldFrame {
  cam_rev: number;
  color: FieldImage;
  depth: DepthBuffer | null;
  h: number;
  layers: FieldLayer[];
  passes: number;
  render_ms: number;
  settings_rev: number;
  step: number;
  type: "field.frame";
  v: 1;
  w: number;
}
/**
 * The part of a frame's payload with its picture.
 */
export interface FieldImage {
  format: "jpeg" | "png" | "webp";
  length: number;
  offset: number;
}
/**
 * w * h little-endian u16, deflated (raw). z = near + value / 65534 * (far - near), along the
 * camera's axis in the units of TrainConfig.frame; 65535: background.
 */
export interface DepthBuffer {
  far: number;
  length: number;
  near: number;
  offset: number;
}
/**
 * Another channel of the same frame, times opacity. `material`: roughness in red, metalness in
 * green.
 */
export interface FieldLayer {
  format: "jpeg" | "png" | "webp";
  length: number;
  name: "normal" | "base_color" | "material";
  offset: number;
}
/**
 * The surface of the field as a mesh. The payload is deflated (raw): quads * 4 u32, the corners
 * counter-clockwise; 2 * vertices * 3 u16, first where the vertices are, then where they were on
 * the shape before, both as origin + value / 65535 * size in TrainConfig.frame; and per vertex the
 * CHANNELS in their order, one u8 for roughness and metallic, three for the others. All are
 * little-endian.
 */
export interface FieldShape {
  channels: ("rgb" | "depth" | "normal" | "accumulation" | "base_color" | "roughness" | "metallic")[];
  moved: number;
  /**
   * @minItems 3
   * @maxItems 3
   */
  origin: [number, number, number];
  quads: number;
  size: number;
  step: number;
  type: "field.shape";
  v: 1;
  vertices: number;
}
/**
 * Sent on connecting and whenever something in it but the step changes.
 */
export interface FieldStatus {
  max_height: number;
  problem: string | null;
  shapes: boolean;
  share: number | null;
  state: "training" | "paused";
  step: number;
  type: "field.status";
  v: 1;
}
/**
 * The last message. `replaced`: another window took over; do not reconnect by itself.
 */
export interface FieldBye {
  reason: "replaced" | "ended";
  type: "field.bye";
  v: 1;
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
 * POST /api/runs/own-masks, a RunSpec: whether masks/ of its input holds masks that the
 * pipeline did not make, or that were changed since it made them.
 */
export interface OwnMasks {
  own: boolean;
}
export interface PhotoDraw {
  max_usd: number;
  redraw_front: boolean;
}
export interface PhotoIndex {
  prices: PhotoPrices;
  projects: PhotoRef[];
}
export interface PhotoPrices {
  drawing: PhotoPrice;
  key: string;
  key_page: string;
  key_set: boolean;
  model: PhotoPrice;
}
export interface PhotoPrice {
  notice: string;
  title: string;
  unit: string;
  usd: number;
}
export interface PhotoRef {
  name: string;
  root: string;
}
export interface PhotoOrder {
  base_diameter: number | null;
  max_usd: number;
}
export interface PhotoProject {
  can_redraw: boolean;
  job: PhotoJob | null;
  models: PhotoModel[];
  name: string;
  redraw: PhotoView | null;
  root: string;
  to_draw: number;
  views: PhotoView[];
}
export interface PhotoJob {
  error: string | null;
  log: string;
  running: boolean;
  step: string;
}
export interface PhotoModel {
  file: string;
  sheet: string | null;
  size: number;
  view: string;
  web: string | null;
}
export interface PhotoView {
  looks_like_front: boolean;
  masked: string | null;
  origin: "given" | "generated" | "redrawn";
  picture: string | null;
  side: string;
  state: "accepted" | "proposed" | "requested" | "skipped";
}
export interface PhotoReview {
  decision: "accept" | "redo" | "skip";
  note: string | null;
  side: string;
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
  fields: FormField[];
  help: string;
  label: string;
  model: string;
  name: string;
  needs_masks: boolean;
  overrides: Override[];
  purpose: string;
  steps: number;
  trainer: "sdf" | "splat" | "nerf";
}
/**
 * The texts of a field of the app's form that is no override.
 */
export interface FormField {
  help: string;
  label: string;
  name: "preset" | "model" | "steps" | "name" | "mode" | "scene" | "stage";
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
  label: string;
  max: number | null;
  min: number | null;
  name: string;
  off_flag: string | null;
  requires: {
    [k: string]: string;
  };
  type: "bool" | "int" | "float" | "choice" | "string_list";
}
/**
 * POST /api/datasets/{id}/remove, which moves a scan out of the gallery, and
 * POST /api/removals/{removal}/undo, which moves it back.
 */
export interface Removal {
  folder: string;
  removal: string;
}
export interface ResumeRequest {
  step: number | null;
}
export interface RunDetail {
  attempts: AttemptSummary[];
  kind: "run";
  run: RunSummary;
  settings: SettingValue[];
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
export interface SettingValue {
  changed: boolean;
  context: "video" | "sfm" | "process" | "train" | "export";
  default: boolean | number | string | string[] | null;
  flag: string;
  help: string;
  label: string;
  value: boolean | number | string | string[] | null;
}
/**
 * An attempt's events up to `seq`, reduced. Continue it with the events after `seq`.
 */
export interface AttemptState {
  artifacts: Artifact[];
  attempt: number;
  checkpoints: Checkpoint[];
  errors: ErrorData[];
  exit_code: number | null;
  notices: string[];
  probe: VideoProbe | null;
  progress: ProgressEvent[];
  reason: string | null;
  run: string;
  scalars: Series[];
  seq: number;
  snapshots_skipped: SnapshotSkipped[];
  stages: StageStatus[];
  status: "starting" | "running" | "cleaning" | "succeeded" | "failed" | "cancelled" | "unfinished";
  train: TrainConfig | null;
  versions: {
    [k: string]: string | null;
  };
}
/**
 * One scalar over training, thinned to at most 2000 points.
 */
export interface Series {
  name: string;
  steps: number[];
  values: (number | null)[];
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
  mode: "local" | "docker";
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
 * GET /api/runs/{run}/settings and /api/results/{id}/settings
 */
export interface Settings {
  command: string | null;
  preset: string | null;
  values: SettingValue[];
  version: string | null;
}
/**
 * GET /api/settings/diff?a=<result>&b=<result>
 */
export interface SettingsDiff {
  rows: SettingDiff[];
  unknown_a: string[];
  unknown_b: string[];
}
export interface SettingDiff {
  a: boolean | number | string | string[] | null;
  b: boolean | number | string | string[] | null;
  context: "video" | "sfm" | "process" | "train" | "export";
  flag: string;
  help: string;
  label: string;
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
  dropped: number[];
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
