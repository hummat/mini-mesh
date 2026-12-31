"""The viewer's wire protocol: the one source for the JSON schemas and the TypeScript types.

Four groups of models:

- producer records, one JSON line each in `producers/<name>.<pid>.jsonl`, written by the pipeline;
- committed events, one JSON line each in `journal.jsonl` and one SSE message each;
- live messages, between the browser and the training process over the WebSocket /live;
- the HTTP API's requests and responses, and the files artifacts carry (prep.json, sfm.json, ...).

Conventions: matrices are flat lists of 16 numbers, row-major, acting on column vectors; times are
Unix milliseconds; paths are relative to the dataset root. Readers ignore unknown fields. Adding an
optional field or an event type keeps the version; anything else needs a new one.

`make protocol` regenerates the schemas and types from this file; `make check` fails when they are
stale.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

VERSION = 1

Stage = Literal["video", "sfm", "process", "train", "export", "score"]
Matrix = Annotated[list[float], Field(min_length=16, max_length=16)]
Vec3 = Annotated[list[float], Field(min_length=3, max_length=3)]
Name = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")]


class Model(BaseModel):
    model_config = ConfigDict(
        extra="ignore",
        populate_by_name=True,
        json_schema_serialization_defaults_required=True,
    )


# ---- coordinate frames and cameras ----


class FrameEdge(Model):
    """The transform from frame `from` to frame `to`: x_to = matrix @ x_from.

    Frames: `sfm/<n>` and `sfm/final` (a COLMAP model revision), `data` (transforms.json),
    `train/<experiment>/<model>` (the field, its meshes and splats), `display` (+Y up).
    """

    from_: str = Field(alias="from")
    to: str
    matrix: Matrix  # complete, scale included
    scale: float = 1.0  # the matrix's uniform scale, for information
    provisional: bool = False  # a guess (mean camera up); use only when no other path exists


class Distortion(Model):
    model: str  # COLMAP's camera model name
    params: list[float]  # OpenCV order: k1, k2, p1, p2, k3, k4 (missing ones are zero)


class Camera(Model):
    """A pinhole camera, OpenCV axes (x right, y down, looking along +z)."""

    name: str
    width: float
    height: float
    fx: float
    fy: float
    cx: float
    cy: float
    distortion: Distortion | None = None  # null: undistorted
    crop: list[float] | None = None  # x0, y0, x1, y1 in the original image's pixels
    convention: Literal["opencv"] = "opencv"
    c2w: Matrix


# ---- artifacts ----


class Resource(Model):
    """One file of an artifact, served at /artifacts/<id>/<rev>/<name>."""

    name: str  # relative to the artifact, so glTF and OBJ references resolve
    size: int
    identity: str  # "sha256:<hex>" or "stat:<device>-<inode>-<size>-<mtime ns>"; the ETag
    relpath: str | None = None  # journal only: the file under the dataset root
    stat: str | None = None  # journal only: "<device>-<inode>-<size>-<mtime ns>" at registration


class Artifact(Model):
    """A registered result. Roles: frames, sharpness, sfm_model, masks, object_bound, transforms,
    prep, mesh, point_cloud, splat, video, orbit_frames, mesh_frame, sheet, scores, export,
    eval_image, mesh_snapshot, splat_snapshot; readers skip the roles they do not know."""

    id: str
    rev: int = 1  # a higher revision replaces the lower ones
    role: str
    attempt: int | None = None  # null outside runs
    frame: str | None = None  # the coordinate frame of its geometry
    status: Literal["ok", "broken", "superseded"] = "ok"
    problem: str | None = None  # why it is broken
    resources: list[Resource]  # the primary file first
    edges: list[FrameEdge] = []  # the transforms this artifact defines
    meta: dict[str, Any] = {}


class ArtifactMeta(Model):
    """Keys of `Artifact.meta` the viewer reads; all optional, by role."""

    label: str | None = None
    stage: Stage | None = None
    experiment: str | None = None  # mesh, splat, point_cloud: train/<experiment>/<model>
    model: str | None = None
    maps: list[str] | None = None  # mesh: base, metal-rough, normal
    radiance: bool | None = None  # mesh: base colour is baked radiance, not albedo
    preferred: bool | None = None  # the result to open first
    outdated: bool | None = None  # export: of an earlier state of the training than its last
    preview: bool | None = None  # a compressed copy made by a preview export
    final: bool | None = None  # sfm_model: the last revision
    registered: int | None = None  # sfm_model: images with a pose
    total: int | None = None  # sfm_model: images given to SfM
    step: int | None = None  # eval_image, mesh_snapshot: training steps done


class ArrayRef(Model):
    """A little-endian binary array in a resource of the same artifact."""

    name: str
    dtype: Literal["f32", "u8"]
    shape: list[int]


class SfmScene(Model):
    """sfm.json, the primary file of an `sfm_model` artifact."""

    cameras: list[Camera]  # in the artifact's frame
    registered: int
    total: int | None
    up: Vec3
    centre: Vec3
    distance: float  # median camera distance from the centre
    points: ArrayRef
    colours: ArrayRef
    points_total: int  # before subsampling


class PrepFrame(Model):
    name: str
    source: str | None
    flags: list[Literal["empty", "hull", "border", "unposed"]]  # worst first
    mask: float | None  # share of the image inside the mask
    border: float | None  # share of the image border inside the mask
    iou: float | None  # of the mask and the hull's silhouette
    extra: float | None  # share of the mask outside the hull's silhouette
    lost: float | None  # share of the hull's silhouette outside the mask
    thumb: str | None  # resource name
    crop: list[float] | None  # x0, y0, x1, y1 of the thumbnail in units of the image size
    camera: Camera | None  # in the `data` frame; null when unposed


class PrepSummary(Model):
    inputs: int
    posed: int
    masked: int | None
    voxels: int | None
    radius: float | None


class Bound(Model):
    center: Vec3
    half_extents: Vec3
    radius: float


class PrepThresholds(Model):
    iou: float
    extra: float
    border: float


class PrepScene(Model):
    """prep.json, the primary file of a `prep` artifact, in the `data` frame."""

    summary: PrepSummary
    warnings: list[str]
    frames: list[PrepFrame]  # worst first
    up: Vec3
    centre: Vec3
    distance: float
    frustum_depth: float  # how far to draw a camera's image plane from its centre
    points: ArrayRef | None
    colours: ArrayRef | None
    voxels: ArrayRef | None  # centres of the mask hull's surface voxels
    step: float  # voxel width
    bound: Bound | None
    sphere: float | None  # radius the object is scaled into the unit sphere with
    thresholds: PrepThresholds


class ComparePane(Model):
    name: str
    mesh: str  # resource name
    gt: bool
    matrix: Matrix  # mesh file coordinates to display
    mb: float
    maps: list[str]
    scores: dict[str, float]
    # Distance of each vertex to the ground-truth surface, for meshes with one. The order is the
    # file's: nodes by index, their primitives, the vertices of its POSITION accessor.
    error: ArrayRef | None = None


class CompareScene(Model):
    scene: str
    center: Vec3
    radius: float
    eye: Vec3
    views: list[str]  # resource names of the input photos
    units: str | None = None  # of the errors
    panes: list[ComparePane]  # ground truth first


class CompareManifest(Model):
    """manifest.json, the primary file of a `scores` artifact."""

    assets: list[CompareScene]


class Sharpness(Model):
    """The file of a `sharpness` artifact."""

    fps: float | None  # of the scored source frames
    scores: list[float]  # one per source frame
    windows: list[list[int]]  # [start, end) in source frames
    picks: list[int]  # the source frames kept, one per window at most
    dropped: list[int] = []  # the picks left out as blurred


# ---- producer records ----


class StageData(Model):
    stage: Stage | None  # null: the run failed before any stage
    state: Literal["running", "skipped", "done", "failed"]
    reason: str | None = None


class ProgressData(Model):
    stage: Stage
    task: str
    done: float
    total: float | None = None
    unit: str = ""


class VideoProbe(Model):
    duration: float | None = None  # seconds
    fps: float | None = None
    width: int | None = None
    height: int | None = None
    frames: int | None = None


class ArtifactOffer(Model):
    """What a producer says about its output; the sequencer hashes, copies and registers it."""

    role: str
    files: Annotated[list[str], Field(min_length=1)]  # relative to the dataset root
    main: str | None = None  # the primary file, one of `files` (default: the first)
    key: str | None = None  # the same key makes a new revision (default: role and primary file)
    meta: dict[str, Any] = {}


class SupersededData(Model):
    id: str
    rev: int


class ErrorData(Model):
    producer: str
    message: str


class NoticeData(Model):
    """A warning about the result that the log would bury."""

    text: str


class AttemptData(Model):
    """`cleaning` is no outcome: the pipeline is over or stopped, but its container is not
    confirmed gone, for the REASON given. The GPU stays taken; the supervisor keeps trying."""

    state: Literal["started", "cleaning", "succeeded", "failed", "cancelled"]
    exit_code: int | None = None
    reason: str | None = None


class ExitData(Model):
    code: int


Channel = Literal["rgb", "depth", "normal", "accumulation", "base_color", "roughness", "metallic"]
Snapshots = Literal["off", "on-demand", "periodic"]


class _Training(Model):
    start_step: int  # above 0 when the attempt resumed
    steps: int  # the run's length, counted from step 0
    train_share: float  # live work gets 1 - train_share seconds per second of training
    channels: list[Channel]  # what the live preview can show; empty without a preview
    snapshots: Snapshots
    snapshot_every: int  # steps, when periodic


class TrainOffer(_Training):
    """What the live hook says about the training that starts."""

    run: str  # the experiment's directory, relative to the dataset root
    transform: list[Annotated[list[float], Field(min_length=4, max_length=4)]] | None = None
    scale_factor: float = 1.0  # x_train = scale_factor * (transform @ x), as in mesh_frame.json


class TrainConfig(_Training):
    experiment: str
    model: str
    frame: str  # train/<experiment>/<model>, in which the live cameras are given
    edge: FrameEdge | None  # to `frame`; null when the trainer reported no transform


class ScalarsData(Model):
    """The latest values of a training's scalars, at most twice a second."""

    step: int
    values: dict[str, float | None]  # null: not finite


class Checkpoint(Model):
    step: int
    present: bool  # false: the trainer deleted it


class SnapshotSkipped(Model):
    step: int
    reason: str


class _Producer(Model):
    pv: Literal[1]
    producer: str
    pseq: int
    t: int


class StageRecord(_Producer):
    type: Literal["stage"]
    data: StageData


class ProgressRecord(_Producer):
    type: Literal["progress"]
    data: ProgressData


class VideoProbeRecord(_Producer):
    type: Literal["video.probe"]
    data: VideoProbe


class ArtifactRecord(_Producer):
    type: Literal["artifact"]
    data: ArtifactOffer


class SupersededRecord(_Producer):
    type: Literal["artifact.superseded"]
    data: SupersededData


class VersionsRecord(_Producer):
    type: Literal["versions"]
    data: dict[str, str | None]


class TrainRecord(_Producer):
    type: Literal["train.config"]
    data: TrainOffer


class ScalarsRecord(_Producer):
    type: Literal["scalars"]
    data: ScalarsData


class CheckpointRecord(_Producer):
    type: Literal["checkpoint"]
    data: Checkpoint


class SnapshotSkippedRecord(_Producer):
    type: Literal["snapshot.skipped"]
    data: SnapshotSkipped


class NoticeRecord(_Producer):
    type: Literal["notice"]
    data: NoticeData


class ExitRecord(_Producer):
    """run.sh's last line. The sequencer takes the outcome from it; it is not committed."""

    type: Literal["exit"]
    data: ExitData


ProducerRecord = Annotated[
    StageRecord
    | ProgressRecord
    | VideoProbeRecord
    | ArtifactRecord
    | SupersededRecord
    | VersionsRecord
    | TrainRecord
    | ScalarsRecord
    | CheckpointRecord
    | SnapshotSkippedRecord
    | NoticeRecord
    | ExitRecord,
    Field(discriminator="type"),
]
_producer: TypeAdapter[ProducerRecord] = TypeAdapter(ProducerRecord)


def parse_producer(line: bytes | str) -> ProducerRecord:
    """One line of a producer journal; ValueError when it is malformed or of an unknown type."""
    return _producer.validate_json(line)


# ---- committed events ----


class Source(Model):
    """Where an event came from, so that it commits together with the reader's position."""

    file: str
    end: int  # byte offset after its line
    pseq: int


class _Event(Model):
    v: Literal[1] = 1
    run: str
    attempt: int
    seq: int  # 1, 2, ... without gaps within the attempt
    t: int
    producer: str
    src: Source | None = None


class StageEvent(_Event):
    type: Literal["stage"] = "stage"
    data: StageData


class ProgressEvent(_Event):
    type: Literal["progress"] = "progress"
    data: ProgressData


class VideoProbeEvent(_Event):
    type: Literal["video.probe"] = "video.probe"
    data: VideoProbe


class ArtifactEvent(_Event):
    type: Literal["artifact"] = "artifact"
    data: Artifact


class SupersededEvent(_Event):
    type: Literal["artifact.superseded"] = "artifact.superseded"
    data: SupersededData


class NoticeEvent(_Event):
    type: Literal["notice"] = "notice"
    data: NoticeData


class AttemptEvent(_Event):
    type: Literal["attempt"] = "attempt"
    data: AttemptData


class VersionsEvent(_Event):
    type: Literal["versions"] = "versions"
    data: dict[str, str | None]


class TrainEvent(_Event):
    type: Literal["train.config"] = "train.config"
    data: TrainConfig


class ScalarsEvent(_Event):
    type: Literal["scalars"] = "scalars"
    data: ScalarsData


class CheckpointEvent(_Event):
    type: Literal["checkpoint"] = "checkpoint"
    data: Checkpoint


class SnapshotSkippedEvent(_Event):
    type: Literal["snapshot.skipped"] = "snapshot.skipped"
    data: SnapshotSkipped


class ErrorEvent(_Event):
    type: Literal["producer.error"] = "producer.error"
    data: ErrorData


Event = Annotated[
    StageEvent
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
    | ErrorEvent,
    Field(discriminator="type"),
]
_event: TypeAdapter[Event] = TypeAdapter(Event)


def parse_event(line: bytes | str | dict[str, Any]) -> Event:
    """One journal line (or its decoded object); ValueError when it is malformed or unknown."""
    return _event.validate_python(line) if isinstance(line, dict) else _event.validate_json(line)


def dump(model: BaseModel) -> str:
    """MODEL as one line of JSON, as journals and the API write it."""
    return model.model_dump_json(by_alias=True)


# ---- live messages ----
#
# The browser sends each command as one JSON text message. The trainer answers with binary
# messages: u32 little-endian header length, header (JSON), payload. Nothing here is recorded.
#
# A trainer whose status says `shapes` keeps a browser that asks for them supplied with the surface
# as a mesh, which the browser turns by itself, and sends pictures once the view rests. Trainers
# without it ignore the commands they do not know; a browser that does not ask gets pictures alone.
# Each shape and each frame takes one credit.


class FieldCameraCommand(Model):
    """Show the field from here; replaces a camera that waits."""

    type: Literal["field.camera"]
    rev: int  # counts up; a frame names the one it shows
    width: Annotated[int, Field(ge=1, le=8192)]  # of the view, for the aspect ratio and a limit
    height: Annotated[int, Field(ge=1, le=8192)]
    fx: Annotated[float, Field(gt=0, allow_inf_nan=False)]
    fy: Annotated[float, Field(gt=0, allow_inf_nan=False)]
    cx: Annotated[float, Field(allow_inf_nan=False)]
    cy: Annotated[float, Field(allow_inf_nan=False)]
    c2w: Annotated[  # OpenCV axes, no scale, in TrainConfig.frame
        list[Annotated[float, Field(allow_inf_nan=False)]], Field(min_length=16, max_length=16)
    ]


class FieldSettingsCommand(Model):
    type: Literal["field.settings"]
    rev: int
    channel: Channel = "rgb"
    depth: bool = False  # send a depth buffer too
    shapes: bool = False  # send meshes, and frames of the object alone with all its channels


class FieldMoveCommand(Model):
    """The view moves: no more frames until the next camera."""

    type: Literal["field.move"]


class FieldBudgetCommand(Model):
    """How much of the time live work may take from now on, until this browser leaves."""

    type: Literal["field.budget"]
    share: Annotated[float, Field(ge=0, le=0.5)]


class FieldPauseCommand(Model):
    """Hold training for TTL_S seconds from now, or go on with 0. Leaving also ends the hold."""

    type: Literal["field.pause"]
    ttl_s: Annotated[float, Field(ge=0, le=60)]


class FieldCreditCommand(Model):
    """The browser has shown a frame or a shape, or is ready for the first: one more may come."""

    type: Literal["credit"]


class FieldSnapshotCommand(Model):
    """Take a mesh snapshot now, in a run whose snapshots are not off."""

    type: Literal["field.snapshot"]


LiveCommand = Annotated[
    FieldCameraCommand
    | FieldSettingsCommand
    | FieldMoveCommand
    | FieldBudgetCommand
    | FieldPauseCommand
    | FieldCreditCommand
    | FieldSnapshotCommand,
    Field(discriminator="type"),
]
_command: TypeAdapter[LiveCommand] = TypeAdapter(LiveCommand)


def parse_command(text: str) -> LiveCommand:
    """A browser's live message; ValueError when it is malformed or unknown."""
    return _command.validate_json(text)


class FieldImage(Model):
    """The part of a frame's payload with its picture."""

    format: Literal["jpeg", "png", "webp"]
    offset: int
    length: int


class FieldLayer(FieldImage):
    """Another channel of the same frame, times opacity. `material`: roughness in red, metalness in
    green."""

    name: Literal["normal", "base_color", "material"]


class DepthBuffer(Model):
    """w * h little-endian u16, deflated (raw). z = near + value / 65534 * (far - near), along the
    camera's axis in the units of TrainConfig.frame; 65535: background."""

    near: float
    far: float
    offset: int
    length: int


class FieldFrame(Model):
    v: Literal[1] = 1
    type: Literal["field.frame"] = "field.frame"
    step: int
    cam_rev: int
    settings_rev: int
    w: int
    h: int
    passes: (
        int  # above 1: the mean of several, each with its rays through other points of the pixels
    )
    render_ms: float
    color: FieldImage  # with opacity when shapes were asked for
    layers: list[FieldLayer] = []  # when shapes were asked for
    depth: DepthBuffer | None = None


class FieldShape(Model):
    """The surface of the field as a mesh. The payload is deflated (raw): quads * 4 u32, the corners
    counter-clockwise; 2 * vertices * 3 u16, first where the vertices are, then where they were on
    the shape before, both as origin + value / 65535 * size in TrainConfig.frame; and per vertex the
    CHANNELS in their order, one u8 for roughness and metallic, three for the others. All are
    little-endian."""

    v: Literal[1] = 1
    type: Literal["field.shape"] = "field.shape"
    step: int
    vertices: int
    quads: int
    origin: Vec3
    size: float
    channels: list[Channel]
    moved: float  # how far the surface went since the shape before, on average


class FieldStatus(Model):
    """Sent on connecting and whenever something in it but the step changes."""

    v: Literal[1] = 1
    type: Literal["field.status"] = "field.status"
    step: int
    state: Literal["training", "paused"]
    max_height: int  # of a frame; halved each time the GPU runs out of memory
    problem: str | None = None  # why there are no frames
    shapes: bool = False  # this trainer sends shapes to who asks for them
    share: float | None = None  # of the time that live work may take


class FieldBye(Model):
    """The last message. `replaced`: another window took over; do not reconnect by itself."""

    v: Literal[1] = 1
    type: Literal["field.bye"] = "field.bye"
    reason: Literal["replaced", "ended"]


LiveMessage = Annotated[
    FieldFrame | FieldShape | FieldStatus | FieldBye, Field(discriminator="type")
]


# ---- runs ----


class Override(Model):
    """A flag the catalogue allows (`run.sh --list-presets --json`)."""

    context: Literal["video", "sfm", "process", "train", "export"]
    name: str
    label: str
    flag: str
    off_flag: str | None = None  # turns a bool off that a preset turns on
    type: Literal["bool", "int", "float", "choice", "string_list"]
    help: str  # the tooltip
    default: bool | float | str | None = None
    min: float | None = None
    max: float | None = None
    choices: list[str] | None = None
    excludes: list[str] = []  # overrides of the same context it cannot be combined with
    requires: dict[str, str] = {}  # values other overrides of the context must have


class FormField(Model):
    """The texts of a field of the app's form that is no override."""

    name: Literal["preset", "model", "steps", "name", "mode", "scene", "stage"]
    label: str
    help: str


class Preset(Model):
    name: str
    label: str
    help: str
    purpose: str
    evidence: str
    model: str
    trainer: Literal["sdf", "splat", "nerf"]
    steps: int
    needs_masks: bool
    default_for: Literal["masked", "unmasked"] | None
    overrides: list[Override]
    fields: list[FormField]


class BenchmarkTarget(Model):
    model_config = ConfigDict(extra="forbid")

    scene: Name


class RunSpec(Model):
    """A run as the browser asks for it. Unknown fields are refused: nothing may slip past."""

    model_config = ConfigDict(extra="forbid")

    root: str  # a configured root's label
    input: str  # video file or image directory, relative to the root
    mode: Literal["local", "docker"]
    preset: str
    steps: Annotated[int, Field(ge=1, le=1_000_000)] | None = None
    name: Name | None = None  # the experiment (default: the dataset directory's name)
    overrides: dict[str, dict[str, bool | int | float | str | list[str]]] = {}
    overwrite: list[Stage] = []
    skip: list[Stage] = []
    benchmark: BenchmarkTarget | None = None


class RunRecord(Model):
    """run.json, written once."""

    v: Literal[1] = 1
    run: str
    created: int
    spec: RunSpec


# unfinished: started elsewhere, and without an outcome.
AttemptStatus = Literal[
    "starting", "running", "cleaning", "succeeded", "failed", "cancelled", "unfinished"
]


class AttemptRecord(Model):
    """attempt.json; stays on the server, since it holds absolute paths."""

    v: Literal[1] = 1
    run: str
    attempt: int
    created: int
    argv: list[str]
    mode: Literal["local", "docker"]
    dataset: str
    repo: str
    mini_mesh: str  # git describe
    image: str | None = None
    parent_attempt: int | None = None
    resumed_from_step: int | None = None
    score_scene: str | None = None


class AttemptSummary(Model):
    attempt: int
    status: AttemptStatus
    started: int | None
    ended: int | None
    exit_code: int | None
    command: str  # the argv, shell-quoted for display
    mode: Literal["local", "docker"]
    versions: dict[str, str | None]
    parent_attempt: int | None
    resumed_from_step: int | None


class StageStatus(Model):
    stage: Stage
    state: Literal["pending", "running", "skipped", "done", "failed"]
    reason: str | None = None
    started: int | None = None
    ended: int | None = None


class Series(Model):
    """One scalar over training, thinned to at most 2000 points."""

    name: str
    steps: list[int]
    values: list[float | None]


class AttemptState(Model):
    """An attempt's events up to `seq`, reduced. Continue it with the events after `seq`."""

    run: str
    attempt: int
    seq: int
    status: AttemptStatus
    exit_code: int | None = None
    reason: str | None = None
    stages: list[StageStatus]  # all six, in pipeline order
    progress: list[ProgressEvent] = []  # the latest per stage and task
    probe: VideoProbe | None = None
    artifacts: list[Artifact] = []  # the latest revision of each
    versions: dict[str, str | None] = {}
    errors: list[ErrorData] = []
    train: TrainConfig | None = None
    scalars: list[Series] = []
    checkpoints: list[Checkpoint] = []
    snapshots_skipped: list[SnapshotSkipped] = []
    notices: list[str] = []


class RunSummary(Model):
    id: str
    title: str
    created: int
    dataset_id: str  # its dataset, for the results of stages an attempt skipped
    root: str
    path: str  # the dataset, relative to the root
    status: AttemptStatus
    attempts: int
    spec: RunSpec
    resumable: bool
    imported: bool = False  # started elsewhere, moved or copied: no stop and no resume


class RunDetail(Model):
    kind: Literal["run"] = "run"
    run: RunSummary
    attempts: list[AttemptSummary]
    state: AttemptState
    settings: list[SettingValue]


class Experiment(Model):
    name: str
    model: str
    steps: int | None  # planned
    last_checkpoint: int | None
    complete: bool | None  # null: unknown


class DatasetSummary(Model):
    id: str
    title: str
    kind: Literal["dataset", "benchmark"]
    root: str
    path: str
    modified: int


class DatasetDetail(Model):
    """A dataset processed from the command line, or a benchmark comparison. Lists what is
    available; it does not say that a stage succeeded."""

    kind: Literal["dataset"] = "dataset"
    dataset: DatasetSummary
    artifacts: list[Artifact]
    experiments: list[Experiment]
    prep: Literal["ready", "building", "missing", "failed", "unavailable"]
    prep_problem: str | None = None


# ---- the rest of the API ----


class Root(Model):
    label: str
    name: str


class Session(Model):
    """GET /api/session"""

    v: Literal[1] = 1
    csrf: str  # send as X-CSRF-Token with every POST
    version: str
    roots: list[Root]
    launcher: bool  # whether runs can start here
    mode: Literal["local", "docker"]  # where runs start unless the form says otherwise
    preview_export: bool  # whether Node and the compression tools are installed
    upload_limit: int  # bytes


class RunIndex(Model):
    """GET /api/runs"""

    runs: list[RunSummary]  # newest first
    datasets: list[DatasetSummary]


class Removal(Model):
    """POST /api/datasets/{id}/remove, which moves a scan out of the gallery, and
    POST /api/removals/{removal}/undo, which moves it back."""

    removal: str  # names it, to undo it
    folder: str  # where the files were moved: the root's folder name, `.removed`, the scan's


class RunRef(Model):
    """The response to starting, resuming or stopping a run."""

    run: str
    attempt: int


class CommandPreview(Model):
    """POST /api/runs/preview: what a RunSpec would execute; starts nothing."""

    command: str
    argv: list[str]


class OwnMasks(Model):
    """POST /api/runs/own-masks, a RunSpec: whether masks/ of its input holds masks that the
    pipeline did not make, or that were changed since it made them."""

    own: bool


class ResumeRequest(Model):
    model_config = ConfigDict(extra="forbid")

    step: Annotated[int, Field(ge=0)] | None = None


class StopRequest(Model):
    """Stop the run, if ATTEMPT is still its last one; else 409 `stale`."""

    model_config = ConfigDict(extra="forbid")

    attempt: Annotated[int, Field(ge=1)]


class BrowseEntry(Model):
    name: str
    path: str  # relative to the root
    kind: Literal["directory", "images", "video"]
    size: int | None
    count: int | None  # images in the directory


class BrowseListing(Model):
    """GET /api/browse"""

    root: str
    path: str
    entries: list[BrowseEntry]


class PhotoPrice(Model):
    title: str
    unit: str
    usd: float
    notice: str  # what is uploaded where


class PhotoPrices(Model):
    key: str  # the environment variable the server needs for paid steps
    key_set: bool
    key_page: str
    drawing: PhotoPrice
    model: PhotoPrice


class PhotoRef(Model):
    root: str
    name: str


class PhotoIndex(Model):
    prices: PhotoPrices
    projects: list[PhotoRef]


class PhotoView(Model):
    side: str
    state: Literal["accepted", "proposed", "requested", "skipped"]
    looks_like_front: bool = False  # a drawn side with the outline of the front or the back
    origin: Literal["given", "generated", "redrawn"]  # redrawn: the photo, drawn again sharp
    picture: str | None = None  # relative to the project
    masked: str | None = None


class PhotoJob(Model):
    step: str
    running: bool
    error: str | None = None
    log: str


class PhotoModel(Model):
    file: str
    sheet: str | None = None
    web: str | None = None  # the compressed copy
    view: str  # what the 3D view loads: the compressed copy where one was written
    size: int  # its bytes


class PhotoProject(Model):
    root: str
    name: str
    views: list[PhotoView]
    to_draw: int  # drawings the next draw orders
    can_redraw: bool  # there is a photo of the front that has not been asked to be redrawn
    redraw: PhotoView | None = None  # the redrawn front, to decide on like a drawn side
    job: PhotoJob | None = None
    models: list[PhotoModel]


class PhotoDraw(Model):
    max_usd: float = Field(gt=0)  # the price the page showed
    redraw_front: bool = False  # ask for the photo of the front redrawn as well


class PhotoReview(Model):
    side: str
    decision: Literal["accept", "redo", "skip"]
    note: str | None = Field(None, max_length=500)


class PhotoOrder(Model):
    max_usd: float = Field(gt=0)
    base_diameter: float | None = Field(None, gt=0, le=1000)


class UploadResult(Model):
    root: str
    input: str  # as RunSpec.input


class LogDelta(Model):
    """SSE data of /api/runs/{run}/log; its id is `to`."""

    from_: int = Field(alias="from")  # byte offsets
    to: int
    text: str


class ExportRequest(Model):
    model_config = ConfigDict(extra="forbid")

    source: str  # run or dataset id
    attempt: int | None = None
    mode: Literal["fidelity", "preview"] = "fidelity"
    with_gt: bool = False
    with_snapshots: bool = False  # all evaluation images and mesh snapshots, not only the last
    max_mb: Annotated[float, Field(gt=0)] | None = None


class ExportSection(Model):
    name: str
    bytes: int  # in the page, base64 included


class ExportResult(Model):
    artifact: Artifact
    bytes: int
    sections: list[ExportSection]


class StaticManifest(Model):
    """The data of a one-file export, in the page's #mm-manifest."""

    v: Literal[1] = 1
    created: int
    version: str
    mode: Literal["fidelity", "preview"]
    detail: Annotated[RunDetail | DatasetDetail, Field(discriminator="kind")]
    dataset_artifacts: list[Artifact] = []  # of stages a run's attempt skipped
    sections: list[ExportSection]


class ApiError(Model):
    """The body of every response with a status of 400 or more."""

    error: str
    message: str
    field: str | None = None  # the request's field at fault, dotted
    suggestion: str | None = None  # a value for that field that would do


class Producer(Model):
    record: ProducerRecord


# ---- gallery ----

ResultKind = Literal["mesh", "splat", "nerf", "field"]  # field: a surface without an export yet
RunState = Literal["queued", "running", "done", "failed", "stopped"]
# recorded: the run's own record; partial: what the trainer's config.yml says; unknown: nothing.
SettingsState = Literal["recorded", "partial", "unknown"]
Context = Literal["video", "sfm", "process", "train", "export"]
SettingData = bool | int | float | str | list[str] | None


class Card(Model):
    """A run, or a result that no run record tells about, of one capture."""

    run: str | None  # None for a result found without a run record
    result: str  # opens it, stores its picture and compares settings; the run's id if it has one
    dataset: str  # the id of the scan or project whose files it is
    name: str  # the experiment, or the file of a result outside train/
    kind: ResultKind | None  # None: nothing produced yet
    route: Literal["scan", "created"]
    status: RunState
    stage: Stage | None  # running or failed there
    progress: float | None  # of the running stage, 0..1
    problem: str | None
    created: int  # ms; a found result: when its file was written
    duration_s: float | None  # of the ended attempts
    preset: str | None  # of a created model: the generator
    settings: SettingsState
    # The geometry, or the film of a NeRF, among the run's, or else the dataset's, artifacts.
    artifact: str | None
    outdated: bool = False  # that artifact is of an earlier state of the training than its last
    picture: str | None  # URL of the strip of `frames` square views
    frames: int  # 1: a still, also without a picture
    upload: bool  # a picture may be stored for it
    scores: dict[str, float]  # only what the run's metrics.json holds


class Capture(Model):
    dataset: str  # the id of /api/datasets/{id}
    name: str
    root: str
    kind: Literal["dataset", "comparison"]
    photo: str | None  # URL of one input photo, scaled down
    runs: list[Card]  # newest first


class Gallery(Model):
    """GET /api/gallery"""

    captures: list[Capture]  # newest activity first


class SettingValue(Model):
    context: Context
    flag: str
    label: str
    help: str  # the tooltip; empty for a setting that the catalogue no longer has
    value: SettingData  # None: left to the pipeline
    default: SettingData  # the preset's; None when it has none, or is unknown
    changed: bool


class Settings(Model):
    """GET /api/runs/{run}/settings and /api/results/{id}/settings"""

    preset: str | None
    command: str | None  # of the last attempt, shell-quoted
    version: str | None  # mini-mesh, `git describe`
    values: list[SettingValue]  # for a partial result only what is certain


class SettingDiff(Model):
    context: Context
    flag: str
    label: str
    help: str
    a: SettingData
    b: SettingData


class SettingsDiff(Model):
    """GET /api/settings/diff?a=<result>&b=<result>"""

    rows: list[SettingDiff]  # only settings known on both sides that differ
    unknown_a: list[str]  # labels of settings that a's side does not record
    unknown_b: list[str]


class Viewer(Model):
    """Everything the browser reads or writes; exists only to root the schema."""

    event: Event
    live_command: LiveCommand
    live_message: LiveMessage
    artifact_meta: ArtifactMeta
    sfm: SfmScene
    prep: PrepScene
    compare: CompareManifest
    sharpness: Sharpness
    presets: list[Preset]
    run_index: RunIndex
    run_detail: RunDetail
    dataset_detail: DatasetDetail
    session: Session
    run_ref: RunRef
    removal: Removal
    command_preview: CommandPreview
    own_masks: OwnMasks
    resume: ResumeRequest
    stop: StopRequest
    browse: BrowseListing
    upload: UploadResult
    photo_index: PhotoIndex
    photo_project: PhotoProject
    photo_ref: PhotoRef
    photo_draw: PhotoDraw
    photo_review: PhotoReview
    photo_order: PhotoOrder
    log: LogDelta
    export_request: ExportRequest
    export_result: ExportResult
    static_manifest: StaticManifest
    api_error: ApiError
    gallery: Gallery
    settings: Settings
    settings_diff: SettingsDiff


def _readable(node: Any) -> Any:
    """The schema NODE without what clutters the TypeScript types: pydantic's per-field titles,
    which would become one alias each, and the matrices' length, a tuple of 16."""
    if isinstance(node, list):
        return [_readable(item) for item in node]
    if not isinstance(node, dict):
        return node
    return {
        k: _readable(v)
        for k, v in node.items()
        if not (k == "title" and isinstance(v, str))
        and not (k in ("minItems", "maxItems") and v == 16)
    }


def schemas() -> dict[str, dict[str, Any]]:
    """The schema files by name: `producer.schema.json` for what the pipeline writes (defaults may
    be left out), `schema.json` for what the browser reads (every field is present)."""
    viewer = _readable(Viewer.model_json_schema(mode="serialization"))
    viewer["title"] = "Viewer"
    for name in ("event", "live_command", "live_message"):
        viewer["properties"][name]["title"] = "".join(map(str.title, name.split("_")))
    producer = _readable(Producer.model_json_schema(mode="validation"))
    return {"producer.schema.json": producer, "schema.json": viewer}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Write the protocol's JSON schemas.")
    parser.add_argument("out", type=Path, help="directory to write them into")
    out = parser.parse_args(argv).out
    out.mkdir(parents=True, exist_ok=True)
    for name, schema in schemas().items():
        text = json.dumps(schema, indent=1, sort_keys=True) + "\n"
        (out / name).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
