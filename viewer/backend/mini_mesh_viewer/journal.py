"""An attempt's journal: the sequencer that writes it and the functions that read it.

The producers of a run each append records to a file of their own (scripts/events.py). The
sequencer, inside the run's one supervisor, merges them into `journal.jsonl` and numbers them. Each
event names the producer file and the position it was read up to, so the journal alone tells a
restarted supervisor where to go on: no event is lost and none is committed twice.
"""

from __future__ import annotations

import json
import os
import re
import stat
import time
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO, get_args

from .artifacts import artifact_id, offer_key, register, train_config
from .protocol import (
    VERSION,
    Artifact,
    ArtifactEvent,
    ArtifactRecord,
    AttemptData,
    AttemptEvent,
    AttemptState,
    Checkpoint,
    CheckpointEvent,
    ErrorData,
    ErrorEvent,
    NoticeEvent,
    ExitRecord,
    ProducerRecord,
    ProgressEvent,
    ScalarsEvent,
    Series,
    SnapshotSkippedEvent,
    Source,
    Stage,
    StageEvent,
    StageRecord,
    StageStatus,
    SupersededEvent,
    TrainConfig,
    TrainEvent,
    TrainRecord,
    VersionsEvent,
    VideoProbeEvent,
    dump,
    parse_event,
    parse_producer,
)

ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
OVERWRITTEN = re.compile(r"[^\r\n]*\r(?!\n)")  # what a progress bar drew before its last state
# A record is held back until every producer was read after it was written. Producers' clocks are
# the host's own; one that is further ahead than this does not hold up the journal.
MAX_WAIT = 1000  # ms
MAX_POINTS = 2000  # of a scalar in a snapshot


def now() -> int:
    return time.time_ns() // 1_000_000


def open_plain(path: Path, append: bool = False) -> BinaryIO:
    """Open a file of an attempt to read, or also to APPEND. The dataset may come from elsewhere, so
    a link or a pipe in the file's place is refused with an OSError."""
    flags = os.O_RDWR | os.O_CREAT | os.O_APPEND if append else os.O_RDONLY
    fd = os.open(path, flags | os.O_NOFOLLOW | os.O_NONBLOCK, 0o666)
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        os.close(fd)
        raise OSError(f"{path} is not a plain file")
    return os.fdopen(fd, "a+b" if append else "rb", buffering=0 if append else -1)


# ---- reading ----


class Tail:
    """The committed events after SINCE, as they arrive. A BRIEF one leaves out what only a view
    of the attempt needs, which is most of a long training's journal: the scalars, and all progress
    but the latest."""

    def __init__(self, attempt_dir: Path, since: int = 0, brief: bool = False) -> None:
        self.path = attempt_dir / "journal.jsonl"
        self.seq = since
        self.offset = 0
        self.brief = brief

    def read(self) -> list[dict[str, Any]]:
        """The events committed since the last call."""
        try:
            with open_plain(self.path) as file:
                file.seek(self.offset)
                data = file.read()
        except FileNotFoundError:
            return []
        whole = data[: data.rfind(b"\n") + 1]  # the last record may still be on its way
        self.offset += len(whole)
        lines = whole.splitlines()
        if self.brief:
            lines = _brief(lines)
        events = [json.loads(line) for line in lines]
        if not all(isinstance(e, dict) and isinstance(e.get("seq"), int) for e in events):
            raise ValueError(f"{self.path} is no journal")
        events = [e for e in events if e["seq"] > self.seq]
        if events:
            self.seq = events[-1]["seq"]
        return events


def _brief(lines: list[bytes]) -> list[bytes]:
    # A quote inside a string is escaped, so these match only an event's own keys.
    latest = next((line for line in reversed(lines) if b'"type":"progress"' in line), None)
    return [
        line
        for line in lines
        if b'"type":"scalars"' not in line and (b'"type":"progress"' not in line or line is latest)
    ]


def read_events(attempt_dir: Path, since: int = 0, brief: bool = False) -> list[dict[str, Any]]:
    return Tail(attempt_dir, since, brief).read()


def ended(attempt_dir: Path) -> int | None:
    """When the attempt's outcome was committed, or None while there is none."""
    try:
        with open_plain(attempt_dir / "journal.jsonl") as file:
            # The outcome is the last event, and a short one.
            file.seek(max(0, file.seek(0, os.SEEK_END) - 4096))
            lines = file.read().split(b"\n")
    except FileNotFoundError:
        return None
    if len(lines) < 2 or b'"type":"attempt"' not in lines[-2]:
        return None
    event = parse_event(lines[-2])
    if not isinstance(event, AttemptEvent) or event.data.state in ("started", "cleaning"):
        return None
    return event.t


def read_log(attempt_dir: Path, start: int = 0, limit: int = 65536) -> tuple[str, int]:
    """Whole lines of the log from byte START on, without terminal codes, and the next START."""
    try:
        with open_plain(attempt_dir / "log.txt") as file:
            file.seek(start)
            data = file.read(limit)
    except FileNotFoundError:
        return "", start
    end = data.rfind(b"\n") + 1
    if end == 0 and len(data) == limit:  # a line longer than the limit comes in pieces
        end = limit
    text = data[:end].decode(errors="replace")
    return OVERWRITTEN.sub("", ANSI.sub("", text)), start + end


def thin(series: Series) -> Series:
    """SERIES at no more than MAX_POINTS points, evenly spread, the first and last among them."""
    last = len(series.steps) - 1
    if last < MAX_POINTS:
        return series
    keep = [round(i * last / (MAX_POINTS - 1)) for i in range(MAX_POINTS)]
    return Series(
        name=series.name,
        steps=[series.steps[i] for i in keep],
        values=[series.values[i] for i in keep],
    )


def nothing_yet(run_id: str, attempt: int) -> AttemptState:
    """The state of an attempt without events."""
    stages = [StageStatus(stage=name, state="pending") for name in get_args(Stage)]
    return AttemptState(run=run_id, attempt=attempt, seq=0, status="starting", stages=stages)


def snapshot(run_id: str, attempt_dir: Path, brief: bool = False) -> AttemptState:
    """The attempt's committed events, reduced; a BRIEF one without scalars."""
    state = nothing_yet(run_id, int(attempt_dir.name))
    stages = {stage.stage: stage for stage in state.stages}
    progress: dict[tuple[str, str], ProgressEvent] = {}
    artifacts: dict[str, Artifact] = {}
    scalars: dict[str, Series] = {}
    checkpoints: dict[int, Checkpoint] = {}
    for line in read_events(attempt_dir, brief=brief):
        event = parse_event(line)
        state.seq = event.seq
        if isinstance(event, AttemptEvent):
            state.status = "running" if event.data.state == "started" else event.data.state
            state.exit_code, state.reason = event.data.exit_code, event.data.reason
        elif isinstance(event, StageEvent):
            if event.data.stage is not None:
                stage = stages[event.data.stage]
                stage.state, stage.reason = event.data.state, event.data.reason
                if event.data.state == "running":
                    stage.started, stage.ended = event.t, None
                else:
                    stage.ended = event.t
        elif isinstance(event, ProgressEvent):
            progress[event.data.stage, event.data.task] = event
        elif isinstance(event, VideoProbeEvent):
            state.probe = event.data
        elif isinstance(event, ArtifactEvent):
            artifacts[event.data.id] = event.data
        elif isinstance(event, SupersededEvent):
            old = artifacts.get(event.data.id)
            if old is not None and old.rev == event.data.rev:
                old.status = "superseded"
        elif isinstance(event, VersionsEvent):
            state.versions |= event.data
        elif isinstance(event, TrainEvent):
            state.train = event.data
        elif isinstance(event, ScalarsEvent):
            for name, value in event.data.values.items():
                series = scalars.setdefault(name, Series(name=name, steps=[], values=[]))
                series.steps.append(event.data.step)
                series.values.append(value)
        elif isinstance(event, CheckpointEvent):
            checkpoints[event.data.step] = event.data
        elif isinstance(event, SnapshotSkippedEvent):
            state.snapshots_skipped.append(event.data)
        elif isinstance(event, NoticeEvent):
            state.notices.append(event.data.text)
        else:
            state.errors.append(event.data)
    state.progress = list(progress.values())
    state.artifacts = list(artifacts.values())
    state.scalars = [thin(series) for series in scalars.values()]
    state.checkpoints = list(checkpoints.values())
    return state


# ---- writing ----


@dataclass
class _Producer:
    """How far one producer file was read, and what of it waits to be committed."""

    end: int = 0  # bytes read
    pseq: int = 0
    latest: int = 0  # the newest time seen; the file's order counts, not its clock
    waiting: deque[tuple[int, Source, ProducerRecord | ErrorData]] = field(default_factory=deque)


def _order(producer: _Producer) -> tuple[int, int, str]:
    """Which waiting record comes first: the oldest. Clocks count milliseconds; within one, a stage
    begins before anything its processes report, and ends after it."""
    t, src, record = producer.waiting[0]
    if isinstance(record, StageRecord) and record.data.state == "running":
        rank = 0
    else:
        rank = 2 if isinstance(record, StageRecord | ExitRecord) else 1
    return t, rank, src.file


class Sequencer:
    """The writer of an attempt's journal; its supervisor's lock makes it the only one."""

    def __init__(
        self, attempt_dir: Path, run_id: str, dataset: Path, roots: Sequence[Path] = ()
    ) -> None:
        self.attempt_dir = attempt_dir
        self.run_id = run_id
        self.attempt = int(attempt_dir.name)
        self.dataset = dataset
        self.roots = roots  # what a comparison may also refer to
        self.seq = 0
        self.exit_codes: dict[str, int] = {}  # what a script reported as its last act
        self.ended = False  # the attempt's outcome is committed
        self.started = False
        self.producers: dict[str, _Producer] = {}
        self.refused: set[str] = set()  # producer files that cannot be read
        self.artifacts: dict[str, Artifact] = {}
        self.train: TrainConfig | None = None
        self.journal = open_plain(attempt_dir / "journal.jsonl", append=True)
        self.journal.seek(0)
        data = self.journal.read()
        whole = data[: data.rfind(b"\n") + 1]
        if len(whole) < len(data):  # the last supervisor died while writing
            self.journal.truncate(len(whole))
        for line in whole.splitlines():
            event = parse_event(line)
            self.seq = event.seq
            if event.src is not None:
                self.producers[event.src.file] = _Producer(event.src.end, event.src.pseq)
            if isinstance(event, ArtifactEvent):
                self.artifacts[event.data.id] = event.data
            elif isinstance(event, TrainEvent):
                self.train = event.data
            elif isinstance(event, AttemptEvent):
                self.started = True
                self.ended = event.data.state not in ("started", "cleaning")

    def close(self) -> None:
        self.journal.close()

    def commit(
        self, kind: Any, producer: str, data: Any, t: int, src: Source | None = None
    ) -> None:
        self.seq += 1
        event = kind(
            v=VERSION, run=self.run_id, attempt=self.attempt, seq=self.seq, t=t,
            producer=producer, src=src, data=data,
        )  # fmt: skip
        self.journal.write(dump(event).encode() + b"\n")

    def commit_attempt(self, data: AttemptData) -> None:
        self.commit(AttemptEvent, "supervisor", data, now())
        self.started = True
        self.ended = data.state not in ("started", "cleaning")

    def poll(self, final: bool = False) -> None:
        """Commit what the producers wrote. With FINAL, when they are gone, nothing is held back."""
        read_from = now()
        files = (self.attempt_dir / "producers").glob("*.jsonl")
        # run.sh first: whatever a stage's processes wrote before run.sh reports its end is then
        # there when their files are read.
        for path in sorted(files, key=lambda p: (not p.name.startswith("run.sh."), p.name)):
            if path.name not in self.refused:
                try:
                    self._read(path)
                except OSError as error:
                    self.refused.add(path.name)
                    problem = ErrorData(producer=path.name, message=str(error)[:500])
                    self.commit(ErrorEvent, "supervisor", problem, read_from)
        waiting = [p for p in self.producers.values() if p.waiting]
        while waiting:
            producer = min(waiting, key=_order)
            t, src, record = producer.waiting[0]
            if not final and read_from < t <= read_from + MAX_WAIT:
                break
            producer.waiting.popleft()
            self._commit_record(t, src, record)
            waiting = [p for p in waiting if p.waiting]

    def _read(self, path: Path) -> None:
        producer = self.producers.setdefault(path.name, _Producer())
        with open_plain(path) as file:
            file.seek(producer.end)
            data = file.read()
        for line in data[: data.rfind(b"\n") + 1].splitlines(keepends=True):
            producer.end += len(line)
            try:
                record = parse_producer(line)
            except ValueError as error:
                message = f"line ending at byte {producer.end}: {error}"
                src = Source(file=path.name, end=producer.end, pseq=producer.pseq)
                problem = ErrorData(producer=path.name, message=message[:500])
                producer.waiting.append((producer.latest, src, problem))
                continue
            if record.pseq <= producer.pseq:
                continue
            producer.pseq = record.pseq
            producer.latest = max(producer.latest, record.t)
            src = Source(file=path.name, end=producer.end, pseq=record.pseq)
            producer.waiting.append((producer.latest, src, record))

    def _commit_record(self, t: int, src: Source, record: ProducerRecord | ErrorData) -> None:
        if isinstance(record, ErrorData):
            self.commit(ErrorEvent, "supervisor", record, t or now(), src)
        elif isinstance(record, ExitRecord):
            self.exit_codes[record.producer] = record.data.code
        elif isinstance(record, ArtifactRecord):
            id = artifact_id(self.run_id, self.attempt, offer_key(record.data))
            artifact = register(
                record.data,
                self.dataset,
                self.attempt_dir,
                self.run_id,
                self.attempt,
                self.artifacts.get(id),
                self.roots,
                train=self.train,
            )
            self.artifacts[id] = artifact
            self.commit(ArtifactEvent, record.producer, artifact, record.t, src)
        elif isinstance(record, TrainRecord):
            try:
                self.train = train_config(record.data, self.dataset)
            except Exception as error:  # it reads the dataset's transforms.json
                problem = ErrorData(producer=record.producer, message=str(error))
                self.commit(ErrorEvent, "supervisor", problem, record.t, src)
                return
            self.commit(TrainEvent, record.producer, self.train, record.t, src)
        else:
            kinds = {
                "stage": StageEvent,
                "progress": ProgressEvent,
                "video.probe": VideoProbeEvent,
                "artifact.superseded": SupersededEvent,
                "versions": VersionsEvent,
                "scalars": ScalarsEvent,
                "checkpoint": CheckpointEvent,
                "snapshot.skipped": SnapshotSkippedEvent,
                "notice": NoticeEvent,
            }
            self.commit(kinds[record.type], record.producer, record.data, record.t, src)


def write_atomic(path: Path, text: str) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)
