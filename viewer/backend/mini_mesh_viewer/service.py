"""What the web service and the command line know: runs, datasets and their artifacts under the
configured roots."""

from __future__ import annotations

import json
import logging
import os
import shlex
import threading
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from . import journal, registry, runs, settings
from . import records
from .artifacts import GEOMETRY, IMAGES, Served, from_journal, mark_preferred
from .datasets import Dataset, Library, cache_dir, dataset_id, find_datasets
from .paths import REMOVED, inside
from .protocol import (
    ApiError,
    Artifact,
    AttemptState,
    AttemptStatus,
    AttemptSummary,
    BrowseEntry,
    BrowseListing,
    DatasetDetail,
    Preset,
    RunDetail,
    RunIndex,
    RunSummary,
)

VIDEOS = (".mp4", ".mov", ".m4v", ".mkv", ".avi", ".webm")

log = logging.getLogger("mini_mesh_viewer")


def package_version() -> str:
    try:
        return version("mini-mesh")
    except PackageNotFoundError:
        return "unknown"  # the Docker image has the files without installing the package


class Problem(Exception):
    """A request that is refused, as `ApiError`."""

    def __init__(self, status: int, error: str, message: str, field: str | None = None) -> None:
        super().__init__(message)
        self.status = status
        self.body = ApiError(error=error, message=message, field=field)


@dataclass
class Entry:
    """An artifact the service knows, and the attempt that registered it (None: found by a scan)."""

    served: Served
    attempt_dir: Path | None = None


class Service:
    """What the handlers share. Its methods block; handlers call them in a thread."""

    def __init__(self, roots: Mapping[str, Path], repo: Path, catalogue: Sequence[Preset]) -> None:
        self.roots = {label: path.resolve() for label, path in roots.items()}
        self.repo = repo
        self.catalogue = catalogue
        self.library = Library(self.roots, repo)
        self.artifacts: dict[tuple[str, int], Entry] = {}
        self.exporting = threading.Lock()  # one export is written at a time
        self.moving = threading.Lock()  # held while a scan is moved, and to claim one
        self.used: Counter[str] = Counter()  # datasets that an export is being made from
        self.states: dict[Path, tuple[int, AttemptState]] = {}
        self.reported = 0  # records in this process's producer files

    # Runs

    def run_dir(self, id: str) -> Path:
        for run_dir in runs.find_runs(self.roots):
            if run_dir.name == id:
                return run_dir
        raise Problem(404, "not_found", "This run does not exist.")

    def attempt_dir(self, id: str, attempt: int | None) -> Path:
        run_dir = self.run_dir(id)
        numbers = runs.attempts(run_dir)
        if not numbers or (attempt is not None and attempt not in numbers):
            raise Problem(404, "not_found", "This attempt does not exist.")
        return run_dir / "attempts" / str(attempt or numbers[-1])

    def state(self, attempt_dir: Path) -> AttemptState:
        """The attempt's snapshot, read again only when its journal has grown."""
        run_dir = attempt_dir.parents[1]
        path = attempt_dir / "journal.jsonl"
        try:
            if not runs.sound(run_dir):
                raise ValueError(f"{run_dir} was damaged")
            size = path.stat().st_size if path.exists() else 0
            cached = self.states.get(attempt_dir)
            if cached is None or cached[0] != size:
                cached = (size, journal.snapshot(run_dir.name, attempt_dir))
                self.states[attempt_dir] = cached
            state = cached[1]
        except (OSError, ValueError):
            if runs.imported(run_dir):
                raise
            state = journal.nothing_yet(run_dir.name, int(attempt_dir.name))
            state.status = "running"
        return runs.settle(state, attempt_dir)

    def stop(self, id: str, attempt: int) -> AttemptStatus:
        """By the private records, so that no damage to the run's directory is in the way."""
        shown = next((path for path in runs.find_runs(self.roots) if path.name == id), None)
        if shown is None and not registry.launches(id):
            raise Problem(404, "not_found", "This run does not exist.")
        if shown is not None and runs.imported(shown):  # it may be a copy of one from here
            raise runs.Imported
        return runs.stop_run(id, attempt)

    def summary(self, run_dir: Path) -> RunSummary:
        record = runs.read_run(run_dir)
        dataset = runs.dataset_of(run_dir)
        numbers = runs.attempts(run_dir)
        last = run_dir / "attempts" / str(numbers[-1])
        root = next(k for k, r in self.roots.items() if dataset.is_relative_to(r))
        return RunSummary(
            id=run_dir.name,
            title=record.spec.name or dataset.name,
            created=record.created,
            dataset_id=dataset_id(dataset),
            root=root,
            path=str(dataset.relative_to(self.roots[root])),
            status=self.state(last).status,
            attempts=len(numbers),
            spec=record.spec,
            imported=runs.imported(run_dir),
            resumable=runs.resumable(run_dir, self.roots, self.repo, self.catalogue),
        )

    def index(self) -> RunIndex:
        found = []
        for run_dir in runs.find_runs(self.roots):
            try:
                found.append(self.summary(run_dir))
            except (OSError, ValueError) as error:  # of another version, or damaged
                log.warning("skipping %s: %s", run_dir, error)
        datasets = [d.summary() for d in self.datasets()]
        datasets.sort(key=lambda d: d.modified, reverse=True)
        return RunIndex(runs=found, datasets=datasets)

    def run_detail(self, id: str, attempt: int | None) -> tuple[RunDetail, list[Served]]:
        attempt_dir = self.attempt_dir(id, attempt)
        run_dir = attempt_dir.parents[1]
        state = self.state(attempt_dir)
        served = [self.registered(attempt_dir, a) for a in state.artifacts]
        shown = [s.current() for s in served]
        dataset = runs.dataset_of(run_dir)
        for artifact, kept in zip(shown, served, strict=True):
            if artifact.role in GEOMETRY and self.outdated(dataset, kept):
                artifact.meta = artifact.meta | {"outdated": True}
        mark_preferred(shown)
        progress = [event.model_copy(update={"src": None}) for event in state.progress]
        attempts = [self._attempt(run_dir / "attempts" / str(n)) for n in runs.attempts(run_dir)]
        detail = RunDetail(
            run=self.summary(run_dir),
            attempts=attempts,
            state=state.model_copy(update={"artifacts": shown, "progress": progress}),
            settings=settings.of_spec(runs.read_run(run_dir).spec, self.catalogue),
        )
        return detail, served

    def outdated(self, dataset: Path, served: Served) -> bool:
        """Whether the export SERVED, which a run's journal registered, is of an earlier state of
        its training."""
        meta, resources = served.artifact.meta, served.artifact.resources
        if "experiment" not in meta or not resources:
            return False
        folder = dataset / "train" / meta["experiment"] / meta["model"]
        folder = folder / "run" if (folder / "run").is_dir() else folder
        copy = served.paths[resources[0].name]
        return copy.is_file() and records.outdated_copy(self.repo, folder, resources[0].name, copy)

    def _attempt(self, attempt_dir: Path) -> AttemptSummary:
        record, state = runs.read_attempt(attempt_dir), self.state(attempt_dir)
        return AttemptSummary(
            attempt=record.attempt,
            status=state.status,
            started=record.created,
            ended=journal.ended(attempt_dir),
            exit_code=state.exit_code,
            command=shlex.join(record.argv),
            mode=record.mode,
            versions=state.versions,
            parent_attempt=record.parent_attempt,
            resumed_from_step=record.resumed_from_step,
        )

    def registered(self, attempt_dir: Path, artifact: Artifact) -> Served:
        """An artifact from a journal, ready to be served."""
        served = from_journal(artifact, runs.dataset_of(attempt_dir.parents[1]))
        self.artifacts[artifact.id, artifact.rev] = Entry(served, attempt_dir)
        return served

    def event(self, attempt_dir: Path, line: dict[str, Any]) -> str:
        """A journal line as the browser gets it, without what concerns only the server."""
        line = {k: v for k, v in line.items() if k != "src"}
        if line["type"] == "artifact":
            shown = self.registered(attempt_dir, Artifact.model_validate(line["data"])).current()
            line["data"] = shown.model_dump(mode="json", by_alias=True)
        return json.dumps(line)

    # Datasets

    def datasets(self, run_dirs: list[Path] | None = None) -> list[Dataset]:
        """What a scan finds, and the datasets of runs where it does not look. RUN_DIRS are the
        runs already found."""
        found = {dataset.path: dataset for dataset in find_datasets(self.roots)}
        for path in map(
            runs.dataset_of, runs.find_runs(self.roots) if run_dirs is None else run_dirs
        ):
            if path not in found and path.is_dir() and path.resolve() == path:
                label, root = next((k, r) for k, r in self.roots.items() if path.is_relative_to(r))
                relpath = str(path.relative_to(root))
                found[path] = Dataset(dataset_id(path), "dataset", label, path, relpath)
        return list(found.values())

    def dataset(self, id: str) -> Dataset:
        for dataset in self.datasets():
            if dataset.id == id:
                return dataset
        raise Problem(404, "not_found", "This scan does not exist.")

    @contextmanager
    def using(self, id: str) -> Iterator[None]:
        """Keep the dataset ID in its place while it is read for an export. One that was moved
        just before is not found by whatever reads it next."""
        with self.moving:
            self.used[id] += 1
        try:
            yield
        finally:
            with self.moving:
                self.used[id] -= 1

    def forget(self, dataset: Dataset) -> None:
        """Stop serving the artifacts of DATASET, which was moved, the converted ones too."""
        folders = (dataset.path, cache_dir() / dataset.id)
        for key, entry in list(self.artifacts.items()):
            if any(p.is_relative_to(f) for p in entry.served.paths.values() for f in folders):
                self.artifacts.pop(key, None)

    def dataset_detail(self, id: str) -> tuple[DatasetDetail, list[Served]]:
        detail, served = self.library.scan(self.dataset(id))
        for s in served:
            self.artifacts[s.artifact.id, s.artifact.rev] = Entry(s)
        return detail, served

    # Artifacts

    def entry(self, id: str, rev: int) -> Entry:
        """The artifact ID at REV. The registry is empty after a restart, and a page may still ask
        for what an earlier process told it, so a miss reads all journals once."""
        if (id, rev) not in self.artifacts:
            for run_dir in runs.find_runs(self.roots):
                for number in runs.attempts(run_dir):
                    attempt_dir = run_dir / "attempts" / str(number)
                    try:
                        for line in journal.read_events(attempt_dir):
                            if line.get("type") == "artifact":
                                found = Artifact.model_validate(line.get("data"))
                                self.registered(attempt_dir, found)
                    except (OSError, ValueError) as error:  # as in `index`
                        log.warning("skipping %s: %s", attempt_dir, error)
        if (id, rev) not in self.artifacts:
            for dataset in self.datasets():
                self.dataset_detail(dataset.id)
        if (id, rev) not in self.artifacts:
            raise Problem(404, "not_found", "This file does not exist.")
        return self.artifacts[id, rev]

    def report_superseded(self, entry: Entry) -> None:
        """Tell the journal of a run that still goes on that an artifact's file has changed."""
        artifact = entry.served.artifact
        if (
            entry.attempt_dir is None
            or not entry.attempt_dir.is_dir()  # the scan was removed
            or artifact.status == "superseded"
            or runs.imported(entry.attempt_dir.parents[1])
            or journal.ended(entry.attempt_dir) is not None
        ):
            return
        artifact.status = "superseded"
        self.reported += 1
        record = {
            "pv": 1,
            "producer": "web",
            "pseq": self.reported,
            "t": journal.now(),
            "type": "artifact.superseded",
            "data": {"id": artifact.id, "rev": artifact.rev},
        }
        path = entry.attempt_dir / "producers" / f"web.{os.getpid()}.jsonl"
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

    # Input files

    def inside_root(self, label: str, path: str) -> Path:
        root = self.roots.get(label)
        if root is None:
            raise Problem(404, "not_found", "The app was not opened on this folder.", "root")
        target = (root / path).resolve()
        if not target.is_relative_to(root):
            raise Problem(
                403,
                "forbidden",
                "This path leads out of the folder that the app was opened on.",
                "path",
            )
        return target

    def browse(self, label: str, path: str) -> BrowseListing:
        folder = self.inside_root(label, path)
        root, found = self.roots[label], []
        if REMOVED in folder.relative_to(root).parts or not folder.is_dir():
            raise Problem(404, "not_found", "This folder does not exist.", "path")
        for entry in sorted(folder.iterdir(), key=lambda p: p.name.lower()):
            if entry.name.startswith(".") or not inside(entry, [root]):
                continue
            if REMOVED in entry.resolve().relative_to(root).parts:  # a link into it
                continue
            relpath = str((folder / entry.name).relative_to(root))
            if entry.is_dir():
                try:
                    count = sum(name.lower().endswith(IMAGES) for name in os.listdir(entry))
                except PermissionError:
                    continue
                kind, size = ("images" if count else "directory"), None
            elif entry.suffix.lower() in VIDEOS:
                kind, size, count = "video", entry.stat().st_size, None
            else:
                continue
            found.append(
                BrowseEntry(
                    name=entry.name, path=relpath, kind=kind, size=size, count=count or None
                )
            )
        return BrowseListing(root=label, path=str(folder.relative_to(root)), entries=found)
