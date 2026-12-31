"""Everything produced so far, by capture: the runs, and the results no run record tells about.

Nothing is kept but what saves reading a file again. A found result's picture goes to the user's
cache, since nothing is written into a dataset for it."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple

from . import journal, pictures, records, registry, runs, settings
from .artifacts import (
    GEOMETRY,
    IMAGES,
    export_order,
    from_journal,
    ply_role,
    preference,
    thumbnail,
)
from .datasets import (
    EXPORTS,
    MALFORMED,
    SIDE_FILES,
    Dataset,
    artifact_id,
    cache_dir,
    created_dirs,
    experiment,
    experiment_dirs,
)
from .paths import Outside, allowed, inside
from .protocol import (
    Artifact,
    AttemptRecord,
    AttemptState,
    AttemptStatus,
    Capture,
    Card,
    Gallery,
    Resource,
    ResultKind,
    RunRecord,
    RunState,
    Settings,
    SettingsDiff,
)
from .service import Problem, Service

PHOTO_SIDE = 512  # pixels
SCORES_LIMIT = 16 << 20  # bytes of a metrics.json
GENERATORS = {"tripo": "Tripo", "pixal3d": "Pixal3D"}
STATES: dict[AttemptStatus, RunState] = {
    "starting": "queued",
    "running": "running",
    "cleaning": "running",
    "succeeded": "done",
    "failed": "failed",
    "cancelled": "stopped",
    "unfinished": "stopped",
}
ELSEWHERE = "Started outside the app, without a recorded end."

log = logging.getLogger("mini_mesh_viewer")


class Export(NamedTuple):
    """A result file, and the artifact it is."""

    main: Path
    kind: ResultKind
    artifact: str
    outdated: bool = False  # of an earlier state of the training than its last


@dataclass
class Result:
    """Where a result's picture and settings are."""

    dataset: Dataset
    main: Path | None = None  # the file its picture shows
    run_dir: Path | None = None
    folder: Path | None = None  # of a found result: the directory of its files
    upload: bool = False

    def pictures(self, id: str) -> Path:
        return self.run_dir or cache_dir() / "pictures" / id


class Attempt(NamedTuple):
    stamp: tuple[int, int]  # size and time of the journal that was read
    record: AttemptRecord
    state: AttemptState
    ended: int | None


@dataclass
class Index:
    """What the last listing found, so that a picture or a photo needs no new scan."""

    datasets: dict[str, Dataset] = field(default_factory=dict)
    results: dict[str, Result] = field(default_factory=dict)


def _scan_of(project: Path) -> Path | None:
    """The scan that the pictures of the create.py PROJECT were taken from, if it says so."""
    try:
        scan = json.loads((project / "create.json").read_text(encoding="utf-8")).get("scan")
    except MALFORMED:
        return None
    return (project / scan).resolve() if isinstance(scan, str) else None


class Catalog:
    """Builds the gallery from the service's roots. Its methods block."""

    def __init__(self, service: Service) -> None:
        self.service = service
        self.index = Index()
        self.attempts: dict[Path, Attempt] = {}

    # ---- the listing ----

    def gallery(self) -> Gallery:
        run_dirs = runs.find_runs(self.service.roots)  # newest first
        datasets = self.service.datasets(run_dirs)
        index = Index({d.id: d for d in datasets})
        by_path = {d.path: d for d in datasets}
        cards: dict[str, list[Card]] = {d.id: [] for d in datasets}
        claimed: dict[Path, set[str]] = {}  # dataset -> prefixes of experiments that runs hold
        for run_dir in run_dirs:
            dataset = by_path.get(runs.dataset_of(run_dir))
            if dataset is None:
                continue
            try:
                card, result = self._run(run_dir, dataset, claimed.setdefault(dataset.path, set()))
            except (OSError, ValueError) as error:  # of another version, or damaged
                log.warning("skipping %s: %s", run_dir, error)
                continue
            cards[dataset.id].append(card)
            index.results[card.result] = result
        joined: set[str] = set()  # projects whose models are listed with the scan they came from
        for dataset in datasets:
            if dataset.kind != "dataset":
                continue
            try:
                found = self._found(dataset, claimed.get(dataset.path, set()))
                for card, result in found:
                    cards[dataset.id].append(card)
                    index.results[card.result] = result
                created = self._created(dataset)
                source = _scan_of(dataset.path) if created else None
                scan = by_path.get(source, dataset) if source else dataset
                if scan is not dataset and not cards[dataset.id]:
                    joined.add(dataset.id)
                for card, result in created:
                    cards[scan.id].append(card)
                    index.results[card.result] = result
            except OSError as error:
                log.warning("skipping results of %s: %s", dataset.path, error)
        self.index = index
        captures = []
        for dataset in datasets:
            if dataset.id in joined:
                continue
            try:
                captures.append(self._capture(dataset, cards[dataset.id]))
            except OSError as error:
                log.warning("skipping %s: %s", dataset.path, error)
        captures.sort(key=lambda c: c[0], reverse=True)
        return Gallery(captures=[capture for _, capture in captures])

    def _capture(self, dataset: Dataset, cards: list[Card]) -> tuple[int, Capture]:
        summary = dataset.summary()
        cards.sort(key=lambda c: c.created, reverse=True)
        photo = self._photo_file(dataset)
        capture = Capture(
            dataset=dataset.id,
            name=summary.title,
            root=dataset.root,
            kind="comparison" if dataset.kind == "benchmark" else "dataset",
            photo=f"/api/datasets/{dataset.id}/photo" if photo else None,
            runs=cards,
        )
        return max([summary.modified, *(c.created for c in cards[:1])]), capture

    # ---- runs ----

    def _attempt(self, run_dir: Path, number: int) -> Attempt:
        folder = run_dir / "attempts" / str(number)
        try:
            status = (folder / "journal.jsonl").stat()
            stamp = status.st_size, status.st_mtime_ns
        except FileNotFoundError:
            stamp = 0, 0
        known = self.attempts.get(folder)
        if known is None or known.stamp != stamp:
            try:
                if not runs.sound(run_dir):
                    raise ValueError(f"{run_dir} was damaged")
                state = journal.snapshot(run_dir.name, folder, brief=True)
                ended = journal.ended(folder)
            except (OSError, ValueError):
                if runs.imported(run_dir):
                    raise
                state, ended = journal.nothing_yet(run_dir.name, number), None
                state.status = "running"
            known = Attempt(stamp, runs.read_attempt(folder), state, ended)
            self.attempts[folder] = known
        return known

    def _run(self, run_dir: Path, dataset: Dataset, claimed: set[str]) -> tuple[Card, Result]:
        record = runs.read_run(run_dir)
        attempts = [self._attempt(run_dir, n) for n in runs.attempts(run_dir)]
        imported = runs.imported(run_dir)
        state = runs.settle(
            attempts[-1].state, run_dir / "attempts" / str(attempts[-1].state.attempt)
        )
        status = STATES[state.status]
        stages = {
            name: [s for a in attempts for s in a.state.stages if s.stage == name]
            for name in ("train", "export")
        }

        export = self._journal_export(dataset, attempts)
        prefix = self._experiment(run_dir, record, attempts)
        # Trained further and exported again since, outside the app: that one is shown.
        if export and export.outdated and prefix:
            newer = self._folder_export(dataset, prefix)
            export = newer if newer and not newer.outdated else export
        ran = any(
            s.state in ("running", "done", "failed") for s in stages["train"] + stages["export"]
        )
        kept = any(
            s.state == "skipped" and (s.reason or "").endswith("already exists")
            for s in stages["export"]
        )
        if (ran or kept) and prefix:
            if export is None and kept and prefix not in claimed:
                export = self._folder_export(dataset, prefix)
            claimed.add(prefix)

        kind = export.kind if export else None
        film = None
        if kind is None and any(s.state == "done" for s in stages["train"]):
            preset = next((p for p in self.service.catalogue if p.name == record.spec.preset), None)
            kind = "nerf" if preset and preset.trainer == "nerf" else "field"
            films = [a for t in attempts for a in t.state.artifacts if a.role == "video"]
            film = films[-1].id if films and kind == "nerf" else None
        upload = (
            export is not None
            and status not in ("queued", "running")
            and not imported
            and os.access(run_dir, os.W_OK)
        )
        result = Result(dataset, export.main if export else None, run_dir, upload=upload)
        running = next((s for s in state.stages if s.state == "running"), None)
        failed = next((s for s in state.stages if s.state == "failed"), None)
        stage = running if status == "running" else failed if status == "failed" else None
        progress = None
        if status == "running" and running:
            for event in state.progress:
                if event.data.stage == running.stage and event.data.total:
                    progress = min(max(event.data.done / event.data.total, 0.0), 1.0)
        problem = None
        if status == "failed":
            errors = [e.message for e in state.errors[-1:]]
            problem = next(
                filter(None, [failed.reason if failed else None, state.reason, *errors]), None
            )
        elif state.status == "cleaning":
            problem = state.reason
        elif state.status == "unfinished":
            problem = ELSEWHERE
        spent = [a.ended - a.record.created for a in attempts if a.ended is not None]
        card = Card(
            run=run_dir.name,
            result=run_dir.name,
            dataset=dataset.id,
            name=record.spec.name or dataset.path.name,
            kind=kind,
            route="scan",
            status=status,
            stage=stage.stage if stage else None,
            progress=progress,
            problem=problem,
            created=record.created,
            duration_s=sum(spent) / 1000 if spent and status != "running" else None,
            preset=settings.preset_label(self.service.catalogue, record.spec.preset),
            settings="recorded",
            artifact=export.artifact if export else film,
            outdated=bool(export and export.outdated),
            scores=self._scores(run_dir, attempts),
            upload=upload,
            **self._picture(run_dir.name, result),
        )
        return card, result

    def _experiment(self, run_dir: Path, record: RunRecord, attempts: Sequence[Attempt]) -> str:
        """Where the run trains, relative to its dataset, as a prefix of experiment folders."""
        known = registry.launches_of(run_dir)
        if known:
            return known[-1].experiment.removesuffix("/run")
        for attempt in reversed(attempts):
            if attempt.state.train:
                return attempt.state.train.frame
        name = record.spec.name or runs.dataset_of(run_dir).name
        preset = next((p for p in self.service.catalogue if p.name == record.spec.preset), None)
        if preset is None:
            return f"train/{name}"
        model = "splatfacto" if preset.model == "splatfacto-mcmc" else preset.model
        return f"train/{name}/{model}"

    def _journal_export(self, dataset: Dataset, attempts: Sequence[Attempt]) -> Export | None:
        """The geometry the latest attempt that exported registered, whose file is still there."""
        for attempt in reversed(attempts):
            found: list[tuple[bool, Artifact, Path]] = []
            for artifact in attempt.state.artifacts:
                if artifact.role in GEOMETRY and artifact.status == "ok" and artifact.resources:
                    main = self._resource(dataset, artifact.resources[0])
                    if main:
                        kept = from_journal(artifact, dataset.path)
                        found.append((self.service.outdated(dataset.path, kept), artifact, main))
            if found:
                outdated, artifact, main = min(found, key=lambda one: (one[0], preference(one[1])))
                kind = "splat" if artifact.role == "splat" else "mesh"
                return Export(main, kind, artifact.id, outdated)
        return None

    def _resource(self, dataset: Dataset, resource: Resource) -> Path | None:
        path = dataset.path / (resource.relpath or resource.name)
        return path if inside(path, [dataset.path]) and path.is_file() else None

    def _scores(self, run_dir: Path, attempts: Sequence[Attempt]) -> dict[str, float]:
        for attempt in reversed(attempts):
            path = (
                run_dir
                / "attempts"
                / str(attempt.state.attempt)
                / "artifacts"
                / "scores"
                / "score"
                / "metrics.json"
            )
            try:
                with journal.open_plain(path) as file:
                    metrics = json.loads(file.read(SCORES_LIMIT))
                return {
                    name: float(value)
                    for section in ("geometry", "images")
                    for name, value in (metrics.get(section) or {}).items()
                    if isinstance(value, int | float) and math.isfinite(value)
                }
            except FileNotFoundError:
                continue
            except MALFORMED as error:
                log.warning("skipping %s: %s", path, error)
        return {}

    # ---- results without a record ----

    def _exports(self, dataset: Dataset, folder: Path) -> Export | None:
        """The export of FOLDER that opens first, as the dataset's scan ranks them."""
        roots = list(self.service.roots.values())
        best: tuple[tuple[bool, bool, int], Export] | None = None
        for path in sorted(folder.iterdir()):
            suffix = path.suffix.lower()
            if suffix not in EXPORTS or path.name in SIDE_FILES or not path.is_file():
                continue
            try:
                allowed(path, roots)
                role = EXPORTS[suffix] or ply_role(path)
            except (Outside, *MALFORMED):
                continue
            relpath = str(path.relative_to(dataset.path))
            id = artifact_id(dataset.id, role, relpath)
            old = folder != dataset.path and records.outdated(self.service.repo, folder, path.name)
            order = old, *export_order(role, path.name)
            if best is None or order < best[0]:
                best = order, Export(path, "splat" if role == "splat" else "mesh", id, old)
        return best[1] if best else None

    def _folder_export(self, dataset: Dataset, prefix: str) -> Export | None:
        for folder in (dataset.path / prefix / "run", dataset.path / prefix):
            if (
                folder.is_dir()
                and inside(folder, [dataset.path])
                and (found := self._exports(dataset, folder))
            ):
                return found
        return None

    def _found(self, dataset: Dataset, claimed: set[str]) -> list[tuple[Card, Result]]:
        roots = list(self.service.roots.values())
        found = []
        for folder in [dataset.path, *experiment_dirs(dataset.path)]:
            relpath = folder.relative_to(dataset.path).as_posix()
            if any(relpath == p or relpath.startswith(f"{p}/") for p in claimed):
                continue
            export = self._exports(dataset, folder)
            trained = None
            if folder != dataset.path:
                trained = experiment(folder, dataset.path, roots, self.service.repo)
            status: RunState = "done"
            problem = None
            # A trained result is called by its scan, and by its experiment where that differs.
            if trained:
                title = dataset.summary().title
                name = title if trained.name == dataset.path.name else f"{title}, {trained.name}"
            elif export:
                name = export.main.name
            else:
                continue
            if export:
                written = export.main
            elif trained and trained.last_checkpoint is not None:
                written = folder / "config.yml"
                if not trained.complete:
                    status, problem = "stopped", "There is no checkpoint of the last step."
            else:
                continue
            id = hashlib.sha256(f"result:{dataset.id}/{relpath}".encode()).hexdigest()[:20]
            result = Result(
                dataset, export.main if export else None, folder=folder, upload=export is not None
            )
            recorded = settings.of_config(folder, roots, self.service.catalogue)
            nerf = trained is not None and settings.trainer_of(trained.model) == "nerf"
            film = None
            if nerf and (folder / "camera_path.mp4").is_file():
                film = artifact_id(dataset.id, "video", f"{relpath}/camera_path.mp4")
            card = Card(
                run=None,
                result=id,
                dataset=dataset.id,
                name=name,
                kind=export.kind if export else "nerf" if nerf else "field",
                route="scan",
                status=status,
                stage=None,
                progress=None,
                problem=problem,
                created=written.stat().st_mtime_ns // 1_000_000,
                duration_s=None,
                preset=None,
                settings=recorded.state,
                artifact=export.artifact if export else film,
                outdated=bool(export and export.outdated),
                scores={},
                upload=result.upload,
                **self._picture(id, result),
            )
            found.append((card, result))
        return found

    def _created(self, dataset: Dataset) -> list[tuple[Card, Result]]:
        """The models scripts/create.py generated from pictures, by the record beside each."""
        roots = list(self.service.roots.values())
        made = []
        for folder in created_dirs(dataset.path):
            export = self._exports(dataset, folder)
            if export is None:
                continue
            try:
                path = allowed(next(folder.glob("*.generated.json")), roots)
                record = json.loads(path.read_text(encoding="utf-8"))
                backend, seconds = record["backend"], float(record["times"]["total_s"])
            except (Outside, *MALFORMED) as error:
                log.warning("skipping %s: %s", folder, error)
                continue
            relpath = folder.relative_to(dataset.path).as_posix()
            id = hashlib.sha256(f"result:{dataset.id}/{relpath}".encode()).hexdigest()[:20]
            result = Result(dataset, export.main, folder=folder, upload=True)
            card = Card(
                run=None,
                result=id,
                dataset=dataset.id,
                name=dataset.summary().title,
                kind=export.kind,
                route="created",
                status="done",
                stage=None,
                progress=None,
                problem=None,
                created=export.main.stat().st_mtime_ns // 1_000_000,
                duration_s=seconds,
                preset=GENERATORS.get(backend, str(backend)),
                settings="unknown",
                artifact=export.artifact,
                scores={},
                upload=True,
                **self._picture(id, result),
            )
            made.append((card, result))
        return made

    # ---- pictures and photos ----

    def _picture(self, id: str, result: Result) -> dict:
        """The card's `picture` and `frames`."""
        picture = None
        if result.main is not None:
            picture = pictures.find(result.pictures(id), pictures.version(result.main))
        if picture is None:
            return {"picture": None, "frames": 1}
        return {
            "picture": f"/api/results/{id}/picture?v={picture.mtime_ns}",
            "frames": picture.frames,
        }

    def result(self, id: str) -> Result:
        known = self.index.results.get(id)
        if known is None or not known.dataset.path.is_dir():  # it may have been removed
            self.gallery()
        if id not in self.index.results:
            raise Problem(404, "not_found", "This result does not exist.")
        return self.index.results[id]

    def picture(self, id: str) -> pictures.Picture:
        result = self.result(id)
        found = None
        if result.main is not None and result.main.is_file():
            found = pictures.find(result.pictures(id), pictures.version(result.main))
        if found is None:
            raise Problem(404, "not_found", "there is no picture of this result")
        return found

    def writable(self, id: str) -> Result:
        """The result ID, if a picture of it may be stored now."""
        result = self.result(id)
        if result.run_dir is not None and runs.imported(result.run_dir):
            raise runs.Imported
        if not result.upload or result.main is None:
            raise Problem(409, "refused", "no picture can be stored for this result")
        return result

    def store_picture(self, id: str, data: bytes, content_type: str) -> None:
        try:
            frames = pictures.check(data, content_type)
        except pictures.Invalid as error:
            raise Problem(400, "invalid", str(error)) from error
        result = self.writable(id)
        folder = result.pictures(id)
        if result.run_dir is None:
            folder.mkdir(parents=True, exist_ok=True)
        elif not runs.sound(folder) or not inside(folder, self.service.roots.values()):
            raise Problem(409, "refused", "the run's directory was replaced")
        assert result.main is not None
        try:
            key = pictures.version(result.main)
        except FileNotFoundError as error:
            raise Problem(409, "refused", "the result is gone") from error
        pictures.store(folder, key, data, content_type, frames)
        log.info("stored the picture of result %s: %d views, %d bytes", id, frames, len(data))

    def _photo_file(self, dataset: Dataset) -> Path | None:
        """One input photo of DATASET, by name; None if it has none inside the roots."""
        if dataset.kind != "dataset":
            return None
        for name in ("images_orig", "images", "pictures"):
            folder = dataset.path / name
            try:
                with os.scandir(folder) as entries:
                    found = [e.name for e in entries if e.name.lower().endswith(IMAGES)]
                # create.py names its pictures after the side they show
                first = min(
                    found,
                    key=lambda n: (name == "pictures" and Path(n).stem != "front", n),
                    default=None,
                )
            except (FileNotFoundError, NotADirectoryError, PermissionError):
                continue
            if (
                first
                and inside(folder / first, self.service.roots.values())
                and (folder / first).is_file()
            ):
                return folder / first
        return None

    def photo(self, id: str) -> tuple[Path, str]:
        """The dataset's photo, and its identity."""
        if id not in self.index.datasets:
            self.gallery()
        dataset = self.index.datasets.get(id)
        path = self._photo_file(dataset) if dataset else None
        if path is None:
            raise Problem(404, "not_found", "there is no photo of this dataset")
        status = path.stat()
        return path, f"{status.st_size}-{status.st_mtime_ns}"

    def photo_jpeg(self, path: Path) -> bytes:
        try:
            with path.open("rb") as file:
                return thumbnail(file, PHOTO_SIDE)
        except MALFORMED as error:
            raise Problem(404, "not_found", "the photo cannot be read") from error

    # ---- settings ----

    def settings(self, id: str) -> settings.Recorded:
        result = self.result(id)
        roots = list(self.service.roots.values())
        if result.run_dir is None:
            return settings.of_config(result.folder, roots, self.service.catalogue)
        record = runs.read_run(result.run_dir)
        last = runs.attempts(result.run_dir)[-1]
        attempt = runs.read_attempt(result.run_dir / "attempts" / str(last))
        return settings.of_run(record.spec, attempt, self.service.catalogue)

    def run_settings(self, run: str) -> Settings:
        if self.result(run).run_dir is None:
            raise Problem(404, "not_found", "This run does not exist.")
        return self.settings(run).settings

    def diff(self, a: str, b: str) -> SettingsDiff:
        return settings.diff(self.settings(a), self.settings(b), self.service.catalogue)
