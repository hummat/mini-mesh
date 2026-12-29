"""Dataset mode: finds datasets processed from the command line, and benchmark comparisons, and
lists what is there. Nothing is written into them; derived files go to the user's cache."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from .artifacts import (
    GEOMETRY,
    IMAGES,
    Served,
    comparison_files,
    export_meta,
    geometry_frame,
    mark_preferred,
    ply_role,
    printable,
    resource_at,
    stat_key,
    write_sfm,
)
from .colmap_model import find_model, model_files
from .frames import camera_up, display_edge, transforms_edges
from .gltf import bundle
from .paths import Outside, allowed
from . import records
from .protocol import Artifact, DatasetDetail, DatasetSummary, Experiment, FrameEdge, SfmScene

MAX_DEPTH = 6  # directory levels searched below a root
# Folders that hold no scans of their own, the places where the pipeline puts things aside included.
SKIPPED = re.compile(
    r"^(\..*|images.*|masks.*|sparse.*|train|colmap|hloc|normals-.*|node_modules"
    r"|mini_mesh_kept|previous_export|previous_training|.*\.previous)$"
)
SIDE_FILES = {"sparse_pc.ply", "raw.glb"}  # raw.glb: what a generator made, before the clean-up
EXPORTS = {".glb": "mesh", ".gltf": "mesh", ".obj": "mesh", ".sog": "splat", ".ply": None}
# What a parser raises on a file that is not what its name says.
MALFORMED = (OSError, ValueError, LookupError, TypeError, AttributeError, RuntimeError)


def cache_dir() -> Path:
    base = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    return Path(base) / "mini-mesh" / "viewer"


@dataclass(frozen=True)
class Dataset:
    id: str
    kind: str  # dataset | benchmark
    root: str  # label
    path: Path  # resolved
    relpath: str

    def summary(self) -> DatasetSummary:
        return DatasetSummary.model_validate(
            {
                "id": self.id,
                "title": self.path.name if self.relpath == "." else self.relpath,
                "kind": self.kind,
                "root": self.root,
                "path": self.relpath,
                "modified": self.path.stat().st_mtime_ns // 1_000_000,
            }
        )


def dataset_id(path: Path) -> str:
    return hashlib.sha256(f"dataset:{path.resolve()}".encode()).hexdigest()[:20]


def artifact_id(dataset: str, role: str, key: str) -> str:
    """The id a scan of dataset DATASET gives its artifact of ROLE and KEY."""
    return hashlib.sha256(f"{dataset}/{role}/{key}".encode()).hexdigest()[:20]


def kind_of(folder: Path) -> str | None:
    """What FOLDER holds, if it is a dataset."""
    if (folder / "manifest.json").is_file() and (folder / "files.json").is_file():
        return "benchmark"
    if (folder / "transforms.json").is_file() or any(
        (folder / name).is_dir() for name in ("sparse", "images", ".mini-mesh")
    ):
        return "dataset"
    if (folder / "create.json").is_file() and created_dirs(folder):
        return "dataset"
    return None


def find_datasets(roots: Mapping[str, Path]) -> list[Dataset]:
    """Datasets and comparisons under the labelled ROOTS, each once, by path. Symlinked
    directories are not followed."""
    found: dict[Path, Dataset] = {}
    for label, root in roots.items():
        queue = [(root, 0)]
        while queue:
            folder, depth = queue.pop()
            if folder in found:
                continue
            if kind := kind_of(folder):
                relpath = str(folder.relative_to(root))
                found[folder] = Dataset(dataset_id(folder), kind, label, folder, relpath)
            elif depth < MAX_DEPTH:
                try:
                    with os.scandir(folder) as entries:
                        queue += [
                            (Path(e.path), depth + 1)
                            for e in entries
                            if e.is_dir(follow_symlinks=False) and not SKIPPED.match(e.name)
                        ]
                except (FileNotFoundError, PermissionError):  # it may have been moved just now
                    continue
    return sorted(found.values(), key=lambda d: (d.root, d.relpath))


# ---- what a dataset holds ----


def _images(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGES and p.is_file())


def _files_key(paths: Iterable[Path], roots: Iterable[Path]) -> str:
    """Changes whenever one of the files at PATHS does, or the ROOTS they may refer to."""
    keys = [*(stat_key(path.stat()) for path in paths), *sorted(map(str, roots))]
    return hashlib.sha256("\n".join(keys).encode()).hexdigest()[:16]


class Library:
    """Scans datasets and remembers the revision of what it saw, so that a file rewritten between
    two scans shows up as a new revision of its artifact."""

    def __init__(self, roots: Mapping[str, Path], repo: Path) -> None:
        self.roots = [root.resolve() for root in roots.values()]
        self.repo = repo
        self.revisions: dict[str, tuple[int, str]] = {}
        self.builds: dict[Path, str | None] = {}  # prep directory -> error, None while building
        self.lock = threading.Lock()

    def scan(self, dataset: Dataset) -> tuple[DatasetDetail, list[Served]]:
        if dataset.kind == "benchmark":
            served, state, problem = [self._comparison(dataset)], "unavailable", None
            experiments = []
        else:
            served = [*self._inputs(dataset), *self._exports(dataset)]
            prep, state, problem = self._prep(dataset)
            served += prep
            experiments = find_experiments(dataset.path, self.roots, self.repo)
        detail = DatasetDetail.model_validate(
            {
                "dataset": dataset.summary(),
                "artifacts": [s.current() for s in served],
                "experiments": experiments,
                "prep": state,
                "prep_problem": problem,
            }
        )
        return detail, served

    def _serve(
        self,
        dataset: Dataset,
        role: str,
        files: Mapping[str, Path],
        key: str = "",
        frame: str | None = None,
        edges: list[FrameEdge] | None = None,
        meta: dict | None = None,
        problem: str | None = None,
        derived: bool = False,
    ) -> Served:
        """FILES as an artifact, broken when one of them lies outside the roots, or outside the
        cache when they are DERIVED."""
        roots = [cache_dir().resolve()] if derived else self.roots
        resources = []
        if problem is None:
            try:
                resources = [resource_at(allowed(p, roots, n), n, False) for n, p in files.items()]
                for name in files:
                    name.encode()
            except (OSError, ValueError) as error:
                resources, problem = [], str(error)
        id = artifact_id(dataset.id, role, key)
        state = "|".join(f"{r.name}:{r.identity}" for r in resources)
        with self.lock:
            rev, seen = self.revisions.get(id, (0, ""))
            if rev == 0 or seen != state:
                rev += 1
                self.revisions[id] = (rev, state)
        artifact = Artifact(
            id=id,
            rev=rev,
            role=role,
            frame=frame,
            status="broken" if problem else "ok",
            problem=problem and printable(problem),
            resources=resources,
            edges=edges or [],
            meta=meta or {},
        )
        return Served(artifact, dict(files), roots)

    def _comparison(self, dataset: Dataset) -> Served:
        try:
            files, problem = comparison_files(dataset.path / "manifest.json", self.roots), None
        except MALFORMED as error:
            files, problem = {}, str(error)
        return self._serve(dataset, "scores", files, problem=problem)

    def _inputs(self, dataset: Dataset) -> list[Served]:
        root, served = dataset.path, []
        # Processing keeps the extracted frames in images_orig/ and writes its own images/.
        frames = _images(root / "images_orig") or _images(root / "images")
        if frames:
            files = {p.name: p for p in frames}
            served.append(self._serve(dataset, "frames", files, meta={"stage": "video"}))
        if masks := _images(root / "masks"):
            files = {p.name: p for p in masks}
            served.append(self._serve(dataset, "masks", files, meta={"stage": "process"}))
        if model := find_model(root / "sparse"):
            served.append(self._sfm(dataset, model, len(frames) or None))
        transforms = root / "transforms.json"
        if transforms.is_file():
            edges, problem = [], None
            try:
                text = allowed(transforms, self.roots).read_text(encoding="utf-8")
                edges = transforms_edges(json.loads(text))
            except MALFORMED as error:
                problem = f"transforms.json: {error}"
            files = {"transforms.json": transforms}
            meta = {"stage": "process"}
            served.append(
                self._serve(
                    dataset, "transforms", files, "", "data", edges, meta=meta, problem=problem
                )
            )
        return served

    def _sfm(self, dataset: Dataset, model: Path, total: int | None) -> Served:
        try:
            out = cache_dir() / dataset.id / f"sfm-{_files_key(model_files(model), self.roots)}"
            if (out / "sfm.json").is_file():
                scene = SfmScene.model_validate_json((out / "sfm.json").read_bytes())
            else:
                work = out.with_name(f"{out.name}.{os.getpid()}.{threading.get_ident()}")
                scene, _ = write_sfm(model, work, self.roots, total)
                _publish(work, out)
        except MALFORMED as error:
            return self._serve(dataset, "sfm_model", {}, frame="sfm/final", problem=str(error))
        return self._serve(
            dataset,
            "sfm_model",
            {name: out / name for name in ("sfm.json", "points.f32", "colours.u8")},
            frame="sfm/final",
            edges=[display_edge("sfm/final", camera_up(scene.cameras), provisional=True)],
            meta={"stage": "sfm", "final": True, "registered": scene.registered, "total": total},
            derived=True,
        )

    def _exports(self, dataset: Dataset) -> list[Served]:
        root = dataset.path
        served = []
        for folder in [root, *experiment_dirs(root), *created_dirs(root)]:
            for main in sorted(p for p in folder.iterdir() if p.is_file()):
                if main.suffix.lower() not in EXPORTS or main.name in SIDE_FILES:
                    continue
                relpath = str(main.relative_to(root))
                role = EXPORTS[main.suffix.lower()]
                try:
                    allowed(main, self.roots)
                    role = role or ply_role(main)
                    files, problem = bundle(main)
                    meta = export_meta(role, main, relpath, self.roots)
                    if folder != root and records.outdated(self.repo, folder, main.name):
                        meta["outdated"] = True
                    frame, edges = geometry_frame(relpath, root, self.roots)
                except MALFORMED as error:
                    role = role or "point_cloud"
                    files, problem, meta, frame, edges = [main], str(error), {}, None, []
                named = {str(p.relative_to(main.parent)): p for p in files}
                served.append(
                    self._serve(dataset, role, named, relpath, frame, edges, meta, problem)
                )
            if folder != root and (video := folder / "camera_path.mp4").is_file():
                relpath = str(video.relative_to(root))
                files = {video.name: video}
                served.append(
                    self._serve(dataset, "video", files, relpath, meta={"stage": "export"})
                )
            if folder != root and (orbit := _images(folder / "orbit_frames")):
                relpath = str((folder / "orbit_frames").relative_to(root))
                files = {p.name: p for p in orbit}
                served.append(
                    self._serve(dataset, "orbit_frames", files, relpath, meta={"stage": "export"})
                )
        # The newest experiment comes first; among its files the ranking decides. An outdated
        # export comes after every current one.
        fine = [s for s in served if s.artifact.role in GEOMETRY and s.artifact.status == "ok"]
        fine = [s for s in fine if not s.artifact.meta.get("outdated")] or fine
        if fine:
            newest = max(_folder(s).stat().st_mtime_ns for s in fine)
            mark_preferred(s.artifact for s in fine if _folder(s).stat().st_mtime_ns == newest)
        return served

    # ---- data preview ----

    def _prep_dir(self, dataset: Dataset) -> Path | None:
        transforms = dataset.path / "transforms.json"
        if not transforms.is_file():
            return None
        folder = dataset.path / "images"
        watched = [transforms] + ([folder] if folder.is_dir() else [])
        return cache_dir() / dataset.id / f"prep-{_files_key(watched, self.roots)}"

    def _prep(self, dataset: Dataset) -> tuple[list[Served], str, str | None]:
        out = self._prep_dir(dataset)
        if out is None:
            return [], "unavailable", None
        if not (out / "prep.json").is_file():
            if out not in self.builds:
                return [], "missing", None
            error = self.builds[out]
            return [], "building" if error is None else "failed", error
        files = {str(p.relative_to(out)): p for p in sorted(out.rglob("*")) if p.is_file()}
        files = {"prep.json": files.pop("prep.json"), **files}
        prep = self._serve(
            dataset, "prep", files, frame="data", meta={"stage": "process"}, derived=True
        )
        return [prep], "ready", None

    def build_prep(self, dataset: Dataset, wait: bool = False) -> None:
        """Build the data preview of DATASET, unless it exists or is under way; in the background
        unless WAIT."""
        out = self._prep_dir(dataset)
        if out is None or (out / "prep.json").is_file():
            return
        with self.lock:
            if out in self.builds and self.builds[out] is None:
                return
            if not (dataset.path / "transforms.json").is_file():  # the scan was just removed
                return
            self.builds[out] = None
        if wait:
            self._run_prep(dataset, out)
        else:
            threading.Thread(target=self._run_prep, args=(dataset, out), daemon=True).start()

    def building(self, id: str) -> bool:
        """Whether the data preview of the dataset ID is being made. The caller holds `lock`."""
        return any(
            out.parent.name == id and error is None and not (out / "prep.json").is_file()
            for out, error in self.builds.items()
        )

    def _run_prep(self, dataset: Dataset, out: Path) -> None:
        work = out.with_name(f"{out.name}.{os.getpid()}.tmp")
        script = self.repo / "scripts" / "prep_viewer.py"
        roots = [option for root in self.roots for option in ("--root", root)]
        done = subprocess.run(
            [sys.executable, script, dataset.path / "transforms.json", "--out-dir", work, *roots],
            capture_output=True,
            text=True,
        )
        if done.returncode == 0:
            _publish(work, out)
            return
        shutil.rmtree(work, ignore_errors=True)
        lines = done.stderr.strip().splitlines()
        self.builds[out] = lines[-1] if lines else f"prep_viewer.py exited with {done.returncode}"


def _publish(work: Path, out: Path) -> None:
    """Move the finished directory WORK to OUT; another process may have been faster."""
    try:
        work.rename(out)
    except OSError:
        if not out.is_dir():
            raise
        shutil.rmtree(work)


def _folder(served: Served) -> Path:
    return served.paths[served.artifact.resources[0].name].parent


def experiment_dirs(root: Path) -> list[Path]:
    """Directories of trained experiments: train/<name>/<model>/run, or without run/."""
    return sorted(
        p.parent for depth in ("*/*", "*/*/run") for p in root.glob(f"train/{depth}/config.yml")
    )


def created_dirs(root: Path) -> list[Path]:
    """Directories of the finished models that scripts/create.py generated in the project ROOT."""
    return sorted({p.parent for p in root.glob("models/[0-9]*/*.generated.json")})


def find_experiments(root: Path, roots: Sequence[Path], repo: Path) -> list[Experiment]:
    found = (experiment(folder, root, roots, repo) for folder in experiment_dirs(root))
    return [entry for entry in found if entry is not None]


def experiment(folder: Path, root: Path, roots: Sequence[Path], repo: Path) -> Experiment | None:
    """The experiment in FOLDER of the dataset ROOT; None when its configuration lies outside
    the ROOTS."""
    name, model = folder.relative_to(root).parts[1:3]
    try:
        config = allowed(folder / "config.yml", roots)
    except Outside:
        return None
    text = config.read_text(encoding="utf-8", errors="replace")
    match = re.search(r"^\s*max_num_iterations: *(\d{1,18})\b", text, re.M)
    steps = int(match[1]) if match else None
    names = [p.stem.removeprefix("step-") for p in folder.glob("*_models/step-*.ckpt")]
    saved = [int(name) for name in names if re.fullmatch(r"[0-9]{1,18}", name)]
    last = max(saved, default=None)
    # Without the record's word a run may have been cut off.
    done = True if records.of(repo).finished(folder) else None
    return Experiment(name=name, model=model, steps=steps, last_checkpoint=last, complete=done)
