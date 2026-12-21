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
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

from .artifacts import (
    IMAGES,
    RANKING,
    Served,
    bundle,
    comparison_files,
    export_meta,
    geometry_frame,
    inside,
    ply_role,
    resource,
    stat_key,
    write_sfm,
)
from .colmap_model import find_model, model_files
from .frames import camera_up, display_edge, transforms_edges
from .protocol import Artifact, DatasetDetail, DatasetSummary, Experiment, FrameEdge, SfmScene

MAX_DEPTH = 6  # directory levels searched below a root
SKIPPED = re.compile(
    r"^(\..*|images.*|masks.*|sparse.*|train|colmap|hloc|normals-.*|node_modules)$"
)
SIDE_FILES = {"sparse_pc.ply"}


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


def _kind(folder: Path) -> str | None:
    if (folder / "manifest.json").is_file() and (folder / "files.json").is_file():
        return "benchmark"
    if (folder / "transforms.json").is_file() or any(
        (folder / name).is_dir() for name in ("sparse", "images", ".mini-mesh")
    ):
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
            if kind := _kind(folder):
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
                except PermissionError:
                    continue
    return sorted(found.values(), key=lambda d: (d.root, d.relpath))


# ---- what a dataset holds ----


def _images(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGES and p.is_file())


def _files_key(paths: Iterable[Path]) -> str:
    """Changes whenever one of the files at PATHS does."""
    keys = [stat_key(path.stat()) for path in paths]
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
            experiments = find_experiments(dataset.path)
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
    ) -> Served:
        allowed = [*self.roots, cache_dir().resolve()]
        outside = next((name for name, path in files.items() if not inside(path, allowed)), None)
        if outside is not None:
            problem = f"{outside} lies outside the configured roots"
        resources = [] if problem else [resource(p, n, False) for n, p in files.items()]
        id = hashlib.sha256(f"{dataset.id}/{role}/{key}".encode()).hexdigest()[:20]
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
            problem=problem,
            resources=resources,
            edges=edges or [],
            meta=meta or {},
        )
        return Served(artifact, dict(files), allowed)

    def _comparison(self, dataset: Dataset) -> Served:
        try:
            files, problem = comparison_files(dataset.path / "manifest.json"), None
            missing = next((name for name, path in files.items() if not path.is_file()), None)
            if missing:
                problem = f"{missing} does not exist"
        except (OSError, ValueError) as error:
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
                edges = transforms_edges(json.loads(transforms.read_text(encoding="utf-8")))
            except (ValueError, KeyError) as error:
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
            out = cache_dir() / dataset.id / f"sfm-{_files_key(model_files(model))}"
            if (out / "sfm.json").is_file():
                scene = SfmScene.model_validate_json((out / "sfm.json").read_bytes())
            else:
                work = out.with_name(f"{out.name}.{os.getpid()}.{threading.get_ident()}")
                scene, _ = write_sfm(model, work, total)
                _publish(work, out)
        except (OSError, ValueError, KeyError) as error:
            return self._serve(dataset, "sfm_model", {}, frame="sfm/final", problem=str(error))
        return self._serve(
            dataset,
            "sfm_model",
            {name: out / name for name in ("sfm.json", "points.f32", "colours.u8")},
            frame="sfm/final",
            edges=[display_edge("sfm/final", camera_up(scene.cameras), provisional=True)],
            meta={"stage": "sfm", "final": True, "registered": scene.registered, "total": total},
        )

    def _exports(self, dataset: Dataset) -> list[Served]:
        root = dataset.path
        served = []
        for folder in [root, *experiment_dirs(root)]:
            for main in sorted(p for p in folder.iterdir() if p.is_file()):
                role = _export_role(main)
                if role is None or main.name in SIDE_FILES:
                    continue
                relpath = str(main.relative_to(root))
                try:
                    files, problem = bundle(main)
                    meta = export_meta(role, main, relpath)
                    frame, edges = geometry_frame(relpath, root)
                except (OSError, ValueError, KeyError) as error:
                    files, problem, meta, frame, edges = [main], str(error), {}, None, []
                named = {str(p.relative_to(main.parent)): p for p in files}
                served.append(
                    self._serve(dataset, role, named, relpath, frame, edges, meta, problem)
                )
            if folder != root and (orbit := _images(folder / "orbit_frames")):
                relpath = str((folder / "orbit_frames").relative_to(root))
                files = {p.name: p for p in orbit}
                served.append(
                    self._serve(dataset, "orbit_frames", files, relpath, meta={"stage": "export"})
                )
        fine = [s for s in served if s.artifact.status == "ok"]
        usable = [s for s in fine if s.artifact.role in ("mesh", "splat")]
        usable = usable or [s for s in fine if s.artifact.role == "point_cloud"]
        if usable:
            newest = max(_folder(s).stat().st_mtime_ns for s in usable)
            candidates = [s for s in usable if _folder(s).stat().st_mtime_ns == newest]
            best = min(candidates, key=_rank)
            best.artifact.meta["preferred"] = True
        return served

    # ---- data preview ----

    def _prep_dir(self, dataset: Dataset) -> Path | None:
        transforms = dataset.path / "transforms.json"
        if not transforms.is_file():
            return None
        folder = dataset.path / "images"
        watched = [transforms] + ([folder] if folder.is_dir() else [])
        return cache_dir() / dataset.id / f"prep-{_files_key(watched)}"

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
        prep = self._serve(dataset, "prep", files, frame="data", meta={"stage": "process"})
        return [prep], "ready", None

    def build_prep(self, dataset: Dataset) -> None:
        """Build the data preview of DATASET in the background, unless it exists or is under way."""
        out = self._prep_dir(dataset)
        if out is None or (out / "prep.json").is_file():
            return
        with self.lock:
            if out in self.builds and self.builds[out] is None:
                return
            self.builds[out] = None
        threading.Thread(target=self._run_prep, args=(dataset, out), daemon=True).start()

    def _run_prep(self, dataset: Dataset, out: Path) -> None:
        work = out.with_name(f"{out.name}.{os.getpid()}.tmp")
        script = self.repo / "scripts" / "prep_viewer.py"
        done = subprocess.run(
            [sys.executable, script, dataset.path / "transforms.json", "--out-dir", work],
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


def _export_role(path: Path) -> str | None:
    suffix = path.suffix.lower()
    if suffix in (".glb", ".gltf", ".obj"):
        return "mesh"
    if suffix == ".sog":
        return "splat"
    return ply_role(path) if suffix == ".ply" else None


def _main(served: Served) -> Path:
    return served.paths[served.artifact.resources[0].name]


def _folder(served: Served) -> Path:
    return _main(served).parent


def _rank(served: Served) -> int:
    name = _main(served).name
    return RANKING.index(name) if name in RANKING else len(RANKING)


def experiment_dirs(root: Path) -> list[Path]:
    """Directories of trained experiments: train/<name>/<model>/run, or without run/."""
    return sorted(
        p.parent for depth in ("*/*", "*/*/run") for p in root.glob(f"train/{depth}/config.yml")
    )


def find_experiments(root: Path) -> list[Experiment]:
    found = []
    for folder in experiment_dirs(root):
        name, model = folder.relative_to(root).parts[1:3]
        text = (folder / "config.yml").read_text(encoding="utf-8", errors="replace")
        match = re.search(r"^\s*max_num_iterations: *(\d+)", text, re.M)
        steps = int(match[1]) if match else None
        saved = [int(p.stem.removeprefix("step-")) for p in folder.glob("*_models/step-*.ckpt")]
        last = max(saved, default=None)
        # Trainers save the last step's checkpoint at the end (run.sh, train_finished); without it
        # a run may have been cut off or cleaned up.
        done = True if last is not None and steps is not None and last >= steps - 1 else None
        found.append(
            Experiment(name=name, model=model, steps=steps, last_checkpoint=last, complete=done)
        )
    return found
