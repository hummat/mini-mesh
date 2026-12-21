"""One HTML file with the viewer and a run's or dataset's results, which opens offline.

The page is the web app's static build (`static/export.html`) with its data in place of a comment:
a manifest, and every file as base64 in a script block the browser does not run. The manifest is
stripped of what describes this computer: absolute paths, commands, error texts.
"""

from __future__ import annotations

import base64
import hashlib
import html
import os
import re
import shutil
import subprocess
import tempfile
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .artifacts import GEOMETRY, Served, preference, resource, subsample
from .datasets import cache_dir
from .protocol import (
    Artifact,
    DatasetDetail,
    ExportRequest,
    ExportResult,
    ExportSection,
    RunDetail,
    SfmScene,
    StaticManifest,
    dump,
)
from .service import Entry, Problem, Service, package_version

TEMPLATE = Path(__file__).with_name("static") / "export.html"
SLOT = "<!--MM-DATA-->"
SFM_POINTS = 40_000
TEXTURE_SIZE = 2048
MAX_TEXT = 2**29 - 24  # characters in one string, as V8 allows
READ = 3 << 20  # bytes at a time; a multiple of 3, so the base64 pieces join up
# Roles whose files go in; `transforms` and `mesh_frame` go in for the frames they define.
INPUTS = ("sharpness", "prep", "sfm_model")
EDGES = ("transforms", "mesh_frame")


class ExportError(RuntimeError):
    """The export cannot be made."""


class TooLarge(ExportError):
    """The page would exceed the size asked for."""


@dataclass
class Blob:
    id: str
    section: str
    size: int
    source: Path


def tools(repo: Path) -> tuple[Path, Path] | None:
    """gltf-transform and splat-transform as viewer/web's lockfile pins them; None when they or
    Node are not installed."""
    folder = repo / "viewer" / "web" / "node_modules" / ".bin"
    found = folder / "gltf-transform", folder / "splat-transform"
    return found if shutil.which("node") and all(path.exists() for path in found) else None


def _compress(command: list[str | Path]) -> None:
    done = subprocess.run(command, capture_output=True, text=True)
    if done.returncode:
        lines = (done.stderr or done.stdout).strip().splitlines()
        name = Path(command[0]).name
        raise ExportError(f"{name} failed: {lines[-1] if lines else done.returncode}")


def _preview(served: Served, repo: Path, work: Path) -> dict[str, Path]:
    """Compressed copies of the export SERVED, or its own files where no tool handles them."""
    found = tools(repo)
    if found is None:
        raise ExportError("preview exports need Node and `npm ci` in viewer/web")
    name = served.artifact.resources[0].name
    main, suffix = served.paths[name], Path(name).suffix.lower()
    out = work / served.artifact.id
    optimize = ["--compress", "meshopt", "--texture-compress", "webp"]
    optimize += ["--texture-size", str(TEXTURE_SIZE)]
    if served.artifact.role == "scores":
        files = dict(served.paths)
        for i, (name, path) in enumerate(served.paths.items()):
            if path.suffix.lower() == ".glb":
                files[name] = out.with_name(f"{out.name}-{i}.glb")
                _compress([found[0], "optimize", path, files[name], *optimize])
        return files
    if served.artifact.role == "mesh" and suffix in (".glb", ".gltf"):
        out = out.with_suffix(".glb")
        _compress([found[0], "optimize", main, out, *optimize])
    elif served.artifact.role == "splat" and suffix == ".ply":
        out = out.with_suffix(".sog")
        _compress([found[1], main, out])
    else:
        return served.paths
    return {str(Path(name).with_suffix(out.suffix)): out}


def _fewer_points(served: Served, work: Path) -> dict[str, Path]:
    """The SfM model of SERVED with at most SFM_POINTS points."""
    scene = SfmScene.model_validate_json(served.paths["sfm.json"].read_bytes())
    keep = subsample(scene.points.shape[0], SFM_POINTS)
    out = work / served.artifact.id
    out.mkdir()
    for ref, dtype in ((scene.points, "<f4"), (scene.colours, "u1")):
        array = np.fromfile(served.paths[ref.name], dtype).reshape(ref.shape)[keep]
        array.tofile(out / ref.name)
        ref.shape = list(array.shape)
    (out / "sfm.json").write_text(dump(scene), encoding="utf-8")
    return {name: out / name for name in served.paths}


def _chosen(served: list[Served], with_gt: bool) -> list[Served]:
    """What goes in: the inputs' views, the best export of each kind and, if asked, the scores
    with their ground truth."""
    usable = [s for s in served if s.current().status == "ok"]
    chosen = [s for s in usable if s.artifact.role in (*INPUTS, *EDGES)]
    finals = [s for s in chosen if s.artifact.role == "sfm_model"]
    chosen = [s for s in chosen if s not in finals[:-1]]
    for role in GEOMETRY:
        exports = [s for s in usable if s.artifact.role == role]
        preferred = [s for s in exports if s.artifact.meta.get("preferred")]
        if exports:
            chosen.append(min(preferred or exports, key=lambda s: preference(s.artifact)))
    if with_gt:
        chosen += [s for s in usable if s.artifact.role == "scores"]
    return chosen


def _strip(detail: RunDetail | DatasetDetail) -> RunDetail | DatasetDetail:
    """DETAIL without what describes this computer."""
    detail = detail.model_copy(deep=True)
    if isinstance(detail, DatasetDetail):
        detail.prep_problem = None
        return detail
    for attempt in detail.attempts:
        attempt.command = ""
    state = detail.state
    state.errors, state.reason = [], None
    for stage in state.stages:
        if stage.reason and "/" in stage.reason:
            stage.reason = None
    return detail


def _parts(template: str, manifest: StaticManifest, blobs: list[Blob]) -> Iterator[str]:
    before, slot, after = template.partition(SLOT)
    if not slot:
        raise ExportError("the export template has no place for the data")
    yield before
    text = dump(manifest).replace("<", "\\u003c")
    yield f'<script type="application/json" id="mm-manifest">{text}</script>\n'
    for blob in blobs:
        yield f'<script type="application/octet-stream" id="{html.escape(blob.id)}">'
        with blob.source.open("rb") as f:
            while piece := f.read(READ):
                yield base64.b64encode(piece).decode()
        yield "</script>\n"
    yield after


def write_page(
    service: Service, request: ExportRequest, out: Path, results: bool = True
) -> tuple[int, list[ExportSection]]:
    """Write the page for REQUEST to OUT; its size and what takes it. Without RESULTS it shows only
    the inputs: capture, cameras and data preview."""
    if not TEMPLATE.is_file():
        raise ExportError("the web app is not built; run `make web`")
    template = TEMPLATE.read_text(encoding="utf-8")
    detail, own, others = _collect(service, request)
    with tempfile.TemporaryDirectory(prefix="mini-mesh-export-") as folder:
        work = Path(folder)
        blobs: list[Blob] = []

        def embed(served: Served) -> Artifact:
            artifact = served.artifact.model_copy(deep=True)
            files = served.paths
            if artifact.role in EDGES:
                files = {}  # mesh_frame.json lists the training images' absolute paths
            elif artifact.role == "sfm_model":
                files = _fewer_points(served, work)
            elif artifact.role in (*GEOMETRY, "scores") and request.mode == "preview":
                files = _preview(served, service.repo, work)
                if files is not served.paths:
                    artifact.meta["preview"] = True
            artifact.resources = []
            for name, path in files.items():
                entry = resource(path, name, True)
                entry.stat = None
                if 4 * entry.size / 3 > MAX_TEXT:
                    raise TooLarge(f"{name} is too large for a browser to read from a page")
                artifact.resources.append(entry)
                id = f"mm-blob:{artifact.id}:{artifact.rev}:{name}"
                blobs.append(Blob(id, artifact.role, entry.size, path))
            return artifact

        def pick(served: list[Served]) -> list[Artifact]:
            chosen = _chosen(served, request.with_gt)
            if not results:
                chosen = [s for s in chosen if s.artifact.role in (*INPUTS, "transforms")]
            return [embed(s) for s in chosen]

        detail = _strip(detail)
        if isinstance(detail, RunDetail):
            detail.state.artifacts = pick(own)
            present = {a.role for a in detail.state.artifacts}
            extra = pick([s for s in others if s.artifact.role not in present])
        else:
            detail.artifacts, extra = pick(own), []

        if not blobs:
            raise ExportError(
                "nothing to embed; a benchmark comparison needs --with-gt (with_gt), since its "
                "scores and meshes come with ground truth whose licence may forbid sharing"
            )
        sizes = {"app": len(template.encode())}
        for blob in blobs:
            sizes[blob.section] = sizes.get(blob.section, 0) + 4 * -(-blob.size // 3)
        sections = [ExportSection(name=name, bytes=size) for name, size in sizes.items()]
        total = sum(sizes.values())
        if request.max_mb is not None and total > request.max_mb * 2**20:
            parts = ", ".join(f"{name} {size / 2**20:.1f} MB" for name, size in sizes.items())
            raise TooLarge(
                f"the page would take {total / 2**20:.1f} MB of the {request.max_mb:g} MB allowed: "
                + parts
            )
        manifest = StaticManifest(
            created=time.time_ns() // 1_000_000,
            version=package_version(),
            mode=request.mode,
            detail=detail,
            dataset_artifacts=extra,
            sections=sections,
        )
        out.parent.mkdir(parents=True, exist_ok=True)
        temporary = out.with_name(f".{out.name}.{os.getpid()}.tmp")
        try:
            with temporary.open("w", encoding="utf-8") as f:
                f.writelines(_parts(template, manifest, blobs))
            temporary.replace(out)
        finally:
            temporary.unlink(missing_ok=True)
    return out.stat().st_size, sections


def _collect(
    service: Service, request: ExportRequest
) -> tuple[RunDetail | DatasetDetail, list[Served], list[Served]]:
    """The run or dataset REQUEST names, its artifacts and, for a run, its dataset's."""
    try:
        detail, served = service.run_detail(request.source, request.attempt)
    except Problem:
        dataset = service.dataset(request.source)
        if dataset.kind == "dataset":
            service.library.build_prep(dataset, wait=True)
        return *service.dataset_detail(request.source), []
    return detail, served, service.dataset_detail(detail.run.dataset_id)[1]


def for_browser(service: Service, request: ExportRequest) -> ExportResult:
    """Write the page into the cache and register it, for the browser to download."""
    detail = _collect(service, request)[0]
    title = detail.run.title if isinstance(detail, RunDetail) else detail.dataset.title
    name = re.sub(r"[^A-Za-z0-9._-]+", "-", title).strip("-.") or "export"
    asked = f"{request.source}/{request.attempt}/{request.mode}/{request.with_gt}"
    id = hashlib.sha256(f"export/{asked}".encode()).hexdigest()[:20]
    page = cache_dir().resolve() / "exports" / id / f"{name}.html"
    size, sections = write_page(service, request, page)
    entry = resource(page, page.name, hashed=False)
    rev = 1 + max((r for i, r in service.artifacts if i == id), default=0)
    artifact = Artifact(id=id, rev=rev, role="export", resources=[entry])
    served = Served(artifact, {page.name: page}, [page.parent])
    service.artifacts[id, rev] = Entry(served)
    return ExportResult(artifact=served.current(), bytes=size, sections=sections)


def breakdown(size: int, sections: list[ExportSection]) -> str:
    rows = [f"  {s.name:<14}{s.bytes / 2**20:8.1f} MB" for s in sections]
    return "\n".join([f"{size / 2**20:.1f} MB", *rows])
