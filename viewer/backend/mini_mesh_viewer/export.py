"""One HTML file with the viewer and a run's or dataset's results, which opens offline.

The page is the web app's static build (`static/export.html`) with its data in place of a comment:
a manifest, and every file as base64 in a script block the browser does not run. The manifest is
stripped of what describes this computer: absolute paths, commands, error texts.
"""

from __future__ import annotations

import base64
import hashlib
import html
import re
import secrets
import shutil
import subprocess
import tempfile
import time
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from io import BufferedReader

import numpy as np

from . import gltf
from .artifacts import GEOMETRY, SNAPSHOTS, Gone, Served, preference, resource, subsample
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
from .web_copy import WebCopyError, find_tool, write_web_copy

TEMPLATE = Path(__file__).with_name("static") / "export.html"
SLOT = "<!--MM-DATA-->"
SFM_POINTS = 40_000
TEXTURE_SIZE = 2048
MAX_TEXT = 2**29 - 24  # characters in one string, as V8 allows
KEPT_PAGES = 4  # of one request
READ = 3 << 20  # bytes at a time; a multiple of 3, so the base64 pieces join up
# Roles whose files go in; `transforms` and `mesh_frame` go in for the frames they define.
INPUTS = ("sharpness", "prep", "sfm_model")
EDGES = ("transforms", "mesh_frame")


class ExportError(RuntimeError):
    """The export cannot be made."""


class TooLarge(ExportError):
    """The page would exceed the size asked for."""


Source = Callable[[], BufferedReader]


@dataclass
class Blob:
    id: str
    section: str
    size: int
    open: Source


def tools(repo: Path) -> tuple[Path, Path] | None:
    """gltf-transform and splat-transform as viewer/web's lockfile pins them; None when they or
    Node are not installed."""
    splats = repo / "viewer" / "web" / "node_modules" / ".bin" / "splat-transform"
    meshes = find_tool(repo)
    return (meshes, splats) if meshes and splats.exists() else None


def _compress(command: list[str | Path]) -> None:
    done = subprocess.run(command, capture_output=True, text=True)
    if done.returncode:
        lines = (done.stderr or done.stdout).strip().splitlines()
        name = Path(command[0]).name
        raise ExportError(f"{name} failed: {lines[-1] if lines else done.returncode}")


def _sources(served: Served) -> dict[str, Source]:
    """SERVED's files by name; opening one checks it as for a download."""

    def source(name: str) -> Source:
        return lambda: served.open(name)

    return {entry.name: source(entry.name) for entry in served.artifact.resources}


def _made(path: Path) -> Source:
    return lambda: path.open("rb")


def _preview(served: Served, repo: Path, work: Path) -> dict[str, Source] | None:
    """Compressed copies of the export SERVED, or None where no tool handles it. The tools get
    copies of the checked files under names of our own; a mesh that refers to other files stays
    as it is, since a tool would read them unchecked."""
    found = tools(repo)
    if found is None:
        raise ExportError("A smaller file needs Node and `npm ci` in viewer/web.")

    def compress(name: str, suffix: str) -> Source | None:
        staged = work / f"{secrets.token_hex(8)}{Path(name).suffix.lower()}"
        with served.open(name) as src, staged.open("xb") as dst:
            shutil.copyfileobj(src, dst)
        out = staged.with_name(f"{staged.stem}-out{suffix}")
        if suffix == ".glb":
            if gltf.references(staged):
                return None
            try:
                write_web_copy(found[0], staged, out, TEXTURE_SIZE)
            except WebCopyError as error:
                raise ExportError(str(error)) from error
        else:
            # The pinned Spark reads SOG up to version 2; the tool writes 3 unless told.
            _compress([found[1], "--sog-version", "2", staged, out])
        return _made(out)

    files = _sources(served)
    name = served.artifact.resources[0].name
    kind = served.artifact.role, Path(name).suffix.lower()
    if kind[0] == "scores":
        # The errors belong to the vertices of the scored files, which compression rearranges.
        files = {name: source for name, source in files.items() if not name.endswith(".f32")}
        for name in files:
            if name.lower().endswith(".glb") and (small := compress(name, ".glb")):
                files[name] = small
        return files
    suffix = {("mesh", ".glb"): ".glb", ("splat", ".ply"): ".sog"}.get(kind)
    small = compress(name, suffix) if suffix else None
    return {str(Path(name).with_suffix(suffix)): small} if suffix and small else None


def _fewer_points(served: Served, work: Path) -> dict[str, Source]:
    """The SfM model of SERVED with at most SFM_POINTS points."""
    with served.open("sfm.json") as f:
        scene = SfmScene.model_validate_json(f.read())
    keep = subsample(scene.points.shape[0], SFM_POINTS)
    out = Path(tempfile.mkdtemp(dir=work))
    for ref, name, dtype in (
        (scene.points, "points.f32", "<f4"),
        (scene.colours, "colours.u8", "u1"),
    ):
        with served.open(ref.name) as f:
            array = np.frombuffer(f.read(), dtype).reshape(ref.shape)[keep]
        (out / name).write_bytes(array.tobytes())
        ref.name, ref.shape = name, list(array.shape)
    (out / "sfm.json").write_text(dump(scene), encoding="utf-8")
    return {name: _made(out / name) for name in ("sfm.json", "points.f32", "colours.u8")}


def _chosen(served: list[Served], request: ExportRequest) -> list[Served]:
    """What goes in: the inputs' views, the best export of each kind, the last evaluation images
    and, if asked, those before them with the mesh snapshots, and the scores with their ground
    truth."""
    usable = [s for s in served if s.current().status == "ok"]
    chosen = [s for s in usable if s.artifact.role in (*INPUTS, *EDGES)]
    finals = [s for s in chosen if s.artifact.role == "sfm_model"]
    chosen = [s for s in chosen if s not in finals[:-1]]
    for role in GEOMETRY:
        exports = [s for s in usable if s.artifact.role == role]
        preferred = [s for s in exports if s.artifact.meta.get("preferred")]
        if exports:
            chosen.append(min(preferred or exports, key=lambda s: preference(s.artifact)))
    evaluated = [s for s in usable if s.artifact.role == "eval_image"]
    if request.with_snapshots:
        chosen += evaluated + [s for s in usable if s.artifact.role in SNAPSHOTS]
    elif evaluated:
        chosen.append(max(evaluated, key=lambda s: s.artifact.meta.get("step") or 0))
    if request.with_gt:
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
    for skipped in state.snapshots_skipped:
        if "/" in skipped.reason:
            skipped.reason = "it could not be written"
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
        with blob.open() as f:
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
        raise ExportError("The app is not built. Run `make web`.")
    template = TEMPLATE.read_text(encoding="utf-8")
    detail, own, others = _collect(service, request)
    with tempfile.TemporaryDirectory(prefix="mini-mesh-export-") as folder:
        work = Path(folder)
        blobs: list[Blob] = []

        def embed(served: Served) -> Artifact:
            artifact = served.artifact.model_copy(deep=True)
            files: Mapping[str, Source] = _sources(served)
            if artifact.role in EDGES:
                files = {}  # mesh_frame.json lists the training images' absolute paths
            elif artifact.role == "sfm_model":
                files = _fewer_points(served, work)
            elif artifact.role in (*GEOMETRY, "scores") and request.mode == "preview":
                if small := _preview(served, service.repo, work):
                    files = small
                    artifact.meta["preview"] = True
            artifact.resources = []
            for name, source in files.items():
                if name.lower().endswith((".glb", ".gltf")):
                    with source() as f:
                        if gltf.uses_draco(f, name):
                            raise ExportError(
                                f"{name} is Draco-compressed, which a shared page cannot open. "
                                "Choose “Smaller file” (--mode preview on the command line), "
                                "which stores a copy that it can."
                            )
                with source() as f:
                    entry = resource(f, name, True)
                entry.stat = None
                if 4 * entry.size / 3 > MAX_TEXT:
                    raise TooLarge(f"{name} is too large for one HTML file.")
                artifact.resources.append(entry)
                id = f"mm-blob:{artifact.id}:{artifact.rev}:{name}"
                blobs.append(Blob(id, artifact.role, entry.size, source))
            return artifact

        def pick(served: list[Served]) -> list[Artifact]:
            chosen = _chosen(served, request)
            if not results:
                chosen = [s for s in chosen if s.artifact.role in (*INPUTS, "transforms")]
            try:
                return [embed(s) for s in chosen]
            except Gone as error:
                raise ExportError(f"The file was not written: {error}") from error
            except (LookupError, ValueError, TypeError) as error:
                raise ExportError(f"A file to include is damaged: {error}") from error

        detail = _strip(detail)
        if isinstance(detail, RunDetail):
            detail.state.artifacts = pick(own)
            present = {a.role for a in detail.state.artifacts}
            extra = pick([s for s in others if s.artifact.role not in present])
        else:
            detail.artifacts, extra = pick(own), []

        if not blobs:
            raise ExportError(
                "Nothing to include. A comparison needs its exact meshes, whose licence may forbid "
                "sharing: turn them on in the app, or with --with-gt (with_gt)."
            )
        sizes = {"app": len(template.encode())}
        for blob in blobs:
            sizes[blob.section] = sizes.get(blob.section, 0) + 4 * -(-blob.size // 3)
        sections = [ExportSection(name=name, bytes=size) for name, size in sizes.items()]

        def check_size(total: int) -> None:
            if request.max_mb is not None and total > request.max_mb * 2**20:
                parts = ", ".join(f"{name} {size / 2**20:.1f} MB" for name, size in sizes.items())
                raise TooLarge(
                    f"The file would take {total / 2**20:.1f} MB of the {request.max_mb:g} MB "
                    f"allowed: {parts}"
                )

        check_size(sum(sizes.values()))  # before anything is written
        manifest = StaticManifest(
            created=time.time_ns() // 1_000_000,
            version=package_version(),
            mode=request.mode,
            detail=detail,
            dataset_artifacts=extra,
            sections=sections,
        )
        out.parent.mkdir(parents=True, exist_ok=True)
        temporary = out.with_name(f".{out.name}.{secrets.token_hex(8)}.tmp")
        try:
            with temporary.open("x", encoding="utf-8") as f:
                f.writelines(_parts(template, manifest, blobs))
            size = temporary.stat().st_size
            check_size(size)  # now with the manifest
            temporary.replace(out)
        except Gone as error:
            raise ExportError(f"The file was not written: {error}") from error
        finally:
            temporary.unlink(missing_ok=True)
    return size, sections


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
    asked = [request.source, request.attempt, request.mode, request.with_gt, request.with_snapshots]
    id = hashlib.sha256(f"export/{asked}".encode()).hexdigest()[:20]
    folder = cache_dir().resolve() / "exports" / id
    page = folder / secrets.token_hex(8) / f"{name}.html"
    dataset = detail.run.dataset_id if isinstance(detail, RunDetail) else detail.dataset.id
    with service.using(dataset), service.exporting:
        size, sections = write_page(service, request, page)
        with page.open("rb") as f:
            entry = resource(f, page.name, hashed=False)
        rev = 1 + max((r for i, r in list(service.artifacts) if i == id), default=0)
        artifact = Artifact(id=id, rev=rev, role="export", resources=[entry])
        served = Served(artifact, {page.name: page}, [page.parent])
        service.artifacts[id, rev] = Entry(served)
        # Whoever asked for the same page just before may still be downloading it.
        pages = sorted(folder.iterdir(), key=lambda p: p.stat().st_mtime_ns)
        for old in pages[:-KEPT_PAGES]:
            shutil.rmtree(old, ignore_errors=True)
    return ExportResult(artifact=served.current(), bytes=size, sections=sections)


def breakdown(size: int, sections: list[ExportSection]) -> str:
    rows = [f"  {s.name:<14}{s.bytes / 2**20:8.1f} MB" for s in sections]
    return "\n".join([f"{size / 2**20:.1f} MB", *rows])
