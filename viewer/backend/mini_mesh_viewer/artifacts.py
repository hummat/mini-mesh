"""Artifacts: how files become registered results, and how their bytes are checked before serving.

A registered file is identified by its content (SHA-256, for artifacts up to HASH_LIMIT) or by
device, inode, size and modification time. Runs keep small files, and large ones where the file
system can share their blocks, under the attempt's `artifacts/`; the rest stays in place. Serving
compares the open file with what was registered, so a rewritten file is refused instead of shown
under an old identity.
"""

from __future__ import annotations

import fcntl
import hashlib
import io
import json
import os
import re
import shutil
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from . import gltf
from .colmap_model import read_model
from .frames import camera_up, display_edge, model_cameras, train_edge, transforms_edges
from .protocol import ArrayRef, Artifact, ArtifactOffer, FrameEdge, Resource, SfmScene, dump

HASH_LIMIT = 256 << 20  # bytes in an artifact; the files of a larger one are known by their stat
COPY_LIMIT = 64 << 20  # bytes; larger files are kept only when no bytes have to be copied
GEOMETRY = ("mesh", "splat", "point_cloud")
IMAGES = (".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp")
EXPERIMENT = re.compile(r"^train/(?P<name>[^/]+)/(?P<model>[^/]+)/")
FICLONE = 0x40049409  # linux/fs.h

# Which export to open first, as webui.py ranked them.
RANKING = (
    "mesh.clean.idarb.glb",
    "mesh.idarb.glb",
    "mesh.clean.glb",
    "mesh.glb",
    "mesh.obj",
    "mesh.ply",
    "poisson_mesh.ply",
    "tsdf_mesh.ply",
    "splat.clean.ply",
    "splat.ply",
)


def preference(artifact: Artifact) -> tuple[bool, int]:
    """Sorts exports by which to open first; a point cloud is the last resort."""
    name = Path(artifact.resources[0].name).name
    known = RANKING.index(name) if name in RANKING else len(RANKING)
    return artifact.role == "point_cloud", known


def mark_preferred(artifacts: Iterable[Artifact]) -> None:
    exports = [a for a in artifacts if a.role in GEOMETRY and a.status == "ok"]
    if exports:
        best = min(exports, key=preference)
        best.meta = best.meta | {"preferred": True}


class Gone(Exception):
    """The file no longer is what was registered."""


# ---- identity ----


def stat_key(status: os.stat_result) -> str:
    return f"{status.st_dev}-{status.st_ino}-{status.st_size}-{status.st_mtime_ns}"


def _sha256(file: io.BufferedReader) -> str:
    return "sha256:" + hashlib.file_digest(file, "sha256").hexdigest()


def resource(path: Path, name: str, hashed: bool, base: Path | None = None) -> Resource:
    """PATH as the resource NAME; with BASE, its journal entry relative to that directory."""
    with path.open("rb") as f:
        status = os.fstat(f.fileno())
        key = stat_key(status)
        identity = _sha256(f) if hashed else f"stat:{key}"
    relpath = None if base is None else os.path.relpath(path, base)
    return Resource(name=name, size=status.st_size, identity=identity, relpath=relpath, stat=key)


def inside(path: Path, roots: Iterable[Path]) -> bool:
    """Whether PATH, symlinks resolved, lies in one of the (resolved) ROOTS."""
    real = path.resolve()
    return any(real.is_relative_to(root) for root in roots)


def open_resource(path: Path, entry: Resource, roots: Sequence[Path]) -> io.BufferedReader:
    """PATH opened for reading, checked against ENTRY; raises Gone when it is another file now, or
    leads out of the ROOTS. The checks look at the open file, so nothing can swap it afterwards."""
    try:
        file = path.open("rb")
    except OSError as error:
        raise Gone(f"{entry.name} is no longer there") from error
    try:
        real = Path(os.readlink(f"/proc/self/fd/{file.fileno()}"))
        if not any(real.is_relative_to(root) for root in roots):
            raise Gone(f"{entry.name} leads out of the configured roots")
        if stat_key(os.fstat(file.fileno())) != entry.stat:
            # Copied run directories have new inodes and times; the content decides, if it can.
            if not entry.identity.startswith("sha256:") or _sha256(file) != entry.identity:
                raise Gone(f"{entry.name} was rewritten")
            file.seek(0)
    except BaseException:
        file.close()
        raise
    return file


def unchanged(path: Path, entry: Resource) -> bool:
    """Whether PATH still looks like ENTRY; cheap, for listings."""
    try:
        status = path.stat()
    except OSError:
        return False
    return stat_key(status) == entry.stat or (
        entry.identity.startswith("sha256:") and status.st_size == entry.size
    )


def thumbnail(file: io.BufferedReader, side: int) -> bytes:
    """A JPEG of the image FILE, at most SIDE pixels long, transparent parts darkened."""
    with Image.open(file) as image:
        image.draft("RGB", (side, side))
        image.thumbnail((side, side), Image.Resampling.BOX, reducing_gap=2)
        if image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info:
            rgba = image.convert("RGBA")
            dark = Image.blend(rgba.convert("RGB"), Image.new("RGB", rgba.size), 0.7)
            flat = Image.composite(rgba.convert("RGB"), dark, rgba.getchannel("A"))
        else:
            flat = image.convert("RGB")
    out = io.BytesIO()
    flat.save(out, "JPEG", quality=82)
    return out.getvalue()


# ---- what a file is ----


def ply_role(path: Path) -> str:
    """splat, mesh or point_cloud, from the PLY's header."""
    faces = False
    with path.open("rb") as f:
        for _ in range(200):
            line = f.readline(1024)
            if line.startswith(b"property") and line.split()[-1] in (b"f_dc_0", b"packed_position"):
                return "splat"
            if line.startswith(b"element face"):
                faces = int(line.split()[2]) > 0
            if line.startswith(b"end_header") or not line:
                break
    return "mesh" if faces else "point_cloud"


def bundle(main: Path) -> tuple[list[Path], str | None]:
    """MAIN with every file it references, directly or through an MTL, and what is wrong with
    them: a reference that is missing or leads above MAIN's directory."""
    base = main.parent
    files, queue, problem = [main], [main], None
    while queue:
        for name in gltf.references(queue.pop()):
            path = base / name
            if "://" in name or not path.resolve().is_relative_to(base.resolve()):
                problem = f"{main.name} refers to {name}, outside its directory"
            elif not path.is_file():
                problem = f"{main.name} refers to {name}, which does not exist"
            elif path not in files:
                files.append(path)
                queue.append(path)
    return files, problem


def export_meta(role: str, main: Path, relpath: str) -> dict[str, Any]:
    """The `ArtifactMeta` of an export, from its name and its experiment's config.yml."""
    meta: dict[str, Any] = {"label": main.name, "stage": "export"}
    if match := EXPERIMENT.match(relpath):
        meta |= {"experiment": match["name"], "model": match["model"]}
    if role != "mesh":
        return meta
    if main.suffix.lower() in (".glb", ".gltf"):
        meta["maps"] = gltf.maps(main)
    config = main.parent / "config.yml"
    if ".idarb." in main.name:
        meta["radiance"] = False
    elif match and config.is_file():
        text = config.read_text(encoding="utf-8", errors="replace")
        kind = re.search(r"^\s+(?:appearance|color_model): *(\w+)", text, re.M)
        meta["radiance"] = kind is None or kind[1] != "pbr"
    return meta


def geometry_frame(relpath: str, dataset: Path) -> tuple[str | None, list[FrameEdge]]:
    """The training frame an experiment's file is in, and the edge to it if one is recorded."""
    match = EXPERIMENT.match(relpath)
    if match is None:
        return None, []
    frame = f"train/{match['name']}/{match['model']}"
    transforms = dataset / "transforms.json"
    data = json.loads(transforms.read_text(encoding="utf-8")) if transforms.is_file() else None
    found = train_edge((dataset / relpath).parent, frame, data)
    return frame, [found] if found else []


# ---- the SfM model in a form the browser reads ----


def subsample(count: int, limit: int | None) -> np.ndarray:
    """Indices of at most LIMIT of COUNT items, the same on every run."""
    if limit is None or count <= limit:
        return np.arange(count)
    return np.sort(np.random.default_rng(0).choice(count, limit, replace=False))


def write_sfm(
    model_dir: Path, out: Path, total: int | None = None, limit: int | None = None
) -> tuple[SfmScene, list[Path]]:
    """Convert the COLMAP model in MODEL_DIR into sfm.json and two arrays in OUT."""
    model = read_model(model_dir)
    cameras = model_cameras(model)
    centres = np.array([np.reshape(c.c2w, (4, 4))[:3, 3] for c in cameras]).reshape(-1, 3)
    keep = subsample(len(model.points), limit)
    xyz = model.points[keep]
    middle = np.median(xyz if len(xyz) else centres, 0) if len(xyz) or len(centres) else np.zeros(3)
    distance = np.median(np.linalg.norm(centres - middle, axis=1)) if len(centres) else 1.0
    scene = SfmScene(
        cameras=cameras,
        registered=len(cameras),
        total=total,
        up=camera_up(cameras).tolist(),
        centre=middle.tolist(),
        distance=float(distance),
        points=ArrayRef(name="points.f32", dtype="f32", shape=[len(xyz), 3]),
        colours=ArrayRef(name="colours.u8", dtype="u8", shape=[len(xyz), 3]),
        points_total=len(model.points),
    )
    out.mkdir(parents=True, exist_ok=True)
    files = [out / name for name in ("sfm.json", "points.f32", "colours.u8")]
    files[0].write_text(dump(scene), encoding="utf-8")
    files[1].write_bytes(xyz.astype("<f4").tobytes())
    files[2].write_bytes(model.colours[keep].tobytes())
    return scene, files


# ---- registration ----


def artifact_id(run_id: str, attempt: int, key: str) -> str:
    return hashlib.sha256(f"{run_id}/{attempt}/{key}".encode()).hexdigest()[:20]


def offer_key(offer: ArtifactOffer) -> str:
    return offer.key or f"{offer.role}:{offer.main or offer.files[0]}"


def _keep(source: Path, target: Path) -> Path:
    """An own copy of SOURCE at TARGET that later writes to SOURCE cannot change (shared blocks) or
    remove (hard link), or a plain copy of a small file; else SOURCE itself."""
    target.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as src, target.open("wb") as dst:
        try:
            fcntl.ioctl(dst.fileno(), FICLONE, src.fileno())
            return target
        except OSError:
            pass
    if source.stat().st_size <= COPY_LIMIT:
        shutil.copyfile(source, target)
        return target
    target.unlink()
    try:
        os.link(source, target)
        return target
    except OSError:
        return source


def _broken(offer: ArtifactOffer, id: str, rev: int, attempt: int, problem: str) -> Artifact:
    return Artifact(
        id=id,
        rev=rev,
        role=offer.role,
        attempt=attempt,
        status="broken",
        problem=problem,
        resources=[],
        meta=offer.meta,
    )


def register(
    offer: ArtifactOffer,
    dataset_root: Path,
    attempt_dir: Path,
    run_id: str,
    attempt: int,
    previous: Artifact | None = None,
) -> Artifact:
    """The artifact for what a producer offered: files checked, kept, identified and described.
    PREVIOUS is the last revision with the same key. A bad offer gives a `broken` artifact."""
    id = artifact_id(run_id, attempt, offer_key(offer))
    rev = previous.rev + 1 if previous else 1
    dataset = dataset_root.resolve()
    main_name = offer.main or offer.files[0]
    ordered = [main_name, *(name for name in dict.fromkeys(offer.files) if name != main_name)]
    files = [dataset / name for name in ordered]
    for name, path in zip(ordered, files, strict=True):
        if not inside(path, [dataset]):
            return _broken(offer, id, rev, attempt, f"{name} lies outside the dataset")
        if not path.is_file():
            return _broken(offer, id, rev, attempt, f"{name} does not exist")
    store = attempt_dir.resolve() / "artifacts" / id / str(rev)
    if store.exists():  # left by a sequencer that died before it committed this revision
        shutil.rmtree(store)
    try:
        return _register(offer, dataset, attempt_dir.resolve(), store, files, id, rev, attempt)
    except (OSError, ValueError, KeyError) as error:
        return _broken(offer, id, rev, attempt, f"{main_name}: {error}")


def _register(
    offer: ArtifactOffer,
    dataset: Path,
    attempt_dir: Path,
    store: Path,
    files: list[Path],
    id: str,
    rev: int,
    attempt: int,
) -> Artifact:
    meta, frame, edges = dict(offer.meta), None, []
    main = files[0]
    relpath = str(main.relative_to(dataset))
    problem = None
    if offer.role == "sfm_model":
        scene, files = write_sfm(main.parent, store, meta.get("total"))
        meta["registered"] = scene.registered
        frame = "sfm/final" if meta.get("final") else f"sfm/{rev}"
        edges = [display_edge(frame, np.array(scene.up), provisional=True)]
        named = {path.name: path for path in files}
    elif offer.role == "scores":
        named = {name: _keep(path, store / name) for name, path in comparison_files(main).items()}
    else:
        if offer.role in ("mesh", "splat", "point_cloud", "mesh_snapshot", "splat_snapshot"):
            meta = export_meta(offer.role, main, relpath) | meta
            frame, edges = geometry_frame(relpath, dataset)
            extra, problem = bundle(main)
            files += [path for path in extra if path not in files]
        elif offer.role == "transforms":
            frame, edges = "data", transforms_edges(json.loads(main.read_text(encoding="utf-8")))
        elif offer.role == "prep":
            frame = "data"
        elif offer.role == "mesh_frame":
            frame, edges = geometry_frame(relpath, dataset)
        base = Path(os.path.commonpath([path.parent for path in files]))
        named = {str(path.relative_to(base)): path for path in files}
        if not main.is_relative_to(attempt_dir):  # what lies there is this attempt's own already
            named = {name: _keep(path, store / name) for name, path in named.items()}
    if problem:
        return _broken(offer, id, rev, attempt, problem)
    hashed = sum(path.stat().st_size for path in named.values()) <= HASH_LIMIT
    return Artifact(
        id=id,
        rev=rev,
        role=offer.role,
        attempt=attempt,
        frame=frame,
        resources=[resource(path, name, hashed, dataset) for name, path in named.items()],
        edges=edges,
        meta=meta,
    )


def comparison_files(manifest: Path) -> dict[str, Path]:
    """The files of a benchmark comparison by resource name: MANIFEST and what the files.json next
    to it lists (scripts/benchmark_viewer.py writes both)."""
    listed = json.loads((manifest.parent / "files.json").read_text(encoding="utf-8"))
    files = {"manifest.json": manifest}
    for name, target in listed.items():
        if name.startswith("/") or ".." in Path(name).parts:
            raise ValueError(f"files.json names a resource {name}")
        files[name] = manifest.parent / target  # an absolute target replaces the directory
    return files


# ---- lookup ----


@dataclass
class Served:
    """An artifact and where its files are."""

    artifact: Artifact
    paths: dict[str, Path]
    roots: list[Path]

    def entry(self, name: str) -> Resource | None:
        return next((r for r in self.artifact.resources if r.name == name), None)

    def open(self, name: str) -> io.BufferedReader:
        entry = self.entry(name)
        if entry is None:
            raise KeyError(name)
        return open_resource(self.paths[name], entry, self.roots)

    def current(self) -> Artifact:
        """The artifact as the API returns it: without journal fields, and marked when a file
        changed since."""
        gone = self.artifact.status == "ok" and any(
            not unchanged(self.paths[r.name], r) for r in self.artifact.resources
        )
        hidden = {"relpath": None, "stat": None}
        public = [r.model_copy(update=hidden) for r in self.artifact.resources]
        status = "superseded" if gone else self.artifact.status
        return self.artifact.model_copy(update={"resources": public, "status": status})


def from_journal(artifact: Artifact, dataset: Path) -> Served:
    """What a run's journal registered; its files must still lie inside the DATASET."""
    root = dataset.resolve()
    paths = {r.name: root / (r.relpath or r.name) for r in artifact.resources}
    return Served(artifact, paths, [root])
