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
from .frames import (
    camera_up,
    dataparser_edge,
    display_edge,
    edge,
    model_cameras,
    train_edge,
    transforms_edges,
)
from .gltf import bundle
from .paths import allowed, inside
from .protocol import (
    ArrayRef,
    Artifact,
    ArtifactOffer,
    FrameEdge,
    Resource,
    SfmScene,
    TrainConfig,
    TrainOffer,
    dump,
)

HASH_LIMIT = 256 << 20  # bytes in an artifact; the files of a larger one are known by their stat
COPY_LIMIT = 64 << 20  # bytes; larger files are kept only when no bytes have to be copied
GEOMETRY = ("mesh", "splat", "point_cloud")
SNAPSHOTS = ("mesh_snapshot", "splat_snapshot")
IMAGES = (".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp")
EXPERIMENT = re.compile(r"^train/(?P<name>[^/]+)/(?P<model>[^/]+)/")
FICLONE = 0x40049409  # linux/fs.h

# Which export to open first: a round base before none, the full mesh before its web copy, and
# among those the photos' detail (--photo-detail) before the trained colour alone.
MESHES = tuple(
    stem + photo
    for stem in ("mesh.clean.idarb", "mesh.idarb", "mesh.clean", "mesh")
    for photo in (".photo", "")
)
RANKING = (
    *(f"{mesh}{kind}.glb" for kind in (".round", "", ".round.web", ".web") for mesh in MESHES),
    "mesh.obj",
    "mesh.ply",
    "poisson_mesh.ply",
    "tsdf_mesh.ply",
    "splat.clean.ply",
    "splat.ply",
)


def preference(artifact: Artifact) -> tuple[bool, bool, int]:
    """Sorts exports by which to open first: one of the training as it is now before an outdated
    one, and a point cloud as the last resort."""
    outdated = bool(artifact.meta.get("outdated"))
    return outdated, *export_order(artifact.role, artifact.resources[0].name)


def export_order(role: str, main: str) -> tuple[bool, int]:
    name = Path(main).name
    known = RANKING.index(name) if name in RANKING else len(RANKING)
    return role == "point_cloud", known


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


def resource(
    file: io.BufferedReader, name: str, hashed: bool, relpath: str | None = None
) -> Resource:
    """The open FILE as the resource NAME; RELPATH is where the journal says it is."""
    status = os.fstat(file.fileno())
    key = stat_key(status)
    identity = _sha256(file) if hashed else f"stat:{key}"
    return Resource(name=name, size=status.st_size, identity=identity, relpath=relpath, stat=key)


def resource_at(path: Path, name: str, hashed: bool, base: Path | None = None) -> Resource:
    """The file at PATH as the resource NAME; with BASE, its journal entry relative to that."""
    with path.open("rb") as f:
        return resource(f, name, hashed, None if base is None else os.path.relpath(path, base))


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


def export_meta(role: str, main: Path, relpath: str, roots: Sequence[Path]) -> dict[str, Any]:
    """The `ArtifactMeta` of an export, from its name and its experiment's config.yml, which must
    lie in one of the ROOTS."""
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
        text = allowed(config, roots).read_text(encoding="utf-8", errors="replace")
        kind = re.search(r"^\s+(?:appearance|color_model): *(\w+)", text, re.M)
        meta["radiance"] = kind is None or kind[1] != "pbr"
    return meta


def read_transforms(dataset: Path, roots: Sequence[Path]) -> dict[str, Any] | None:
    path = dataset / "transforms.json"
    return json.loads(allowed(path, roots).read_text(encoding="utf-8")) if path.is_file() else None


def geometry_frame(
    relpath: str, dataset: Path, roots: Sequence[Path]
) -> tuple[str | None, list[FrameEdge]]:
    """The frame an experiment's file is in and the edges from it, as far as they are recorded in
    files that lie in one of the ROOTS. That is the training frame, or for a model that was scaled
    to real size a frame of its own, so that cameras and photos still meet it."""
    match = EXPERIMENT.match(relpath)
    if match is None:
        return None, []
    frame = f"train/{match['name']}/{match['model']}"
    data = read_transforms(dataset, roots)
    found = train_edge((dataset / relpath).parent, frame, data, roots)
    edges = [found] if found else []
    path = dataset / relpath
    if path.suffix.lower() in (".glb", ".gltf"):
        scale = gltf.real_size_scale(allowed(path, roots))
        if scale != 1:
            scaled = f"{frame}*{scale!r}"
            edges.append(edge(scaled, frame, np.diag([1 / scale] * 3 + [1.0])))
            return scaled, edges
    return frame, edges


def train_config(offer: TrainOffer, dataset: Path) -> TrainConfig:
    """What the live hook OFFERs about its training, with the frame it trains in."""
    match = EXPERIMENT.match(f"{offer.run}/")
    if match is None:
        raise ValueError(f"{offer.run} is not an experiment's directory")
    frame = f"train/{match['name']}/{match['model']}"
    found = None
    if offer.transform is not None:
        data = read_transforms(dataset, [dataset.resolve()])
        found = dataparser_edge(offer.transform, offer.scale_factor, frame, data)
    config = TrainConfig(
        experiment=match["name"],
        model=match["model"],
        frame=frame,
        edge=found,
        **offer.model_dump(exclude={"run", "transform", "scale_factor"}),
    )
    return TrainConfig.model_validate_json(dump(config))  # as in _register: no NaN gets through


# ---- the SfM model in a form the browser reads ----


def subsample(count: int, limit: int | None) -> np.ndarray:
    """Indices of at most LIMIT of COUNT items, the same on every run."""
    if limit is None or count <= limit:
        return np.arange(count)
    return np.sort(np.random.default_rng(0).choice(count, limit, replace=False))


def write_sfm(
    model_dir: Path,
    out: Path,
    roots: Sequence[Path],
    total: int | None = None,
    limit: int | None = None,
) -> tuple[SfmScene, list[Path]]:
    """Convert the COLMAP model in MODEL_DIR, whose files must lie in one of the ROOTS, into
    sfm.json and two arrays in OUT."""
    for path in sorted(model_dir.glob("*.[bt][ix][nt]")):  # .bin and .txt
        allowed(path, roots)
    model = read_model(model_dir)
    cameras = model_cameras(model)
    poses = np.array([c.c2w for c in cameras])
    if not (np.isfinite(model.points).all() and np.isfinite(poses).all()):
        raise ValueError("the SfM model holds numbers that are not finite")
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


def printable(text: str) -> str:
    """TEXT without the lone surrogates a file may bring in, which cannot be encoded."""
    return text.encode("utf-8", "replace").decode()


def broken(offer: ArtifactOffer, id: str, rev: int, attempt: int, problem: str) -> Artifact:
    return Artifact(
        id=id,
        rev=rev,
        role=offer.role,
        attempt=attempt,
        status="broken",
        problem=printable(problem),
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
    roots: Sequence[Path] = (),
    train: TrainConfig | None = None,
) -> Artifact:
    """The artifact for what a producer offered: files checked, kept, identified and described.
    PREVIOUS is the last revision with the same key, TRAIN the attempt's training, whose frame
    snapshots are in. The files lie in the dataset; what a comparison lists may also lie in one of
    the ROOTS. Whatever the files hold, this returns: a bad offer gives a `broken` artifact."""
    id = artifact_id(run_id, attempt, offer_key(offer))
    rev = previous.rev + 1 if previous else 1
    main_name = offer.main or offer.files[0]
    try:
        dataset = dataset_root.resolve()
        ordered = [main_name, *(name for name in dict.fromkeys(offer.files) if name != main_name)]
        files = [dataset / name for name in ordered]
        store = attempt_dir.resolve() / "artifacts" / id / str(rev)
        for name, path in [*zip(ordered, files, strict=True), ("the attempt's copy", store)]:
            if not inside(path, [dataset]):
                raise ValueError(f"{name} lies outside the dataset")
        for name, path in zip(ordered, files, strict=True):
            if not path.is_file():
                raise ValueError(f"{name} does not exist")
        if store.exists():  # left by a sequencer that died before it committed this revision
            shutil.rmtree(store)
        return _register(
            offer, dataset, roots, attempt_dir.resolve(), store, files, id, rev, attempt, train
        )
    except Exception as error:  # parsers meet untrusted files here, and the run must go on
        return broken(offer, id, rev, attempt, f"{main_name}: {error or type(error).__name__}")


def _register(
    offer: ArtifactOffer,
    dataset: Path,
    roots: Sequence[Path],
    attempt_dir: Path,
    store: Path,
    files: list[Path],
    id: str,
    rev: int,
    attempt: int,
    train: TrainConfig | None,
) -> Artifact:
    meta, frame, edges = dict(offer.meta), None, []
    main = files[0]
    relpath = str(main.relative_to(dataset))
    problem = None
    if offer.role == "sfm_model":
        scene, files = write_sfm(main.parent, store, [dataset], meta.get("total"))
        meta["registered"] = scene.registered
        frame = "sfm/final" if meta.get("final") else f"sfm/{rev}"
        edges = [display_edge(frame, np.array(scene.up), provisional=True)]
        named = {path.name: path for path in files}
    elif offer.role == "scores":
        listed = comparison_files(main, [dataset, *(root.resolve() for root in roots)])
        named = {name: _keep(path, store / name) for name, path in listed.items()}
    else:
        if offer.role in SNAPSHOTS and train is not None:
            meta = {"stage": "train", "experiment": train.experiment, "model": train.model} | meta
            frame, edges = train.frame, [train.edge] if train.edge else []
        elif offer.role in GEOMETRY:
            meta = export_meta(offer.role, main, relpath, [dataset]) | meta
            frame, edges = geometry_frame(relpath, dataset, [dataset])
            extra, problem = bundle(main)
            files += [path for path in extra if path not in files]
        elif offer.role == "transforms":
            frame, edges = "data", transforms_edges(json.loads(main.read_text(encoding="utf-8")))
        elif offer.role == "prep":
            frame = "data"
        elif offer.role in ("mesh_frame", "video"):  # the film of a NeRF, to turn the NeRF from it
            frame, edges = geometry_frame(relpath, dataset, [dataset])
        base = Path(os.path.commonpath([path.parent for path in files]))
        named = {str(path.relative_to(base)): path for path in files}
        if not main.is_relative_to(attempt_dir):  # what lies there is this attempt's own already
            named = {name: _keep(path, store / name) for name, path in named.items()}
    if problem:
        return broken(offer, id, rev, attempt, problem)
    hashed = sum(path.stat().st_size for path in named.values()) <= HASH_LIMIT
    artifact = Artifact(
        id=id,
        rev=rev,
        role=offer.role,
        attempt=attempt,
        frame=frame,
        resources=[resource_at(path, name, hashed, dataset) for name, path in named.items()],
        edges=edges,
        meta=meta,
    )
    # The journal must be readable afterwards: a NaN from a file would come back as null.
    return Artifact.model_validate_json(dump(artifact))


def comparison_files(manifest: Path, roots: Sequence[Path]) -> dict[str, Path]:
    """The files of a benchmark comparison by resource name: MANIFEST and what the files.json next
    to it lists (scripts/benchmark_viewer.py writes both). Each must lie in one of the ROOTS, and
    a mesh may refer only to files that are listed."""
    text = allowed(manifest.parent / "files.json", roots).read_text(encoding="utf-8")
    listed = json.loads(text)
    if not isinstance(listed, dict) or not all(isinstance(t, str) for t in listed.values()):
        raise ValueError("files.json does not list files by name")
    files = {"manifest.json": allowed(manifest, roots)}
    for name, target in listed.items():
        if name.startswith("/") or ".." in Path(name).parts:
            raise ValueError(f"files.json names a resource {name}")
        # An absolute target replaces the directory.
        files[name] = allowed(manifest.parent / target, roots, name)
        if not files[name].is_file():
            raise ValueError(f"{name} does not exist")
    for name, path in files.items():
        if Path(name).suffix.lower() in (".glb", ".gltf", ".obj", ".mtl"):
            gltf.check_listed(name, path, files)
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
