#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = [
#     "numpy<2",
#     "open3d>=0.19,<0.20",  # 0.20's TSDF volume comes back empty
#     "opencv-python-headless>=4.9",
#     "pillow>=10",
#     "pycolmap>=3.10",
#     "scikit-image>=0.22",
#     "scipy>=1.11",
#     "torch>=2.4,<2.16",  # 2.16 cannot load the legacy-format LPIPS weights torchmetrics ships
#     "torchmetrics[image]>=1.4",
#     "torchvision>=0.19",
#     "trimesh>=4",
# ]
#
# [tool.uv]
# sources = { torch = { index = "pytorch-cpu" }, torchvision = { index = "pytorch-cpu" } }
#
# [[tool.uv.index]]
# name = "pytorch-cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
# ///
"""Ground-truth benchmark for miniature reconstruction (docs/benchmark.md).

A scene splits into what a method may see and what only the scorer sees:

  <scene>/input/images/<frame>.png      RGB training frames
  <scene>/input/masks/<frame>.png       RGBA masked photos on black (`process --mask true`)
  <scene>/input/cameras.json            training cameras, for methods that take poses
  <scene>/input/views.json              matched-budget view subsets, e.g. {"4": [...]}
  <scene>/reference/scene.json          tier, units, source, all cameras, held-out frame names
  <scene>/reference/heldout/<frame>.png RGBA held-out frames, alpha = object
  <scene>/reference/gt_mesh.glb|.npz    synthetic tier: ground truth in mm, z up, base on z=0
  <scene>/reference/gt_mesh.npz         real tier with --gt-mesh: the same, registered to the SfM
  <scene>/reference/points.ply          real tier: object SfM points, used for alignment

Cameras are {name, w, h, fx, fy, cx, cy, c2w}: c2w 4x4 with OpenCV axes, intrinsics in the COLMAP
pixel convention. Meshes are read and rendered through Blender (scripts/benchmark_blender.py), so
every mesh format a method emits goes through one loader.

Subcommands: synthetic, assets, polyhaven, nerf, real, colmap, score, poses, report, pack, fetch.
`uv run scripts/benchmark.py` installs the dependencies above into a separate environment, so the
pipeline's own environment stays as it is; rendering needs Blender on PATH (or $BLENDER).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from collections.abc import Iterable
from pathlib import Path

import numpy as np

BLENDER_SCRIPT = Path(__file__).with_name("benchmark_blender.py")
FSCORE_MM = (0.05, 0.1, 0.25)
# Relief: held-out views it is measured in, the blur that takes away the smooth part of the normal
# map (px), and how far along the ray the surfaces may differ: mm, or this share of the GT diagonal.
RELIEF_VIEWS, RELIEF_BLUR_PX, RELIEF_NEAR_MM, RELIEF_NEAR_DIAG = 6, 4.0, 0.5, 0.0125
# Small alignment of a render to a photo (`photos`): control points per side, the largest shift as a
# share of the short side, and the frame border left out of the scores.
ALIGN_NODES, ALIGN_CAP, PHOTO_BORDER = 9, 0.02, 0.02
NORMAL_RADIUS_MM = 0.25
VISIBLE_TOL_MM = 0.01
VIEW_BUDGETS = (4, 8)
# Blender's glTF import turns glTF's y up into z up: x, y, z -> x, -z, y.
GLTF_TO_BLENDER = np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]])
# `score --frame`: largest distance, in scene units, between a training camera of mesh_frame.json
# taken back to the scene and the scene's own camera; a correct frame lands within 3e-5 mm.
FRAME_CAMERA_TOL = 1e-3
# Held-out silhouette IoU of a registered prediction below which `score` stops: failed
# registrations measured 0.07-0.52, the poorest correct one (ReconViaGen, 8 views) 0.65.
MIN_ALIGNED_SILHOUETTE_IOU = 0.6
OBJAVERSE_URL = "https://huggingface.co/datasets/allenai/objaverse/resolve/main/"
# Poly Haven HDRIs for `score --relit`, none of which lights a benchmark scene: sun and sky, and
# studio softboxes.
RELIT_HDRIS = ("kloofendal_48d_partly_cloudy_puresky", "studio_small_09")
# `poses`: rays per pixel axis, integer shift search radius and crop margin in px, Gaussian blur in
# px before the sub-pixel fit, and the cameras a view's residual is compared with.
POSE_SUPERSAMPLE = 4
POSE_SEARCH_PX = 10
POSE_PAD_PX = 24
POSE_BLUR_PX = 1.0
POSE_NEIGHBOURS = 4
# scene.json fields that may hold paths on the machine that built the scene; `pack` keeps their
# file names only.
SCENE_PATH_FIELDS = ("source", "gt_mesh", "gt_reposed")
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}


# --- Blender --------------------------------------------------------------------------------------


def run_blender(*args: str | Path | float) -> None:
    """Run one benchmark_blender.py mode; Blender's log is shown only on failure."""
    cmd = [os.environ.get("BLENDER", "blender"), "-b", "--factory-startup"]
    cmd += ["--python-exit-code", "1", "--python", str(BLENDER_SCRIPT), "--", *map(str, args)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode:
        sys.stderr.write(proc.stdout[-5000:] + proc.stderr[-5000:])
        raise RuntimeError(f"Blender {args[0]} failed on {args[1]}")


def load_triangles(mesh: Path, work: Path) -> tuple[np.ndarray, np.ndarray]:
    """Vertices and faces of MESH in Blender world coordinates."""
    npz = work / f"{mesh.stem}_geometry.npz"
    run_blender("geometry", mesh, npz)
    data = np.load(npz)
    return data["vertices"], data["faces"]


def render(
    mesh: Path,
    frames: list[dict],
    out_dir: Path,
    matrix: np.ndarray | None = None,
    plane: bool = False,
    hdri: Path | None = None,
    paint: bool = False,
) -> None:
    """Render MESH, moved by the 4x4 MATRIX, from FRAMES into OUT_DIR/<name>.png; unlit, or
    under the environment map HDRI with the mesh's own materials. PAINT gives a ground-truth
    asset without texture a procedural paint."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cams = out_dir / "cameras.json"
    cams.write_text(json.dumps({"frames": frames}))
    args: list[str | Path] = ["render", mesh, cams, out_dir]
    if matrix is not None:
        args += ["--matrix", *(repr(float(x)) for x in matrix.ravel())]
    if plane:
        args.append("--plane")
    if hdri is not None:
        args += ["--hdri", hdri]
    if paint:
        args.append("--paint")
    run_blender(*args)
    cams.unlink()


# --- Cameras --------------------------------------------------------------------------------------


def look_at(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    """OpenCV camera-to-world matrix at EYE looking at TARGET, image up along UP."""
    z = target - eye
    z = z / np.linalg.norm(z)
    x = np.cross(z, up)
    x = x / np.linalg.norm(x)
    c2w = np.eye(4)
    c2w[:3, :3] = np.column_stack([x, np.cross(z, x), z])
    c2w[:3, 3] = eye
    return c2w


def write_pose_model(posed: list[tuple[int, int, dict]], out: Path) -> None:
    """Binary COLMAP model in OUT with no 3D points, one PINHOLE camera per image, from
    (image_id, camera_id, frame) triples; images are named <name>.png."""
    from scipy.spatial.transform import Rotation

    out.mkdir(parents=True, exist_ok=True)
    cams = [struct.pack("<Q", len(posed))]
    imgs = [struct.pack("<Q", len(posed))]
    for image_id, camera_id, f in posed:
        intr = (f["fx"], f["fy"], f["cx"], f["cy"])
        cams.append(struct.pack("<iiQQ4d", camera_id, 1, f["w"], f["h"], *intr))  # 1 = PINHOLE
        w2c = np.linalg.inv(np.asarray(f["c2w"], dtype=float))
        x, y, z, w = Rotation.from_matrix(w2c[:3, :3]).as_quat()
        imgs.append(struct.pack("<i7di", image_id, w, x, y, z, *w2c[:3, 3], camera_id))
        imgs.append(f"{f['name']}.png".encode() + b"\0" + struct.pack("<Q", 0))
    (out / "cameras.bin").write_bytes(b"".join(cams))
    (out / "images.bin").write_bytes(b"".join(imgs))
    (out / "points3D.bin").write_bytes(struct.pack("<Q", 0))


def colmap_model(scene: Path, out: Path) -> None:
    """COLMAP model in OUT of the scene's training cameras, with SIFT points triangulated at those
    fixed poses, so a pipeline that finds it skips SfM. The feature database goes next to OUT."""
    import pycolmap

    images = scene / "input" / "images"
    cameras = json.loads((scene / "input" / "cameras.json").read_text())["frames"]
    frames = {f"{f['name']}.png": f for f in cameras}
    db = out.parent / "database.db"
    reader = pycolmap.ImageReaderOptions()
    reader.camera_model = "PINHOLE"
    pycolmap.extract_features(
        db, images, camera_mode=pycolmap.CameraMode.PER_IMAGE, reader_options=reader
    )
    pycolmap.match_exhaustive(db)
    with pycolmap.Database.open(db) as database:
        posed = [(im.image_id, im.camera_id, frames[im.name]) for im in database.read_all_images()]
    # The pose model takes the database's IDs, which triangulation requires to match.
    with tempfile.TemporaryDirectory() as tmp:
        write_pose_model(posed, Path(tmp))
        reconstruction = pycolmap.Reconstruction(tmp)
    out.mkdir(parents=True, exist_ok=True)
    pycolmap.triangulate_points(reconstruction, db, images, out)


def orbit_frames(
    center: np.ndarray,
    radius: float,
    *,
    elevations: tuple[float, ...] = (15, 35, 55),
    per_ring: int = 32,
    w: int = 1080,
    h: int = 1440,
    hfov_deg: float = 30.0,
    fill: float = 0.8,
) -> list[dict]:
    """Phone-like rings around a z-up object; azimuth 0 looks at its front (from -y)."""
    fx = w / 2 / math.tan(math.radians(hfov_deg) / 2)
    half_fov = min(math.atan(w / 2 / fx), math.atan(h / 2 / fx))
    dist = radius / math.sin(fill * half_fov)
    frames = []
    for ring, elev in enumerate(np.radians(elevations)):
        for k in range(per_ring):
            az = 2 * math.pi * (k + ring / len(elevations)) / per_ring
            d = np.array(
                [math.sin(az) * math.cos(elev), -math.cos(az) * math.cos(elev), math.sin(elev)]
            )
            c2w = look_at(center + dist * d, center, np.array([0.0, 0.0, 1.0]))
            frames.append(
                {
                    "name": f"{len(frames) + 1:04d}",
                    "w": w,
                    "h": h,
                    "fx": fx,
                    "fy": fx,
                    "cx": w / 2,
                    "cy": h / 2,
                    "c2w": c2w.tolist(),
                }
            )
    return frames


def heldout_names(names: list[str], every: int) -> list[str]:
    """Every EVERY-th of NAMES in sorted order, starting mid-stride."""
    return [n for i, n in enumerate(sorted(names)) if i % every == every // 2]


def select_views(frames: list[dict], center: np.ndarray, n: int) -> list[str]:
    """N frames nearest to equal azimuth steps from the first frame, counter-clockwise seen from
    above, at the median elevation; with 4 that is front, left, back, right."""
    c2w = np.array([f["c2w"] for f in frames])
    up = -c2w[:, :3, 1].mean(0)
    up /= np.linalg.norm(up)
    d = c2w[:, :3, 3] - center
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    elev = np.degrees(np.arcsin(np.clip(d @ up, -1, 1)))
    flat = d - np.outer(d @ up, up)
    e0 = flat[0] / np.linalg.norm(flat[0])
    e1 = np.cross(up, e0)
    az = np.degrees(np.arctan2(flat @ e1, flat @ e0)) % 360
    picks: list[str] = []
    for k in range(n):
        diff = np.abs((az - 360 * k / n + 180) % 360 - 180)
        cost = diff + np.abs(elev - np.median(elev))
        cost[[i for i, f in enumerate(frames) if f["name"] in picks]] = np.inf
        picks.append(frames[int(np.argmin(cost))]["name"])
    return picks


def write_scene(out: Path, scene: dict, train: list[dict], center: np.ndarray) -> None:
    (out / "reference" / "scene.json").write_text(json.dumps(scene, indent=1))
    (out / "input" / "cameras.json").write_text(json.dumps({"frames": train}, indent=1))
    views = {str(n): select_views(train, center, n) for n in VIEW_BUDGETS}
    (out / "input" / "views.json").write_text(json.dumps(views, indent=1))


# --- Scene preparation ----------------------------------------------------------------------------


def prepare_synthetic(
    asset: Path,
    out: Path,
    height_mm: float,
    *,
    per_ring: int = 32,
    width: int = 1080,
    height: int = 1440,
    hfov: float = 30.0,
    holdout_every: int = 8,
    hdri: Path | None = None,
    turntable: bool = False,
) -> None:
    """Normalize ASSET to HEIGHT_MM and render a synthetic scene into OUT.

    Unlit, the training frames show the base colour as stored. With HDRI they show the asset's
    materials lit by it, with shadows on the ground, and TURNTABLE turns the light with the camera
    as if the object spun under fixed lamps. Held-out frames stay unlit either way, so the image
    metrics score base colour; the lit held-out frames go to reference/heldout_lit for viewing.
    An asset without texture, such as a sculpt made for printing, is painted procedurally.
    """
    from PIL import Image

    ref, inp = out / "reference", out / "input"
    for d in (ref / "heldout", inp / "images", inp / "masks"):
        d.mkdir(parents=True, exist_ok=True)
    gt = ref / "gt_mesh.glb"
    run_blender("normalize", asset, gt, ref / "gt_mesh.npz", "--height-mm", height_mm)
    verts = np.load(ref / "gt_mesh.npz")["vertices"]
    lo, hi = verts.min(0), verts.max(0)
    center = (lo + hi) / 2
    frames = orbit_frames(
        center,
        float(np.linalg.norm(hi - lo)) / 2,
        per_ring=per_ring,
        w=width,
        h=height,
        hfov_deg=hfov,
    )
    if turntable:
        for f in frames:
            x, y = np.asarray(f["c2w"])[:2, 3] - center[:2]
            f["light_z_deg"] = math.degrees(math.atan2(x, -y))  # the camera's azimuth
    held = heldout_names([f["name"] for f in frames], holdout_every)
    train = [f for f in frames if f["name"] not in held]
    if hdri is not None:
        (ref / "heldout_lit").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        objects, scenes = Path(tmp) / "objects", Path(tmp) / "scenes"
        render(gt, frames, objects, paint=True)
        render(gt, train if hdri is None else frames, scenes, plane=True, hdri=hdri, paint=True)
        for f in frames:
            name = f["name"] + ".png"
            if f["name"] in held:
                shutil.move(objects / name, ref / "heldout" / name)
                if hdri is not None:
                    shutil.move(scenes / name, ref / "heldout_lit" / name)
                continue
            if hdri is None:
                shutil.move(objects / name, inp / "masks" / name)
            else:  # the masked photo shows the lit colours, never the stored base colour
                alpha = np.array(Image.open(objects / name))[..., 3:]
                lit = np.array(Image.open(scenes / name).convert("RGB")) * (alpha > 0)
                Image.fromarray(np.concatenate([lit, alpha], -1)).save(inp / "masks" / name)
            shutil.move(scenes / name, inp / "images" / name)
    licence = asset.parent / "LICENSE.txt"
    if licence.exists():
        shutil.copy(licence, out / "LICENSE.txt")
    scene = {
        "tier": "synthetic",
        "units": "mm",
        "source": str(asset),
        "height_mm": height_mm,
        "heldout": held,
        "frames": frames,
    }
    if hdri is not None:
        scene["lighting"] = {"hdri": hdri.name, "turntable": turntable}
    write_scene(out, scene, train, center)


def nerf_frames(dataset: Path, split: str) -> list[tuple[dict, Path]]:
    """Cameras of a NeRF-synthetic split in scene units, each with its RGBA frame."""
    from PIL import Image

    meta = json.loads((dataset / f"transforms_{split}.json").read_text())
    frames = []
    for i, f in enumerate(meta["frames"]):
        png = dataset / (f["file_path"] + ".png")
        w, h = Image.open(png).size
        fx = w / 2 / math.tan(meta["camera_angle_x"] / 2)
        # Blender camera axes (y up, looking down -z) to OpenCV.
        c2w = np.array(f["transform_matrix"]) @ np.diag([1.0, -1.0, -1.0, 1.0])
        cam = {"name": f"{split}_{i:03d}", "w": w, "h": h, "fx": fx, "fy": fx}
        frames.append(({**cam, "cx": w / 2, "cy": h / 2, "c2w": c2w.tolist()}, png))
    return frames


def prepare_nerf(
    dataset: Path, blend: Path, out: Path, mm_per_unit: float, holdout_every: int
) -> None:
    """Build a scene from a NeRF-synthetic DATASET (transforms_train.json, transforms_test.json
    and their RGBA frames) and the BLEND they were rendered from.

    Training frames are the train split over white, held-out frames every HOLDOUT_EVERY-th test
    frame, both lit as rendered. The ground truth is what the blend's camera renders, less the
    faces no training camera has in view (light panels), scaled by MM_PER_UNIT and placed like a
    synthetic scene's: base on z = 0, centred in x and y.
    """
    from PIL import Image

    ref, inp = out / "reference", out / "input"
    for d in (ref / "heldout", inp / "images", inp / "masks"):
        d.mkdir(parents=True, exist_ok=True)
    train = nerf_frames(dataset, "train")
    held = nerf_frames(dataset, "test")[holdout_every // 2 :: holdout_every]
    with tempfile.TemporaryDirectory() as tmp:
        verts, faces = load_triangles(blend, Path(tmp))
    seen = np.zeros(len(verts), bool)
    for f, _ in train:
        uv, depth = project(verts, f)
        seen |= (depth > 0) & (uv >= 0).all(1) & (uv < [f["w"], f["h"]]).all(1)
    used, faces = np.unique(faces[seen[faces].any(1)], return_inverse=True)
    verts, faces = verts[used], faces.reshape(-1, 3)
    lo, hi = verts.min(0), verts.max(0)
    m = similarity(mm_per_unit, np.eye(3), -mm_per_unit * np.append((lo + hi)[:2] / 2, lo[2]))
    verts = apply(m, verts)
    np.savez(ref / "gt_mesh.npz", vertices=verts, faces=faces)
    for f, png in train:
        rgba = np.array(Image.open(png).convert("RGBA"))
        alpha = rgba[..., 3:] / 255.0
        white = rgba[..., :3] * alpha + 255.0 * (1 - alpha)
        Image.fromarray(white.round().astype(np.uint8)).save(inp / "images" / f"{f['name']}.png")
        rgba[..., :3] *= rgba[..., 3:] > 0
        Image.fromarray(rgba).save(inp / "masks" / f"{f['name']}.png")
    for f, png in held:
        shutil.copy(png, ref / "heldout" / f"{f['name']}.png")
    if (dataset / "README.txt").exists():  # the dataset's licences
        shutil.copy(dataset / "README.txt", out / "LICENSE.txt")
    train_frames = [move_camera(f, m) for f, _ in train]
    scene = {
        "tier": "synthetic",
        "units": "mm",
        "source": str(dataset),
        "mm_per_unit": mm_per_unit,
        "heldout": [f["name"] for f, _ in held],
        "frames": train_frames + [move_camera(f, m) for f, _ in held],
    }
    write_scene(out, scene, train_frames, (verts.min(0) + verts.max(0)) / 2)


def scene_name(slug: str, hdri: Path | None, turntable: bool) -> str:
    """SLUG, suffixed with the lighting of a lit scene."""
    if hdri is None:
        return slug
    return f"{slug}-{hdri.stem.removesuffix('_2k')}" + ("-turntable" if turntable else "")


def polyhaven(url: str) -> bytes:
    """GET from Poly Haven, whose API asks clients to identify themselves."""
    req = urllib.request.Request(url, headers={"User-Agent": "mini-mesh-benchmark"})
    with urllib.request.urlopen(req) as r:
        return r.read()


def fetch_hdri(name: str) -> Path:
    """NAME if it is a file, else the Poly Haven HDRI of that slug at 2k, cached."""
    if Path(name).is_file():
        return Path(name)
    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "mini-mesh" / "hdri"
    path = cache / f"{name}_2k.hdr"
    if not path.exists():
        files = json.loads(polyhaven(f"https://api.polyhaven.com/files/{name}"))
        cache.mkdir(parents=True, exist_ok=True)
        path.write_bytes(polyhaven(files["hdri"]["2k"]["hdr"]["url"]))
    return path


def fetch_polyhaven_model(slug: str, out: Path) -> Path:
    """The Poly Haven model SLUG as glTF with 2k textures in OUT, with its licence (CC0)."""
    gltf = json.loads(polyhaven(f"https://api.polyhaven.com/files/{slug}"))["gltf"]["2k"]["gltf"]
    path = out / Path(gltf["url"]).name
    if not path.exists():
        for rel, f in gltf.get("include", {}).items():
            (out / rel).parent.mkdir(parents=True, exist_ok=True)
            (out / rel).write_bytes(polyhaven(f["url"]))
        path.write_bytes(polyhaven(gltf["url"]))
    info = json.loads(polyhaven(f"https://api.polyhaven.com/info/{slug}"))
    (out / "LICENSE.txt").write_text(
        f"{info['name']} by {', '.join(info['authors'])}\nCC0 1.0\nhttps://polyhaven.com/a/{slug}\n"
    )
    return path


def build_assets(table: Path, root: Path, **render_opts) -> None:
    """Fetch every asset in TABLE from Objaverse with its licence, then render its scene.

    Rows without an Objaverse path need a manual Sketchfab download into
    ROOT/assets/<slug>/model.glb; they are rendered once that file exists.
    """
    with table.open(newline="") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    for row in rows:
        asset_dir = root / "assets" / row["slug"]
        glb = asset_dir / "model.glb"
        if not glb.exists():
            if not row["objaverse_path"]:
                print(f"skip {row['slug']}: download {row['sketchfab_url']} to {glb}")
                continue
            asset_dir.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(OBJAVERSE_URL + row["objaverse_path"], glb)
        licence = asset_dir / "LICENSE.txt"
        if not licence.exists():
            licence.write_text(
                f"{row['name']} by {row['author']}\n{row['license']}\n{row['sketchfab_url']}\n"
            )
        lit = render_opts.get("hdri"), render_opts.get("turntable", False)
        scene = root / "scenes" / scene_name(row["slug"], *lit)
        if not (scene / "reference" / "scene.json").exists():
            print(f"rendering {scene.name}")
            prepare_synthetic(glb, scene, float(row["height_mm"]), **render_opts)


def colmap_intrinsics(cam) -> tuple[np.ndarray, np.ndarray]:
    """K and OpenCV distortion coefficients of a pycolmap camera."""
    model = getattr(cam, "model_name", None) or cam.model.name
    p = list(cam.params)
    if model in {"SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL"}:
        f, cx, cy, *k = p
        fx = fy = f
        dist = (k + [0.0, 0.0])[:2] + [0.0, 0.0]
    elif model in {"PINHOLE", "OPENCV", "FULL_OPENCV"}:
        fx, fy, cx, cy, *dist = p
    else:
        raise SystemExit(f"unsupported COLMAP camera model {model}")
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
    return K, np.array(dist or [0.0, 0.0, 0.0, 0.0])


def prepare_real(args: argparse.Namespace) -> None:
    import cv2
    import open3d as o3d
    import pycolmap
    from PIL import Image

    cap: Path = args.capture
    rec = pycolmap.Reconstruction(str(cap / "sparse"))
    images = sorted(rec.images.values(), key=lambda im: im.name)
    img_dir = next(
        d for d in (cap / "images_orig", cap / "images") if (d / images[0].name).exists()
    )
    out: Path = args.out
    ref, inp = out / "reference", out / "input"
    for d in (ref / "heldout", inp / "images", inp / "masks"):
        d.mkdir(parents=True, exist_ok=True)
    held = heldout_names([Path(im.name).stem for im in images], args.holdout_every)
    frames, masks = [], {}
    for im in images:
        name = Path(im.name).stem
        cam = rec.cameras[im.camera_id]
        K, dist = colmap_intrinsics(cam)
        rgba = np.array(Image.open(img_dir / im.name).convert("RGBA"))
        mask_file = cap / "masks" / f"{name}.png"
        if mask_file.exists():
            rgba[..., 3] = np.array(Image.open(mask_file).convert("RGBA"))[..., 3]
        elif rgba[..., 3].min() == 255:
            raise SystemExit(f"no mask for {im.name}: real scenes need masks/ or RGBA images")
        # cv2 puts pixel centres on integers, COLMAP on +0.5; undistort in cv2's frame.
        K_cv = K - np.array([[0, 0, 0.5], [0, 0, 0.5], [0, 0, 0]])
        rgba = cv2.undistort(rgba, K_cv, dist)
        f = math.ceil(max(rgba.shape[:2]) / args.max_side)
        h, w = rgba.shape[0] // f, rgba.shape[1] // f
        rgba = cv2.resize(rgba[: h * f, : w * f], (w, h), interpolation=cv2.INTER_AREA)
        cfw = im.cam_from_world() if callable(im.cam_from_world) else im.cam_from_world
        w2c = np.eye(4)
        w2c[:3] = cfw.matrix()
        frames.append(
            {
                "name": name,
                "w": w,
                "h": h,
                "fx": K[0, 0] / f,
                "fy": K[1, 1] / f,
                "cx": K[0, 2] / f,
                "cy": K[1, 2] / f,
                "c2w": np.linalg.inv(w2c).tolist(),
            }
        )
        masks[name] = rgba[..., 3] > 127
        if name in held:
            Image.fromarray(rgba).save(ref / "heldout" / f"{name}.png")
            continue
        # sdfstudio drops alpha unless given a background colour, so masked photos are black
        # outside the object, like the pipeline's own rembg output.
        masked = rgba.copy()
        masked[..., :3] = np.round(rgba[..., :3] * (rgba[..., 3:] / 255.0)).astype(np.uint8)
        Image.fromarray(masked).save(inp / "masks" / f"{name}.png")
        Image.fromarray(rgba[..., :3]).save(inp / "images" / f"{name}.png")
    points = np.array([p.xyz for p in rec.points3D.values()])
    points = points[object_points(points, frames, masks)]
    scene: dict = {"tier": "real", "units": "colmap", "source": str(cap), "heldout": held}
    if args.gt_mesh:
        to_scene, gt, residual_mm = place_ground_truth(
            args.gt_mesh, points, frames, masks, args.height_mm
        )
        np.savez(ref / "gt_mesh.npz", vertices=gt[0], faces=gt[1])
        points = apply(to_scene, points)
        frames = [move_camera(f, to_scene) for f in frames]
        iou = silhouette_iou(sample_surface(*gt, 200_000)[0], frames, masks)
        scene.update(
            units="mm",
            height_mm=args.height_mm,
            gt_mesh=str(args.gt_mesh),
            gt_residual_mm=residual_mm,
            gt_mask_iou=iou,
        )
        # A low residual alone does not show success: scaled ICP can shrink a few stray SfM
        # points onto any patch of the GT. The silhouettes test the whole registration.
        print(
            f"GT registered to the SfM points: median residual {residual_mm:.3f} mm, "
            f"mean silhouette IoU with the masks {iou:.2f}"
        )
    o3d.io.write_point_cloud(
        str(ref / "points.ply"), o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    )
    scene["frames"] = frames
    train = [f for f in frames if f["name"] not in held]
    write_scene(out, scene, train, points.mean(0))


def project(points: np.ndarray, frame: dict) -> tuple[np.ndarray, np.ndarray]:
    """Pixel coordinates (COLMAP convention) and depths of world POINTS in FRAME."""
    w2c = np.linalg.inv(np.array(frame["c2w"]))
    x = points @ w2c[:3, :3].T + w2c[:3, 3]
    uv = x[:, :2] / x[:, 2:] * [frame["fx"], frame["fy"]] + [frame["cx"], frame["cy"]]
    return uv, x[:, 2]


def object_points(
    points: np.ndarray, frames: list[dict], masks: dict[str, np.ndarray]
) -> np.ndarray:
    """Visual-hull test: inside the mask in >= 90% of at least 3 views that see the point."""
    inside, seen = np.zeros(len(points)), np.zeros(len(points))
    for f in frames:
        uv, z = project(points, f)
        u, v = np.floor(uv).astype(int).T
        ok = (z > 0) & (u >= 0) & (u < f["w"]) & (v >= 0) & (v < f["h"])
        seen += ok
        inside[ok] += masks[f["name"]][v[ok], u[ok]]
    return (seen >= 3) & (inside >= 0.9 * seen)


def silhouette_iou(
    points: np.ndarray, frames: list[dict], masks: dict[str, np.ndarray], step: int = 8
) -> float:
    """Mean IoU over FRAMES between the silhouette of POINTS (dense surface samples) and the
    masks, on a grid STEP pixels coarse."""
    import cv2

    ious = []
    for f in frames:
        m = masks[f["name"]][step // 2 :: step, step // 2 :: step]
        uv, z = project(points, f)
        u, v = np.floor(uv[z > 0] / step).astype(int).T
        ok = (u >= 0) & (u < m.shape[1]) & (v >= 0) & (v < m.shape[0])
        sil = np.zeros(m.shape, np.uint8)
        sil[v[ok], u[ok]] = 1
        sil = cv2.morphologyEx(sil, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0
        ious.append((sil & m).sum() / max((sil | m).sum(), 1))
    return float(np.mean(ious))


def check_registration(
    points: np.ndarray, frames: list[dict], masks: dict[str, np.ndarray]
) -> float:
    """Mean silhouette IoU of a registered prediction's surface samples POINTS with the held-out
    MASKS of FRAMES. Exits below MIN_ALIGNED_SILHOUETTE_IOU: scaled ICP can lock onto a patch of a
    prediction that carries extra geometry and still report a small residual, so only the
    silhouettes show a failed registration (or a mesh that is mostly not the object)."""
    iou = silhouette_iou(points, frames, masks)
    if iou < MIN_ALIGNED_SILHOUETTE_IOU:
        raise SystemExit(
            f"registration failed: held-out silhouette IoU {iou:.2f} < "
            f"{MIN_ALIGNED_SILHOUETTE_IOU}; no metrics written"
        )
    return iou


def refine_by_silhouettes(
    m: np.ndarray, points: np.ndarray, frames: list[dict], masks: dict[str, np.ndarray]
) -> np.ndarray:
    """The similarity M, which places surface samples POINTS among FRAMES, adjusted to maximise
    their mean silhouette IoU with the masks: Nelder-Mead over a rotation, a translation and a log
    scale about the placed samples' centroid, on about 40 of the frames."""
    from scipy.optimize import minimize
    from scipy.spatial.transform import Rotation

    fit = frames[:: max(1, len(frames) // 40)]
    placed = apply(m, points)
    c = placed.mean(0)
    r = np.sqrt(((placed - c) ** 2).sum(1).mean())

    def delta(x: np.ndarray) -> np.ndarray:  # x: rotation vector, shift in RMS radii, log scale
        rot = np.exp(x[6]) * Rotation.from_rotvec(x[:3]).as_matrix()
        return similarity(1.0, rot, c + r * x[3:6] - rot @ c)

    x0 = np.zeros(7)
    res = minimize(
        lambda x: -silhouette_iou(apply(delta(x), placed), fit, masks, step=4),
        x0,
        method="Nelder-Mead",
        options={
            "initial_simplex": np.vstack([x0, np.diag([0.03] * 3 + [0.02] * 4)]),
            "xatol": 1e-4,
            "fatol": 1e-5,
            "maxfev": 600,
        },
    )
    return delta(res.x) @ m


def place_ground_truth(
    mesh: Path,
    points: np.ndarray,
    frames: list[dict],
    masks: dict[str, np.ndarray],
    height_mm: float,
) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray], float]:
    """Register the ground-truth MESH to a capture's object SfM POINTS, refine the fit on the
    frames' MASKS, and pick the scene frame of the synthetic tier: the GT axis nearest the
    cameras' mean up becomes z, the base sits on z=0 centred on the z axis, and the height becomes
    HEIGHT_MM. Returns the similarity from capture to scene coordinates, the GT triangles in scene
    coordinates, and the median distance of the SfM points to the GT in mm."""
    from scipy.spatial import cKDTree

    with tempfile.TemporaryDirectory() as tmp:
        verts, faces = load_triangles(mesh, Path(tmp))
    gt_pts, _ = sample_surface(verts, faces, 200_000, seed=4)
    cam_up = -np.mean([np.array(f["c2w"])[:3, 1] for f in frames], axis=0)
    # ICP moves REF onto PRED, so the partial SfM cloud goes onto the complete GT surface. Phones
    # orbit an object upright, so the cameras' mean up lands on one of the GT's signed axes and
    # only the turn about it is open; unconstrained, partial coverage can fit the GT far off
    # upright.
    to_capture, _ = register(points, gt_pts, upright_rotations(cam_up))
    # Noisy or unevenly spread SfM points can leave that fit degrees and percent off; the masks
    # pin the whole outline from every side. The samples are random, so a prefix is a subsample.
    to_capture = refine_by_silhouettes(to_capture, gt_pts[:40_000], frames, masks)
    residual = np.median(cKDTree(apply(to_capture, gt_pts)).query(points)[0])
    to_gt = np.linalg.inv(to_capture)
    up = cam_up @ to_gt[:3, :3].T
    up /= np.linalg.norm(up)
    axis = int(np.argmax(np.abs(up)))
    if abs(up[axis]) < math.cos(math.radians(30)):
        raise SystemExit(f"{mesh}: no GT axis within 30 degrees of the cameras' mean up")
    z = np.sign(up[axis]) * np.eye(3)[axis]
    x = np.eye(3)[(axis + 1) % 3]
    rot = np.stack([x, np.cross(z, x), z])
    v = verts @ rot.T
    lo, hi = v.min(0), v.max(0)
    k = height_mm / (hi[2] - lo[2])
    gt_to_scene = similarity(k, rot, -k * np.array([(lo + hi)[0] / 2, (lo + hi)[1] / 2, lo[2]]))
    to_scene = gt_to_scene @ to_gt
    scale = float(np.cbrt(np.linalg.det(to_scene[:3, :3])))
    return to_scene, (apply(gt_to_scene, verts), faces), residual * scale


def move_camera(frame: dict, m: np.ndarray) -> dict:
    """FRAME with its pose moved by the similarity M; intrinsics stay."""
    c2w = np.array(frame["c2w"])
    moved = np.eye(4)
    moved[:3, :3] = m[:3, :3] @ c2w[:3, :3] / np.cbrt(np.linalg.det(m[:3, :3]))
    moved[:3, 3] = apply(m, c2w[:3, 3])
    return {**frame, "c2w": moved.tolist()}


# --- Alignment ------------------------------------------------------------------------------------


def sample_surface(
    verts: np.ndarray, faces: np.ndarray, n: int, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """N area-weighted uniform samples on a triangle mesh, and each sample's unit face normal."""
    rng = np.random.default_rng(seed)
    tri = verts[faces]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = np.linalg.norm(cross, axis=1)
    idx = rng.choice(len(faces), n, p=area / area.sum())
    a, b = rng.random((2, n, 1))
    flip = a + b > 1
    a, b = np.where(flip, 1 - a, a), np.where(flip, 1 - b, b)
    t = tri[idx]
    pts = t[:, 0] + a * (t[:, 1] - t[:, 0]) + b * (t[:, 2] - t[:, 0])
    return pts, cross[idx] / area[idx, None]


def candidate_rotations() -> list[np.ndarray]:
    """The 24 axis-aligned rotations, each also turned 30 and 60 degrees about z: no orientation is
    further than about 30 degrees from a candidate."""
    cube = []
    for perm in ([0, 1, 2], [1, 2, 0], [2, 0, 1], [0, 2, 1], [2, 1, 0], [1, 0, 2]):
        for signs in np.array(np.meshgrid([1, -1], [1, -1], [1, -1])).T.reshape(-1, 3):
            r = np.eye(3)[perm] * signs[:, None]
            if np.linalg.det(r) > 0:
                cube.append(r)
    out = []
    for deg in (0, 30, 60):
        c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
        rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        out += [rz @ r for r in cube]
    return out


def upright_rotations(up: np.ndarray) -> list[np.ndarray]:
    """Rotations taking the direction UP onto one of the six signed axes, each at 12 turns of 30
    degrees about that axis."""

    def frame(z: np.ndarray) -> np.ndarray:  # right-handed, columns x, y, z
        x = np.cross(z, [1.0, 0.0, 0.0] if abs(z[0]) < 0.9 else [0.0, 1.0, 0.0])
        x /= np.linalg.norm(x)
        return np.stack([x, np.cross(z, x), z], axis=1)

    c = frame(up / np.linalg.norm(up))
    out = []
    for z in np.vstack([np.eye(3), -np.eye(3)]):
        g = frame(z)
        for deg in range(0, 360, 30):
            co, si = math.cos(math.radians(deg)), math.sin(math.radians(deg))
            rz = np.array([[co, -si, 0], [si, co, 0], [0, 0, 1]])
            out.append(g @ rz @ c.T)
    return out


def similarity(scale: float, rot: np.ndarray, trans: np.ndarray) -> np.ndarray:
    m = np.eye(4)
    m[:3, :3] = scale * rot
    m[:3, 3] = trans
    return m


def apply(m: np.ndarray, pts: np.ndarray) -> np.ndarray:
    return pts @ m[:3, :3].T + m[:3, 3]


def register(
    ref: np.ndarray, pred: np.ndarray, rotations: list[np.ndarray] | None = None
) -> tuple[np.ndarray, float]:
    """Similarity transform taking PRED points onto REF points, and the median distance of REF
    points to the aligned PRED cloud in REF units.

    ICP moves REF onto PRED, so extra geometry in PRED (floaters, table) attracts no
    correspondences. Starts are the 72 candidate rotations about the centroids with RMS-radius
    scale, plus the identity for methods that already output in the reference frame; ROTATIONS
    (taking REF directions to PRED ones) replaces both when the caller knows more. Each start
    gets rigid ICP at its own scale and, separately, scaled ICP; the best five get scaled ICP at
    tighter distances. Scaled ICP fixes a start scale that extra geometry threw off, but at wide
    distances it can also shrink toward parts the prediction lacks (a missing polearm), which the
    rigid branch avoids. Each stage keeps the pose with the lowest symmetric truncated Chamfer
    distance seen, its start included, and that distance also picks the winner.
    """
    import open3d as o3d
    from scipy.spatial import cKDTree

    reg = o3d.pipelines.registration
    rng = np.random.default_rng(0)

    def cloud(p: np.ndarray, n: int) -> o3d.geometry.PointCloud:
        p = p[rng.choice(len(p), min(n, len(p)), replace=False)]
        return o3d.geometry.PointCloud(o3d.utility.Vector3dVector(p))

    src, dst = cloud(ref, 4000), cloud(pred, 40000)
    src_pts, dst_pts = np.asarray(src.points), np.asarray(dst.points)
    dst_tree = cKDTree(dst_pts)
    cs, cd = src_pts.mean(0), dst_pts.mean(0)
    rs = np.sqrt(((src_pts - cs) ** 2).sum(1).mean())
    rd = np.sqrt(((dst_pts - cd) ** 2).sum(1).mean())
    rigid = reg.TransformationEstimationPointToPoint(with_scaling=False)
    scaled = reg.TransformationEstimationPointToPoint(with_scaling=True)
    crit = reg.ICPConvergenceCriteria(max_iteration=30)

    def score(m: np.ndarray) -> float:
        # Scaled ICP can shrink REF onto one patch of PRED, and when PRED has much surface that
        # REF does not cover (hidden interiors), the truncated Chamfer of that collapse beats the
        # true pose. A REF shrunk to a quarter of its RMS-radius scale is never the answer.
        if np.cbrt(np.linalg.det(m[:3, :3])) < 0.25 * rd / rs:
            return math.inf
        moved = apply(m, src_pts)
        cap = 0.1 * rd
        d1 = np.minimum(dst_tree.query(moved)[0], cap).mean()
        d2 = np.minimum(cKDTree(moved).query(dst_pts)[0], cap).mean()
        return float(d1 + d2)

    def refine(m: np.ndarray, fractions: tuple[float, ...], est) -> tuple[np.ndarray, float]:
        best = (m, score(m))
        for frac in fractions:
            m = reg.registration_icp(src, dst, frac * rd, m, est, crit).transformation
            if not np.isfinite(m).all():  # scaled ICP on a single correspondence: a dead start
                break
            if (s := score(m)) < best[1]:
                best = (m, s)
        return best

    starts = [np.eye(4)] if rotations is None else []
    rots = candidate_rotations() if rotations is None else rotations
    starts += [similarity(rd / rs, r, cd - rd / rs * r @ cs) for r in rots]
    coarse = sorted(
        (refine(m, (0.5, 0.2), est) for m in starts for est in (rigid, scaled)), key=lambda t: t[1]
    )
    m = min((refine(m, (0.1, 0.03, 0.01), scaled) for m, _ in coarse[:5]), key=lambda t: t[1])[0]
    to_ref = np.linalg.inv(m)
    residual = np.median(cKDTree(apply(to_ref, pred)).query(ref)[0])
    return to_ref, float(residual)


# --- Metrics --------------------------------------------------------------------------------------


def surface_distance(verts: np.ndarray, faces: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Unsigned distance of PTS to the triangle mesh."""
    import open3d as o3d

    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(
        o3d.core.Tensor(verts.astype(np.float32)), o3d.core.Tensor(faces.astype(np.uint32))
    )
    return scene.compute_distance(o3d.core.Tensor(pts.astype(np.float32))).numpy()


def smooth_normals(pts: np.ndarray, normals: np.ndarray, radius: float, k: int = 16) -> np.ndarray:
    """Mean unit normal of each sample's K nearest samples within RADIUS, each flipped to agree with
    the sample's own: surface orientation at the scale of RADIUS, blind to the faceting of single
    triangles that smooth shading hides, and to inconsistent face orientation."""
    from scipy.spatial import cKDTree

    _, idx = cKDTree(pts).query(pts, k=k, distance_upper_bound=radius)
    valid = idx < len(pts)
    nb = normals[np.where(valid, idx, 0)] * valid[..., None]
    nb *= np.sign((nb * normals[:, None]).sum(-1, keepdims=True))
    mean = nb.sum(1)
    return mean / np.linalg.norm(mean, axis=1, keepdims=True)


def visible_samples(
    verts: np.ndarray, faces: np.ndarray, pts: np.ndarray, frames: list[dict], floor_z: float
) -> np.ndarray:
    """Which of PTS, samples on the mesh VERTS/FACES, some camera in FRAMES sees: inside its
    image, with neither the mesh itself nor the table at FLOOR_Z in front of them."""
    import open3d as o3d

    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(
        o3d.core.Tensor(verts.astype(np.float32)), o3d.core.Tensor(faces.astype(np.uint32))
    )
    r, z = 1e6, floor_z - VISIBLE_TOL_MM
    table = np.array([[-r, -r, z], [r, -r, z], [r, r, z], [-r, r, z]], np.float32)
    scene.add_triangles(
        o3d.core.Tensor(table), o3d.core.Tensor(np.array([[0, 1, 2], [0, 2, 3]], np.uint32))
    )
    seen = np.zeros(len(pts), bool)
    for f in frames:
        uv, depth = project(pts, f)
        inside = (depth > 0) & (uv >= 0).all(1) & (uv < [f["w"], f["h"]]).all(1)
        idx = np.flatnonzero(inside & ~seen)
        eye = np.array(f["c2w"])[:3, 3]
        ray = pts[idx] - eye
        dist = np.linalg.norm(ray, axis=1)
        rays = np.hstack([np.broadcast_to(eye, ray.shape), ray / dist[:, None]])
        hit = scene.cast_rays(o3d.core.Tensor(rays.astype(np.float32)))["t_hit"].numpy()
        seen[idx[hit >= dist - VISIBLE_TOL_MM]] = True
    return seen


def fscore(acc: np.ndarray, comp: np.ndarray, tau: float) -> float:
    """Harmonic mean of the shares of ACC (prediction to GT) and COMP (GT to prediction) below
    TAU."""
    p, r = (acc < tau).mean(), (comp < tau).mean()
    return float(2 * p * r / (p + r)) if p + r else 0.0


def geometry_metrics(
    gt: tuple[np.ndarray, np.ndarray],
    pred: tuple[np.ndarray, np.ndarray],
    frames: list[dict] | None = None,
    n: int = 200_000,
) -> dict:
    """Accuracy (prediction to GT), completeness (GT to prediction), Chamfer and F-scores, in the
    GT's units (mm), plus normal consistency: the mean |cos| between each sample's normal and that
    of the nearest sample on the other surface, both directions, with normals averaged over
    NORMAL_RADIUS_MM, and the share off by more than 30 degrees. Bumps, dents and misplaced fine
    detail too shallow to move the F-scores still tilt the normals. Given the training FRAMES,
    the F-scores are repeated over the samples those cameras see on each surface (`_visible`),
    with the table under the GT base as an occluder."""
    from scipy.spatial import cKDTree

    pred_pts, pred_n = sample_surface(*pred, n, seed=1)
    gt_pts, gt_n = sample_surface(*gt, n, seed=2)
    acc = surface_distance(*gt, pred_pts)
    comp = surface_distance(*pred, gt_pts)
    pred_n = smooth_normals(pred_pts, pred_n, NORMAL_RADIUS_MM)
    gt_n = smooth_normals(gt_pts, gt_n, NORMAL_RADIUS_MM)
    to_gt = cKDTree(gt_pts).query(pred_pts)[1]
    to_pred = cKDTree(pred_pts).query(gt_pts)[1]
    cos = np.abs(np.concatenate([(pred_n * gt_n[to_gt]).sum(1), (gt_n * pred_n[to_pred]).sum(1)]))
    out = {
        "accuracy_mm": float(acc.mean()),
        "completeness_mm": float(comp.mean()),
        "chamfer_mm": float((acc.mean() + comp.mean()) / 2),
        "accuracy_p90_mm": float(np.percentile(acc, 90)),
        "completeness_p90_mm": float(np.percentile(comp, 90)),
        "normal_consistency": float(cos.mean()),
        "normal_off_30deg": float((cos < np.cos(np.radians(30))).mean()),
    }
    for tau in FSCORE_MM:
        out[f"fscore_{tau}mm"] = fscore(acc, comp, tau)
    if frames is not None:
        floor = float(gt[0][:, 2].min())
        pred_seen = visible_samples(*pred, pred_pts, frames, floor)
        gt_seen = visible_samples(*gt, gt_pts, frames, floor)
        for tau in FSCORE_MM:
            out[f"fscore_{tau}mm_visible"] = fscore(acc[pred_seen], comp[gt_seen], tau)
    return out


# --- Relief ---------------------------------------------------------------------------------------


def smooth_shading_mesh(verts: np.ndarray, faces: np.ndarray) -> tuple:
    """A ray-cast scene of the mesh with vertex normals as a viewer shades them: vertices merged by
    position, so that seams of a UV atlas add no edges."""
    import open3d as o3d
    import trimesh

    mesh = trimesh.Trimesh(verts, faces, process=False)
    mesh.merge_vertices(merge_tex=True, merge_norm=True)
    scene = o3d.t.geometry.RaycastingScene()
    # Plain arrays: Open3D 0.19 refuses trimesh's array subclass here.
    scene.add_triangles(np.asarray(mesh.vertices, np.float32), np.asarray(mesh.faces, np.uint32))
    return scene, np.asarray(mesh.faces), np.asarray(mesh.vertex_normals, np.float32)


def normal_map(mesh: tuple, camera: dict, size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Smooth normals in camera space and ray depth (inf off the mesh) of MESH, a
    smooth_shading_mesh, at CAMERA with SIZE (height, width)."""
    import open3d as o3d

    c2w = np.array(camera["c2w"])
    u, v = np.meshgrid(np.arange(size[1]) + 0.5, np.arange(size[0]) + 0.5)
    ray = [(u - camera["cx"]) / camera["fx"], (v - camera["cy"]) / camera["fy"], np.ones_like(u)]
    d = np.stack(ray, -1) @ c2w[:3, :3].T
    rays = np.concatenate([np.broadcast_to(c2w[:3, 3], d.shape), d], -1).astype(np.float32)
    hit = mesh[0].cast_rays(o3d.core.Tensor(rays))
    depth = hit["t_hit"].numpy()
    ok = np.isfinite(depth)
    f = mesh[1][np.where(ok, hit["primitive_ids"].numpy(), 0).astype(np.int64)]
    b = hit["primitive_uvs"].numpy()
    n = (mesh[2][f] * np.dstack([1 - b.sum(-1), b])[..., None]).sum(-2)
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)
    n = n @ c2w[:3, :3]
    n *= np.where(n[..., 2:] > 0, -1, 1)
    n[~ok] = 0
    return n, np.where(ok, depth, np.inf)


def relief_of(normals: np.ndarray, ok: np.ndarray) -> np.ndarray:
    """NORMALS less their blur (RELIEF_BLUR_PX) over the pixels in OK."""
    from scipy.ndimage import gaussian_filter

    w = np.maximum(gaussian_filter(ok.astype(np.float32), RELIEF_BLUR_PX), 1e-6)
    low = [
        gaussian_filter(np.where(ok, normals[..., c], 0).astype(np.float32), RELIEF_BLUR_PX) / w
        for c in range(3)
    ]
    return normals - np.dstack(low)


def relief_metrics(
    gt: tuple[np.ndarray, np.ndarray],
    pred: tuple[np.ndarray, np.ndarray],
    views: list[tuple[dict, tuple[int, int]]],
) -> dict:
    """Visible surface detail of PRED against GT, both in the GT's frame, as a viewer shades it at
    VIEWS, (camera, (height, width)) pairs. `relief_err_deg` is the mean angle between the
    normals, `relief_corr` the correlation of the relief (normals less their blur) with the GT's
    and `relief_amount` its strength over the GT's. Pixels count where the surfaces lie within
    RELIEF_NEAR_MM (or RELIEF_NEAR_DIAG of the GT's diagonal, if larger) along the ray, two
    pixels in from the edge of that region; `relief_seen` is the region's share of the figure."""
    from scipy.ndimage import binary_erosion

    near = max(RELIEF_NEAR_MM, RELIEF_NEAR_DIAG * float(np.linalg.norm(np.ptp(gt[0], axis=0))))
    truth, ours = smooth_shading_mesh(*gt), smooth_shading_mesh(*pred)
    rows = []
    for camera, size in views:
        (g, gd), (n, nd) = normal_map(truth, camera, size), normal_map(ours, camera, size)
        figure = np.isfinite(gd)
        ok = figure & (np.abs(np.where(figure, nd, np.inf) - np.where(figure, gd, 0)) < near)
        inner = binary_erosion(ok, iterations=2)
        if inner.sum() < 2:
            rows.append([np.nan, np.nan, np.nan, ok.sum() / figure.sum()])
            continue
        err = np.degrees(np.arccos(np.clip((g * n).sum(-1), -1, 1)))[inner]
        x, y = relief_of(g, ok)[inner], relief_of(n, ok)[inner]
        rows.append(
            [
                err.mean(),
                correlation(x.ravel(), y.ravel()),
                y.std() / x.std(),
                ok.sum() / figure.sum(),
            ]
        )
    keys = ("relief_err_deg", "relief_corr", "relief_amount", "relief_seen")
    return dict(zip(keys, np.nanmean(rows, axis=0).tolist(), strict=True))


LUMA = np.array([0.2126, 0.7152, 0.0722])  # Rec. 709, applied to sRGB-encoded values
DETAIL_SIGMAS = (2.0, 8.0)  # px, the detail band; the low band is coarser than its upper end
FINE_SIGMAS = (0.5, 2.0)  # px, the fine band below it
# A material map is flat in constant regions up to the render filter's anti-aliasing, so its GT
# band needs about one 8-bit level of spread before it counts as detail.
MAP_FLAT_RMS = 0.005
FLAT_RMS = 1e-4  # a GT detail band this flat gets no detail scores, which would score noise


def correlation(a: np.ndarray, b: np.ndarray) -> float:
    """Pearson correlation of two arrays, NaN if either is constant."""
    a, b = a - a.mean(), b - b.mean()
    den = math.sqrt(float((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / den) if den > 0 else math.nan


def band_metrics(
    gt: np.ndarray, pred: np.ndarray, mask: np.ndarray, flat_rms: float = FLAT_RMS
) -> dict:
    """Luminance bands of PRED against GT, RGB on 0-1, over the pixels in MASK; blurs are divided
    by the blurred mask, so the silhouette adds no edge. `detail_corr` correlates the detail band
    (difference of Gaussians, DETAIL_SIGMAS) and `detail_amp` is its standard deviation over the
    GT's. Correlation ignores gain, so the two are read together: a blurred texture keeps its
    correlation and loses amplitude. `fine_corr` and `fine_amp` do the same for FINE_SIGMAS, the
    finest detail a render holds. `low_corr` correlates the band coarser than the detail band,
    where shading and broad highlights baked into a texture show."""
    from scipy.ndimage import gaussian_filter

    names = ("low_corr", "detail_corr", "detail_amp", "fine_corr", "fine_amp")
    if mask.sum() < 2:
        return dict.fromkeys(names, math.nan)
    w = mask.astype(np.float64)
    coarse = DETAIL_SIGMAS[1]

    def blur(lum: np.ndarray, sigma: float) -> np.ndarray:
        return gaussian_filter(lum * w, sigma) / np.maximum(gaussian_filter(w, sigma), 1e-6)

    g_lum, p_lum = gt @ LUMA, pred @ LUMA
    out = {"low_corr": correlation(blur(g_lum, coarse)[mask], blur(p_lum, coarse)[mask])}
    for name, (lo, hi) in (("detail", DETAIL_SIGMAS), ("fine", FINE_SIGMAS)):
        g = (blur(g_lum, lo) - blur(g_lum, hi))[mask]
        p = (blur(p_lum, lo) - blur(p_lum, hi))[mask]
        flat = g.std() <= flat_rms
        out[f"{name}_corr"] = math.nan if flat else correlation(g, p)
        out[f"{name}_amp"] = math.nan if flat else float(p.std() / g.std())
    return out


def image_metrics(gt: np.ndarray, pred: np.ndarray, lpips=None) -> dict:
    """Silhouette IoU, PSNR inside the GT mask, SSIM/LPIPS on the crop around both masks, and
    band_metrics inside both masks.

    GT and PRED are uint8 RGBA of the same size; colours are composited on black first.
    """
    from skimage.metrics import structural_similarity

    g, p = gt.astype(np.float64) / 255, pred.astype(np.float64) / 255
    gm, pm = g[..., 3] > 0.5, p[..., 3] > 0.5
    union = gm | pm
    g_rgb, p_rgb = g[..., :3] * g[..., 3:], p[..., :3] * p[..., 3:]
    mse = max(float(((g_rgb - p_rgb)[gm] ** 2).mean()), 1e-10)
    out = {"iou": float((gm & pm).sum() / union.sum()), "psnr": 10 * math.log10(1 / mse)}
    out |= band_metrics(g_rgb, p_rgb, gm & pm)
    ys, xs = np.nonzero(union)
    y0, y1 = max(ys.min() - 8, 0), min(ys.max() + 9, g.shape[0])
    x0, x1 = max(xs.min() - 8, 0), min(xs.max() + 9, g.shape[1])
    gc, pc = g_rgb[y0:y1, x0:x1], p_rgb[y0:y1, x0:x1]
    out["ssim"] = float(structural_similarity(gc, pc, channel_axis=2, data_range=1.0))
    if lpips is not None:
        import torch

        def t(a: np.ndarray) -> torch.Tensor:
            return torch.from_numpy(a).permute(2, 0, 1)[None].float()

        with torch.no_grad():
            out["lpips"] = float(lpips(t(pc), t(gc)))
    return out


# --- Held-out photos ------------------------------------------------------------------------------


def node_weights(h: int, w: int):
    """Bilinear weights of the ALIGN_NODES x ALIGN_NODES control points at every pixel."""
    from scipy import sparse

    n = ALIGN_NODES
    y, x = np.mgrid[0:h, 0:w]
    gx, gy = ((x + 0.5) / w * (n - 1)).ravel(), ((y + 0.5) / h * (n - 1)).ravel()
    ix, iy = np.minimum(gx.astype(int), n - 2), np.minimum(gy.astype(int), n - 2)
    fx, fy = gx - ix, gy - iy
    rows = np.tile(np.arange(h * w), 4)
    node = iy * n + ix
    cols = np.concatenate([node, node + 1, node + n, node + n + 1])
    vals = np.concatenate([(1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy])
    return sparse.csr_matrix((vals, (rows, cols)), shape=(h * w, n**2))


def small_align(pred: np.ndarray, gt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """PRED (RGB on 0-1) warped onto GT by a smooth warp of ALIGN_NODES control points per side,
    at most ALIGN_CAP of the short side, and the control points' shifts in pixels. It takes out
    what calibration leaves (rolling shutter, lens residue, pose error), so that detail scores see
    the texture and not a shift of a pixel. PRED is returned as is when the warp does not lower
    the error."""
    import cv2
    from scipy import sparse

    n = ALIGN_NODES
    pred, gt = pred.astype(np.float32), gt.astype(np.float32)
    h, w = gt.shape[:2]
    grey = [im @ np.array([0.299, 0.587, 0.114], np.float32) for im in (pred, gt)]
    f = np.zeros((n**2, 2))
    limit = ALIGN_CAP * min(h, w)
    d2 = np.diff(np.eye(n), n=2, axis=0)
    bend = np.kron(np.eye(n), d2).T @ np.kron(np.eye(n), d2)
    bend = bend + np.kron(d2, np.eye(n)).T @ np.kron(d2, np.eye(n))

    def warp(im: np.ndarray, weights, shift: np.ndarray) -> np.ndarray:
        d = (weights @ shift).reshape(*im.shape[:2], 2).astype(np.float32)
        y, x = np.mgrid[0 : im.shape[0], 0 : im.shape[1]].astype(np.float32)
        return cv2.remap(
            im, x + d[..., 0], y + d[..., 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
        )

    def flat(x: np.ndarray) -> np.ndarray:
        return x - cv2.GaussianBlur(x, (0, 0), 8)

    for div in (8, 4, 2):
        size = (w // div, h // div)
        p, g = (cv2.resize(x, size, interpolation=cv2.INTER_AREA) for x in grey)
        g = flat(g)
        b = node_weights(size[1], size[0])
        inside = np.zeros(g.shape, bool)
        inside[3:-3, 3:-3] = True

        def cost(q: np.ndarray, scale: float) -> float:  # only called within this level
            r = (flat(warp(p, b, q / div)) - g)[inside]  # noqa: B023
            return float(np.log1p((r / scale) ** 2).mean())

        for _ in range(12):
            m = flat(warp(p, b, f / div))
            r = g - m
            scale = max(1.5 * float(np.median(np.abs(r[inside]))), 1e-3)
            wt = (inside / (1 + (r / scale) ** 2)).ravel()
            jx, jy = (cv2.Sobel(m, cv2.CV_32F, dx, 1 - dx, scale=1 / 8).ravel() for dx in (1, 0))
            jac = sparse.hstack([b.multiply(jx[:, None]), b.multiply(jy[:, None])]).tocsr()
            jw = jac.multiply(wt[:, None]).T.tocsr()
            a = (jw @ jac).toarray()
            lam = np.trace(a) / len(a)
            if not lam > 0:  # nothing to align to, as in an all-black render: keep the displacement
                break
            prior = lam * np.kron(np.eye(2), 1e-3 * np.eye(n**2) + 0.1 * bend)
            rhs = jw @ r.ravel() - prior @ (f / div).T.ravel()
            step = np.linalg.solve(a + prior, rhs).reshape(2, -1).T * div
            new = np.clip(f + step, -limit, limit)
            if cost(new, scale) >= cost(f, scale):
                break
            done = np.abs(new - f).max() < 0.02
            f = new
            if done:
                break
    if not f.any():
        return pred, f
    out = warp(pred, node_weights(h, w), f).clip(0, 1)
    b_px = max(round(PHOTO_BORDER * min(h, w)), 1)
    crop = (slice(b_px, -b_px), slice(b_px, -b_px))
    if np.abs(out - gt)[crop].mean() >= np.abs(pred - gt)[crop].mean():
        return pred, np.zeros_like(f)
    return out, f


def photo_metrics(gt: np.ndarray, pred: np.ndarray, lpips: dict | None = None) -> dict:
    """PSNR, SSIM, each of LPIPS (name to torchmetrics module) and the bands of band_metrics of the
    render PRED against the photo GT, both uint8 RGB of one size: as they are and (`*_aligned`)
    after small_align. PHOTO_BORDER of the short side is cut from the frame first."""
    from skimage.metrics import structural_similarity

    g, p = gt[..., :3] / 255, pred[..., :3] / 255
    b = round(PHOTO_BORDER * min(g.shape[:2]))
    crop = (slice(b, g.shape[0] - b), slice(b, g.shape[1] - b))
    out: dict = {}
    for suffix, q in (("", p), ("_aligned", small_align(p, g)[0])):
        gc, qc = g[crop], np.asarray(q, np.float64)[crop]
        row = {
            "psnr": psnr(qc, gc),
            "ssim": float(structural_similarity(gc, qc, channel_axis=2, data_range=1.0)),
        }
        row |= band_metrics(gc, qc, np.ones(gc.shape[:2], bool))
        for name, module in (lpips or {}).items():
            import torch

            def t(a: np.ndarray) -> torch.Tensor:
                return torch.from_numpy(np.ascontiguousarray(a)).permute(2, 0, 1)[None].float()

            with torch.no_grad():
                row[name] = float(module(t(qc), t(gc)))
        out |= {f"{k}{suffix}": v for k, v in row.items()}
    return out


def training_points(args: argparse.Namespace) -> None:
    """The COLMAP model SPARSE with points that only the --train photos support. The given poses
    stay; each track keeps its observations in training photos, is triangulated again from those
    and takes its colour from them. A point with fewer than --min-views of them is dropped."""
    import pycolmap
    from PIL import Image

    rec = pycolmap.Reconstruction(args.sparse)
    names = set(json.loads(args.train.read_text()))
    train = {i: image for i, image in rec.images.items() if image.name in names}
    if len(train) != len(names):
        raise SystemExit(f"{args.sparse} lacks training photos of {args.train}")
    poses = {i: image.cam_from_world() for i, image in train.items()}
    cameras = {i: rec.cameras[image.camera_id] for i, image in train.items()}
    keypoints = {i: np.array([p.xy for p in image.points2D]) for i, image in train.items()}
    options = pycolmap.EstimateTriangulationOptions()
    options.min_tri_angle = math.radians(1.5)  # COLMAP's own filter
    options.ransac.random_seed = 0
    before = len(rec.points3D)
    for point_id in sorted(rec.points3D):
        track = [(e.image_id, e.point2D_idx) for e in rec.points3D[point_id].track.elements]
        seen = [(i, j) for i, j in track if i in train]
        found, kept = None, []
        if len({i for i, _ in seen}) >= args.min_views:
            found = pycolmap.estimate_triangulation(
                np.array([keypoints[i][j] for i, j in seen]),
                [poses[i] for i, _ in seen],
                [cameras[i] for i, _ in seen],
                options,
            )
            if found is not None:
                kept = [o for o, ok in zip(seen, found["inliers"], strict=True) if ok]
        if found is None or len({i for i, _ in kept}) < args.min_views:
            rec.delete_point3D(point_id)
            continue
        rec.points3D[point_id].xyz = found["xyz"]
        for observation in set(track) - set(kept):
            rec.delete_observation(*observation)
    total = {i: np.zeros(3) for i in rec.points3D}
    count = dict.fromkeys(rec.points3D, 0)
    for image in train.values():
        pixels = np.asarray(Image.open(args.images / image.name).convert("RGB"))
        limit = np.array(pixels.shape[1::-1]) - 1
        for point in image.points2D:
            if point.has_point3D():
                x, y = np.clip(point.xy.astype(int), 0, limit)
                total[point.point3D_id] += pixels[y, x]
                count[point.point3D_id] += 1
    for point_id, point in rec.points3D.items():
        point.color = np.round(total[point_id] / count[point_id]).astype(np.uint8)
    rec.update_point_3d_errors()
    args.out.mkdir(parents=True, exist_ok=True)
    rec.write_binary(args.out)
    print(f"points: {before} -> {len(rec.points3D)} from {len(train)} training photos")


def score_photos(args: argparse.Namespace) -> None:
    """photo_metrics of every render in PRED against the held-out photo of the same file stem in
    GT, written with their means to OUT/metrics.json. Both must hold exactly the photos that
    --split holds out."""
    from PIL import Image

    held = {Path(p).stem for p in json.loads(args.split.read_text())["test_filenames"]}
    renders = {p.stem: p for p in args.pred.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES}
    photos = {p.stem: p for p in args.gt.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES}
    for folder, found in ((args.pred, renders), (args.gt, photos)):
        if not held or set(found) != held:
            raise SystemExit(
                f"{folder} must hold exactly the {len(held)} held-out photos of {args.split}; "
                f"missing {sorted(held - set(found))[:5]}, extra {sorted(set(found) - held)[:5]}"
            )
    from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

    lpips = {
        name: LearnedPerceptualImagePatchSimilarity(net_type=net, normalize=True)
        for name, net in (("lpips", "alex"), ("lpips_vgg", "vgg"))
    }
    per_frame = {}
    for stem in sorted(renders):
        gt = np.asarray(Image.open(photos[stem]).convert("RGB"))
        pred = np.asarray(Image.open(renders[stem]).convert("RGB"))
        if gt.shape != pred.shape:
            raise SystemExit(f"{stem}: render is {pred.shape[:2]}, photo {gt.shape[:2]}")
        per_frame[stem] = photo_metrics(gt, pred, lpips)
    metrics = {
        "scene": args.scene or args.gt.name,
        "method": json.loads(args.meta.read_text()) if args.meta else {},
        "images": mean_metrics(per_frame.values()),
        "images_per_frame": per_frame,
    }
    metrics["method"].setdefault("name", args.pred.name)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=1))
    print(json.dumps(metrics["images"], indent=1))


# --- Materials ------------------------------------------------------------------------------------


def srgb_to_linear(c: np.ndarray) -> np.ndarray:
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    """PSNR of values on 0-1."""
    return float(10 * np.log10(1 / max(float(((a - b) ** 2).mean()), 1e-10)))


def fit_scale(pred: np.ndarray, gt: np.ndarray) -> float:
    """The scale s minimising |s PRED - GT|^2; not negative for colours."""
    return float((pred * gt).sum() / max(float((pred * pred).sum()), 1e-12))


def light_scale(pairs: Iterable[tuple[np.ndarray, np.ndarray]]) -> float:
    """fit_scale of the PRED to the GT colours, in linear RGB, over the pixels inside both masks of
    every (GT, PRED) pair of uint8 RGBA images."""
    lin_gt, lin_pred = [], []
    for g, p in pairs:
        both = (g[..., 3] > 127) & (p[..., 3] > 127)
        lin_gt.append(srgb_to_linear(g[..., :3][both] / 255))
        lin_pred.append(srgb_to_linear(p[..., :3][both] / 255))
    return fit_scale(np.concatenate(lin_pred), np.concatenate(lin_gt))


def frame_metrics(
    gt: dict[str, np.ndarray], pred: dict[str, np.ndarray], scale: float, lpips=None
) -> dict[str, dict]:
    """image_metrics of each frame of PRED against GT, uint8 RGBA by frame name: as rendered, and
    (`*_scaled`) with PRED's colours multiplied by SCALE in linear RGB."""
    out = {}
    for n, g in gt.items():
        p = pred[n]
        s = p.copy()
        lin = srgb_to_linear(p[..., :3] / 255) * scale
        s[..., :3] = (linear_to_srgb(lin) * 255).round().astype(np.uint8)
        scaled = image_metrics(g, s, lpips)
        out[n] = image_metrics(g, p, lpips) | {
            f"{k}_scaled": v for k, v in scaled.items() if k != "iou"
        }
    return out


def mean_metrics(rows: Iterable[dict]) -> dict:
    """Each key's mean over ROWS, skipping NaN (frames without a score)."""
    rows = list(rows)
    return {k: float(np.nanmean([r[k] for r in rows])) for k in rows[0]}


def read_glb(path: Path) -> tuple[dict, bytes]:
    """The glTF JSON of the GLB at PATH and the rest of the file (its BIN chunk), untouched."""
    data = path.read_bytes()
    n = struct.unpack("<I", data[12:16])[0]
    return json.loads(data[20 : 20 + n]), data[20 + n :]


def metal_rough_as_base_colour(src: Path, out: Path) -> str | None:
    """Write OUT, a copy of the GLB SRC in which every material shows roughness in G and metallic
    in B of its base colour (as glTF's metallicRoughness texture holds them), so an unlit render
    shows them. A texture is applied with its material's factors; factors other than 1 are baked
    into a PNG next to OUT, since a baseColorFactor would multiply in linear light while the
    texture is read as sRGB. The map loses its metallicRoughness and occlusion references, since
    Blender's importer would otherwise read the image as Non-Color data and the unlit render would
    encode it to sRGB. A material without the texture shows its factors as a constant colour.
    Returns which of the two the materials use, or None, writing nothing, for a file without
    materials (the glTF default material: roughness 1, metallic 1)."""
    from PIL import Image

    gltf, rest = read_glb(src)
    materials = gltf.get("materials", [])
    if not materials:
        return None
    out.parent.mkdir(parents=True, exist_ok=True)
    kinds = set()
    for i, mat in enumerate(materials):
        pbr = mat.setdefault("pbrMetallicRoughness", {})
        rough, metal = pbr.get("roughnessFactor", 1.0), pbr.get("metallicFactor", 1.0)
        mat.pop("occlusionTexture", None)
        if "metallicRoughnessTexture" not in pbr:
            kinds.add("factors")
            pbr.pop("baseColorTexture", None)
            pbr["baseColorFactor"] = [0.0, *srgb_to_linear(np.array([rough, metal])).tolist(), 1.0]
            continue
        kinds.add("metallicRoughness")
        info = pbr.pop("metallicRoughnessTexture")  # keeps texCoord and transform extensions
        if (rough, metal) != (1.0, 1.0):
            img = gltf["images"][gltf["textures"][info["index"]]["source"]]
            if "bufferView" in img:
                view = gltf["bufferViews"][img["bufferView"]]
                start = 8 + view.get("byteOffset", 0)  # past the BIN chunk header
                encoded = rest[start : start + view["byteLength"]]
            else:
                encoded = (src.parent / img["uri"]).read_bytes()
            mr = np.asarray(Image.open(io.BytesIO(encoded)).convert("RGB"), np.float64)
            mr[..., 1] *= rough
            mr[..., 2] *= metal
            name = f"{out.stem}_mr{i}.png"
            Image.fromarray(mr.round().astype(np.uint8)).save(out.parent / name)
            gltf.setdefault("images", []).append({"uri": name})
            gltf.setdefault("textures", []).append({"source": len(gltf["images"]) - 1})
            info = {**info, "index": len(gltf["textures"]) - 1}
        pbr["baseColorFactor"] = [1.0, 1.0, 1.0, 1.0]
        pbr["baseColorTexture"] = info
    js = json.dumps(gltf, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)
    body = struct.pack("<II", len(js), 0x4E4F534A) + js + rest  # 0x4E4F534A: JSON chunk
    out.write_bytes(b"glTF" + struct.pack("<II", 2, 12 + len(body)) + body)
    return "+".join(sorted(kinds))


def material_metrics(
    gt_albedo: dict[str, np.ndarray],
    gt_mr: dict[str, np.ndarray],
    albedo: dict[str, np.ndarray],
    mr: dict[str, np.ndarray] | None,
) -> dict:
    """Base colour, roughness and metallic of a run against the ground truth, from uint8 RGBA
    renders by frame name: GT_ALBEDO and ALBEDO show base colour, GT_MR and MR roughness in G and
    metallic in B. MR None stands for a run without materials, which glTF gives roughness 1 and
    metallic 1. Scored over the GT foreground (in both GT renders) that the run covers (in both of
    its renders); `coverage` is that share of the GT foreground. Base colour PSNR is given as
    rendered and after one positive scale fitted in linear RGB, since albedo and light intensity
    trade off; a per-channel fit would also forgive a colour cast. Roughness and metallic also get
    the detail and fine bands of band_metrics, in the frames where the GT map has detail there."""
    px, total = {}, 0
    for n, g in gt_albedo.items():
        gt_fg = (g[..., 3] > 127) & (gt_mr[n][..., 3] > 127)
        run_fg = albedo[n][..., 3] > 127
        if mr is not None:
            run_fg &= mr[n][..., 3] > 127
        px[n] = gt_fg & run_fg
        total += int(gt_fg.sum())

    def take(images: dict[str, np.ndarray], channel: int | slice) -> np.ndarray:
        return np.concatenate([images[n][..., channel][px[n]] for n in px]) / 255

    def detail(channel: int, key: str) -> dict:
        """band_metrics of one channel of the maps, only where the GT's has detail."""
        rows = []
        for n, g in gt_mr.items():
            gt_c = g[..., channel] / 255
            p_c = mr[n][..., channel] / 255 if mr is not None else np.ones_like(gt_c)
            gt_rgb, p_rgb = (np.repeat(c[..., None], 3, axis=-1) for c in (gt_c, p_c))
            rows.append(band_metrics(gt_rgb, p_rgb, px[n], MAP_FLAT_RMS))
        return {
            f"{key}_{k}": float(np.mean(v))
            if (v := [r[k] for r in rows if not math.isnan(r[k])])
            else math.nan
            for k in ("detail_corr", "detail_amp", "fine_corr", "fine_amp")
        }

    gt_a, a = take(gt_albedo, slice(0, 3)), take(albedo, slice(0, 3))
    gt_r, gt_m = take(gt_mr, 1), take(gt_mr, 2)
    r, m = (take(mr, 1), take(mr, 2)) if mr is not None else (np.ones(len(a)), np.ones(len(a)))
    la = srgb_to_linear(a)
    scale = fit_scale(la, srgb_to_linear(gt_a))
    return (
        {
            "coverage": len(a) / total,
            "pixels": len(a),
            "albedo_psnr": psnr(a, gt_a),
            "albedo_psnr_scaled": psnr(linear_to_srgb(la * scale), gt_a),
            "albedo_scale": scale,
            "roughness_mae": float(np.abs(r - gt_r).mean()),
            "roughness_mean": float(r.mean()),
            "metallic_mae": float(np.abs(m - gt_m).mean()),
            "metallic_mean": float(m.mean()),
        }
        | detail(1, "roughness")
        | detail(2, "metallic")
    )


def load_renders(out_dir: Path, frames: list[dict]) -> dict[str, np.ndarray]:
    """uint8 RGBA renders of FRAMES in OUT_DIR, by frame name."""
    from PIL import Image

    return {
        f["name"]: np.asarray(Image.open(out_dir / f"{f['name']}.png").convert("RGBA"))
        for f in frames
    }


def score_materials(
    ref: Path,
    mesh: Path,
    held: list[dict],
    gt_albedo: dict[str, np.ndarray],
    albedo: dict[str, np.ndarray],
    to_ref: np.ndarray,
    out: Path,
) -> dict:
    """material_metrics of the GLB MESH, placed by TO_REF, on a lit scene's held-out frames HELD,
    whose GT_ALBEDO are the scene's held-out frames and ALBEDO the unlit renders of MESH. Renders
    roughness and metallic of the GT and of MESH into OUT."""
    metal_rough_as_base_colour(ref / "gt_mesh.glb", out / "gt_mr.glb")
    render(out / "gt_mr.glb", held, out / "gt_mr")
    mr = None
    maps = metal_rough_as_base_colour(mesh, out / "mesh_mr.glb")
    if maps is not None:
        render(out / "mesh_mr.glb", held, out / "mesh_mr", matrix=to_ref)
        mr = load_renders(out / "mesh_mr", held)
    gt_mr = load_renders(out / "gt_mr", held)
    return material_metrics(gt_albedo, gt_mr, albedo, mr) | {"maps": maps or "no materials"}


def relit_metrics(
    gt: dict[str, dict[str, np.ndarray]], pred: dict[str, dict[str, np.ndarray]], lpips=None
) -> dict:
    """frame_metrics of PRED against GT, uint8 RGBA renders by HDRI and frame name, averaged over
    the frames of each HDRI, with one light_scale over every HDRI at once. Light intensity and
    albedo trade off, but one material must hold under every light; a per-channel or per-HDRI fit
    would forgive colour casts and a wrong balance between environments."""
    scale = light_scale((g, pred[h][n]) for h, frames in gt.items() for n, g in frames.items())
    hdris = {
        h: mean_metrics(frame_metrics(frames, pred[h], scale, lpips).values())
        for h, frames in gt.items()
    }
    return {"scale": scale, "hdris": hdris}


def score_relit(
    ref: Path, mesh: Path, held: list[dict], to_ref: np.ndarray, hdris: list[str], out: Path, lpips
) -> dict:
    """relit_metrics of MESH, placed by TO_REF, against the scene's GT GLB, both rendered with their
    own materials at the held-out cameras HELD under each of HDRIS (Cycles, 128 samples, denoised;
    renders in OUT/<hdri>/{gt,mesh})."""
    gt, pred = {}, {}
    for name in hdris:
        hdri = fetch_hdri(name)
        render(ref / "gt_mesh.glb", held, out / name / "gt", hdri=hdri)
        render(mesh, held, out / name / "mesh", matrix=to_ref, hdri=hdri)
        gt[name] = load_renders(out / name / "gt", held)
        pred[name] = load_renders(out / name / "mesh", held)
    return relit_metrics(gt, pred, lpips)


# --- Pose check -----------------------------------------------------------------------------------


def projection_jacobian(point: np.ndarray, frame: dict) -> np.ndarray:
    """2x3 derivative of the pixel position of the world POINT in FRAME with respect to POINT."""
    w2c = np.linalg.inv(np.asarray(frame["c2w"]))
    x, y, z = w2c[:3, :3] @ point + w2c[:3, 3]
    fx, fy = frame["fx"], frame["fy"]
    d = np.array([[fx / z, 0, -fx * x / z**2], [0, fy / z, -fy * y / z**2]])
    return d @ w2c[:3, :3]


class Silhouette:
    """Ray-cast silhouette of a triangle mesh in the cameras of a scene."""

    def __init__(self, vertices: np.ndarray, faces: np.ndarray):
        import open3d as o3d

        self.scene = o3d.t.geometry.RaycastingScene()
        self.scene.add_triangles(
            o3d.core.Tensor(vertices.astype(np.float32)), o3d.core.Tensor(faces.astype(np.uint32))
        )
        self.vertices = vertices
        self.centre = np.median(vertices, 0)

    def crop(self, frame: dict, mask: np.ndarray) -> tuple[int, int, int, int]:
        """(y0, y1, x0, x1) around the projected mesh and the MASK, POSE_PAD_PX wider."""
        uv, z = project(self.vertices, frame)
        uv = uv[z > 0]
        ys, xs = np.nonzero(mask >= 0.5)
        x0 = min(uv[:, 0].min(), xs.min() if len(xs) else np.inf)
        x1 = max(uv[:, 0].max(), xs.max() + 1 if len(xs) else -np.inf)
        y0 = min(uv[:, 1].min(), ys.min() if len(ys) else np.inf)
        y1 = max(uv[:, 1].max(), ys.max() + 1 if len(ys) else -np.inf)
        return (
            int(max(0, np.floor(y0) - POSE_PAD_PX)),
            int(min(frame["h"], np.ceil(y1) + POSE_PAD_PX)),
            int(max(0, np.floor(x0) - POSE_PAD_PX)),
            int(min(frame["w"], np.ceil(x1) + POSE_PAD_PX)),
        )

    def coverage(self, frame: dict, box: tuple[int, int, int, int]) -> np.ndarray:
        """Share of each pixel of BOX the mesh covers, POSE_SUPERSAMPLE^2 rays per pixel."""
        import open3d as o3d

        y0, y1, x0, x1 = box
        ss = POSE_SUPERSAMPLE
        sub = (np.arange(ss) + 0.5) / ss
        uu, vv = np.meshgrid(
            (np.arange(x0, x1)[:, None] + sub).ravel(), (np.arange(y0, y1)[:, None] + sub).ravel()
        )
        d = np.stack(
            [(uu - frame["cx"]) / frame["fx"], (vv - frame["cy"]) / frame["fy"], np.ones_like(uu)],
            -1,
        )
        c2w = np.asarray(frame["c2w"], dtype=float)
        d = d @ c2w[:3, :3].T
        rays = np.concatenate([np.broadcast_to(c2w[:3, 3], d.shape), d], -1).astype(np.float32)
        hit = self.scene.test_occlusions(o3d.core.Tensor(rays)).numpy().astype(np.float32)
        return hit.reshape(y1 - y0, ss, x1 - x0, ss).mean((1, 3))


def best_shift(render: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """(dx, dy) with MASK(x) ~ RENDER(x - d), both coverage images: integer FFT correlation search
    over +-POSE_SEARCH_PX, then Lucas-Kanade on the images blurred by POSE_BLUR_PX."""
    from scipy.ndimage import gaussian_filter
    from scipy.ndimage import shift as nd_shift

    corr = np.fft.irfft2(np.fft.rfft2(mask) * np.conj(np.fft.rfft2(render)), s=mask.shape)
    r = np.arange(-POSE_SEARCH_PX, POSE_SEARCH_PX + 1)  # corr[dy, dx] = sum mask(x) render(x - d)
    window = corr[np.ix_(r % mask.shape[0], r % mask.shape[1])]
    iy, ix = np.unravel_index(np.argmax(window), window.shape)
    d = np.array([r[iy], r[ix]], dtype=float)  # (dy, dx)
    rb, mb = gaussian_filter(render, POSE_BLUR_PX), gaussian_filter(mask, POSE_BLUR_PX)
    for _ in range(30):
        rs = nd_shift(rb, d, order=1, mode="constant")
        gy, gx = np.gradient(rs)
        g = np.stack([gy.ravel(), gx.ravel()], 1)
        step = np.clip(-np.linalg.lstsq(g, (mb - rs).ravel(), rcond=None)[0], -2, 2)
        d += step
        if np.abs(step).max() < 1e-3:
            break
    return d[::-1]


def silhouette_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Mean distance transform of each boolean silhouette over the other's pixels, both ways."""
    from scipy.ndimage import distance_transform_edt

    if not a.any() or not b.any():
        return float("nan")
    return float((distance_transform_edt(~b)[a].mean() + distance_transform_edt(~a)[b].mean()) / 2)


def compare_silhouette(sil: Silhouette, frame: dict, mask: np.ndarray) -> dict:
    """IoU, silhouette distance and best image shift between the mesh's silhouette in FRAME and
    MASK (coverage on 0-1)."""
    box = sil.crop(frame, mask)
    y0, y1, x0, x1 = box
    cov, m = sil.coverage(frame, box), mask[y0:y1, x0:x1]
    a, b = cov >= 0.5, m >= 0.5
    d = best_shift(cov, m)
    return {
        "name": frame["name"],
        "iou": float((a & b).sum() / max(1, (a | b).sum())),
        "dist_px": silhouette_distance(a, b),
        "shift": d.tolist(),
        "shift_px": float(np.hypot(*d)),
        "shift_deg": float(np.degrees(np.arctan(np.hypot(*d) / frame["fx"]))),
        "box": list(box),
    }


def outlier_threshold(x: np.ndarray) -> float:
    med = np.median(x)
    return float(max(1.5, med + 4 * np.median(np.abs(x - med))))


def separate_shifts(views: list[dict], frames: list[dict], centre: np.ndarray) -> dict:
    """Split each view's shift into the part a move dX of the mesh CENTRE explains (fitted by least
    squares over all views, refitted on the inliers three times) and the camera's own residual;
    adds residual, neighbour and global terms and the flag to VIEWS."""
    jac = np.stack([projection_jacobian(centre, f) for f in frames])
    d = np.array([v["shift"] for v in views])

    def fit(inliers: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        dx = np.linalg.lstsq(jac[inliers].reshape(-1, 3), d[inliers].ravel(), rcond=None)[0]
        res = d - jac @ dx
        size = np.hypot(*res.T)
        return dx, res, size, outlier_threshold(size)

    dx, res, size, thr = fit(np.ones(len(views), bool))
    for _ in range(3):
        dx, res, size, thr = fit(size <= thr)
    pos = np.array([np.asarray(f["c2w"])[:3, 3] for f in frames])
    dist = np.linalg.norm(pos[:, None] - pos[None], axis=-1)
    near = np.argsort(dist, 1)[:, 1 : POSE_NEIGHBOURS + 1]
    nbr = np.hypot(*(res - np.median(res[near], 1)).T)
    glob = jac @ dx
    for v, f, r, s, n, g in zip(views, frames, res, size, nbr, glob, strict=True):
        v.update(
            residual=r.tolist(),
            residual_px=float(s),
            residual_deg=float(np.degrees(np.arctan(s / f["fx"]))),
            nbr_px=float(n),
            global_px=float(np.hypot(*g)),
            flagged=bool(s > thr),
        )
    return {"centre_move": dx.tolist(), "threshold_px": thr}


def pose_summary(views: list[dict], fit: dict) -> dict:
    def q(key: str) -> dict:
        x = np.array([v[key] for v in views])
        return {"median": float(np.nanmedian(x)), "p90": float(np.nanpercentile(x, 90))}

    keys = ("iou", "dist_px", "shift_px", "global_px", "residual_px", "residual_deg", "nbr_px")
    return {
        "views": len(views),
        **{k: q(k) for k in keys},
        **fit,
        "flagged": [v["name"] for v in views if v["flagged"]],
    }


def pose_report(title: str, summary: dict, views: list[dict]) -> str:
    """Markdown summary and the ten views with the largest residuals."""
    s = summary

    def mp(key: str, spec: str) -> str:
        return f"{s[key]['median']:{spec}} / {s[key]['p90']:{spec}}"

    lines = [
        f"# Pose check: {title}",
        "",
        "Median / p90 over views. shift = best image shift aligning render to mask; global = the",
        "part a move of the mesh centre explains; residual = shift - global; nbr = residual minus",
        f"the median residual of the {POSE_NEIGHBOURS} nearest cameras.",
        "",
        "| views | IoU | dist px | shift px | global px | residual px | residual deg | nbr px |",
        "|---|---|---|---|---|---|---|---|",
        f"| {s['views']} | {mp('iou', '.3f')} | {mp('dist_px', '.2f')} | {mp('shift_px', '.2f')} "
        f"| {mp('global_px', '.2f')} | {mp('residual_px', '.2f')} | {mp('residual_deg', '.3f')} "
        f"| {mp('nbr_px', '.2f')} |",
        "",
        f"Mesh centre move: {np.round(s['centre_move'], 3).tolist()} (scene units). "
        f"Flag threshold {s['threshold_px']:.2f} px. "
        f"Flagged ({len(s['flagged'])}): {', '.join(s['flagged']) or 'none'}.",
        "",
        "## 10 worst views by residual",
        "",
        "| view | IoU | dist px | shift (dx, dy) px | residual px | residual deg | nbr px "
        "| flagged |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for v in sorted(views, key=lambda v: -v["residual_px"])[:10]:
        dx, dy = v["shift"]
        lines.append(
            f"| {v['name']} | {v['iou']:.3f} | {v['dist_px']:.2f} | ({dx:+.2f}, {dy:+.2f}) "
            f"| {v['residual_px']:.2f} | {v['residual_deg']:.3f} | {v['nbr_px']:.2f} "
            f"| {'yes' if v['flagged'] else ''} |"
        )
    return "\n".join(lines) + "\n"


def worst_views_sheet(
    path: Path,
    sil: Silhouette,
    worst: list[dict],
    frames: dict[str, dict],
    masks: dict[str, np.ndarray],
    photos: dict[str, Path],
) -> None:
    """JPEG of the six views in WORST: red = rendered only, cyan = mask only."""
    from PIL import Image, ImageDraw

    tiles = []
    for v in worst[:6]:
        y0, y1, x0, x1 = v["box"]
        a = sil.coverage(frames[v["name"]], tuple(v["box"])) >= 0.5
        b = masks[v["name"]][y0:y1, x0:x1] >= 0.5
        photo = np.asarray(Image.open(photos[v["name"]]).convert("RGB"))[y0:y1, x0:x1]
        img = photo.astype(np.float32) * 0.55
        img[a & ~b] = 0.25 * img[a & ~b] + 0.75 * np.array([255, 40, 40])
        img[b & ~a] = 0.25 * img[b & ~a] + 0.75 * np.array([0, 210, 255])
        tile = Image.fromarray(img.clip(0, 255).astype(np.uint8))
        tile = tile.resize((round(tile.width * 520 / tile.height), 520), Image.Resampling.LANCZOS)
        label = f"{v['name']} r={v['residual_px']:.1f}px iou={v['iou']:.2f}"
        ImageDraw.Draw(tile).text((6, 6), label, fill=(255, 255, 0))
        tiles.append(tile)
    cols = min(3, len(tiles))
    cw = max(t.width for t in tiles)
    sheet = Image.new("RGB", (cw * cols, 520 * -(-len(tiles) // cols)))
    for i, t in enumerate(tiles):
        sheet.paste(t, ((i % cols) * cw, (i // cols) * 520))
    sheet.save(path, quality=88)


def placement(path: Path) -> np.ndarray:
    """Matrix taking a predicted mesh, as Blender imports it, into the scene frame: the alignment
    in a `score` metrics.json, or, from a JSON with the sdfstudio dataparser's `transform` (3x4)
    and `scale_factor` (scene to field frame), the inverse of that map after undoing Blender's
    glTF y-up import, for a mesh exported in the field frame."""
    meta = json.loads(path.read_text())
    if "alignment" in meta:
        return np.asarray(meta["alignment"]["matrix"])
    return frame_to_scene(meta)


def frame_to_scene(frame: dict) -> np.ndarray:
    """4x4 taking a mesh exported in an SDF run's field frame, as Blender's glTF import places it,
    into the scene frame. FRAME (a mesh_frame.json) holds the dataparser's `transform` [A|t] (3x4)
    and `scale_factor` s, which take a point p of the run's `sparse/` world, the scene's with given
    poses, to the field frame at s (A p + t)."""
    t = np.asarray(frame["transform"], dtype=float)
    a_inv = np.linalg.inv(t[:, :3])
    m = np.eye(4)
    m[:3, :3] = a_inv @ GLTF_TO_BLENDER.T / float(frame["scale_factor"])
    m[:3, 3] = -a_inv @ t[:, 3]
    return m


def check_frame(scene: Path, frame: dict) -> float:
    """Largest distance, in scene units, between a training camera centre of FRAME (a
    mesh_frame.json) taken back to the scene frame and the SCENE's camera for that image. The run's
    images are the scene's input images renumbered in name order (frame_00001 the first). Exits
    above FRAME_CAMERA_TOL: the run did not train on the scene's cameras, so its frame is not known.
    """
    cams = {c["name"]: c for c in json.loads((scene / "input/cameras.json").read_text())["frames"]}
    names = sorted(p.stem for p in (scene / "input/images").glob("*.png"))
    t = np.asarray(frame["transform"], dtype=float)
    a_inv = np.linalg.inv(t[:, :3])
    err = 0.0
    for f in frame["frames"]:
        name = names[int(Path(f["image"]).stem.removeprefix("frame_")) - 1]
        centre = a_inv @ (
            np.asarray(f["c2w"], dtype=float)[:3, 3] / frame["scale_factor"] - t[:, 3]
        )
        err = max(err, float(np.linalg.norm(centre - np.asarray(cams[name]["c2w"])[:3, 3])))
    if err > FRAME_CAMERA_TOL:
        raise SystemExit(
            f"mesh frame does not match the scene: training cameras off by up to {err:.3g} "
            f"(> {FRAME_CAMERA_TOL}); no metrics written"
        )
    return err


def check_poses(args: argparse.Namespace) -> dict:
    """Per-view silhouette check of a scene's cameras against its masks; writes poses.{json,md}
    and poses_worst.jpg into args.out."""
    from PIL import Image

    scene_dir: Path = args.scene
    meta = json.loads((scene_dir / "reference" / "scene.json").read_text())
    held = set(meta["heldout"])
    if args.mesh is None:
        gt = np.load(scene_dir / "reference" / "gt_mesh.npz")
        verts, faces = gt["vertices"].astype(np.float64), gt["faces"]
        frames = meta["frames"]
        title = f"{scene_dir.name} (reference mesh, all cameras)"
    else:
        with tempfile.TemporaryDirectory() as tmp:
            verts, faces = load_triangles(args.mesh, Path(tmp))
        if args.placement is not None:
            verts = apply(placement(args.placement), verts)
        frames = [f for f in meta["frames"] if f["name"] in held]
        title = f"{scene_dir.name} ({args.mesh.name}, held-out cameras)"

    def image(name: str, kind: str) -> Path:
        sub = "reference/heldout" if name in held else f"input/{kind}"
        return scene_dir / sub / f"{name}.png"

    sil = Silhouette(verts, faces)
    masks = {}
    views = []
    for i, f in enumerate(frames):
        alpha = np.asarray(Image.open(image(f["name"], "masks")).convert("RGBA"))[..., 3]
        masks[f["name"]] = alpha.astype(np.float32) / 255
        views.append(compare_silhouette(sil, f, masks[f["name"]]))
        if i % 20 == 0:
            print(f"{i}/{len(frames)} {f['name']} IoU {views[-1]['iou']:.3f}", flush=True)
    summary = pose_summary(views, separate_shifts(views, frames, sil.centre))
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    (out / "poses.json").write_text(json.dumps({"summary": summary, "views": views}, indent=1))
    (out / "poses.md").write_text(pose_report(title, summary, views))
    worst_views_sheet(
        out / "poses_worst.jpg",
        sil,
        sorted(views, key=lambda v: -v["residual_px"]),
        {f["name"]: f for f in frames},
        masks,
        {f["name"]: image(f["name"], "images") for f in frames},
    )
    print(json.dumps({k: summary[k] for k in ("iou", "dist_px", "residual_px", "flagged")}))
    return summary


# --- Distribution ---------------------------------------------------------------------------------


def public_scene_json(data: bytes) -> bytes:
    """scene.json with each of SCENE_PATH_FIELDS cut to its file name."""
    scene = json.loads(data)
    for key in SCENE_PATH_FIELDS:
        if isinstance(scene.get(key), str):
            scene[key] = Path(scene[key]).name
    return json.dumps(scene, indent=1).encode()


def pack_scene(scene: Path, out: Path) -> str:
    """Write SCENE as the uncompressed tar OUT (PNGs do not compress) holding <scene name>/...,
    byte for byte the same on every run; return its sha256. reference/scene.json goes through
    public_scene_json, and reference/gt_backup (meshes `ldraw_gt.py drop` replaced) stays out."""
    files = sorted(
        p
        for p in scene.rglob("*")
        if p.is_file() and not p.relative_to(scene).as_posix().startswith("reference/gt_backup/")
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out, "w", format=tarfile.PAX_FORMAT) as tar:
        for p in files:
            rel = p.relative_to(scene).as_posix()
            data = p.read_bytes()
            if rel == "reference/scene.json":
                data = public_scene_json(data)
            info = tarfile.TarInfo(f"{scene.name}/{rel}")
            info.size, info.mode, info.mtime = len(data), 0o644, 0
            tar.addfile(info, io.BytesIO(data))
    return sha256(out)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def fetch_scenes(table: Path, root: Path, only: list[str] | None = None) -> None:
    """Download the scenes listed in TABLE (or the ONLY ones), check their sha256 and unpack them to
    ROOT/scenes/<scene>; scenes already there are skipped."""
    with table.open(newline="") as fh:
        rows = [r for r in csv.DictReader(fh, delimiter="\t") if not only or r["scene"] in only]
    if only and len(rows) < len(only):
        missing = set(only) - {r["scene"] for r in rows}
        raise SystemExit(f"not in {table}: {', '.join(sorted(missing))}")
    scenes = root / "scenes"
    scenes.mkdir(parents=True, exist_ok=True)
    for row in rows:
        name = row["scene"]
        if (scenes / name / "reference" / "scene.json").exists():
            print(f"skip {name}: already in {scenes}")
            continue
        print(f"fetching {name} ({int(row['bytes']) / 1e6:.0f} MB)", flush=True)
        with tempfile.NamedTemporaryFile(dir=scenes, suffix=".tar") as tmp:
            req = urllib.request.Request(row["url"], headers={"User-Agent": "mini-mesh-benchmark"})
            with urllib.request.urlopen(req) as r:
                shutil.copyfileobj(r, tmp)
            tmp.flush()
            digest = sha256(Path(tmp.name))
            if digest != row["sha256"]:
                raise SystemExit(f"{name}: sha256 {digest}, expected {row['sha256']}")
            with tarfile.open(tmp.name) as tar:
                if any(not m.name.startswith(f"{name}/") for m in tar.getmembers()):
                    raise SystemExit(f"{name}: archive holds files outside {name}/")
                tar.extractall(scenes, filter="data")


def score(args: argparse.Namespace) -> None:
    from PIL import Image
    from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

    ref = args.scene / "reference"
    scene = json.loads((ref / "scene.json").read_text())
    frame = None
    placed_by: dict = {"placement": "icp"}
    if args.frame is not None:
        if args.mesh.suffix.lower() not in {".glb", ".gltf"}:
            raise SystemExit(f"--frame places a glTF mesh (its y-up import), not {args.mesh.name}")
        frame = json.loads(args.frame.read_text())
        placed_by = {
            "placement": "known",
            "frame": str(args.frame),
            "camera_err_max": check_frame(args.scene, frame),
        }
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    pred = load_triangles(args.mesh, out)
    pred_pts, _ = sample_surface(*pred, 200_000, seed=3)
    gt = None
    if (ref / "gt_mesh.npz").exists():
        gt_npz = np.load(ref / "gt_mesh.npz")
        gt = (gt_npz["vertices"], gt_npz["faces"])
    if scene["tier"] == "synthetic":
        assert gt is not None
        ref_pts, _ = sample_surface(*gt, 200_000, seed=4)
    else:
        import open3d as o3d

        ref_pts = np.asarray(o3d.io.read_point_cloud(str(ref / "points.ply")).points)
    held = [f for f in scene["frames"] if f["name"] in scene["heldout"]]
    held_rgba = {
        f["name"]: np.array(Image.open(ref / "heldout" / f"{f['name']}.png").convert("RGBA"))
        for f in held
    }
    held_masks = {n: a[..., 3] > 127 for n, a in held_rgba.items()}
    if frame is None:
        to_ref, residual = register(ref_pts, pred_pts)
        sil_iou = check_registration(apply(to_ref, pred_pts), held, held_masks)
    else:
        # The frame is known and checked, so a low IoU is the reconstruction's, not a misplacement.
        from scipy.spatial import cKDTree

        to_ref = frame_to_scene(frame)
        placed = apply(to_ref, pred_pts)
        residual = float(np.median(cKDTree(placed).query(ref_pts)[0]))
        sil_iou = silhouette_iou(placed, held, held_masks)
    has_gt_glb = (ref / "gt_mesh.glb").exists()
    if args.relit and not has_gt_glb:
        raise SystemExit("--relit needs a scene with reference/gt_mesh.glb (synthetic tier)")
    lit_by = (scene.get("lighting") or {}).get("hdri", "")
    relit_by = {Path(h).stem.removesuffix("_2k") for h in args.relit_hdris}
    if args.relit and Path(lit_by).stem.removesuffix("_2k") in relit_by:
        raise SystemExit(f"--relit-hdris must not include {lit_by}, which lights the scene")
    metrics: dict = {
        "scene": args.scene.name,
        "tier": scene["tier"],
        "mesh": str(args.mesh),
        "method": json.loads(args.meta.read_text()) if args.meta else {},
        "alignment": {
            "matrix": to_ref.tolist(),
            "scale": float(np.cbrt(np.linalg.det(to_ref[:3, :3]))),
            "median_residual": residual,
            "silhouette_iou": sil_iou,
            "units": scene["units"],
            **placed_by,
        },
    }
    metrics["method"].setdefault("name", args.mesh.parent.name)
    if gt is not None:
        train = [f for f in scene["frames"] if f["name"] not in scene["heldout"]]
        placed_mesh = (apply(to_ref, pred[0]), pred[1])
        metrics["geometry"] = geometry_metrics(gt, placed_mesh, train)
        names = scene["heldout"]
        picks = np.linspace(0, len(names) - 1, min(RELIEF_VIEWS, len(names))).astype(int)
        cameras = {f["name"]: f for f in scene["frames"]}
        views = [(cameras[names[i]], held_rgba[names[i]].shape[:2]) for i in picks]
        metrics["geometry"] |= relief_metrics(gt, placed_mesh, views)
    render(args.mesh, held, out / "renders", matrix=to_ref)
    renders = load_renders(out / "renders", held)
    lpips = LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True)
    # Light intensity and base colour trade off: one scale for all channels, so a cast still counts.
    scale = light_scale((g, renders[n]) for n, g in held_rgba.items())
    per_frame = frame_metrics(held_rgba, renders, scale, lpips)
    metrics["images"] = mean_metrics(per_frame.values()) | {"scale": scale}
    metrics["images_per_frame"] = per_frame
    if scene.get("lighting") and has_gt_glb:
        if args.mesh.suffix.lower() == ".glb":
            metrics["materials"] = score_materials(
                ref, args.mesh, held, held_rgba, renders, to_ref, out / "materials"
            )
        else:
            print(f"no material scores: they need a .glb, not {args.mesh.name}")
    if args.relit:
        metrics["relit"] = score_relit(
            ref, args.mesh, held, to_ref, args.relit_hdris, out / "relit", lpips
        )
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1))
    keys = ("scene", "geometry", "images", "materials", "relit")
    print(json.dumps({k: metrics[k] for k in keys if k in metrics}, indent=1))


# --- Report ---------------------------------------------------------------------------------------


def report(paths: list[Path]) -> str:
    """Markdown table, one row per metrics.json, sorted by scene then method. It shows the scores
    that notice a damage the others miss (docs/benchmark.md, "Which scores decide"); metrics.json
    keeps the rest. Files of `photos` have their own table."""
    rows = [json.loads(p.read_text()) for p in paths]
    photos = [m for m in rows if "alignment" not in m]
    if photos:
        meshes = [p for p, m in zip(paths, rows, strict=True) if "alignment" in m]
        keys = {"PSNR": "psnr", "SSIM": "ssim", "LPIPS": "lpips", "LPIPS vgg": "lpips_vgg"}
        keys |= {f"{name} aligned": f"{key}_aligned" for name, key in keys.items()}
        lines = ["| scene | method | " + " | ".join(keys) + " |", "|---" * (len(keys) + 2) + "|"]
        for m in sorted(photos, key=lambda m: (m["scene"], m["method"]["name"])):
            values = [f"{m['images'][k]:.3f}" if k in m["images"] else "" for k in keys.values()]
            lines.append("| " + " | ".join([m["scene"], m["method"]["name"], *values]) + " |")
        table = "\n".join(lines) + "\n"
        return report(meshes) + "\n" + table if meshes else table
    cols = [
        "scene",
        "method",
        "views",
        "poses",
        "relief ρ",
        "F@0.05 vis",
        "F@0.1 vis",
        "N>30°",
        "CD mm",
        "IoU",
        "PSNR s",
        "LPIPS",
        "amp s",
        "fine ρ s",
        "fine amp s",
        "align res",
        "min",
    ]
    materials = any("materials" in m for m in rows)
    relit = any("relit" in m for m in rows)
    if materials:
        cols += ["base PSNR s", "rough MAE", "rough amp", "rough fine ρ", "metal MAE"]
    if relit:
        cols += ["relit PSNR s", "relit LPIPS s"]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for m in sorted(rows, key=lambda m: (m["scene"], m["method"]["name"])):
        meth, img, geo = m["method"], m["images"], m.get("geometry") or {}

        def fmt(v: float | None, spec: str) -> str:
            return "" if v is None else format(v, spec)

        cells = [
            m["scene"],
            meth["name"],
            str(meth.get("views", "")),
            meth.get("poses", ""),
            fmt(geo.get("relief_corr"), ".3f"),
            fmt(geo.get("fscore_0.05mm_visible"), ".3f"),
            fmt(geo.get("fscore_0.1mm_visible"), ".3f"),
            fmt(geo.get("normal_off_30deg"), ".3f"),
            fmt(geo.get("chamfer_mm"), ".3f"),
            fmt(img["iou"], ".3f"),
            fmt(img.get("psnr_scaled"), ".2f"),
            fmt(img.get("lpips"), ".3f"),
            fmt(img.get("detail_amp_scaled"), ".2f"),
            fmt(img.get("fine_corr_scaled"), ".3f"),
            fmt(img.get("fine_amp_scaled"), ".2f"),
            fmt(m["alignment"]["median_residual"], ".3g"),
            fmt(meth.get("time_s", 0) / 60 if "time_s" in meth else None, ".1f"),
        ]
        if materials:
            mat = m.get("materials") or {}
            cells += [
                fmt(mat.get("albedo_psnr_scaled"), ".2f"),
                fmt(mat.get("roughness_mae"), ".3f"),
                fmt(mat.get("roughness_detail_amp"), ".2f"),
                fmt(mat.get("roughness_fine_corr"), ".3f"),
                fmt(mat.get("metallic_mae"), ".3f"),
            ]
        if relit:
            hdris = list(m["relit"]["hdris"].values()) if "relit" in m else []
            for key, spec in (("psnr_scaled", ".2f"), ("lpips_scaled", ".3f")):
                cells.append(fmt(float(np.mean([h[key] for h in hdris])) if hdris else None, spec))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    render_options = argparse.ArgumentParser(add_help=False)
    render_options.add_argument("--per-ring", type=int, default=32, help="frames per ring, 3 rings")
    render_options.add_argument("--width", type=int, default=1080)
    render_options.add_argument("--height", type=int, default=1440)
    render_options.add_argument("--hfov", type=float, default=30.0, help="horizontal FOV, degrees")
    render_options.add_argument("--holdout-every", type=int, default=8)
    render_options.add_argument(
        "--hdri", help="light the training frames: an .hdr/.exr file or a Poly Haven HDRI slug"
    )
    render_options.add_argument(
        "--turntable", action="store_true", help="with --hdri, turn the light with the camera"
    )
    p = sub.add_parser(
        "synthetic", parents=[render_options], help="render a scene from a textured asset"
    )
    p.add_argument("asset", type=Path, help="textured mesh, upright (z up after import)")
    p.add_argument("out", type=Path)
    p.add_argument("--height-mm", type=float, default=32.0, help="figure height incl. base")
    p = sub.add_parser(
        "assets",
        parents=[render_options],
        help="fetch the assets of a TSV table and render their scenes",
    )
    p.add_argument("table", type=Path, help="e.g. scripts/benchmark-assets.tsv")
    p.add_argument("root", type=Path, help="writes <root>/assets/<slug>, <root>/scenes/<slug>")
    p = sub.add_parser(
        "polyhaven",
        parents=[render_options],
        help="fetch Poly Haven models (CC0) and render their scenes",
    )
    p.add_argument("slugs", nargs="+", help="model slugs, e.g. brass_goblets")
    p.add_argument("root", type=Path, help="writes <root>/assets/<slug>, <root>/scenes/<slug>")
    p.add_argument("--height-mm", type=float, default=32.0, help="object height")
    p = sub.add_parser("nerf", help="build a scene from a NeRF-synthetic scene and its .blend")
    p.add_argument("dataset", type=Path, help="dir with transforms_{train,test}.json and frames")
    p.add_argument("blend", type=Path, help="the .blend the frames were rendered from")
    p.add_argument("out", type=Path)
    p.add_argument(
        "--mm-per-unit",
        type=float,
        default=10.0,
        help="scene scale; at 10 a pixel covers about as much of the object as in the mini scenes",
    )
    p.add_argument("--holdout-every", type=int, default=8, help="hold out every N-th test frame")
    p = sub.add_parser("real", help="build a scene from a mini-mesh capture with masks")
    p.add_argument("capture", type=Path, help="dir with sparse/, images_orig/ or images/, masks/")
    p.add_argument("out", type=Path)
    p.add_argument("--max-side", type=int, default=1920)
    p.add_argument("--holdout-every", type=int, default=8)
    p.add_argument(
        "--gt-mesh", type=Path, help="ground-truth mesh of the object; adds geometry metrics"
    )
    p.add_argument("--height-mm", type=float, default=32.0, help="GT height in the scene")
    p = sub.add_parser("colmap", help="write a scene's training cameras as a COLMAP model")
    p.add_argument("scene", type=Path)
    p.add_argument("out", type=Path, help="model directory, e.g. <run>/sparse")
    p = sub.add_parser("score", help="align a predicted mesh and write metrics.json")
    p.add_argument("scene", type=Path)
    p.add_argument("mesh", type=Path, help=".glb, .gltf, .obj or .ply")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--frame",
        type=Path,
        help="mesh_frame.json of an SDF run trained on the scene's cameras (--poses given): place "
        "the .glb/.gltf mesh by it instead of by ICP",
    )
    p.add_argument("--meta", type=Path, help="JSON with name, views, poses, time_s")
    p.add_argument(
        "--relit",
        action="store_true",
        help="also render GT and prediction under --relit-hdris and compare (GPU advised)",
    )
    p.add_argument(
        "--relit-hdris",
        nargs="+",
        default=list(RELIT_HDRIS),
        metavar="HDRI",
        help="Poly Haven HDRI slugs or .hdr/.exr files that do not light the scene",
    )
    p = sub.add_parser("photos", help="score renders of held-out views against the photos")
    p.add_argument("gt", type=Path, help="the held-out photos")
    p.add_argument("pred", type=Path, help="the renders, each named like its photo")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--scene", help="scene name in metrics.json (default: name of GT)")
    p.add_argument("--meta", type=Path, help="JSON with name, time_s and the like")
    p.add_argument(
        "--split", type=Path, required=True, help="transforms.json; its test_filenames are scored"
    )
    p = sub.add_parser("train-points", help="SfM points from the training photos only")
    p.add_argument("sparse", type=Path, help="COLMAP model of all photos")
    p.add_argument("images", type=Path, help="the photos it names")
    p.add_argument("out", type=Path)
    p.add_argument("--train", type=Path, required=True, help="JSON list of the training photos")
    p.add_argument("--min-views", type=int, default=3, help="training photos a point needs")
    p = sub.add_parser("poses", help="check a scene's cameras against its masks by silhouettes")
    p.add_argument("scene", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--mesh", type=Path, help="predicted mesh, checked at the held-out cameras (default: GT)"
    )
    p.add_argument(
        "--placement",
        type=Path,
        help="places --mesh in the scene: a score metrics.json, or a JSON with the dataparser's "
        "transform and scale_factor (default: --mesh is in the scene frame)",
    )
    p = sub.add_parser("report", help="Markdown table of metrics.json files")
    p.add_argument("metrics", type=Path, nargs="+")
    p = sub.add_parser("pack", help="pack scenes into tars for download, one per scene")
    p.add_argument("scenes", type=Path, nargs="+")
    p.add_argument("--out", type=Path, required=True, help="writes <out>/<scene>.tar")
    p = sub.add_parser("fetch", help="download and unpack the scenes of a TSV table")
    p.add_argument("table", type=Path, help="e.g. scripts/benchmark-scenes.tsv")
    p.add_argument("root", type=Path, help="writes <root>/scenes/<scene>")
    p.add_argument("--only", nargs="+", metavar="SCENE", help="these scenes only")
    args = parser.parse_args(argv)
    if args.cmd in {"synthetic", "assets", "polyhaven"}:
        if args.turntable and not args.hdri:
            parser.error("--turntable needs --hdri")
        opts = dict(
            per_ring=args.per_ring,
            width=args.width,
            height=args.height,
            hfov=args.hfov,
            holdout_every=args.holdout_every,
            hdri=fetch_hdri(args.hdri) if args.hdri else None,
            turntable=args.turntable,
        )
        if args.cmd == "synthetic":
            prepare_synthetic(args.asset, args.out, args.height_mm, **opts)
        elif args.cmd == "assets":
            build_assets(args.table, args.root, **opts)
        else:
            for slug in args.slugs:
                gltf = fetch_polyhaven_model(slug, args.root / "assets" / slug)
                scene = args.root / "scenes" / scene_name(slug, opts["hdri"], args.turntable)
                if not (scene / "reference" / "scene.json").exists():
                    print(f"rendering {scene.name}")
                    prepare_synthetic(gltf, scene, args.height_mm, **opts)
    elif args.cmd == "nerf":
        prepare_nerf(args.dataset, args.blend, args.out, args.mm_per_unit, args.holdout_every)
    elif args.cmd == "real":
        prepare_real(args)
    elif args.cmd == "colmap":
        colmap_model(args.scene, args.out)
    elif args.cmd == "score":
        score(args)
    elif args.cmd == "photos":
        score_photos(args)
    elif args.cmd == "train-points":
        training_points(args)
    elif args.cmd == "poses":
        if args.placement and not args.mesh:
            parser.error("--placement needs --mesh")
        check_poses(args)
    elif args.cmd == "pack":
        print("scene\tsha256\tbytes")
        for scene in args.scenes:
            tar = args.out / f"{scene.name}.tar"
            print(f"{scene.name}\t{pack_scene(scene, tar)}\t{tar.stat().st_size}", flush=True)
    elif args.cmd == "fetch":
        fetch_scenes(args.table, args.root, args.only)
    else:
        sys.stdout.write(report(args.metrics))
    return 0


if __name__ == "__main__":
    sys.exit(main())
