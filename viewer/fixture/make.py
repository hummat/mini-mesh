#!/usr/bin/env python3
"""Write the viewer's test data into viewer/fixture/data.

A made-up object (a block with a tower, so that no mirror image or quarter turn of it looks
right) seen by 24 cameras: a processed dataset with an SDF and a splat experiment, a benchmark
comparison and one recorded run. Every frame of reference differs from the others by a rotation,
a scale and a shift, so a transform that is left out shows.

The data is committed; run this again only when a format changes:

    uv run --with "open3d>=0.19" python viewer/fixture/make.py
"""

from __future__ import annotations

import json
import shutil
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(REPO / "scripts"), str(REPO / "viewer" / "backend")]
import benchmark_viewer  # noqa: E402
import prep_viewer  # noqa: E402
from mini_mesh_viewer.journal import Sequencer  # noqa: E402
from mini_mesh_viewer.protocol import (  # noqa: E402
    AttemptData,
    AttemptEvent,
    AttemptRecord,
    RunRecord,
    RunSpec,
    dump,
)

RUN = "20261221T120000Z-0f1c7e5a"
START = 1_797_854_400_000  # ms
W, H, F, CX, CY = 160, 120, 170.0, 84.0, 57.0  # the principal point is off centre
VIEWS = 24
DROPS_PART, UNPOSED, EMPTY, CUT_OFF = 4, 7, 12, 18  # input images with a problem
# Boxes (low corner, high corner) in the object's own frame, z up.
BLOCK = ((-1.0, -0.6, 0.0), (1.0, 0.6, 0.8))
TOWER = ((0.3, -0.4, 0.8), (0.9, 0.2, 2.0))
FLOATER = ((-1.7, 0.9, 1.4), (-1.5, 1.1, 1.6))
FACE_COLOURS = np.array(
    [[196, 92, 60], [120, 52, 38], [72, 132, 170], [40, 82, 120], [226, 196, 110], [90, 90, 96]]
)  # +x, -x, +y, -y, +z, -z


def similarity(scale: float, axis: tuple, angle: float, shift: tuple) -> np.ndarray:
    k = np.asarray(axis, float) / np.linalg.norm(axis)
    cross = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    matrix = np.eye(4)
    matrix[:3, :3] = scale * (
        np.eye(3) + np.sin(angle) * cross + (1 - np.cos(angle)) * cross @ cross
    )
    matrix[:3, 3] = shift
    return matrix


def move(matrix: np.ndarray, points: np.ndarray) -> np.ndarray:
    return points @ matrix[:3, :3].T + matrix[:3, 3]


def move_pose(matrix: np.ndarray, c2w: np.ndarray) -> np.ndarray:
    out = matrix @ c2w
    out[:3, :3] /= np.cbrt(np.linalg.det(matrix[:3, :3]))
    return out


TO_SFM = similarity(1.7, (1, 2, 0.5), 1.1, (0.4, -1.2, 2.0))  # object frame to the COLMAP model
APPLIED = np.array([[1.0, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]])  # to `data`
DATA_TO_TRAIN = similarity(0.28, (0, 0.3, 1), 0.6, (-0.1, 0.5, 0.35))
SFM_TO_TRAIN = DATA_TO_TRAIN @ APPLIED
TO_TRAIN = SFM_TO_TRAIN @ TO_SFM


def look_at(eye: np.ndarray, target: np.ndarray) -> np.ndarray:
    """OpenCV camera-to-world."""
    forward = (target - eye) / np.linalg.norm(target - eye)
    right = np.cross(forward, [0, 0, 1])
    right /= np.linalg.norm(right)
    c2w = np.eye(4)
    c2w[:3, :3] = np.stack([right, np.cross(forward, right), forward], -1)
    c2w[:3, 3] = eye
    return c2w


def cameras() -> list[np.ndarray]:
    poses = []
    for i in range(VIEWS):
        angle, height = 2 * np.pi * i / 12, 1.0 if i < 12 else 3.4
        radius = 4.6 if i + 1 != CUT_OFF else 2.9
        eye = np.array([radius * np.cos(angle), radius * np.sin(angle), height])
        poses.append(look_at(eye, np.array([0.1, 0, 0.8])))
    return poses


def render(c2w: np.ndarray, boxes: tuple = (BLOCK, TOWER)) -> tuple[np.ndarray, np.ndarray]:
    """RGB image and the index of the box each pixel shows (-1: none)."""
    rgb, shown, _ = render_view(c2w, boxes, W, H, (F, F, CX, CY))
    return rgb, shown


def render_view(
    c2w: np.ndarray, boxes: tuple, width: int, height: int, intrinsics: tuple
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """As render, from any pinhole camera (fx, fy, cx, cy), and the depth along its axis."""
    fx, fy, cx, cy = intrinsics
    v, u = np.mgrid[0:height, 0:width] + 0.5
    rays = np.stack([(u - cx) / fx, (v - cy) / fy, np.ones_like(u)], -1) @ c2w[:3, :3].T
    eye = c2w[:3, 3]
    nearest, shown = np.full((height, width), np.inf), np.full((height, width), -1)
    rgb = np.empty((height, width, 3))
    rgb[:] = (150, 156, 160)
    for index, (lo, hi) in enumerate(boxes):
        a, b = (np.array(lo) - eye) / rays, (np.array(hi) - eye) / rays
        enter = np.minimum(a, b)
        near, axis = enter.max(-1), enter.argmax(-1)
        hit = (near < np.maximum(a, b).min(-1)) & (near < nearest)
        direction = np.take_along_axis(rays, axis[..., None], -1)[..., 0]
        point = eye + rays * near[..., None]
        checks = np.floor(point * 4 + 1e-6).sum(-1) % 2
        colour = FACE_COLOURS[2 * axis + (direction > 0)] * (0.8 + 0.2 * checks)[..., None]
        rgb[hit], nearest[hit], shown[hit] = colour[hit], near[hit], index
    return rgb.astype(np.uint8), shown, nearest


def quads(boxes: tuple) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Corners (n, 4, 3) of the BOXES' faces, their normals and their index in FACE_COLOURS."""
    corners, normals, faces = [], [], []
    for lo, hi in boxes:
        for axis in range(3):
            for negative in (0, 1):
                u, v = (axis + 1) % 3, (axis + 2) % 3
                if negative:
                    u, v = v, u
                quad = np.tile(np.array(lo if negative else hi), (4, 1))
                for k, (su, sv) in enumerate(((0, 0), (1, 0), (1, 1), (0, 1))):
                    quad[k, u], quad[k, v] = (lo, hi)[su][u], (lo, hi)[sv][v]
                normal = np.zeros(3)
                normal[axis] = -1 if negative else 1
                corners.append(quad)
                normals.append(normal)
                faces.append(2 * axis + negative)
    return np.array(corners), np.array(normals), np.array(faces)


def triangles(boxes: tuple) -> tuple[np.ndarray, np.ndarray]:
    corners, _, _ = quads(boxes)
    faces = np.arange(len(corners))[:, None, None] * 4 + np.array([[0, 1, 2], [0, 2, 3]])
    return corners.reshape(-1, 3), faces.reshape(-1, 3)


def textures() -> dict[str, Image.Image]:
    """Atlases of 3 x 2 tiles, one per face direction: checkers, a metallic half, bumps."""
    size = 32
    y, x = np.mgrid[0 : 2 * size, 0 : 3 * size]
    tile = (y // size) * 3 + x // size
    checks = (x // 8 + y // 8) % 2
    base = FACE_COLOURS[tile] * (0.75 + 0.25 * checks)[..., None]
    orm = np.stack([np.full_like(x, 255), 60 + 150 * checks, 255 * (tile == 4)], -1)
    bump = np.stack([0.4 * np.sin(x * np.pi / 4), 0.4 * np.sin(y * np.pi / 4)], -1)
    normal = np.concatenate([bump, np.sqrt(1 - (bump**2).sum(-1, keepdims=True))], -1)
    arrays = {"basecolor": base, "orm": orm, "normal": normal * 127.5 + 127.5}
    return {name: Image.fromarray(a.astype(np.uint8)) for name, a in arrays.items()}


def uv_of(faces: np.ndarray) -> np.ndarray:
    corner = np.array([[0.05, 0.95], [0.95, 0.95], [0.95, 0.05], [0.05, 0.05]])
    origin = np.stack([faces % 3, faces // 3], -1)[:, None]
    return ((origin + corner) / [3, 2]).reshape(-1, 2)


def write_glb(path: Path, boxes: tuple, place: np.ndarray) -> None:
    corners, normals, faces = quads(boxes)
    rotation = place[:3, :3] / np.cbrt(np.linalg.det(place[:3, :3]))
    arrays = [
        move(place, corners.reshape(-1, 3)).astype("<f4"),
        np.repeat(normals @ rotation.T, 4, 0).astype("<f4"),
        uv_of(faces).astype("<f4"),
        triangles(boxes)[1].astype("<u2").ravel(),
    ]
    blobs = [a.tobytes() for a in arrays]
    for name, image in textures().items():
        with tempfile.TemporaryFile() as file:
            image.save(file, "PNG")
            file.seek(0)
            blobs.append(file.read())
        assert name
    views, data = [], b""
    for blob in blobs:
        views.append({"buffer": 0, "byteOffset": len(data), "byteLength": len(blob)})
        data += blob + b"\0" * (-len(blob) % 4)
    accessors = [
        {
            "bufferView": i,
            "componentType": 5123 if a.ndim == 1 else 5126,
            "count": len(a),
            "type": "SCALAR" if a.ndim == 1 else f"VEC{a.shape[1]}",
        }
        for i, a in enumerate(arrays)
    ]
    accessors[0] |= {"min": arrays[0].min(0).tolist(), "max": arrays[0].max(0).tolist()}
    doc = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [
            {
                "primitives": [
                    {
                        "attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2},
                        "indices": 3,
                        "material": 0,
                    }
                ]
            }
        ],
        "materials": [
            {
                "pbrMetallicRoughness": {
                    "baseColorTexture": {"index": 0},
                    "metallicRoughnessTexture": {"index": 1},
                },
                "normalTexture": {"index": 2},
            }
        ],
        "textures": [{"source": i} for i in range(3)],
        "images": [{"bufferView": 4 + i, "mimeType": "image/png"} for i in range(3)],
        "accessors": accessors,
        "bufferViews": views,
        "buffers": [{"byteLength": len(data)}],
    }
    text = json.dumps(doc).encode()
    text += b" " * (-len(text) % 4)
    header = struct.pack("<4sII", b"glTF", 2, 28 + len(text) + len(data))
    path.write_bytes(
        header
        + struct.pack("<II", len(text), 0x4E4F534A)
        + text
        + struct.pack("<II", len(data), 0x004E4942)
        + data
    )


def write_obj(path: Path, place: np.ndarray) -> None:
    corners, _, faces = quads((BLOCK, TOWER))
    lines = [f"mtllib {path.stem}.mtl", "usemtl object"]
    lines += ["v {:.6f} {:.6f} {:.6f}".format(*p) for p in move(place, corners.reshape(-1, 3))]
    lines += [f"vt {u:.6f} {1 - v:.6f}" for u, v in uv_of(faces)]
    lines += [
        "f " + " ".join(f"{i + 1}/{i + 1}" for i in face)
        for face in triangles((BLOCK, TOWER))[1].tolist()
    ]
    path.write_text("\n".join(lines) + "\n")
    path.with_suffix(".mtl").write_text("newmtl object\nKd 1 1 1\nmap_Kd texture.png\n")
    textures()["basecolor"].save(path.with_name("texture.png"))


def write_ply(path: Path, columns: dict[str, np.ndarray], faces: np.ndarray | None = None) -> None:
    kinds = {"f": "float", "u": "uchar"}
    count = len(next(iter(columns.values())))
    header = ["ply", "format binary_little_endian 1.0", f"element vertex {count}"]
    header += [f"property {kinds[c.dtype.kind]} {name}" for name, c in columns.items()]
    if faces is not None:
        header += [f"element face {len(faces)}", "property list uchar int vertex_indices"]
    table = np.zeros(count, [(name, c.dtype.str) for name, c in columns.items()])
    for name, column in columns.items():
        table[name] = column
    body = table.tobytes()
    for face in [] if faces is None else faces.tolist():
        body += struct.pack("<B3i", 3, *face)
    path.write_bytes("\n".join([*header, "end_header\n"]).encode() + body)


def xyz_columns(points: np.ndarray) -> dict[str, np.ndarray]:
    return {axis: points[:, i].astype("<f4") for i, axis in enumerate("xyz")}


def surface_points(count: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Points on the object, spread by area, and their colours."""
    rng = np.random.default_rng(seed)
    corners, _, faces = quads((BLOCK, TOWER))
    a, b = corners[:, 1] - corners[:, 0], corners[:, 3] - corners[:, 0]
    area = np.linalg.norm(np.cross(a, b), axis=1)
    pick = rng.choice(len(corners), count, p=area / area.sum())
    s, t = rng.random((2, count, 1))
    points = corners[pick, 0] + s * a[pick] + t * b[pick]
    shade = 0.8 + 0.2 * (np.floor(points * 4).sum(1, keepdims=True) % 2)
    return points, (FACE_COLOURS[faces[pick]] * shade).astype(np.uint8)


def write_model(folder: Path, poses: dict[str, np.ndarray], points: np.ndarray, rgb) -> None:
    """A binary COLMAP model of the POSES (OpenCV, object frame) by image name."""
    folder.mkdir(parents=True, exist_ok=True)
    camera = struct.pack("<QiiQQ4d", 1, 1, 1, W, H, F, F, CX, CY)
    (folder / "cameras.bin").write_bytes(camera)
    data = struct.pack("<Q", len(poses))
    for i, (name, pose) in enumerate(poses.items(), start=1):
        c2w = move_pose(TO_SFM, pose)
        rotation = c2w[:3, :3].T
        # The rotation's quaternion is the eigenvector of this matrix (Bar-Itzhack).
        r = rotation
        k = np.array(
            [
                [r[0, 0] - r[1, 1] - r[2, 2], 0, 0, 0],
                [r[0, 1] + r[1, 0], r[1, 1] - r[0, 0] - r[2, 2], 0, 0],
                [r[0, 2] + r[2, 0], r[1, 2] + r[2, 1], r[2, 2] - r[0, 0] - r[1, 1], 0],
                [r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1], np.trace(r)],
            ]
        )
        x, y, z, w = np.linalg.eigh(k)[1][:, -1]
        data += struct.pack("<i7di", i, w, x, y, z, *(-rotation @ c2w[:3, 3]), 1)
        data += name.encode() + b"\0" + struct.pack("<Q", 0)
    (folder / "images.bin").write_bytes(data)
    data = struct.pack("<Q", len(points))
    for i, (p, c) in enumerate(zip(move(TO_SFM, points), rgb.tolist(), strict=True), start=1):
        data += struct.pack("<Q3d3BdQ", i, *p, *c, 0.5, 0)
    (folder / "points3D.bin").write_bytes(data)


def write_dataset(root: Path) -> None:
    for name in ("images", "images_orig", "masks"):
        (root / name).mkdir(parents=True)
    poses, frames = cameras(), []
    for i, pose in enumerate(poses, start=1):
        rgb, shown = render(pose)
        mask = shown >= 0
        if i == DROPS_PART:  # the mask misses the tower and half of the block
            mask = (shown == 0) & (np.arange(W) < CX)
        if i == EMPTY:
            mask[:] = False
        # Photos, masks and SfM keep the video's names; processing numbers the frames anew.
        photo, name = f"{i:04d}.png", f"frame_{i:05d}.png"
        alpha = Image.fromarray((255 * mask).astype(np.uint8))
        Image.fromarray(rgb).save(root / "images_orig" / photo)
        alpha.save(root / "masks" / photo)
        image = Image.fromarray(rgb)
        image.putalpha(alpha)
        image.save(root / "images" / name)
        if i != UNPOSED:
            c2w = APPLIED @ move_pose(TO_SFM, pose) @ np.diag([1, -1, -1, 1])
            frames.append({"file_path": f"images/{name}", "transform_matrix": c2w.tolist()})

    points, rgb = surface_points(500, 0)
    ground = np.random.default_rng(1).uniform([-2.5, -2.5, 0], [2.5, 2.5, 0], (150, 3))
    points = np.concatenate([points, ground])
    rgb = np.concatenate([rgb, np.full((150, 3), 150, np.uint8)])
    posed = {f"{i:04d}.png": p for i, p in enumerate(poses, start=1) if i != UNPOSED}
    write_model(root / "sparse" / "0", posed, points, rgb)
    colours = {name: rgb[:, i] for i, name in enumerate(("red", "green", "blue"))}
    write_ply(root / "sparse_pc.ply", xyz_columns(move(APPLIED @ TO_SFM, points)) | colours)
    transforms = {
        "w": W,
        "h": H,
        "fl_x": F,
        "fl_y": F,
        "cx": CX,
        "cy": CY,
        "camera_model": "OPENCV",
        "applied_transform": APPLIED[:3].tolist(),
        "ply_file_path": "sparse_pc.ply",
        "fg_mask_from_alpha": True,
        "frames": frames,
    }
    (root / "transforms.json").write_text(json.dumps(transforms, indent=1))

    run = root / "train" / "statue" / "neus-facto" / "run"
    run.mkdir(parents=True)
    scale = float(np.cbrt(np.linalg.det(SFM_TO_TRAIN[:3, :3])))
    transform = (SFM_TO_TRAIN[:3] / scale).tolist()
    frame = {"scale_factor": scale, "transform": transform, "masked": True, "frames": []}
    (run / "mesh_frame.json").write_text(json.dumps(frame, indent=1))
    (run / "config.yml").write_text(
        "trainer:\n  max_num_iterations: 10001\npipeline:\n  model:\n    appearance: pbr\n"
    )
    write_glb(run / "mesh.glb", (BLOCK, TOWER, FLOATER), TO_TRAIN)
    write_glb(run / "mesh.clean.glb", (BLOCK, TOWER), TO_TRAIN)
    write_obj(run / "mesh.obj", TO_TRAIN)
    vertices, faces = triangles((BLOCK, TOWER, FLOATER))
    write_ply(run / "mesh.ply", xyz_columns(move(TO_TRAIN, vertices)), faces)
    (run / "orbit_frames").mkdir()
    for i in range(12):
        angle = 2 * np.pi * i / 12
        eye = np.array([4.4 * np.cos(angle), 4.4 * np.sin(angle), 1.8])
        picture = Image.fromarray(render(look_at(eye, np.array([0, 0, 0.9])))[0])
        picture.save(run / "orbit_frames" / f"{i:05d}.jpg", quality=85)

    run = root / "train" / "statue" / "splatfacto" / "run"
    run.mkdir(parents=True)
    (run / "dataparser_transforms.json").write_text(
        json.dumps({"transform": transform, "scale": scale}, indent=1)
    )
    (run / "config.yml").write_text("max_num_iterations: 30000\n")
    points, rgb = surface_points(1500, 2)
    columns = xyz_columns(move(TO_TRAIN, points))
    colours = {name: rgb[:, i] for i, name in enumerate(("red", "green", "blue"))}
    write_ply(run / "point_cloud.ply", columns | colours)
    size = 0.045 * np.cbrt(np.linalg.det(TO_TRAIN[:3, :3]))
    flat = {name: np.zeros(len(points), "<f4") for name in ("nx", "ny", "nz")}
    dc = (rgb / 255 - 0.5) / 0.28209479177387814  # of the zeroth spherical harmonic
    columns |= flat | {f"f_dc_{i}": dc[:, i].astype("<f4") for i in range(3)}
    columns["opacity"] = np.full(len(points), 3.0, "<f4")
    columns |= {f"scale_{i}": np.full(len(points), np.log(size), "<f4") for i in range(3)}
    columns |= {f"rot_{i}": np.full(len(points), float(i == 0), "<f4") for i in range(4)}
    write_ply(run / "splat.ply", columns)


def write_comparison(out: Path, dataset: Path, work: Path) -> None:
    """What scripts/benchmark_viewer.py makes of two scored runs, with the files next to it."""
    to_mm = np.diag([20.0, 20.0, 20.0, 1.0])
    reference, given = (work / "scenes" / "statue" / name for name in ("reference", "input"))
    reference.mkdir(parents=True)
    (given / "images").mkdir(parents=True)
    vertices, faces = triangles((BLOCK, TOWER))
    np.savez(reference / "gt_mesh.npz", vertices=move(to_mm, vertices), faces=faces)
    poses = cameras()
    names = [f"{i:04d}" for i in range(VIEWS)]
    frames = [
        {"name": name, "c2w": move_pose(to_mm, pose).tolist()}
        for name, pose in zip(names, poses, strict=True)
    ]
    (reference / "scene.json").write_text(json.dumps({"frames": frames, "units": "mm"}))
    views = names[:12:3]
    (given / "views.json").write_text(json.dumps({"4": views}))
    for name in views:
        Image.fromarray(render(poses[int(name)])[0]).save(given / "images" / f"{name}.png")

    # `benchmark.py score` fits meshes after turning their glTF axes to z up.
    alignment = to_mm @ np.linalg.inv(TO_TRAIN) @ benchmark_viewer.ZUP_TO_GLTF
    metrics = []
    train = dataset / "train" / "statue" / "neus-facto" / "run"
    rough = similarity(1.0, (0, 1, 0), 0.02, (0.01, 0, 0)) @ TO_TRAIN  # a slightly wrong result
    write_glb(work / "rough.glb", (BLOCK, TOWER, FLOATER), rough)
    for name, mesh, score in (
        ("mini-mesh", train / "mesh.clean.glb", 0.91),
        ("another method", work / "rough.glb", 0.62),
    ):
        path = work / name / "metrics.json"
        path.parent.mkdir()
        row = {
            "scene": "statue",
            "mesh": str(mesh),
            "method": {"name": name, "views": None},
            "alignment": {"matrix": alignment.tolist()},
            "geometry": {
                "fscore_0.25mm": score,
                "fscore_0.1mm_visible": score - 0.2,
                "chamfer_mm": 0.4 - 0.3 * score,
                "normal_off_30deg": 0.3 - 0.3 * score,
            },
            "images": {"iou": score + 0.05, "psnr": 20 + 10 * score, "lpips": 0.3 - 0.25 * score},
        }
        path.write_text(json.dumps(row))
        metrics.append(path)
    built = work / "view"
    benchmark_viewer.build(metrics, work / "scenes", built)
    listed = json.loads((built / "files.json").read_text())
    for name, target in listed.items():
        (out / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(built / target, out / name)
    shutil.copyfile(built / "manifest.json", out / "manifest.json")
    (out / "files.json").write_text(json.dumps({name: name for name in listed}, indent=1))


def train_offer(root: Path, run: str) -> dict:
    """What the live hook says first about the training in RUN."""
    frame = json.loads((root / run / "mesh_frame.json").read_text())
    return {
        "run": run,
        "start_step": 0,
        "steps": 10000,
        "train_share": 0.9,
        "channels": ["rgb", "depth", "normal", "accumulation"],
        "snapshots": "periodic",
        "snapshot_every": 2500,
        "transform": frame["transform"],
        "scale_factor": frame["scale_factor"],
    }


def scalars_at(step: int) -> dict[str, float | None]:
    """Made-up curves under the names the trainer uses."""
    fall, wave = float(np.exp(-step / 2500)), 0.02 * float(np.sin(step / 90))
    values: dict[str, float | None] = {
        "Train Loss": 0.05 + 0.4 * fall + wave * fall,
        "Train Loss Dict/rgb_loss": 0.02 + 0.3 * fall + wave * fall,
        "Train Loss Dict/eikonal_loss": 0.03 + 0.1 * fall if step != 900 else None,
        "Train Metrics Dict/psnr": 31 - 17 * fall + 20 * wave,
        "Train Rays / Sec": 60000 + 3e5 * wave,
        "learning_rate/fields": 5e-4 * min(1.0, step / 500) * (0.95 * fall + 0.05),
    }
    if step and step % 2500 == 0:
        values["Eval Images Metrics/psnr"] = 29 - 15 * fall
    return values


def write_eval(folder: Path, step: int) -> list[Path]:
    """The evaluation images of STEP, truth beside prediction, which sharpens over training."""
    folder.mkdir(parents=True)
    view = cameras()[step // 2500]
    truth, shown = render(view)
    small = Image.fromarray(truth).resize((W * step // 10000, H * step // 10000))
    pair = np.concatenate([truth, np.asarray(small.resize((W, H)))], 1)
    paths = [folder / "img.jpg", folder / "accumulation.jpg"]
    Image.fromarray(pair).save(paths[0], quality=85)
    Image.fromarray((255 * (shown >= 0)).astype(np.uint8)).save(paths[1], quality=85)
    return paths


def write_snapshot(path: Path, step: int) -> None:
    """The mesh at STEP: the tower grows until the end."""
    low, high = TOWER
    height = low[2] + (high[2] - low[2]) * step / 10000
    vertices, faces = triangles((BLOCK, (low, (*high[:2], height))))
    path.parent.mkdir(parents=True, exist_ok=True)
    write_ply(path, xyz_columns(move(TO_TRAIN, vertices)), faces)


def record_run(root: Path, comparison: Path) -> None:
    """A finished run of ROOT: the producers' records, sequenced as the supervisor does it."""
    run_dir = root / ".mini-mesh" / "runs" / RUN
    attempt = run_dir / "attempts" / "1"
    (attempt / "producers").mkdir(parents=True)
    spec = RunSpec(
        root="data", input="statue/images_orig", mode="local", preset="object-draft", name="statue"
    )
    (run_dir / "run.json").write_text(dump(RunRecord(run=RUN, created=START, spec=spec)))
    argv = ["/opt/mini-mesh/scripts/run.sh", "--input", "/data/statue/images_orig"]
    argv += ["--preset", "object-draft", "--exp-name", "statue"]
    record = AttemptRecord(
        run=RUN,
        attempt=1,
        created=START,
        argv=argv,
        mode="local",
        dataset="/data/statue",
        repo="/opt/mini-mesh",
        mini_mesh="v0.0.0-fixture",
    )
    (attempt / "attempt.json").write_text(dump(record))
    prep_viewer.write_dir(prep_viewer.build(root / "transforms.json"), attempt / "artifacts/prep")
    shutil.copytree(comparison, attempt / "artifacts/scores")
    # A model of the first eight images, as the live SfM view shows while mapping goes on.
    early = attempt / "early"
    poses = {f"frame_{i:05d}.png": p for i, p in enumerate(cameras()[:8], start=1) if i != UNPOSED}
    write_model(early, poses, *surface_points(200, 3))
    scores = [round(100 + 40 * float(np.sin(i / 3)), 2) for i in range(VIEWS * 5)]
    windows = [[5 * i, 5 * i + 5] for i in range(VIEWS)]
    picks = [max(range(a, b), key=lambda i: scores[i]) for a, b in windows]
    sharpness = {"fps": 10.0, "scores": scores, "windows": windows, "picks": picks}
    (attempt / "artifacts" / "sharpness.json").write_text(json.dumps(sharpness))

    records, clock = [], START

    def say(kind: str, seconds: float, **data) -> None:
        nonlocal clock
        clock += round(seconds * 1000)
        records.append(
            {
                "pv": 1,
                "producer": "run.sh",
                "pseq": len(records) + 1,
                "t": clock,
                "type": kind,
                "data": data,
            }
        )

    def offer(role: str, *files: Path, key: str | None = None, **meta) -> None:
        names = [str(path.relative_to(root)) for path in files]
        say("artifact", 0.2, role=role, files=names, key=key, meta=meta)

    say("versions", 0.5, **{"mini-mesh": "v0.0.0-fixture", "sdfstudio": "0.12.0"})
    say("stage", 0.1, stage="video", state="running")
    say("video.probe", 0.3, duration=12.0, fps=10.0, width=W, height=H, frames=120)
    pictures = sorted((root / "images_orig").iterdir())
    offer("frames", *pictures[:12], key="frames/1")
    offer("frames", *pictures[12:], key="frames/2")
    offer("sharpness", attempt / "artifacts" / "sharpness.json")
    say("progress", 0.1, stage="video", task="Extracting frames", done=24, total=24, unit="frames")
    say("stage", 1, stage="video", state="done")
    say("stage", 0.1, stage="sfm", state="running")
    say("progress", 8, stage="sfm", task="Mapping", done=8, total=24, unit="images")
    model = root / "sparse" / "0"
    parts = ("images.bin", "cameras.bin", "points3D.bin")
    offer("sfm_model", *(early / p for p in parts), key="sfm", total=VIEWS)
    say("progress", 9, stage="sfm", task="Mapping", done=23, total=24, unit="images")
    offer("sfm_model", *(model / p for p in parts), key="sfm", total=VIEWS, final=True)
    say("stage", 1, stage="sfm", state="done")
    say("stage", 0.1, stage="process", state="running")
    offer("masks", *sorted((root / "masks").iterdir()), key="masks/1")
    offer("transforms", root / "transforms.json")
    prep = attempt / "artifacts" / "prep"
    others = [p for p in sorted(prep.rglob("*")) if p.is_file() and p.name != "prep.json"]
    offer("prep", prep / "prep.json", *others)
    say("stage", 2, stage="process", state="done")
    say("stage", 0.1, stage="train", state="running")
    run = root / "train" / "statue" / "neus-facto" / "run"
    say("train.config", 5, **train_offer(root, str(run.relative_to(root))))
    for step in range(100, 10001, 100):
        say("scalars", 6, step=step, values=scalars_at(step))
        if step % 500 == 0:
            say("progress", 0, stage="train", task="Training", done=step, total=10000, unit="steps")
        if step % 2500:
            continue
        if step > 2500:
            say("checkpoint", 0, step=step - 2500, present=False)
        say("checkpoint", 0.1, step=step, present=True)
        pictures = write_eval(attempt / "artifacts" / "eval" / f"{step:06d}", step)
        offer("eval_image", *pictures, key=f"eval/{step}", step=step)
        if step == 7500:
            say("snapshot.skipped", 0.1, step=step, reason="the last one was not finished")
        else:
            snapshot = attempt / "artifacts" / "snapshots" / f"mesh_{step:06d}.ply"
            write_snapshot(snapshot, step)
            offer("mesh_snapshot", snapshot, key=f"snapshot/{step // 2500}", step=step)
    say("stage", 5, stage="train", state="done")
    say("stage", 0.1, stage="export", state="running")
    offer("mesh_frame", run / "mesh_frame.json")
    offer("mesh", run / "mesh.obj", run / "mesh.mtl", run / "texture.png")
    offer("mesh", run / "mesh.glb")
    offer("mesh", run / "mesh.clean.glb", preferred=True)
    offer("orbit_frames", *sorted((run / "orbit_frames").iterdir()), key="orbit")
    say("stage", 30, stage="export", state="done")
    say("stage", 0.1, stage="score", state="running")
    offer("scores", *(attempt / "artifacts/scores" / n for n in ("manifest.json", "files.json")))
    say("stage", 60, stage="score", state="done")
    say("exit", 0.1, code=0)
    lines = "".join(json.dumps(r) + "\n" for r in records)
    (attempt / "producers" / "run.sh.4242.jsonl").write_text(lines)

    sequencer = Sequencer(attempt, RUN, root)
    sequencer.commit(AttemptEvent, "supervisor", AttemptData(state="started"), START)
    sequencer.poll(final=True)
    done = AttemptData(state="succeeded", exit_code=0)
    sequencer.commit(AttemptEvent, "supervisor", done, clock)
    sequencer.close()
    for path in (early, attempt / "artifacts" / "scores"):  # the registry keeps its own copies
        shutil.rmtree(path)
    said = [r for r in records if r["type"] not in ("artifact", "scalars")]
    log = [f"[{r['type']}] {json.dumps(r['data'])[:100]}" for r in said]
    (attempt / "log.txt").write_text("\n".join(log) + "\n")


def main() -> None:
    out = HERE / "data"
    shutil.rmtree(out, ignore_errors=True)
    write_dataset(out / "statue")
    with tempfile.TemporaryDirectory() as work:
        write_comparison(out / "comparison", out / "statue", Path(work))
    record_run(out / "statue", out / "comparison")


if __name__ == "__main__":
    main()
