#!/usr/bin/env python3
"""Write the bound of a masked object into its transforms.json.

Carves the object's visual hull from the masks in the images' alpha channel and
writes, in the world frame of `frames[].transform_matrix`:

    "object_bound": {"center": [x, y, z], "half_extents": [hx, hy, hz], "radius": r}

`center` and `half_extents` describe the hull's axis-aligned box (voxel extent
included), `radius` the largest distance from `center` to a hull voxel centre
plus half a voxel diagonal. The sdfstudio fork's dataparser scales the object
from it (`--object-radius`). When no hull is found the key is left out and the
dataparser falls back to its camera-based scale.

A voxel stays in the hull when it projects in front of the camera and inside the
image in at least half of all views, and inside the mask in at least 90% of
those views. Each voxel is tested as the sphere around it, so parts thinner than
a voxel survive. Carving runs twice: 64^3 over a cube seeded from the masks,
then 128^3 over the first hull's box; a hull that touches its grid's boundary is
carved again in a larger grid. The grid ends before the nearest camera, which
bounds the hull of an object photographed from one side. Around a large object
that limit can cut the object itself: when the box misses much of the masks, the
hull is carved without it, and that one counts if it ends inside its grid.

    python3 scripts/object_bound.py DATA/transforms.json
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import events
import numpy as np
from mesh_frame import project, read_mask
from PIL import Image

KEEP = 0.9  # share of the views that see a voxel whose mask must hold it
SEEN = 0.5  # share of all views that must see a voxel
MAX_SIDE = 320  # long side of the carving masks, in pixels
GRIDS = (64, 128)  # voxels along the longest side, per pass
MARGIN = 2  # first-pass voxels around the first hull's box
RETRIES = 3  # enlargements of a grid whose hull touches its boundary
MIN_VIEWS = 3
MAX_DILATE = 16  # largest voxel footprint, in mask pixels
SILHOUETTE_WARN = 0.98
CUT = 0.9  # a lower median share of the masks in the box: the nearest camera's limit cut the object


@dataclass
class View:
    name: str
    camera: dict  # mesh_frame.project camera, intrinsics in carving-mask pixels
    rotation: np.ndarray  # camera-to-world (3, 3), OpenGL axes
    origin: np.ndarray  # camera centre (3,)
    width: float  # image size in carving-mask pixels
    height: float
    near: np.ndarray  # distance in carving-mask pixels to the nearest foreground pixel
    samples: np.ndarray  # (n, 2) normalised undistorted image coordinates of foreground pixels


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Write the masked object's bound into transforms.json."
    )
    parser.add_argument(
        "transforms", type=Path, help="transforms.json; its images carry the mask in alpha"
    )
    return parser.parse_args(argv)


def pool(mask: np.ndarray, k: int) -> np.ndarray:
    """Max-pool MASK by K: a block is foreground when any of its pixels is."""
    h, w = mask.shape
    padded = np.zeros((-(-h // k) * k, -(-w // k) * k), bool)
    padded[:h, :w] = mask
    return padded.reshape(padded.shape[0] // k, k, padded.shape[1] // k, k).any(axis=(1, 3))


def foreground_distance(mask: np.ndarray, cap: int = MAX_DILATE) -> np.ndarray:
    """Chebyshev distance from each pixel to the nearest foreground pixel; 255 beyond CAP."""
    near = np.full(mask.shape, 255, np.uint8)
    grown = mask.copy()
    near[grown] = 0
    for d in range(1, cap + 1):
        rows = grown.copy()
        rows[1:] |= grown[:-1]
        rows[:-1] |= grown[1:]
        both = rows.copy()
        both[:, 1:] |= rows[:, :-1]
        both[:, :-1] |= rows[:, 1:]
        near[both & ~grown] = d
        grown = both
    return near


def undistort(
    xd: np.ndarray, yd: np.ndarray, distortion: tuple[float, ...]
) -> tuple[np.ndarray, np.ndarray]:
    """Invert the OpenCV distortion (k1, k2, k3, p1, p2) on normalised image coordinates."""
    k1, k2, k3, p1, p2 = distortion
    if not any(distortion):
        return xd, yd
    x, y = xd, yd
    for _ in range(20):
        r2 = x * x + y * y
        radial = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
        x = (xd - 2 * p1 * x * y - p2 * (r2 + 2 * x * x)) / radial
        y = (yd - p1 * (r2 + 2 * y * y) - 2 * p2 * x * y) / radial
    return x, y


def has_alpha(path: Path) -> bool:
    with Image.open(path) as image:
        return image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info


def camera(meta: dict, frame: dict, width: float, height: float) -> dict:
    """The mesh_frame.project camera of FRAME for its image at WIDTH x HEIGHT pixels."""

    def get(key: str, default: float | None = None) -> float:
        """A frame's camera parameter, else the file's."""
        return float(frame.get(key, meta.get(key, default)))

    # The intrinsics may refer to another image size than the file's.
    sx, sy = width / get("w"), height / get("h")
    k1, k2, k3, p1, p2 = (get(key, 0.0) for key in ("k1", "k2", "k3", "p1", "p2"))
    return {
        "c2w": np.asarray(frame["transform_matrix"], dtype=float)[:3],
        "fx": get("fl_x") * sx,
        "fy": get("fl_y") * sy,
        "cx": get("cx") * sx,
        "cy": get("cy") * sy,
        "distortion": [k1, k2, k3, 0.0, p1, p2],
    }


def make_view(meta: dict, frame: dict, mask: np.ndarray) -> View:
    """The view of FRAME, whose image's non-empty object MASK is given at the image's size."""
    full = camera(meta, frame, mask.shape[1], mask.shape[0])
    fx, fy, cx, cy = (full[key] for key in ("fx", "fy", "cx", "cy"))
    k1, k2, k3, _, p1, p2 = full["distortion"]
    k = max(1, round(max(mask.shape) / MAX_SIDE))
    # Foreground pixels at the carving-mask blocks' centres, for the seed and silhouette check.
    rows, cols = np.nonzero(mask[k // 2 :: k, k // 2 :: k])
    x, y = undistort(
        ((cols * k + k // 2 + 0.5) - cx) / fx,
        ((rows * k + k // 2 + 0.5) - cy) / fy,
        (k1, k2, k3, p1, p2),
    )
    return View(
        name=frame["file_path"],
        camera={**full, "fx": fx / k, "fy": fy / k, "cx": cx / k, "cy": cy / k},
        rotation=full["c2w"][:, :3],
        origin=full["c2w"][:, 3],
        width=mask.shape[1] / k,
        height=mask.shape[0] / k,
        near=foreground_distance(pool(mask, k)),
        samples=np.stack([x, y], -1),
    )


def load_views(meta: dict, root: Path) -> list[View]:
    """Views with a non-empty alpha mask."""
    views = []
    for frame in meta["frames"]:
        path = root / frame["file_path"]
        mask = read_mask(path) if has_alpha(path) else None
        if mask is not None and mask.any():
            views.append(make_view(meta, frame, mask))
    return views


def rays(view: View, xy: np.ndarray) -> np.ndarray:
    """World directions (n, 3) through normalised undistorted image coordinates XY (n, 2)."""
    # OpenGL camera: y up, looking down -z
    return np.stack([xy[:, 0], -xy[:, 1], -np.ones(len(xy))], -1) @ view.rotation.T


def seed(views: list[View]) -> tuple[np.ndarray, float]:
    """Point nearest to the rays through the mask centroids; a half-size that holds the object."""
    dirs = np.stack([rays(v, v.samples.mean(0, keepdims=True))[0] for v in views])
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    origins = np.stack([v.origin for v in views])
    projectors = np.eye(3) - dirs[:, :, None] * dirs[:, None, :]
    centre = np.linalg.lstsq(
        projectors.sum(0), np.einsum("nij,nj->i", projectors, origins), rcond=None
    )[0]
    halves = []
    for v, d in zip(views, dirs, strict=True):
        edge = rays(v, v.samples)
        edge /= np.linalg.norm(edge, axis=1, keepdims=True)
        angle = np.arccos(np.clip(edge @ d, -1, 1)).max()
        halves.append(np.linalg.norm(centre - v.origin) * np.tan(min(angle, 1.4)))
    return centre, 1.5 * float(np.percentile(halves, 90))


def reach(views: list[View], centre: np.ndarray) -> float:
    """Largest half-diagonal of a box about CENTRE in front of every camera facing CENTRE."""
    depths = np.array([-(centre - v.origin) @ v.rotation[:, 2] for v in views])
    return 0.9 * float(depths[depths > 0].min()) if (depths > 0).any() else np.inf


def grid(lo: np.ndarray, hi: np.ndarray, n: int) -> tuple[np.ndarray, float, tuple[int, ...]]:
    """Cubic voxel centres over [LO, HI], N along the longest side; their spacing and grid shape."""
    step = float((hi - lo).max()) / (n - 1)
    counts = np.minimum(np.ceil((hi - lo) / step - 1e-6).astype(int) + 1, n)
    mid = (lo + hi) / 2
    axes = [m + step * (np.arange(c) - (c - 1) / 2) for m, c in zip(mid, counts, strict=True)]
    points = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    return points, step, tuple(int(c) for c in counts)


def carve(points: np.ndarray, step: float, views: list[View]) -> np.ndarray:
    """Mask of the POINTS (voxel centres STEP apart) that stay in the visual hull."""
    n = len(views)
    max_unseen, max_missed = (1 - SEEN) * n, (1 - KEEP) * n
    footprint = step * np.sqrt(3) / 2  # sphere about the voxel
    alive = np.arange(len(points))
    candidates = points
    seen = np.zeros(len(points), np.int32)
    held = np.zeros(len(points), np.int32)
    # Spread the views so that hopeless voxels drop out early.
    order = np.random.default_rng(0).permutation(n)
    for i, view in enumerate(views[j] for j in order):
        uv, depth = project(candidates, view.camera)
        u, v = uv[:, 0], uv[:, 1]
        with np.errstate(invalid="ignore"):
            ok = (depth > 0) & (u >= 0) & (u < view.width) & (v >= 0) & (v < view.height)
        near = view.near[np.where(ok, v, 0).astype(np.intp), np.where(ok, u, 0).astype(np.intp)]
        # The voxel's sphere reaches a foreground pixel: the projection may sit anywhere in its
        # pixel, so a foreground pixel NEAR pixels away is at least NEAR - 1 away.
        reach_px = max(view.camera["fx"], view.camera["fy"]) * footprint
        seen += ok
        held += ok & ((near - 1.0) * depth <= reach_px)
        hopeful = (i + 1 - seen <= max_unseen) & (seen - held <= max_missed)
        if hopeful.sum() < 0.8 * len(hopeful):  # the final test drops the rest
            alive, candidates = alive[hopeful], candidates[hopeful]
            seen, held = seen[hopeful], held[hopeful]
    keep = np.zeros(len(points), bool)
    keep[alive] = (seen >= SEEN * n) & (held >= KEEP * seen)
    return keep


def hull(
    lo: np.ndarray, hi: np.ndarray, n: int, views: list[View], limited: bool
) -> tuple[np.ndarray, float, bool]:
    """Hull voxel centres in an N-voxel grid over [LO, HI], their spacing, and whether the hull
    still touches the grid after it was enlarged; a LIMITED grid stays in front of the cameras."""
    limit = reach(views, (lo + hi) / 2) if limited else np.inf
    attempt = 0
    while True:
        points, step, shape = grid(lo, hi, n)
        keep = carve(points, step, views).reshape(shape)
        touches = any(np.take(keep, i, axis=a).any() for a in range(3) for i in (0, -1))
        mid, half = (lo + hi) / 2, (hi - lo) / 2
        grown = min(2.0, limit / float(np.linalg.norm(half)))
        if not touches or attempt == RETRIES or grown <= 1.0:
            return points[keep.reshape(-1)], step, touches
        lo, hi = mid - grown * half, mid + grown * half
        attempt += 1


def carve_from(
    centre: np.ndarray, half: float, views: list[View], limited: bool
) -> tuple[np.ndarray, float, bool]:
    """The `hull` of the finest grid, or the first empty one, from a cube about CENTRE."""
    lo, hi = centre - half, centre + half
    voxels, step, touches = np.empty((0, 3)), 0.0, False
    for i, n in enumerate(GRIDS):
        if i:
            lo, hi = voxels.min(0) - MARGIN * step, voxels.max(0) + MARGIN * step
        voxels, step, touches = hull(lo, hi, n, views, limited)
        if not len(voxels):
            break
    return voxels, step, touches


def carve_object(views: list[View]) -> tuple[np.ndarray, float] | None:
    """The object's hull voxel centres and their spacing; None when the hull is empty."""
    centre, half = seed(views)
    near = reach(views, centre) / np.sqrt(3)
    voxels, step, touches = carve_from(centre, min(half, near), views, limited=True)
    if not len(voxels):
        return None
    if touches and np.median(shares(views, object_bound(voxels, step))) < CUT:
        wide, wide_step, wide_touches = carve_from(centre, half, views, limited=False)
        if len(wide) and not wide_touches:
            voxels, step, touches = wide, wide_step, False
    if touches:
        print("[WARN]: object hull touches its voxel grid; the bound may cut the object")
    return voxels, step


def object_bound(voxels: np.ndarray, step: float) -> dict:
    """transforms.json's `object_bound` of the hull VOXELS, centres STEP apart."""
    lo, hi = voxels.min(0), voxels.max(0)
    centre = (lo + hi) / 2
    return {
        "center": centre.tolist(),
        "half_extents": ((hi - lo) / 2 + step / 2).tolist(),
        "radius": float(np.linalg.norm(voxels - centre, axis=1).max() + step * np.sqrt(3) / 2),
    }


def silhouette(view: View, lo: np.ndarray, hi: np.ndarray) -> float:
    """Share of the view's foreground pixels whose camera ray hits the box [LO, HI]."""
    dirs = rays(view, view.samples)
    with np.errstate(divide="ignore", invalid="ignore"):
        a, b = (lo - view.origin) / dirs, (hi - view.origin) / dirs
    near = np.fmax(np.minimum(a, b).max(1), 0)
    far = np.maximum(a, b).min(1)
    return float(np.mean(near <= far))


def shares(views: list[View], bound: dict) -> np.ndarray:
    """The `silhouette` of the box of BOUND in each of the VIEWS."""
    centre, half = np.array(bound["center"]), np.array(bound["half_extents"])
    return np.array([silhouette(v, centre - half, centre + half) for v in views])


def main(argv: list[str] | None = None) -> None:
    path = parse_args(argv).transforms
    meta = json.loads(path.read_text(encoding="utf-8"))
    views = load_views(meta, path.parent)
    carved = carve_object(views) if len(views) >= MIN_VIEWS else None
    if carved is None:
        print(
            f"[WARN]: no object bound from {len(views)} of {len(meta['frames'])} views with a "
            "mask; training falls back to the camera-based scale"
        )
        if meta.pop("object_bound", None) is not None:
            path.write_text(json.dumps(meta, indent=4), encoding="utf-8")
        return
    voxels, step = carved
    bound, count = object_bound(voxels, step), len(voxels)
    meta["object_bound"] = bound
    path.write_text(json.dumps(meta, indent=4), encoding="utf-8")
    if (attempt := events.attempt_dir()) is not None:
        copy = attempt / "artifacts" / "object_bound.json"
        copy.parent.mkdir(parents=True, exist_ok=True)
        copy.write_text(json.dumps(bound), encoding="utf-8")
        events.offer("object_bound", [copy])

    centre, half = np.array(bound["center"]), np.array(bound["half_extents"])
    inside = shares(views, bound)
    print(
        f"[INFO]: object bound from {len(views)} of {len(meta['frames'])} views, "
        f"{count} hull voxels: center {np.round(centre, 4).tolist()}, "
        f"half_extents {np.round(half, 4).tolist()}, radius {bound['radius']:.4f}; "
        f"mask pixels inside the bound per view: min {inside.min():.1%} "
        f"({views[int(inside.argmin())].name}), median {np.median(inside):.1%}"
    )
    low = [v.name for v, s in zip(views, inside, strict=True) if s < SILHOUETTE_WARN]
    if low:
        more = " ..." if len(low) > 5 else ""
        print(
            f"[WARN]: {len(low)} views keep less than {SILHOUETTE_WARN:.0%} of their mask inside "
            f"the object bound (those pixels cannot be reconstructed): {', '.join(low[:5])}{more}. "
            "Check the masks too: a mask that lacks a base or stand cuts it from the bound. Photos "
            "that each show only a small part of a large object cut it too."
        )


if __name__ == "__main__":
    main()
