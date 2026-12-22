"""Where the pictures of one object were taken from, for scripts/create.py.

The frame is glTF's: y up, the object's front towards +z, its left side towards +x, its centre near
the origin and its longest side about 1. A camera is a dict as in
`mesh_frame.json` (scripts/mesh_frame.py): `c2w` (3x4, OpenGL axes: x right, y up, looking down
-z), `fx`, `fy`, `cx`, `cy`, `w`, `h`.

`from_angles` trusts the side each picture is said to show. `from_poses` takes rotations a pose
network predicted. Both know the directions only, so `fit` moves the cameras until the masks agree
on one shape: it grows the visual hull's silhouettes to fill the masks.
"""

from __future__ import annotations

import math

import numpy as np

Camera = dict
FOV = 20.0  # degrees over the picture's longer side, when the picture does not say: a long lens
GRID = 56  # cells along the hull's cube while fitting
MASK = 112  # longer side of the masks while fitting


def rotation(azimuth: float, elevation: float) -> np.ndarray:
    """Camera axes (columns: right, up, back) of a camera AZIMUTH degrees around the object from its
    front towards its left side, looking ELEVATION degrees down at it."""
    a, e = np.radians([azimuth, elevation])
    back = np.array([np.sin(a) * np.cos(e), np.sin(e), np.cos(a) * np.cos(e)])
    right = np.array([np.cos(a), 0.0, -np.sin(a)])
    return np.stack([right, np.cross(back, right), back], 1)


def angles(axes: np.ndarray) -> tuple[float, float]:
    """Azimuth (0 to 360) and elevation in degrees of a camera with these AXES."""
    back = axes[:, 2]
    azimuth = math.degrees(math.atan2(back[0], back[2])) % 360
    return azimuth, math.degrees(math.asin(np.clip(back[1], -1, 1)))


def box(mask: np.ndarray) -> tuple[int, int, int, int]:
    """Left, top, right, bottom of the object in MASK (exclusive at the right and bottom)."""
    ys, xs = np.nonzero(mask)
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def aimed(axes: np.ndarray, mask: np.ndarray, focal: float, size: float) -> Camera:
    """A camera with these AXES that sees the middle of the MASK at the origin, from where SIZE
    units fill the mask's longer side."""
    x0, y0, x1, y1 = box(mask)
    distance = focal * size / max(x1 - x0, y1 - y0)
    # Off-centre objects: the ray through the mask's middle passes the origin.
    height, width = mask.shape
    offset = np.array([(x0 + x1 - width) / 2, -(y0 + y1 - height) / 2, -focal]) * distance / focal
    return {
        "c2w": np.column_stack([axes, -axes @ offset]).tolist(),
        "fx": focal,
        "fy": focal,
        "cx": width / 2,
        "cy": height / 2,
        "w": width,
        "h": height,
        "distortion": [0.0] * 6,
    }


def focal_length(mask: np.ndarray, fov: float) -> float:
    return max(mask.shape) / 2 / math.tan(math.radians(fov) / 2)


def place(axes: list[np.ndarray], masks: list[np.ndarray], fovs: list[float]) -> list[Camera]:
    """Cameras with these AXES whose MASKS show one object about 1 unit large. An upright object is
    equally tall from every side, so the heights set the distances; `fit` corrects the rest."""
    longer = []  # the longer side of each mask in object heights
    for x0, y0, x1, y1 in map(box, masks):
        longer.append(max(x1 - x0, y1 - y0) / (y1 - y0))
    cameras = []
    for turn, mask, fov, length in zip(axes, masks, fovs, longer, strict=True):
        size = length / max(longer)
        cameras.append(aimed(turn, mask, focal_length(mask, fov), size))
    return fit(cameras, masks) if len(cameras) > 1 else cameras


def upright(axes: list[np.ndarray], elevation: float) -> list[np.ndarray]:
    """Turn predicted camera AXES so that the object stands upright and faces +z in the first one.
    Nobody tilts a phone sideways much, so the up direction is the one all pictures' horizontal
    edges are square to. Two pictures from the same or opposite sides leave it open; then the first
    picture's ELEVATION decides."""
    _, spread, directions = np.linalg.svd(np.array([a[:, 0] for a in axes]))
    if len(axes) > 1 and spread[1] > 0.3:
        y = directions[2] * np.sign(directions[2] @ np.mean([a[:, 1] for a in axes], 0))
    else:
        e = math.radians(elevation)
        y = math.cos(e) * axes[0][:, 1] + math.sin(e) * axes[0][:, 2]
    z = axes[0][:, 2] - (axes[0][:, 2] @ y) * y
    z /= np.linalg.norm(z)
    world = np.stack([np.cross(y, z), y, z])
    return [world @ a for a in axes]


def small(mask: np.ndarray) -> tuple[np.ndarray, float]:
    """MASK reduced to about MASK px around, and the scale: a cell counts when half of it does."""
    step = max(1, max(mask.shape) // MASK)
    height, width = (n // step * step for n in mask.shape)
    cells = mask[:height, :width].reshape(height // step, step, width // step, step)
    return cells.mean((1, 3)) >= 0.5, 1 / step


def pixels(points: np.ndarray, camera: Camera, scale: float = 1.0) -> np.ndarray:
    """Pixel indices (n, 2) of POINTS in CAMERA, whose picture was scaled by SCALE; -1 outside."""
    c2w = np.asarray(camera["c2w"])
    p = (points - c2w[:, 3]) @ c2w[:, :3]
    depth = np.maximum(-p[:, 2], 1e-9)
    u = np.floor((camera["fx"] * p[:, 0] / depth + camera["cx"]) * scale).astype(int)
    v = np.floor((-camera["fy"] * p[:, 1] / depth + camera["cy"]) * scale).astype(int)
    out = (u < 0) | (v < 0) | (u >= int(camera["w"] * scale)) | (v >= int(camera["h"] * scale))
    return np.where((out | (p[:, 2] >= 0))[:, None], -1, np.stack([u, v], 1))


def inside(points: np.ndarray, camera: Camera, mask: np.ndarray, scale: float) -> np.ndarray:
    uv = pixels(points, camera, scale)
    return (uv[:, 0] >= 0) & mask[uv[:, 1], uv[:, 0]]


def grid(half: float, n: int) -> np.ndarray:
    axis = (np.arange(n) + 0.5) / n * 2 * half - half
    return np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), -1).reshape(-1, 3)


def uncovered(points: np.ndarray, cameras: list[Camera], masks: list, half: float) -> float:
    """Mean share of each mask that the silhouette of the hull POINTS leaves empty."""
    from scipy import ndimage

    if not len(points):
        return 1.0
    total = 0.0
    for camera, (mask, scale) in zip(cameras, masks, strict=True):
        uv = pixels(points, camera, scale)
        uv = uv[uv[:, 0] >= 0]
        drawn = np.zeros(mask.shape, bool)
        drawn[uv[:, 1], uv[:, 0]] = True
        distance = np.linalg.norm(np.asarray(camera["c2w"])[:, 3])
        cell = 2 * half / GRID * camera["fx"] * scale / distance  # px between neighbouring points
        drawn = ndimage.binary_closing(drawn, np.ones((3, 3)), iterations=math.ceil(cell / 2) + 1)
        total += 1 - (drawn & mask).sum() / mask.sum()
    return total / len(cameras)


def fit(cameras: list[Camera], masks: list[np.ndarray]) -> list[Camera]:
    """Move every camera but the first until the hull of all masks fills each of them. Directions
    stay: silhouettes from a few sides do not fix them. A pattern search over the three axes of
    each camera, with steps from 8% of the object down to 0.5%."""
    half = 1.0
    points = grid(half, GRID)
    reduced = [small(m) for m in masks]
    cameras = [dict(c) for c in cameras]
    kept = [inside(points, c, *m) for c, m in zip(cameras, reduced, strict=True)]
    best = uncovered(points[np.logical_and.reduce(kept)], cameras, reduced, half)
    step = 0.08
    while step > 0.004:
        moved = False
        for i in range(1, len(cameras)):
            others = np.logical_and.reduce([k for j, k in enumerate(kept) if j != i])
            for axis in range(3):
                for sign in (1, -1):
                    pose = np.array(cameras[i]["c2w"])
                    # Along the view, an equal change of the picture needs a longer way.
                    reach = np.linalg.norm(pose[:, 3]) if axis == 2 else 1.0
                    pose[:, 3] += sign * step * reach * pose[:, axis]
                    camera = cameras[i] | {"c2w": pose.tolist()}
                    mine = inside(points, camera, *reduced[i])
                    trial = cameras[:i] + [camera] + cameras[i + 1 :]
                    score = uncovered(points[others & mine], trial, reduced, half)
                    if score < best - 1e-4:
                        best, cameras, kept[i], moved = score, trial, mine, True
                        break
        if not moved:
            step /= 2
    return cameras


def agreement(cameras: list[Camera], masks: list[np.ndarray]) -> float:
    """How well one shape can explain all MASKS: 1 when the hull fills every one of them."""
    points, reduced = grid(1.0, GRID), [small(m) for m in masks]
    kept = [inside(points, c, *m) for c, m in zip(cameras, reduced, strict=True)]
    return 1 - uncovered(points[np.logical_and.reduce(kept)], cameras, reduced, 1.0)


def bounds(cameras: list[Camera], masks: list[np.ndarray]) -> dict:
    """What a generator needs to know about the object's place: its `centre`, its longest side
    `size`, and `reach`, half the side of the cube around the centre, turned like the first camera,
    that holds it. One picture does not show the depth; there the object is taken to be as deep as
    it is wide or tall."""
    if len(cameras) == 1:
        return {"centre": [0.0, 0.0, 0.0], "size": 1.0, "reach": 0.5}
    points = grid(1.0, 128)
    keep = np.ones(len(points), bool)
    for camera, mask in zip(cameras, masks, strict=True):
        keep[keep] = inside(points[keep], camera, mask, 1.0)
    hull = points[keep]
    if len(hull) < 100:
        raise ValueError("The pictures do not fit one object from these sides")
    low, high = hull.min(0), hull.max(0)
    centre = (low + high) / 2
    turned = (hull - centre) @ np.asarray(cameras[0]["c2w"])[:, :3]
    return {
        "centre": centre.tolist(),
        "size": float((high - low).max()),
        "reach": float(np.abs(turned).max()),
    }
