"""Camera poses for turntable photos that COLMAP could not place, called by sfm.sh.

A studio turntable set taken with a very long lens (field of view of a few degrees) defeats
COLMAP's initial guess of the focal length: it registers a handful of photos, or, on a single level
ring, all of them with wrong poses. When the finished model holds under half of the photos (sfm.sh
decides, after a second mapping without lens distortion, which `--accept` checks), or when it is
wrong for a studio turntable set (`--verify`: file names in turntable order and a plain backdrop),
this script, using the matches COLMAP already has,

1. maps them again with the focal length fixed at several long values, registering the photos the
   mapper left out against its model, and
2. if no result passes, fits a ring model: one camera per ring that stands still while the object
   turns in equal steps, with the shared lens, each ring's elevation and aim as the unknowns, then
   frees every camera in a bundle adjustment that holds the focal length and lens.

Both need to know the turntable order, which comes from the file names: `HH-AA` (ring and step) or
one numbered sequence (a single ring), each ring a full turn. A result must pass the checks in
`refusals` and `turntable_faults` (the second mapping's `model_faults`). It then replaces the sparse
model, which needs no further bundle adjustment (another round would let the focal length drift,
which the photos barely determine).
Otherwise the sparse directory is removed and the run fails, except after `--verify`: a model that
placed enough photos stays, with a warning. The names cannot tell a single ring from several rings
numbered through or from part of a turn, whose correct poses look wrong here.
"""

from __future__ import annotations

import argparse
import re
import shutil
import sqlite3
import struct
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.append(str(Path(__file__).resolve().parents[1] / "viewer" / "backend"))
from mini_mesh_viewer.colmap_model import (  # noqa: E402
    MODELS,
    ONE_FOCAL,
    SparseModel,
    find_model,
    read_model,
)
from pair_prior import IMAGE_SUFFIXES, MAX_IMAGE_ID, image_names  # noqa: E402

# Focal lengths of the second mapping, as multiples of the longer image side. Studio turntable sets
# seen so far sit near 9 to 10 (6 degrees field of view); COLMAP starts at 1.2, and its mapper
# found no first image pair at 11.
FOCAL_MULTIPLES = (5.0, 8.0)
MIN_RING_FRAMES = 8  # fewer steps than 45 degrees do not match reliably
MIN_SHARE = 0.9  # of the photos that must get a pose
MAX_ERROR_PX = 1.5  # mean reprojection error, at 800 px images; grows with larger ones
MIN_INLIER_SHARE = 0.6  # of all matched observations, ring fit
MIN_DIRECTION_MARGIN = 1.2  # the other direction of turn must fit this much worse
MIN_ELEVATION = -10.0  # degrees: turntable cameras are level with the object or above it
# Degrees the cameras look down on average, at least, where the matches leave the direction of turn
# open: a long lens fits the mirrored turn, with the camera as far under the object, about as well.
LEVEL_ELEVATION = 1.0
MAX_DEPTH_RATIO = 3.0  # of the points' extent along the view to that across it
MAX_FOCAL_ASPECT = 1.05  # between the two focal lengths of a camera with square pixels
BACKDROP_TOLERANCE = 16  # grey levels around the backdrop colour
MIN_FRAME_OBSERVATIONS = 20
MIN_TRACKS = 100
MATCH_SPAN_DEG = 60.0  # ring fit: use matches of frames at most this far apart on the turntable
# Ring fit, degrees: a ring above this is also tried this far past straight above (or short of it).
NEAR_POLE, PAST_POLE = 80.0, 3.0
PINHOLE_MODELS = {"SIMPLE_PINHOLE", "PINHOLE"}
RING_MODELS = PINHOLE_MODELS | {"SIMPLE_RADIAL", "RADIAL", "OPENCV", "FULL_OPENCV"}


@dataclass
class Layout:
    frames: dict[str, tuple[int, int]]  # name -> (ring, step), both from 0
    rings: int
    steps: int  # per full turn


def ring_layout(names: Sequence[str]) -> Layout | None:
    """The turntable order the file names give, or None: `HH-AA` (ring, step) or one numbered
    sequence with a common prefix. The highest step number that occurs is taken as a full turn."""
    stems = [Path(name).stem for name in names]
    parsed = [re.fullmatch(r"(\d+)[-_](\d+)", stem) for stem in stems]
    if all(parsed):
        keys = [(int(m[1]), int(m[2])) for m in parsed if m]
    else:
        parsed = [re.fullmatch(r"(.*?)(\d+)", stem) for stem in stems]
        if not all(parsed) or len({m[1] for m in parsed if m}) != 1:
            return None
        keys = [(0, int(m[2])) for m in parsed if m]
    steps = sorted({step for _, step in keys})
    rings = sorted({ring for ring, _ in keys})
    n = len(steps)
    if len(set(keys)) != len(keys) or n < MIN_RING_FRAMES or steps[-1] - steps[0] != n - 1:
        return None
    frames = {
        name: (rings.index(ring), step - steps[0])
        for name, (ring, step) in zip(names, keys, strict=True)
    }
    return Layout(frames, len(rings), n)


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


def _wrap(angle: np.ndarray) -> np.ndarray:
    return (angle + np.pi) % (2 * np.pi) - np.pi


def plain_backdrop(files: Sequence[Path]) -> bool:
    """Whether nearly every photo's border has one colour, the same in all of them: a studio
    backdrop, which a handheld capture does not have."""
    colours = []
    for path in files:
        try:
            with Image.open(path) as image:
                image.draft("RGB", (128, 128))  # decodes a large JPEG at a fraction of its size
                small = np.asarray(image.convert("RGB").resize((64, 64)), np.float32)
        except OSError:
            return False
        border = np.concatenate(
            [small[:2], small[-2:], small[:, :2].swapaxes(0, 1), small[:, -2:].swapaxes(0, 1)]
        ).reshape(-1, 3)
        colour = np.median(border, axis=0)
        # The object may reach the edge in places.
        if (np.abs(border - colour).max(axis=1) <= BACKDROP_TOLERANCE).mean() >= 0.9:
            colours.append(colour)
    if len(colours) < 0.95 * len(files) or not colours:
        return False
    apart = np.abs(np.array(colours) - np.median(colours, axis=0)).max(axis=1)
    return bool((apart <= BACKDROP_TOLERANCE).sum() >= 0.95 * len(files))


def model_faults(model: SparseModel, layout: Layout) -> list[str]:
    """`turntable_faults` of a COLMAP model, whether its camera has two different focal lengths
    (a level ring cannot tell the object's height from the vertical one, so it comes out
    stretched at a fine reprojection error), and whether its points are stretched along the view:
    with a long lens COLMAP can tilt the turntable and pull the object far apart in depth, which
    leaves the turns consistent."""
    faults = turntable_faults({image.name: image.c2w for image in model.images}, layout)
    return faults + shape_faults(model)


def shape_faults(model: SparseModel) -> list[str]:
    """The `model_faults` that need no turntable order."""
    faults = []
    for camera in model.cameras.values():
        fx, fy = camera.intrinsics()[:2]
        if max(fx, fy) > MAX_FOCAL_ASPECT * min(fx, fy):
            faults.append(f"the focal length is {fx:.0f} px across and {fy:.0f} px down")
    ratios = []
    for image in model.images:
        seen = (model.points - image.c2w[:3, 3]) @ image.c2w[:3, :3]
        depth, width = np.subtract(*np.percentile(seen[:, [2, 0]], [90, 10], axis=0))
        ratios.append(depth / max(width, 1e-12))
    ratio = np.median(ratios)
    if ratio > MAX_DEPTH_RATIO:
        faults.append(f"the object comes out {ratio:.0f} times deeper than wide")
    return faults


def turntable_faults(
    c2w: dict[str, np.ndarray], layout: Layout, direction_decided: bool = False
) -> list[str]:
    """What is wrong with these camera-to-world rotations as poses of the layout's turntable; empty
    when nothing is. It catches a folded orbit, a turn that reverses and rings out of phase, and,
    because cameras then look up at the object, the mirrored solution of a long lens. Unless the
    matches decided the direction of turn, the cameras must be above the object."""
    at = {layout.frames[name]: name for name in c2w}
    turns = []
    for (ring, step), name in at.items():
        following = at.get((ring, (step + 1) % layout.steps))
        if following is not None:
            m = c2w[following][:3, :3] @ c2w[name][:3, :3].T
            turns.append([m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1]])
    if not turns:
        return ["no two neighbouring frames of the turntable have poses"]
    turn = _unit(np.mean(turns, axis=0))
    up = np.mean([-c2w[name][:3, 1] for name in c2w], axis=0)
    sense = 1.0 if turn @ up >= 0 else -1.0
    axis = sense * turn
    first = _unit(np.cross(axis, [1.0, 0.0, 0.0] if abs(axis[0]) < 0.9 else [0.0, 1.0, 0.0]))
    second = np.cross(axis, first)
    # Every camera's right vector is horizontal: its azimuth minus the turntable's is one constant.
    offsets = []
    for name, rotation in c2w.items():
        right = rotation[:3, 0]
        azimuth = np.arctan2(right @ second, right @ first)
        offsets.append(azimuth - sense * 2 * np.pi * layout.frames[name][1] / layout.steps)
    offsets = np.array(offsets)
    centre = np.angle(np.exp(1j * offsets).mean())
    deviations = np.sort(np.degrees(np.abs(_wrap(offsets - centre))))
    deviation = deviations[-1]
    limit = min(180.0 / layout.steps, 10.0)
    # One camera a little further out is a weak photo, which the outline check can still leave out.
    stray = deviation > 2 * limit or (len(deviations) > 1 and deviations[-2] > limit)
    elevations = np.degrees(
        [np.arcsin(np.clip(-rotation[:3, 2] @ axis, -1, 1)) for rotation in c2w.values()]
    )
    faults = []
    if stray:
        faults.append(f"a camera is {deviation:.0f} degrees off its turntable step")
    if elevations.min() < MIN_ELEVATION:
        faults.append(f"a camera looks up at the object from {-elevations.min():.0f} degrees below")
    elif not direction_decided and elevations.mean() < LEVEL_ELEVATION:
        faults.append(
            f"the cameras look down {elevations.mean():.1f} degrees, "
            "so the mirrored turn fits as well"
        )
    return faults


def refusals(
    share: float,
    error: float,
    scale: float,
    inlier_share: float | None = None,
) -> list[str]:
    """Why a result with these figures is not good enough; empty when it is."""
    found = []
    if share < MIN_SHARE:
        found.append(f"only {share:.0%} of the photos got a pose")
    if not error <= MAX_ERROR_PX * scale:
        found.append(f"reprojection error {error:.2f} px")
    if inlier_share is not None and inlier_share < MIN_INLIER_SHARE:
        found.append(f"only {inlier_share:.0%} of the matches fit")
    return found


# ---------------------------------------------------------------- ring model
# Object frame: z is the turntable axis. Frame k of ring r is the ring's camera turned about z by
# sign * k * 360 / steps degrees. That camera sits at elevation e_r at distance 1 from the origin
# and looks at (0, d_r, h_r), rolled by psi_r. Parameters: [log f, k1, then e, h, d, psi per ring].


def ring_cameras(p: np.ndarray, layout: Layout, frames: np.ndarray, sign: int) -> tuple:
    """Camera-to-world rotations (n, 3, 3) and centres (n, 3) of the (ring, step) rows FRAMES."""
    e, h, d, psi = p[2:].reshape(4, layout.rings)
    zero = np.zeros(layout.rings)
    centre = np.stack([np.cos(e), zero, np.sin(e)], 1)
    forward = np.stack([zero, d, h], 1) - centre
    forward /= np.linalg.norm(forward, axis=1, keepdims=True)
    right = np.array([0.0, 1.0, 0.0]) - forward[:, 1:2] * forward
    right /= np.linalg.norm(right, axis=1, keepdims=True)
    down = np.cross(forward, right)
    c, s = np.cos(psi)[:, None], np.sin(psi)[:, None]
    base = np.stack([c * right + s * down, c * down - s * right, forward], 2)
    ring, step = frames[:, 0], frames[:, 1]
    a = sign * 2 * np.pi * step / layout.steps
    turn = np.zeros((len(frames), 3, 3))
    turn[:, 0, 0] = turn[:, 1, 1] = np.cos(a)
    turn[:, 1, 0] = np.sin(a)
    turn[:, 0, 1] = -turn[:, 1, 0]
    turn[:, 2, 2] = 1
    return turn @ base[ring], np.einsum("nij,nj->ni", turn, centre[ring])


@dataclass
class Observations:
    frame: np.ndarray  # image index
    point: np.ndarray  # track index, sorted, without gaps
    uv: np.ndarray  # (n, 2)
    keypoint: np.ndarray

    def subset(self, keep: np.ndarray) -> Observations:
        """The observations KEEP, of the tracks that still have two, numbered anew."""
        count = np.bincount(self.point[keep], minlength=int(self.point.max()) + 1)
        keep = keep & (count[self.point] >= 2)
        _, point = np.unique(self.point[keep], return_inverse=True)
        return Observations(self.frame[keep], point, self.uv[keep], self.keypoint[keep])

    def starts(self) -> np.ndarray:
        return np.flatnonzero(np.r_[True, self.point[1:] != self.point[:-1]])


@dataclass
class Rig:
    """What the ring model needs besides its parameters and the points."""

    layout: Layout
    frames: np.ndarray  # (images, 2): ring and step
    sign: int
    centre: np.ndarray  # principal point

    def residuals(self, p: np.ndarray, points: np.ndarray, obs: Observations) -> np.ndarray:
        rotation, position = ring_cameras(p, self.layout, self.frames, self.sign)
        x = np.einsum("ni,nij->nj", points[obs.point] - position[obs.frame], rotation[obs.frame])
        u = x[:, :2] / np.maximum(x[:, 2:], 1e-3)
        distortion = 1 + p[1] * (u * u).sum(1, keepdims=True)
        res = np.exp(p[0]) * distortion * u + self.centre - obs.uv
        res[x[:, 2] <= 1e-3] = 1e4
        return res

    def triangulate(self, p: np.ndarray, obs: Observations) -> np.ndarray:
        """Linear triangulation of every track, ignoring the distortion."""
        rotation, position = ring_cameras(p, self.layout, self.frames, self.sign)
        world = rotation.transpose(0, 2, 1)[obs.frame]
        u = (obs.uv - self.centre) / np.exp(p[0])
        a = u[:, :, None] * world[:, 2:3, :] - world[:, :2, :]
        b = np.einsum("nij,nj->ni", a, position[obs.frame])
        starts = obs.starts()
        h = np.add.reduceat(np.einsum("nki,nkj->nij", a, a), starts) + 1e-12 * np.eye(3)
        g = np.add.reduceat(np.einsum("nki,nk->ni", a, b), starts)
        return np.linalg.solve(h, g[..., None])[..., 0]


def bundle_adjust(
    rig: Rig,
    p: np.ndarray,
    points: np.ndarray,
    obs: Observations,
    scale: float,
    iterations: int,
    fixed: Sequence[int] = (),
) -> tuple[np.ndarray, np.ndarray]:
    """Levenberg-Marquardt with a Huber loss (as reweighting) and the points eliminated by their
    Schur complement. FIXED: indices of parameters that stay."""
    free = np.setdiff1d(np.arange(len(p)), fixed)
    starts = obs.starts()

    def cost(res: np.ndarray) -> tuple[float, np.ndarray]:
        n = np.linalg.norm(res, axis=1)
        total = np.where(n > scale, 2 * scale * n - scale**2, n**2).sum()
        return float(total), np.sqrt(np.minimum(1.0, scale / np.maximum(n, 1e-12)))[:, None]

    res = rig.residuals(p, points, obs)
    best, weight = cost(res)
    damping = 1e-3
    for _ in range(iterations):
        jp = np.empty((len(res), 2, len(free)))
        for k, c in enumerate(free):
            q = p.copy()
            h = 1e-6 * max(1.0, abs(q[c]))
            q[c] += h
            jp[:, :, k] = (rig.residuals(q, points, obs) - res) / h
        jx = np.empty((len(res), 2, 3))
        for c in range(3):
            moved = points.copy()
            moved[:, c] += 1e-7
            jx[:, :, c] = (rig.residuals(p, moved, obs) - res) / 1e-7
        jp *= weight[:, :, None]
        jx *= weight[:, :, None]
        r = res * weight
        hpp = np.einsum("nka,nkb->ab", jp, jp)
        gp = np.einsum("nka,nk->a", jp, r)
        hxx = np.add.reduceat(np.einsum("nka,nkb->nab", jx, jx), starts)
        gx = np.add.reduceat(np.einsum("nka,nk->na", jx, r), starts)
        hpx = np.add.reduceat(np.einsum("nka,nkb->nab", jp, jx), starts)
        while damping < 1e8:
            inverse = np.linalg.inv(hxx + damping * (hxx * np.eye(3) + 1e-6 * np.eye(3)))
            w = hpx @ inverse
            s = hpp + damping * np.diag(np.diag(hpp) + 1e-9) - np.einsum("nab,ncb->ac", w, hpx)
            dp = -np.linalg.solve(s, gp - np.einsum("nab,nb->a", w, gx))
            dx = -np.einsum("nab,nb->na", inverse, gx + np.einsum("nab,a->nb", hpx, dp))
            q = p.copy()
            q[free] += dp
            trial = rig.residuals(q, points + dx, obs)
            value, trial_weight = cost(trial)
            if value < best:
                break
            damping *= 10
        else:
            break
        gain = (best - value) / max(best, 1e-12)
        p, points, res, best, weight = q, points + dx, trial, value, trial_weight
        damping = max(damping / 10, 1e-7)
        if gain < 1e-5:
            break
    return p, points


@dataclass
class RingFit:
    params: np.ndarray
    points: np.ndarray
    obs: Observations  # the inliers
    sign: int
    supported: np.ndarray  # per image: enough inliers to trust its pose
    error: float
    inlier_share: float
    margin: float


def fit_ring(
    obs: Observations,
    layout: Layout,
    frames: np.ndarray,
    size: tuple[int, int],
    distortion: bool,
) -> RingFit | None:
    """Fit the ring model to the tracks OBS, from a grid of focal lengths, elevations and both
    directions of turn; None when no start explains enough of them."""
    width, height = size
    scale = max(1.0, max(size) / 800)
    rng = np.random.default_rng(0)
    tracks = int(obs.point.max()) + 1
    sample = obs
    if tracks > 1500:
        sample = obs.subset(np.isin(obs.point, rng.choice(tracks, 1500, replace=False)))
    fixed_k1 = () if distortion else (1,)

    def fit(rig: Rig, p: np.ndarray, use: Observations, rounds: tuple) -> np.ndarray | None:
        """Triangulate, keep the tracks that roughly agree, adjust; per round (Huber scale,
        iterations, fixed parameters)."""
        for limit, huber, iterations, fixed in rounds:
            points = rig.triangulate(p, use)
            error = np.linalg.norm(rig.residuals(p, points, use), axis=1)
            keep = np.maximum.reduceat(error, use.starts()) < limit * scale
            if keep.sum() < 20:
                return None
            chosen = use.subset(keep[use.point])
            p, _ = bundle_adjust(rig, p, points[keep], chosen, huber * scale, iterations, fixed)
        return p

    def score(rig: Rig, p: np.ndarray) -> float:
        res = rig.residuals(p, rig.triangulate(p, sample), sample)
        return float(np.minimum(np.linalg.norm(res, axis=1), 4 * scale).mean())

    best: dict[int, tuple[float, np.ndarray]] = {}
    index = np.arange(layout.rings)
    # One elevation per ring, from the lowest ring up (or down from the top); one ring needs no gap.
    starts = {
        tuple(np.clip(base + gap * index, -5, 89).tolist())
        for base, gap in ((0, 25), (0, 12), (20, 20), (75, -25))
    }
    for sign in (1, -1):
        rig = Rig(layout, frames, sign, np.array([width / 2, height / 2]))
        for multiple in (3.0, 9.0):
            for elevations in sorted(starts):
                p = np.zeros(2 + 4 * layout.rings)
                p[0] = np.log(multiple * max(size))
                p[2 : 2 + layout.rings] = np.radians(elevations)
                fitted = fit(rig, p, sample, ((60, 8, 15, (0, 1)), (20, 2, 25, (1,))))
                # A long lens fits the mirrored turn nearly as well, with the camera under the
                # object: only fits from level or above compete.
                if fitted is None or np.degrees(fitted[2 : 2 + layout.rings]).min() < MIN_ELEVATION:
                    continue
                value = score(rig, fitted)
                if sign not in best or value < best[sign][0]:
                    best[sign] = (value, fitted)
    if not best:
        return None
    sign = min(best, key=lambda s: best[s][0])
    margin = best[-sign][0] / max(best[sign][0], 1e-9) if -sign in best else np.inf
    if margin < MIN_DIRECTION_MARGIN:
        # The two are about a mirror pair; the studio camera is the one looking down.
        down = {s: -ring_cameras(best[s][1], layout, frames, s)[0][:, 2, 2].mean() for s in best}
        sign = max(down, key=down.__getitem__)
    p = best[sign][1]
    rig = Rig(layout, frames, sign, np.array([width / 2, height / 2]))
    p = fit(rig, p, obs, ((20, 2, 40, fixed_k1),))
    if p is None:
        return None
    # A camera that looks nearly straight down has a second minimum across the pole, a few degrees
    # off, where the matches fit about as well but the outlines do not; no start leads over it.
    elevations = np.degrees(p[2 : 2 + layout.rings])
    high = np.flatnonzero(elevations > NEAR_POLE)
    if len(high):
        other = p.copy()
        across = np.where(elevations[high] < 90, 90 + PAST_POLE, 90 - PAST_POLE)
        other[2 + high] = np.radians(across)
        other[2 + layout.rings + high] = 0  # looking at the origin again
        other = fit(rig, other, obs, ((60, 8, 15, fixed_k1), (20, 2, 40, fixed_k1)))
        if other is not None and score(rig, other) < score(rig, p):
            p = other
    points = rig.triangulate(p, obs)
    inlier = np.linalg.norm(rig.residuals(p, points, obs), axis=1) < 4 * scale
    if not inlier.any():
        return None
    used = obs.subset(inlier)
    if len(used.point) == 0:
        return None
    p, points = bundle_adjust(rig, p, rig.triangulate(p, used), used, scale, 40, fixed_k1)
    error = np.linalg.norm(rig.residuals(p, points, used), axis=1)
    support = np.bincount(used.frame[error < 4 * scale], minlength=len(frames))
    return RingFit(
        p,
        points,
        used,
        sign,
        support >= MIN_FRAME_OBSERVATIONS,
        float(error.mean()),
        len(used.point) / len(obs.point),
        float(margin),
    )


def ring_tracks(
    database: Path, images: list[int], layout: Layout, frames: np.ndarray
) -> tuple[Observations | None, dict[int, np.ndarray]]:
    """Tracks over the verified matches of views that the turntable order puts near each other
    (wider pairs add false matches on the self-similar parts), and every image's keypoints."""
    db = sqlite3.connect(database)
    keypoints = {
        image_id: np.frombuffer(data, np.float32).reshape(rows, cols)[:, :2]
        for image_id, rows, cols, data in db.execute(
            "SELECT image_id, rows, cols, data FROM keypoints"
        )
    }
    index = {image_id: i for i, image_id in enumerate(images)}
    span = max(1, int(MATCH_SPAN_DEG * layout.steps / 360))
    parent: dict[tuple[int, int], tuple[int, int]] = {}

    def find(node: tuple[int, int]) -> tuple[int, int]:
        while parent.setdefault(node, node) != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    query = "SELECT pair_id, rows, data FROM two_view_geometries WHERE rows > 0"
    for pair_id, rows, data in db.execute(query):
        first, second = divmod(pair_id, MAX_IMAGE_ID)
        a, b = index[first], index[second]
        apart = abs(int(frames[a, 1]) - int(frames[b, 1]))
        if abs(frames[a, 0] - frames[b, 0]) > 1 or min(apart, layout.steps - apart) > span:
            continue
        for m, n in np.frombuffer(data, np.uint32).reshape(rows, 2).tolist():
            root_a, root_b = find((a, m)), find((b, n))
            if root_a != root_b:
                parent[root_a] = root_b
    db.close()
    groups: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for node in list(parent):
        groups.setdefault(find(node), []).append(node)
    # A track with two keypoints of one image is a wrong match somewhere.
    tracks = [
        sorted(group)
        for group in groups.values()
        if len(group) > 1 and len({i for i, _ in group}) == len(group)
    ]
    if len(tracks) < MIN_TRACKS:
        return None, keypoints
    frame = np.array([i for track in tracks for i, _ in track])
    keypoint = np.array([k for track in tracks for _, k in track])
    point = np.repeat(np.arange(len(tracks)), [len(track) for track in tracks])
    uv = np.array(
        [keypoints[images[i]][k] for i, k in zip(frame.tolist(), keypoint.tolist(), strict=True)],
        float,
    )
    return Observations(frame, point, uv, keypoint), keypoints


# ---------------------------------------------------------------- COLMAP


@dataclass
class Camera:
    id: int
    model: str
    width: int
    height: int
    params: list[float]

    def with_focal(self, focal: float, k1: float = 0.0) -> list[float]:
        """Parameters of this camera model with this focal length, a centred principal point and no
        distortion but K1 where the model has it."""
        focals = [focal] * (1 if self.model in ONE_FOCAL else 2)
        params = [*focals, self.width / 2, self.height / 2]
        rest = len(self.params) - len(params)
        return params + ([k1] + [0.0] * (rest - 1) if rest else [])


def database_camera(database: Path) -> Camera:
    db = sqlite3.connect(database)
    rows = db.execute("SELECT camera_id, model, width, height, params FROM cameras").fetchall()
    db.close()
    camera_id, model, width, height, params = rows[0]
    if len(rows) != 1:
        raise SystemExit("[ERROR]: The SfM fallback needs all photos from one camera")
    name, count = MODELS[model]
    return Camera(camera_id, name, width, height, list(struct.unpack(f"<{count}d", params)))


def colmap(log: Path, *args: str | Path) -> int:
    with log.open("ab") as output:
        return subprocess.run(["colmap", *map(str, args)], stdout=output, stderr=output).returncode


def model_error(folder: Path) -> float:
    """Mean reprojection error of a model in px."""
    report = subprocess.run(
        ["colmap", "model_analyzer", "--path", str(folder)],
        capture_output=True,
        text=True,
        check=True,
    )
    found = re.search(r"Mean reprojection error: ([\d.]+)", report.stdout + report.stderr)
    return float(found[1]) if found else float("inf")


def long_focal_mapping(
    work: Path, database: Path, images: Path, camera: Camera, layout: Layout, total: int
) -> tuple[Path | None, list[str]]:
    """Map again with fixed long focal lengths, then free the lens in a bundle adjustment of the
    finished model; the best model that passes, and what was tried."""
    # One focal length and no distortion, whatever the database's camera model: a level ring leaves
    # a second focal length free, and a long lens barely constrains distortion, so both run away at
    # a fine reprojection error. Fisheye lenses keep their model.
    if camera.model in RING_MODELS:
        camera = Camera(camera.id, "SIMPLE_PINHOLE", camera.width, camera.height, [0.0] * 3)
    model_id = next(i for i, (name, _) in MODELS.items() if name == camera.model)
    tried = []
    passing: list[tuple[int, float, Path]] = []
    side = max(camera.width, camera.height)
    for multiple in FOCAL_MULTIPLES:
        run = work / f"focal-{multiple:g}"
        (run / "sparse").mkdir(parents=True)
        shutil.copy(database, run / "database.db")
        params = camera.with_focal(multiple * side)
        db = sqlite3.connect(run / "database.db")
        db.execute(
            "UPDATE cameras SET model = ?, params = ?, prior_focal_length = 1",
            (model_id, struct.pack(f"<{len(params)}d", *params)),
        )
        db.commit()
        db.close()
        colmap(
            run / "colmap.log",
            "mapper",
            "--database_path",
            run / "database.db",
            "--image_path",
            images,
            "--output_path",
            run / "sparse",
            "--Mapper.ba_refine_focal_length",
            "0",
            "--Mapper.ba_refine_extra_params",
            "0",
        )
        models = [
            (read_model(folder), folder)
            for folder in sorted((run / "sparse").iterdir())
            if find_model(folder)
        ]
        label = f"mapping at focal length {multiple * side:.0f} px"
        if not models:
            tried.append(f"{label}: no model")
            print(f"[INFO]: {tried[-1]}", flush=True)
            continue
        model, folder = max(models, key=lambda item: len(item[0].images))
        candidates = [(label, folder, "adjusted")]
        if len(model.images) < total:
            # The mapper gives up on photos that its finished model can still register.
            more = run / "registered"
            more.mkdir()
            if not colmap(
                run / "colmap.log",
                "image_registrator",
                "--database_path",
                run / "database.db",
                "--input_path",
                folder,
                "--output_path",
                more,
                "--Mapper.ba_refine_focal_length",
                "0",
                "--Mapper.ba_refine_extra_params",
                "0",
            ) and len(read_model(more).images) > len(model.images):
                candidates.append((f"{label}, missing photos registered", more, "adjusted-more"))
        for label, folder, name in candidates:
            adjusted = run / name
            adjusted.mkdir()
            if colmap(
                run / "colmap.log",
                "bundle_adjuster",
                "--input_path",
                folder,
                "--output_path",
                adjusted,
            ):
                raise SystemExit(f"[ERROR]: COLMAP's bundle adjustment failed on the {label}")
            model = read_model(adjusted)
            registered, error = len(model.images), model_error(adjusted)
            faults = refusals(registered / total, error, max(1.0, side / 800)) or model_faults(
                model, layout
            )
            outcome = "; ".join(faults) if faults else "accepted"
            tried.append(f"{label}: {registered}/{total} photos, {error:.2f} px, {outcome}")
            print(f"[INFO]: {tried[-1]}", flush=True)
            if not faults:
                passing.append((-registered, error, adjusted))
    return (min(passing)[2] if passing else None), tried


def write_ring_model(
    folder: Path,
    camera: Camera,
    names: dict[int, str],
    fit: RingFit,
    layout: Layout,
    frames: np.ndarray,
    keypoints: dict[int, np.ndarray],
) -> None:
    """The fit as a COLMAP text model, with all keypoints and the inlier tracks."""
    rotations, centres = ring_cameras(fit.params, layout, frames, fit.sign)
    images = sorted(names)
    used = fit.obs.subset(fit.supported[fit.obs.frame])
    # subset() renumbers the tracks in their old order, so the surviving points keep their rows.
    count = np.bincount(fit.obs.point[fit.supported[fit.obs.frame]], minlength=len(fit.points))
    points = fit.points[count >= 2]
    rig = Rig(layout, frames, fit.sign, np.array([camera.width / 2, camera.height / 2]))
    errors = np.linalg.norm(rig.residuals(fit.params, points, used), axis=1)
    errors = np.add.reduceat(errors, used.starts()) / np.diff(np.r_[used.starts(), len(used.point)])
    params = camera.with_focal(float(np.exp(fit.params[0])), float(fit.params[1]))
    values = " ".join(f"{v:.10g}" for v in params)
    (folder / "cameras.txt").write_text(
        f"{camera.id} {camera.model} {camera.width} {camera.height} {values}\n"
    )
    lines = []
    for i, image_id in enumerate(images):
        if not fit.supported[i]:
            continue
        world_to_camera = rotations[i].T
        translation = -world_to_camera @ centres[i]
        pose = " ".join(f"{v:.12g}" for v in (*quaternion(world_to_camera), *translation))
        point_ids = np.full(len(keypoints[image_id]), -1)
        mine = used.frame == i
        point_ids[used.keypoint[mine]] = used.point[mine] + 1
        lines.append(f"{image_id} {pose} {camera.id} {names[image_id]}")
        lines.append(
            " ".join(
                f"{u:.3f} {v:.3f} {p}"
                for (u, v), p in zip(keypoints[image_id].tolist(), point_ids.tolist(), strict=True)
            )
        )
    (folder / "images.txt").write_text("\n".join(lines) + "\n")
    starts = np.r_[used.starts(), len(used.point)]
    lines = []
    for n, xyz in enumerate(points.tolist()):
        track = " ".join(
            f"{images[used.frame[j]]} {used.keypoint[j]}" for j in range(starts[n], starts[n + 1])
        )
        lines.append(
            f"{n + 1} {xyz[0]:.9g} {xyz[1]:.9g} {xyz[2]:.9g} 128 128 128 {errors[n]:.4f} {track}"
        )
    (folder / "points3D.txt").write_text("\n".join(lines) + "\n")


def quaternion(rotation: np.ndarray) -> np.ndarray:
    """(w, x, y, z) of a rotation matrix."""
    m = rotation
    q = np.array(
        [
            [m[0, 0] + m[1, 1] + m[2, 2], 0, 0, 0],
            [m[2, 1] - m[1, 2], m[0, 0] - m[1, 1] - m[2, 2], 0, 0],
            [m[0, 2] - m[2, 0], m[0, 1] + m[1, 0], m[1, 1] - m[0, 0] - m[2, 2], 0],
            [
                m[1, 0] - m[0, 1],
                m[0, 2] + m[2, 0],
                m[1, 2] + m[2, 1],
                m[2, 2] - m[0, 0] - m[1, 1],
            ],
        ]
    )
    vector = np.linalg.eigh(q)[1][:, -1]  # reads the lower triangle
    return vector if vector[0] >= 0 else -vector


def ring_fit_model(
    work: Path, database: Path, images: Path, camera: Camera, layout: Layout
) -> tuple[Path | None, str]:
    """Fit the ring model; the accepted model, and what came of it."""
    if camera.model not in RING_MODELS:
        return None, f"turntable ring fit: not available for the {camera.model} camera model"
    names = image_names(database)
    ids = sorted(names)
    frames = np.array([layout.frames[names[i]] for i in ids])
    obs, keypoints = ring_tracks(database, ids, layout, frames)
    label = f"turntable ring fit ({layout.rings} ring(s) of {layout.steps} steps)"
    if obs is None:
        return None, f"{label}: too few matches between neighbouring photos"
    size = (camera.width, camera.height)
    # One ring leaves the radial term free to run away, like a second focal length.
    radial = layout.rings > 1 and camera.model not in PINHOLE_MODELS
    fit = fit_ring(obs, layout, frames, size, radial)
    if fit is None:
        return None, f"{label}: no ring explains the matches"
    supported = int(fit.supported.sum())
    scale = max(1.0, max(size) / 800)
    faults = refusals(supported / len(ids), fit.error, scale, fit.inlier_share)
    rotations, _ = ring_cameras(fit.params, layout, frames, fit.sign)
    decided = fit.margin >= MIN_DIRECTION_MARGIN
    faults += turntable_faults({names[i]: rotations[k] for k, i in enumerate(ids)}, layout, decided)
    elevations = np.degrees(fit.params[2 : 2 + layout.rings])
    direction = (
        f"other direction of turn {fit.margin:.1f}x worse"
        if decided
        else f"directions of turn within {fit.margin:.1f}x, the one seen from above taken"
    )
    figures = (
        f"{supported}/{len(ids)} photos, {fit.error:.2f} px, "
        f"{fit.inlier_share:.0%} of the matches, "
        f"focal length {np.exp(fit.params[0]):.0f} px, elevations "
        f"{', '.join(f'{e:.0f}' for e in elevations)} degrees, {direction}"
    )
    if faults:
        return None, f"{label}: {figures}; {'; '.join(faults)}"
    text = work / "ring-text"
    binary = work / "ring"
    text.mkdir()
    binary.mkdir()
    write_ring_model(text, camera, names, fit, layout, frames, keypoints)
    log = work / "ring.log"
    if colmap(
        log,
        "model_converter",
        "--input_path",
        text,
        "--output_path",
        binary,
        "--output_type",
        "BIN",
    ) or colmap(
        log,
        "color_extractor",
        "--image_path",
        images,
        "--input_path",
        binary,
        "--output_path",
        binary,
    ):
        raise SystemExit(f"[ERROR]: COLMAP could not write the ring model:\n{log.read_text()}")
    adjusted, note = adjust_ring_model(work, binary, layout, decided, scale)
    return adjusted, f"{label}: {figures}; accepted, {note}"


def adjust_ring_model(
    work: Path, model: Path, layout: Layout, decided: bool, scale: float
) -> tuple[Path, str]:
    """Free every camera of the ring MODEL in a bundle adjustment, focal length and lens held: a
    real turntable is not exact. The result replaces the model unless the adjustment diverged or
    it breaks the turntable."""
    adjusted = work / "ring-adjusted"
    adjusted.mkdir()
    if colmap(
        work / "ring.log",
        "bundle_adjuster",
        "--input_path",
        model,
        "--output_path",
        adjusted,
        "--BundleAdjustment.refine_focal_length",
        "0",
        "--BundleAdjustment.refine_extra_params",
        "0",
    ):
        return model, "bundle adjustment failed, ring model kept"
    error = model_error(adjusted)
    if refusals(1.0, error, scale):
        return model, f"bundle adjustment diverged ({error:.3g} px), ring model kept"
    poses = {image.name: image.c2w for image in read_model(adjusted).images}
    faults = turntable_faults(poses, layout, decided)
    if faults:
        why = "; ".join(faults)
        return model, f"the freed cameras leave the turntable ({why}), ring model kept"
    return adjusted, f"cameras freed, reprojection error {error:.2f} px"


ADVICE = """What you can do:
  Turntable set: keep the camera still (or raise it between rings) while the object turns a full
  circle in equal steps, level with the object or above it, against a plain backdrop, at least 8
  photos per ring with the same zoom; name them HH-AA (ring-step, e.g. 02-07.jpg) or number one ring
  in shooting order (01.jpg, 02.jpg, ...).
  Other captures: more overlap between neighbouring photos, sharp images and a textured object, or
  learned features with `sfm --method hloc --hloc_feature aliked-n16 --hloc_matcher aliked+lightglue
  --matcher sequential`; see docs/troubleshooting.md. `sfm --fallback none` keeps COLMAP's own
  result."""


def verify(database: Path, images: Path, sparse: Path) -> int:
    """Look for better poses than the model in SPARSE if the photos are a studio turntable set and
    it is wrong for one."""
    files = sorted(p for p in images.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    layout = ring_layout([p.name for p in files])
    if layout is None or not plain_backdrop(files):
        print("[INFO]: Not a studio turntable set; no fallback needed")
        return 0
    found = find_model(sparse)
    assert found is not None  # sfm.sh made it
    faults = model_faults(read_model(found), layout)
    if not faults:
        print("[INFO]: COLMAP's poses turn as the turntable does; no fallback needed")
        return 0
    wrong = "; ".join(faults)
    print(f"[WARN]: Studio turntable set, but COLMAP's poses are wrong: {wrong}", flush=True)
    return run(database, images, sparse, wrong)


def accept(database: Path, images: Path, sparse: Path) -> int:
    """Whether sfm.sh may take its second mapping (no lens distortion) in SPARSE: 0, or 1 and why
    not. The mapper's own registration is no proof, so it must pass the checks of a fallback result,
    and for a studio turntable set the turntable's too."""
    found = find_model(sparse)
    assert found is not None  # sfm.sh made it
    model = read_model(found)
    camera = database_camera(database)
    scale = max(1.0, max(camera.width, camera.height) / 800)
    share = len(model.images) / len(image_names(database))
    faults = refusals(share, model_error(found), scale) + shape_faults(model)
    files = sorted(p for p in images.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    layout = ring_layout([p.name for p in files])
    if layout is not None and plain_backdrop(files):
        faults += turntable_faults({image.name: image.c2w for image in model.images}, layout)
    if faults:
        print(f"[WARN]: Not taking the second mapping: {'; '.join(faults)}")
        return 1
    print(f"[INFO]: Taking the second mapping, with {len(model.images)} photos")
    return 0


def run(database: Path, images: Path, sparse: Path, wrong: str | None = None) -> int:
    """Replace the model in SPARSE with acceptable turntable poses (0), or remove it (1). WRONG:
    what seems wrong with a model that placed enough photos, which stays if nothing better is
    found (0)."""
    names = image_names(database)
    total = len(names)
    found = find_model(sparse)
    registered = len(read_model(found).images) if found else 0
    layout = ring_layout(sorted(names.values()))
    accepted = None
    tried = []
    with tempfile.TemporaryDirectory(dir=database.parent, prefix=".sfm-fallback.") as folder:
        work = Path(folder)
        if layout is None:
            tried.append(
                "nothing: the file names give no turntable order to check a result against "
                "(HH-AA, or one numbered sequence of at least 8 photos)"
            )
        else:
            camera = database_camera(database)
            accepted, tried = long_focal_mapping(work, database, images, camera, layout, total)
            if accepted is None:
                accepted, outcome = ring_fit_model(work, database, images, camera, layout)
                tried.append(outcome)
                print(f"[INFO]: {outcome}", flush=True)
        if accepted is not None or not wrong:
            shutil.rmtree(sparse, ignore_errors=True)
        if accepted is not None:
            shutil.copytree(accepted, sparse)
            print(f"[INFO]: The fallback's model replaces COLMAP's in {sparse}")
            return 0
    attempts = "Tried:\n" + "\n".join(f"  - {line}" for line in tried)
    if wrong:
        print(
            f"[WARN]: Keeping COLMAP's poses, since the fallback found none it can trust. If every"
            f" ring is one full turn, they are wrong ({wrong}), and the reconstruction will fail."
            " Several rings numbered through, or part of a turn, look like this too and are fine."
            f"\n{attempts}",
            file=sys.stderr,
        )
        return 0
    print(
        f"[ERROR]: No usable camera poses. SfM registered {registered} of {total} photos, and the"
        f" fallback found nothing it can trust.\n{attempts}\n{ADVICE}",
        file=sys.stderr,
    )
    return 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("database", type=Path)
    parser.add_argument("images", type=Path)
    parser.add_argument("sparse", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--verify", action="store_true", help="act only on a wrong model of a studio turntable set"
    )
    mode.add_argument(
        "--accept", action="store_true", help="only check the model of sfm.sh's second mapping"
    )
    args = parser.parse_args()
    command = verify if args.verify else accept if args.accept else run
    sys.exit(command(args.database, args.images, args.sparse))


if __name__ == "__main__":
    main()
