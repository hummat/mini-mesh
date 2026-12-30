#!/usr/bin/env python3
"""Check the cameras of a masked dataset against its masks, and leave out the photos that fail.

The visual hull of all masks, projected back into a photo, must reach the outline of its mask. Where
a camera is wrong (or a mask lacks a part), the hull is carved away and the outline stands free. A
view's error is how far its outline lies from the reprojected hull, as a share of the picture's
longest side. Thin parts leave short arcs of it even with good cameras, so a percentile is taken.
When a set fails and every photo that is off fits, to the pixel, the looser hull of what three
quarters of the photos show, the cameras are right and other masks lack a part: nothing is left out
or moved.

With `--repair auto` (default) a whole ring of cameras (photos from the same height), or else the
single views that are off, are left out: at most a third of them, keeping 24, without opening a gap
of more than 90 degrees around the object, and only when the rest then passes. A turntable photo
that would be left out gets a new camera instead (camera_place.py) if its outline then fits the
others. A set that passes with a group of views a little off loses that group too, within the same
limits, when the others then fit far better. transforms.all.json keeps every frame as it was.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path

# The projections are small matrix products, run from a thread pool: OpenBLAS's own threads only
# spin there, at several times the CPU time of the product. run.sh has set it to all cores.
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np
from PIL import Image
from scipy.ndimage import (
    binary_closing,
    binary_dilation,
    binary_erosion,
    binary_fill_holes,
    binary_opening,
    distance_transform_edt,
    label,
)
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
import camera_place  # noqa: E402
import mesh_frame  # noqa: E402
import object_bound  # noqa: E402

SIDE = 640  # the masks are checked at this longest side
EVERY = 2  # of the outline's pixels
STRIDE = 16  # of the points along the outline's rays, tried ahead of the others
KEEP = 0.9  # share of the other masks that must hold a point, as the object bound asks
# A part that this share of the other masks hold, and the rest lack, carves the hull above without
# a camera being wrong. A wrong camera's outline stands free of this looser hull too.
PART = 0.75
# times the object bound: where that hull is searched. A bound from masks that lack a part may end
# well short of it.
REACH = 3.0
PERCENTILE = 97  # of a view's outline: short arcs on thin parts do not decide
# A view is off when that percentile of its outline lies further from the hull than this share of
# the picture's longest side (51 px on a 1280 px photo). On about 90 sets of tabletop figures, good
# cameras leave at most two views beyond it, and sets with a wrong ring of cameras four or more.
OFF = 0.04
# A set can pass and still be loose: a later pass around a figure that was nudged, or a phone that
# stabilised its picture, leaves a group of views a little off while the others fit to the pixel.
# Views beyond this are such a group; it is left out when the rest then fit far better.
LOOSE = OFF / 3
TIGHTER = 1 / 3  # the rest's 90th percentile must fall to this share of what it was
MOST = 1 / 3  # share of the views that may be left out
FEWEST = 24  # views that must remain
GAP = 90.0  # degrees around the object without a camera that leaving out may open
RING = 10.0  # degrees of elevation that separate two rings of cameras
TURNED = 3.0  # degrees, or SHIFTED of the distance to the object: a camera that is another
SHIFTED = 0.05
BLAMED = 20  # of the worst views, whose free outline is traced to the masks that carve it away
SHARE = 0.3  # of the free outline that a mask has to carve for its photo to be named
SHOWN = 6  # photos in the picture
PICTURE = "camera_check.jpg"
# Mask repair. The bound from masks that lost a part cuts that part off, so it is searched in a
# wider one; voxels near the carved points that this share of the photos hold are the lost part.
BOX = 1.5  # times the object bound
VOXEL = 1 / 500  # of the wider bound's longest side
THICK = 0.6  # voxels around the carved points
AGREE = 0.55
LONG = 0.1  # of the object's longest side: shorter clusters of carved points are no part
BACKUP = "images_unrepaired"


@dataclass
class View:
    camera: dict  # mesh_frame.project camera of the mask
    grown: np.ndarray  # the mask grown by one pixel
    outline: np.ndarray  # (n, 2) pixel coordinates (x, y)
    cut: bool  # the object runs out of the picture


def load_view(meta: dict, root: Path, frame: dict) -> View:
    mask = mesh_frame.read_mask(root / frame["file_path"])
    scale = min(1.0, SIDE / max(mask.shape))
    if scale < 1:
        size = (round(mask.shape[1] * scale), round(mask.shape[0] * scale))
        image = Image.fromarray(mask.astype(np.uint8) * 255).resize(size, Image.Resampling.BOX)
        mask = np.asarray(image) > 127
    camera = object_bound.camera(meta, frame, mask.shape[1], mask.shape[0])
    edge = mask & ~binary_erosion(mask)
    edge[[0, -1]] = False
    edge[:, [0, -1]] = False  # the picture's border is not the object's outline
    v, u = np.nonzero(edge)
    grown = ~binary_erosion(~mask, np.ones((3, 3)), border_value=1)
    border = mask[[0, -1]].sum() + mask[:, [0, -1]].sum()
    return View(camera, grown, np.stack([u[::EVERY], v[::EVERY]], 1), bool(border > 2))


def ray_points(view: View, centre: np.ndarray, half: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Points along the rays of VIEW's outline pixels inside the box, and the pixel of each."""
    c, pixels = view.camera, view.outline
    k1, k2, k3, _, p1, p2 = c["distortion"]
    x, y = object_bound.undistort(
        (pixels[:, 0] + 0.5 - c["cx"]) / c["fx"],
        (pixels[:, 1] + 0.5 - c["cy"]) / c["fy"],
        (k1, k2, k3, p1, p2),
    )
    c2w = c["c2w"]
    rays = np.stack([x, -y, -np.ones_like(x)], 1) @ c2w[:3, :3].T
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    origin = c2w[:3, 3]
    with np.errstate(divide="ignore", invalid="ignore"):
        t0, t1 = (centre - half - origin) / rays, (centre + half - origin) / rays
    near, far = np.fmax(np.minimum(t0, t1).max(1), 0), np.maximum(t0, t1).min(1)
    step = 0.7 * np.linalg.norm(centre - origin) / c["fx"]
    counts = np.where(far > near, ((far - near) / step).astype(int) + 1, 0)
    ray = np.repeat(np.arange(len(pixels)), counts)
    along = np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts)
    return origin + rays[ray] * (near[ray] + along * step)[:, None], ray


def holds(view: View, points: np.ndarray) -> np.ndarray:
    uv, depth = mesh_frame.project(points, view.camera)
    a, b = np.floor(uv[:, 0]).astype(np.int64), np.floor(uv[:, 1]).astype(np.int64)
    h, w = view.grown.shape
    inside = (depth > 0) & (a >= 0) & (b >= 0) & (a < w) & (b < h)
    # Where the object runs out of the picture, what lies beyond was not photographed and cannot
    # speak against another photo. A picture with all of the object says there is nothing beyond.
    held = np.full(len(points), view.cut) & ~inside
    held[inside] = view.grown[b[inside], a[inside]]
    return held


def count_misses(
    views: list[View],
    others: list[int],
    points: np.ndarray,
    alive: np.ndarray,
    limit: int | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Those of POINTS[ALIVE] that at most LIMIT (one number, or one for each) of the views OTHERS
    do not hold, and how many do not."""
    candidates, limit = points[alive], np.broadcast_to(limit, alive.shape)
    missed = np.zeros(len(alive), np.int16)
    for j in others:
        if not len(alive):
            break
        missed += ~holds(views[j], candidates)
        keep = missed <= limit
        if not keep.all():
            alive, candidates = alive[keep], candidates[keep]
            missed, limit = missed[keep], limit[keep]
    return alive, missed


def other_views(n: int, i: int) -> list[int]:
    """The N views but I, neighbours last: they leave out the least, so start a quarter turn off."""
    return [j for j in ((i + k + n // 4) % n for k in range(n)) if j != i]


def outline_gaps(
    views: list[View], i: int, centre: np.ndarray, half: np.ndarray, keep: float
) -> np.ndarray:
    """How many pixels each outline pixel of view I lies from the hull that KEEP of the other masks
    hold."""
    view = views[i]
    points, ray = ray_points(view, centre, half)
    allowed = int((1 - keep) * (len(views) - 1))
    others = other_views(len(views), i)
    reached = np.zeros(len(view.outline), bool)
    # One point of a ray in the hull is enough for its pixel, so a few of every ray go first and
    # the rest only of the rays that are still out.
    first = np.arange(len(points)) % STRIDE == 0
    for batch in (np.flatnonzero(first), np.flatnonzero(~first)):
        alive, _ = count_misses(views, others, points, batch[~reached[ray[batch]]], allowed)
        reached[ray[alive]] = True
    hit = np.zeros(view.grown.shape, bool)
    u, v = view.outline[:, 0], view.outline[:, 1]
    hit[v[reached], u[reached]] = True
    return distance_transform_edt(~hit)[v, u] if reached.any() else np.full(len(u), max(hit.shape))


def view_error(
    views: list[View], i: int, centre: np.ndarray, half: np.ndarray, keep: float = KEEP
) -> float:
    """The error of view I as a share of the picture's longest side."""
    if not len(views[i].outline):
        return 0.0
    gaps = outline_gaps(views, i, centre, half, keep)
    return float(np.percentile(gaps, PERCENTILE)) / max(views[i].grown.shape)


def errors(views: list[View], centre: np.ndarray, half: np.ndarray) -> np.ndarray:
    with ThreadPoolExecutor(4) as pool:
        return np.array(
            list(pool.map(lambda i: view_error(views, i, centre, half), range(len(views))))
        )


def masks_lack_a_part(
    views: list[View], centre: np.ndarray, half: np.ndarray, error: np.ndarray
) -> bool:
    """Whether every view that is off by ERROR fits, to the pixel, what PART of the photos show:
    then no camera is wrong and other masks lost a part. Stops at the first view that does not,
    the worst first and alone, so that a set with a wrong camera costs one view."""
    off = sorted(np.flatnonzero(error > OFF).tolist(), key=lambda i: -error[i])

    def fits(i: int) -> bool:
        return view_error(views, i, centre, REACH * half, PART) <= LOOSE

    with ThreadPoolExecutor(4) as pool:
        return all(map(fits, off[:1])) and all(
            all(pool.map(fits, off[start : start + 4])) for start in range(1, len(off), 4)
        )


def broad(view: View, gaps: np.ndarray) -> bool:
    """Whether most of the outline of VIEW that stands free (by its GAPS) bounds something wider
    than a thin part, such as a rock: mask repair cannot give that back whole."""
    longest = max(view.grown.shape)
    radius = round(OFF * longest / 2)
    y, x = np.ogrid[-radius : radius + 1, -radius : radius + 1]
    wide = binary_dilation(binary_opening(view.grown, x * x + y * y <= radius**2))
    u, v = view.outline[gaps > OFF * longest].T
    return bool(len(u)) and float(wide[v, u].mean()) > 0.5


def bound_of(meta: dict, root: Path) -> dict | None:
    carved = object_bound.carve_object(object_bound.load_views(meta, root))
    return None if carved is None else object_bound.object_bound(*carved)


def mean_up(views: list[View]) -> np.ndarray:
    up = np.mean([v.camera["c2w"][:3, 1] for v in views], axis=0)
    return up / np.linalg.norm(up)


def elevations(views: list[View], centre: np.ndarray) -> np.ndarray:
    """Degrees above the level through CENTRE, about the cameras' mean up, of every camera."""
    up = mean_up(views)
    directions = np.array([v.camera["c2w"][:3, 3] - centre for v in views])
    height = directions @ up / np.linalg.norm(directions, axis=1)
    return np.degrees(np.arcsin(np.clip(height, -1, 1)))


def rings(views: list[View], centre: np.ndarray) -> list[list[int]]:
    """The views grouped by the height they were taken from."""
    height = elevations(views, centre)
    order = np.argsort(height)
    cuts = np.flatnonzero(np.diff(height[order]) > RING) + 1
    return [sorted(part.tolist()) for part in np.split(order, cuts)]


def widest_gap(views: list[View], kept: list[int], centre: np.ndarray) -> float:
    """The widest angle around the object (about mean up) without a camera of KEPT."""
    up = mean_up(views)
    across = np.cross(up, [1.0, 0, 0] if abs(up[0]) < 0.9 else [0, 1.0, 0])
    across /= np.linalg.norm(across)
    third = np.cross(up, across)
    angles = []
    for i in kept:
        d = views[i].camera["c2w"][:3, 3] - centre
        level = d - up * (d @ up)
        if np.linalg.norm(level) > 0.2 * np.linalg.norm(d):  # one from straight above fills nothing
            angles.append(np.degrees(np.arctan2(level @ third, level @ across)) % 360)
    if len(angles) < 2:
        return 360.0
    angles.sort()
    return float(np.max(np.diff([*angles, angles[0] + 360])))


def off_views(error: np.ndarray) -> int:
    return int((error > OFF).sum())


def passes(error: np.ndarray) -> bool:
    """A view or two off is within what masks and thin parts do."""
    return off_views(error) <= max(1, len(error) // 20)


@dataclass
class Verdict:
    before: np.ndarray  # error of every view
    dropped: list[int]  # frames to leave out; empty when nothing was wrong or nothing helped
    after: np.ndarray  # errors of the views kept
    # new transform_matrix of the frames that keep their photo with another camera
    placed: dict[int, np.ndarray] = field(default_factory=dict)
    masked: list[Path] = field(default_factory=list)  # images whose masks got a lost part back
    lacking: bool = False  # the views are off only because other masks lack a part they show


def candidates(views: list[View], error: np.ndarray, centre: np.ndarray) -> list[list[int]]:
    """What might be left out, likeliest first: whole rings by their share of views that are off,
    then the views that are off."""
    off = set(np.flatnonzero(error > OFF).tolist())
    ranked = sorted(rings(views, centre), key=lambda r: -len(off & set(r)) / len(r))
    groups = [r for r in ranked if off & set(r)]
    worst = sorted(off, key=lambda i: -error[i])
    return [*groups, worst]


def tighten(views: list[View], meta: dict, root: Path, verdict: Verdict) -> None:
    """Leave out the loosely fitting views of a set that passes, when the others then fit far
    better; within the same limits as a repair."""
    if np.percentile(verdict.after, 90) <= LOOSE:  # no more than stragglers: a set that fits
        return
    everyone = list(range(len(views)))
    kept = [i for i in everyone if i not in set(verdict.dropped)]
    loose = [i for i, e in zip(kept, verdict.after, strict=True) if e > LOOSE]
    out = sorted([*verdict.dropped, *loose])
    rest = [i for i in everyone if i not in set(out)]
    centre = np.array(meta["object_bound"]["center"])
    gap = max(GAP, widest_gap(views, everyone, centre))
    most = min(int(MOST * len(views)), len(views) - FEWEST)
    if len(out) > most or widest_gap(views, rest, centre) > gap:
        return
    smaller = bound_of({**meta, "frames": [meta["frames"][k] for k in rest]}, root)
    if smaller is None:
        return
    after = errors(
        [views[k] for k in rest], np.array(smaller["center"]), np.array(smaller["half_extents"])
    )
    if passes(after) and np.percentile(after, 90) <= TIGHTER * np.percentile(verdict.after, 90):
        verdict.dropped, verdict.after = out, after


def check(meta: dict, root: Path, repair: bool, mask_repair: bool = False) -> Verdict | None:
    """What is wrong with the views of META, which get a new camera and which to leave out; None
    without a bound. With REPAIR, wrong turntable cameras are replaced or their photos left out;
    with MASK_REPAIR, masks that lost a part may then get it back, which changes META's bound."""
    bound = meta.get("object_bound")
    if bound is None or len(meta["frames"]) < object_bound.MIN_VIEWS:
        return None
    with ThreadPoolExecutor(8) as pool:
        views = list(pool.map(lambda f: load_view(meta, root, f), meta["frames"]))
    centre, half = np.array(bound["center"]), np.array(bound["half_extents"])
    before = errors(views, centre, half)
    verdict = Verdict(before, [], before)
    verdict.lacking = not passes(before) and masks_lack_a_part(views, centre, half, before)
    suspect = {}  # new cameras that only repaired masks can bear out
    if repair and not passes(before) and not verdict.lacking:
        leave_out(views, meta, root, verdict)
        lost = verdict.dropped or np.flatnonzero(before > OFF).tolist()
        proposals = camera_place.propose(meta, root, lost)
        fitting = place(meta, root, views, verdict, lost, proposals) if proposals else {}
        if not passes(verdict.after):
            suspect = {
                i: m for i, m in proposals.items() if elsewhere(meta["frames"][i], m, centre)
            } | fitting
    cameras = verdict.placed | suspect
    used = with_cameras(meta, cameras)
    for i, matrix in cameras.items():
        views[i] = moved(views[i], meta, meta["frames"][i], matrix)
    # Only where leaving photos out cannot help, and never from cameras known to be wrong: a few
    # of those would else be painted over. A broad part comes back in shreds, so it is left alone.
    if (
        mask_repair
        and not passes(verdict.after)
        and not (
            verdict.lacking
            and any(
                broad(views[i], outline_gaps(views, i, centre, half, KEEP))
                for i in np.flatnonzero(before > OFF).tolist()
            )
        )
    ):
        error = before
        if suspect:
            error = errors(views, centre, half)
        if done := repaired(used, root, views, error):
            verdict.masked, new, after = done
            meta["object_bound"] = used["object_bound"] = new["object_bound"]
            verdict.dropped, verdict.before, verdict.after = [], after, after
            verdict.placed, verdict.lacking = cameras, False
            with ThreadPoolExecutor(8) as pool:
                views = list(pool.map(lambda f: load_view(used, root, f), used["frames"]))
    if repair and passes(verdict.after):
        tighten(views, used, root, verdict)
        verdict.placed = {i: m for i, m in verdict.placed.items() if i not in verdict.dropped}
    return verdict


def leave_out(views: list[View], meta: dict, root: Path, verdict: Verdict) -> None:
    """Leave out a ring of views, or the single ones, that are off, when the rest then passes."""
    before, centre = verdict.before, np.array(meta["object_bound"]["center"])
    everyone = list(range(len(views)))
    most = min(int(MOST * len(views)), len(views) - FEWEST)
    gap = max(GAP, widest_gap(views, everyone, centre))
    tries = candidates(views, before, centre)
    for out in tries:  # grows while it is walked: a ring that leaves stragglers is tried with them
        kept = [i for i in everyone if i not in set(out)]
        if len(out) > most or widest_gap(views, kept, centre) > gap:
            continue
        smaller = bound_of({**meta, "frames": [meta["frames"][k] for k in kept]}, root)
        if smaller is None:
            continue
        after = errors(
            [views[k] for k in kept],
            np.array(smaller["center"]),
            np.array(smaller["half_extents"]),
        )
        if passes(after):
            verdict.dropped, verdict.after = sorted(out), after
            break
        stragglers = [kept[k] for k in np.flatnonzero(after > OFF)]
        tries.append([*out, *stragglers])


def moved(view: View, meta: dict, frame: dict, matrix: np.ndarray) -> View:
    """VIEW with the camera MATRIX (transform_matrix) instead of its own."""
    height, width = view.grown.shape
    frame = {**frame, "transform_matrix": matrix.tolist()}
    return replace(view, camera=object_bound.camera(meta, frame, width, height))


def with_cameras(meta: dict, placed: dict[int, np.ndarray]) -> dict:
    """META with the transform_matrix of PLACED."""
    frames = [
        {**f, "transform_matrix": placed[i].tolist()} if i in placed else f
        for i, f in enumerate(meta["frames"])
    ]
    return {**meta, "frames": frames}


def elsewhere(frame: dict, matrix: np.ndarray, centre: np.ndarray) -> bool:
    """Whether MATRIX is another camera than FRAME's, beyond how well two solutions agree."""
    old = np.array(frame["transform_matrix"])
    cosine = (np.trace(old[:3, :3].T @ matrix[:3, :3]) - 1) / 2
    shift = np.linalg.norm(matrix[:3, 3] - old[:3, 3])
    return bool(
        cosine < np.cos(np.radians(TURNED)) or shift > SHIFTED * np.linalg.norm(old[:3, 3] - centre)
    )


def place(
    meta: dict,
    root: Path,
    views: list[View],
    verdict: Verdict,
    lost: list[int],
    proposals: dict[int, np.ndarray],
) -> dict[int, np.ndarray]:
    """Give the LOST frames (those VERDICT would leave out or, when it found no way, those that are
    off) the cameras of PROPOSALS where the outlines bear them out, and leave out the rest, when
    what is left then passes. Returns the cameras the outlines bear out, taken or not."""
    kept = [i for i in range(len(views)) if i not in set(lost)]
    others = {**meta, "frames": [meta["frames"][i] for i in kept]}
    bound = bound_of(others, root)
    if bound is None:
        return {}
    centre, half = np.array(bound["center"]), np.array(bound["half_extents"])
    fitting = [views[i] for i in kept]

    def fits(view: View) -> bool:
        return view_error([*fitting, view], len(fitting), centre, half) <= OFF

    new_views, placed, unmoved = list(views), {}, set()
    for i in lost:
        if fits(views[i]):  # dropped with its ring, but fine against the others: stays as it is
            unmoved.add(i)
        elif i in proposals:
            view = moved(views[i], meta, meta["frames"][i], proposals[i])
            if fits(view):
                placed[i] = proposals[i]
                new_views[i] = view
    if not placed and not unmoved:
        return {}
    everyone = list(range(len(views)))
    dropped = sorted(set(lost) - set(placed) - unmoved)
    remaining = [i for i in everyone if i not in set(dropped)]
    used = with_cameras(meta, placed)
    bound = bound_of({**used, "frames": [used["frames"][i] for i in remaining]}, root)
    if bound is None:
        return placed
    after = errors(
        [new_views[i] for i in remaining],
        np.array(bound["center"]),
        np.array(bound["half_extents"]),
    )
    most = min(int(MOST * len(views)), len(views) - FEWEST)
    gap = max(GAP, widest_gap(views, everyone, centre))
    if passes(after) and (
        not dropped or len(dropped) <= most and widest_gap(new_views, remaining, centre) <= gap
    ):
        verdict.dropped, verdict.after, verdict.placed = dropped, after, placed
    return placed


def apply(path: Path, meta: dict, verdict: Verdict) -> None:
    """Move the placed cameras and take the dropped frames out of transforms.json, keeping them all
    as they were in transforms.all.json."""
    path.with_name("transforms.all.json").write_text(json.dumps(meta, indent=4), encoding="utf-8")
    path.write_text(json.dumps(corrected(meta, path.parent, verdict), indent=4), encoding="utf-8")


def corrected(meta: dict, root: Path, verdict: Verdict) -> dict:
    """META with VERDICT's cameras and without its dropped frames."""
    frames = with_cameras(meta, verdict.placed)["frames"]
    meta = {**meta, "frames": [f for i, f in enumerate(frames) if i not in set(verdict.dropped)]}
    bound = bound_of(meta, root)
    if bound is not None:
        meta["object_bound"] = bound
    return meta


def carved_points(
    views: list[View], error: np.ndarray, centre: np.ndarray, half: np.ndarray, worst: int
) -> tuple[list[tuple[int, np.ndarray]], int]:
    """For every view, the points in space that its mask carves away although the outlines of the
    WORST views reach them, and how many such points there are in all."""
    allowed = int((1 - KEEP) * (len(views) - 1))
    most = len(views) // 2  # of the masks that may carve a point that still counts

    def of_view(i: int) -> np.ndarray:
        """Of every ray of view I, the point that most masks hold, where the outline's part most
        likely is, unless the hull holds it or more than MOST masks carve it."""
        points, ray = ray_points(views[i], centre, half)
        others = other_views(len(views), i)
        first = np.arange(len(points)) % STRIDE == 0
        sample, missed = count_misses(views, others, points, np.flatnonzero(first), most)
        # A point that more masks carve than one of its ray's sample cannot be that ray's, and a
        # ray with a sampled point in the hull has none.
        fewest = np.full(len(views[i].outline), most)
        np.minimum.at(fewest, ray[sample], missed)
        rest = np.flatnonzero(~first)
        rest = rest[fewest[ray[rest]] > allowed]
        rest, more = count_misses(views, others, points, rest, fewest[ray[rest]])
        alive, misses = np.concatenate([sample, rest]), np.concatenate([missed, more])
        order = np.lexsort((alive, misses, ray[alive]))
        best = order[np.unique(ray[alive[order]], return_index=True)[1]]
        return points[alive[best[misses[best] > allowed]]]

    carved: list[list[np.ndarray]] = [[] for _ in views]
    total = 0
    with ThreadPoolExecutor(4) as pool:
        chosen = np.argsort(-error)[: min(worst, off_views(error))]
        for i, best in zip(chosen, pool.map(of_view, chosen), strict=True):
            total += len(best)
            for j in range(len(views)):
                if j != i:
                    carved[j].append(best[~holds(views[j], best)])
    return [(j, np.concatenate(p)) for j, p in enumerate(carved) if p], total


def blame(
    views: list[View], error: np.ndarray, meta: dict, reach: float = 1.0
) -> list[tuple[int, np.ndarray]]:
    """The photos whose masks carve away what other outlines hold, the most first, with the points
    they carve. A part that masks lost shows up here: the photos that have it stand free, and the
    ones that lack it are named. A wrong camera looks the same."""
    centre, half = (np.array(meta["object_bound"][k]) for k in ("center", "half_extents"))
    found, total = carved_points(views, error, centre, reach * half, BLAMED)
    found = [(j, p) for j, p in found if total and len(p) >= SHARE * total]
    return sorted(found, key=lambda f: -len(f[1]))


def lost_part(views: list[View], error: np.ndarray, meta: dict) -> np.ndarray | None:
    """Voxel centres of the parts that a few photos' masks lost, long ones such as a weapon; None
    when there is none, or when so many masks carve that the cameras are more likely wrong."""
    centre = np.array(meta["object_bound"]["center"])
    half = BOX * np.array(meta["object_bound"]["half_extents"])
    found, total = carved_points(views, error, centre, half, len(views))
    if not total or sum(len(p) >= SHARE * total for _, p in found) > MOST * len(views):
        return None
    points = np.concatenate([p for _, p in found])
    step = 2 * half.max() * VOXEL
    cells = np.unique(np.round(points / step).astype(np.int64), axis=0)
    low = cells.min(0)
    grid = np.zeros(cells.max(0) - low + 1, bool)
    grid[tuple((cells - low).T)] = True
    labels, _ = label(grid, np.ones((3, 3, 3)))
    cluster = labels[tuple((cells - low).T)]
    longest = 2 * half.max() / BOX
    long = [
        k
        for k in np.unique(cluster)
        if np.linalg.norm(np.ptp(cells[cluster == k], axis=0)) * step >= LONG * longest
    ]
    if not long:
        return None
    cells = cells[np.isin(cluster, long)]
    offsets = np.stack(np.meshgrid(*[np.arange(-1, 2)] * 3), -1).reshape(-1, 3)
    near = np.unique((cells[:, None] + offsets[None]).reshape(-1, 3), axis=0) * step
    near = near[cKDTree(points).query(near, workers=-1)[0] <= THICK * step]
    share = sum(holds(v, near).astype(np.int32) for v in views) / len(views)
    return near[share >= AGREE]


def drawn_into(mask: np.ndarray, part: np.ndarray, camera: dict) -> np.ndarray:
    """The pixels PART adds to MASK: where it reaches clearly off the mask, never a hole of it."""
    h, w = mask.shape
    drawn = np.zeros(mask.shape, bool)
    uv, depth = mesh_frame.project(part, camera)
    with np.errstate(invalid="ignore"):
        ok = (depth > 0) & (uv >= 0).all(1) & (uv[:, 0] < w - 1) & (uv[:, 1] < h - 1)
    u, v = uv[ok].astype(int).T
    for dv in (0, 1):
        for du in (0, 1):
            drawn[v + dv, u + du] = True
    add = binary_closing(drawn, iterations=2) & ~binary_fill_holes(mask)
    far = binary_opening(add & ~binary_dilation(mask, iterations=3))
    pieces, _ = label(far)
    size = np.bincount(pieces.ravel())
    size[0] = 0
    return add & binary_dilation((size >= 40)[pieces], iterations=4)


def repair_masks(meta: dict, root: Path, part: np.ndarray) -> list[Path]:
    """Add PART to the masks of the images that lack it (not their downscaled copies); the masked
    images as they were go to images_unrepaired. The images changed."""

    def one(frame: dict) -> Path | None:
        path = root / frame["file_path"]
        with Image.open(path) as image:
            if image.mode != "RGBA":
                return None
            rgba = np.array(image)
        h, w = rgba.shape[:2]
        add = drawn_into(rgba[..., 3] > 127, part, object_bound.camera(meta, frame, w, h))
        if not add.any():
            return None
        backup = root / BACKUP / path.name
        backup.parent.mkdir(exist_ok=True)
        shutil.copy2(path, backup)
        rgba[add, 3] = 255
        Image.fromarray(rgba).save(path)
        return path

    with ThreadPoolExecutor(8) as pool:
        return [p for p in pool.map(one, meta["frames"]) if p]


def downscaled(root: Path, image: Path, alpha: Image.Image) -> None:
    """Give the downscaled copies of IMAGE the mask ALPHA."""
    for factor in (2, 4, 8):
        path = root / f"images_{factor}" / image.name
        if path.is_file():
            with Image.open(path) as small:
                copy = small.copy()
            copy.putalpha(alpha.resize(copy.size, Image.Resampling.NEAREST))
            copy.save(path)


def repaired(
    meta: dict, root: Path, views: list[View], error: np.ndarray
) -> tuple[list[Path], dict, np.ndarray] | None:
    """Masks given back a lost part, kept only when the check passes with them: the images changed,
    META with the new bound, and the new errors."""
    part = lost_part(views, error, meta)
    if part is None or not len(part):
        return None
    changed = repair_masks(meta, root, part)
    if not changed:
        return None
    new = {**meta, "object_bound": bound_of(meta, root) or meta["object_bound"]}
    with ThreadPoolExecutor(8) as pool:
        views = list(pool.map(lambda f: load_view(new, root, f), new["frames"]))
    centre, half = (np.array(new["object_bound"][k]) for k in ("center", "half_extents"))
    after = errors(views, centre, half)
    keep = passes(after)

    def settle(path: Path) -> None:
        if not keep:
            shutil.move(root / BACKUP / path.name, path)
        with Image.open(path) as image:
            downscaled(root, path, image.getchannel("A"))

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(settle, changed))
    if keep:
        return changed, new, after
    (root / BACKUP).rmdir()
    return None


def picture(views: list[View], meta: dict, root: Path, found: list[tuple[int, np.ndarray]]) -> None:
    """The first photos of FOUND with the points their masks carve away in red, where they see them,
    and what their masks leave out darkened."""
    tiles = []
    for j, points in found[:SHOWN]:
        h, w = views[j].grown.shape
        with Image.open(root / meta["frames"][j]["file_path"]) as photo:
            rgb = np.array(photo.convert("RGB").resize((w, h)), dtype=np.float32)
        rgb[~views[j].grown] *= 0.45
        uv, depth = mesh_frame.project(points, views[j].camera)
        with np.errstate(invalid="ignore"):
            ok = (depth > 0) & (uv >= 0).all(1) & (uv[:, 0] < w - 1) & (uv[:, 1] < h - 1)
        u, v = uv[ok].astype(int).T
        for dv in (0, 1):
            for du in (0, 1):
                rgb[v + dv, u + du] = (255, 30, 30)
        tiles.append(Image.fromarray(rgb.astype(np.uint8)))
    columns = min(3, len(tiles))
    w, h = max(t.width for t in tiles), max(t.height for t in tiles)
    sheet = Image.new("RGB", (columns * w, -(-len(tiles) // columns) * h))
    for i, tile in enumerate(tiles):
        sheet.paste(tile, ((i % columns) * w, (i // columns) * h))
    sheet.save(root / PICTURE, quality=90)


def masks_hint(meta: dict, found: list[tuple[int, np.ndarray]]) -> str:
    names = [Path(meta["frames"][j]["file_path"]).name for j, _ in found]
    listed = ", ".join(names[:12]) + (f" and {len(names) - 12} more" if len(names) > 12 else "")
    return (
        f"[WARN]: Masks: if the cameras are right, a thin part such as a weapon may be missing "
        f"from the masks of {listed}: they cut away what other photos show ({PICTURE} has it in "
        "red). Try --mask sam3 with --mask-prompt naming the part, or your own masks."
    )


def lacking_hint(meta: dict, found: list[tuple[int, np.ndarray]]) -> str:
    names = [Path(meta["frames"][j]["file_path"]).name for j, _ in found]
    listed = ", ".join(names[:12]) + (f" and {len(names) - 12} more" if len(names) > 12 else "")
    seen = f" ({PICTURE} has it in red)" if found else ""
    return (
        f"[WARN]: Masks: the masks of {listed or 'some photos'} miss a part that other photos "
        f"show{seen}. Mask again with --mask sam3 and --mask-prompt naming the part, or use your "
        "own masks (--mask true). If they miss nothing, some cameras are wrong instead."
    )


def report(verdict: Verdict, root: Path) -> str:
    total, off = len(verdict.before), off_views(verdict.before)
    if verdict.placed:
        left = f", left out {len(verdict.dropped)}" if verdict.dropped else ""
        return (
            f"[INFO]: Cameras: gave {len(verdict.placed)} of {total} photos a new camera{left}; "
            "transforms.all.json keeps the old ones."
        )
    if verdict.dropped:
        return (
            f"[INFO]: Cameras: left out {len(verdict.dropped)} of {total} photos whose outlines do "
            "not fit the others; transforms.all.json keeps them."
        )
    if passes(verdict.before):
        return f"[INFO]: Cameras: the outlines of {total - off} of {total} photos fit."
    if verdict.lacking:
        return (
            f"[INFO]: Cameras: the cameras of all {total} photos fit; {off} of them show a part "
            "that other masks miss."
        )
    worst = 100 * np.median(verdict.before[verdict.before > OFF])
    return (
        f"[WARN]: Cameras: outlines are off by {worst:.0f}% of the picture in {off} of {total} "
        "photos, too many to leave out. The mesh will be wrong there. Check them in the Prep view "
        f"or {root / 'prep.html'}; retake those photos or run sfm again."
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Check a masked dataset's cameras and masks.")
    parser.add_argument("transforms", type=Path)
    parser.add_argument("--repair", choices=("auto", "off"), default="auto")
    parser.add_argument("--mask-repair", choices=("auto", "off"), default="off")
    args = parser.parse_args(argv)
    meta = json.loads(args.transforms.read_text(encoding="utf-8"))
    verdict = check(meta, args.transforms.parent, args.repair == "auto", args.mask_repair == "auto")
    if verdict is None:
        print("[INFO]: Cameras: not checked (no object bound).")
        return
    if verdict.dropped or verdict.placed:
        apply(args.transforms, meta, verdict)
    elif verdict.masked:  # the new bound
        args.transforms.write_text(json.dumps(meta, indent=4), encoding="utf-8")
    message = report(verdict, args.transforms.parent)
    if verdict.masked:
        names = ", ".join(p.name for p in verdict.masked[:12])
        more = f" and {len(verdict.masked) - 12} more" if len(verdict.masked) > 12 else ""
        message = (
            f"[INFO]: Masks: gave {len(verdict.masked)} photos back a part their masks had lost, "
            f"seen in the others ({names}{more}); {BACKUP} has them as they were.\n{message}"
        )
    (args.transforms.parent / PICTURE).unlink(missing_ok=True)
    notices = []  # the warnings in the app's words
    unfit = not (verdict.dropped or verdict.placed or verdict.lacking or passes(verdict.before))
    if unfit:
        notices.append(
            f"{off_views(verdict.before)} of {len(verdict.before)} photos do not fit the others, "
            "so the model may be wrong there. Check the Cameras step at the top."
        )
    if unfit or verdict.lacking:
        root = args.transforms.parent
        with ThreadPoolExecutor(8) as pool:
            views = list(pool.map(lambda f: load_view(meta, root, f), meta["frames"]))
        found = blame(views, verdict.before, meta, REACH if verdict.lacking else 1.0)
        if verdict.lacking:  # the photos that are off show the part, the others may lack it
            found = [(j, points) for j, points in found if verdict.before[j] <= OFF]
        if found:
            picture(views, meta, root, found)
        if verdict.lacking:
            message = f"{message}\n{lacking_hint(meta, found)}"
            notices.append(
                f"The masks of {len(found) or 'some'} photos miss a part. "
                "Check the Mask step at the top."
            )
        elif found:
            message = f"{message}\n{masks_hint(meta, found)}"
            notices.append(
                f"The masks of {len(found)} photos may miss a thin part, such as a weapon. "
                "Check the Mask step at the top."
            )
    print(message)
    note = {
        "off": 0 if verdict.lacking else off_views(verdict.before),  # for their cameras
        "dropped": len(verdict.dropped),
        "placed": len(verdict.placed),
        "message": message,
        "notices": notices,
    }
    (args.transforms.parent / "camera_check.json").write_text(json.dumps(note), encoding="utf-8")


if __name__ == "__main__":
    main()
