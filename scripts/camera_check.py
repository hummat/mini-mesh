#!/usr/bin/env python3
"""Check the cameras of a masked dataset against its masks, and leave out the photos that fail.

The visual hull of all masks, projected back into a photo, must reach the outline of its mask. Where
a camera is wrong (or a mask lacks a part), the hull is carved away and the outline stands free. A
view's error is how far its outline lies from the reprojected hull, as a share of the picture's
longest side. Thin parts leave short arcs of it even with good cameras, so a percentile is taken.

With `--repair auto` (default) a whole ring of cameras (photos from the same height), or else the
single views that are off, are left out: at most a third of them, keeping 24, without opening a gap
of more than 90 degrees around the object, and only when the rest then passes. A turntable photo
that would be left out gets a new camera instead (camera_place.py) if its outline then fits the
others. transforms.all.json keeps every frame as it was.
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion, distance_transform_edt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import camera_place  # noqa: E402
import mesh_frame  # noqa: E402
import object_bound  # noqa: E402

SIDE = 640  # the masks are checked at this longest side
EVERY = 2  # of the outline's pixels
KEEP = 0.9  # share of the other masks that must hold a point, as the object bound asks
PERCENTILE = 97  # of a view's outline: short arcs on thin parts do not decide
# A view is off when that percentile of its outline lies further from the hull than this share of
# the picture's longest side (51 px on a 1280 px photo). On about 90 sets of tabletop figures, good
# cameras leave at most two views beyond it, and sets with a wrong ring of cameras four or more.
OFF = 0.04
MOST = 1 / 3  # share of the views that may be left out
FEWEST = 24  # views that must remain
GAP = 90.0  # degrees around the object without a camera that leaving out may open
RING = 10.0  # degrees of elevation that separate two rings of cameras


@dataclass
class View:
    camera: dict  # mesh_frame.project camera of the mask
    grown: np.ndarray  # the mask grown by one pixel
    outline: np.ndarray  # (n, 2) pixel coordinates (x, y)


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
    return View(camera, grown, np.stack([u[::EVERY], v[::EVERY]], 1))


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
    held = np.zeros(len(points), bool)
    held[inside] = view.grown[b[inside], a[inside]]
    return held


def view_error(views: list[View], i: int, centre: np.ndarray, half: np.ndarray) -> float:
    """The error of view I as a share of the picture's longest side."""
    view = views[i]
    if not len(view.outline):
        return 0.0
    points, ray = ray_points(view, centre, half)
    allowed = int((1 - KEEP) * (len(views) - 1))
    alive = np.arange(len(points))
    missed = np.zeros(len(points), np.int16)
    for k in range(len(views)):  # neighbours leave out the least, so start a quarter turn off
        j = (i + k + len(views) // 4) % len(views)
        if j == i or not len(alive):
            continue
        out = ~holds(views[j], points[alive])
        missed[alive[out]] += 1
        alive = alive[missed[alive] <= allowed]
    reached = np.zeros(len(view.outline), bool)
    reached[ray[alive]] = True
    hit = np.zeros(view.grown.shape, bool)
    u, v = view.outline[:, 0], view.outline[:, 1]
    hit[v[reached], u[reached]] = True
    longest = max(hit.shape)
    short = distance_transform_edt(~hit)[v, u] if reached.any() else np.full(len(u), longest)
    return float(np.percentile(short, PERCENTILE)) / longest


def errors(views: list[View], centre: np.ndarray, half: np.ndarray) -> np.ndarray:
    with ThreadPoolExecutor(4) as pool:
        return np.array(
            list(pool.map(lambda i: view_error(views, i, centre, half), range(len(views))))
        )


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


def candidates(views: list[View], error: np.ndarray, centre: np.ndarray) -> list[list[int]]:
    """What might be left out, likeliest first: whole rings by their share of views that are off,
    then the views that are off."""
    off = set(np.flatnonzero(error > OFF).tolist())
    ranked = sorted(rings(views, centre), key=lambda r: -len(off & set(r)) / len(r))
    groups = [r for r in ranked if off & set(r)]
    worst = sorted(off, key=lambda i: -error[i])
    return [*groups, worst]


def check(meta: dict, root: Path, repair: bool) -> Verdict | None:
    """What is wrong with the views of META and which to leave out; None without a bound."""
    bound = meta.get("object_bound")
    if bound is None or len(meta["frames"]) < object_bound.MIN_VIEWS:
        return None
    with ThreadPoolExecutor(8) as pool:
        views = list(pool.map(lambda f: load_view(meta, root, f), meta["frames"]))
    centre, half = np.array(bound["center"]), np.array(bound["half_extents"])
    before = errors(views, centre, half)
    verdict = Verdict(before, [], before)
    if not repair or passes(before):
        return verdict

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
    place(meta, root, views, verdict)
    return verdict


def moved(view: View, meta: dict, frame: dict, matrix: np.ndarray) -> View:
    """VIEW with the camera MATRIX (transform_matrix) instead of its own."""
    height, width = view.grown.shape
    frame = {**frame, "transform_matrix": matrix.tolist()}
    return replace(view, camera=object_bound.camera(meta, frame, width, height))


def place(meta: dict, root: Path, views: list[View], verdict: Verdict) -> None:
    """Give the frames VERDICT would leave out (or, when it found no way, those that are off) new
    cameras where the turntable knows better ones and the outlines bear them out."""
    lost = verdict.dropped or np.flatnonzero(verdict.before > OFF).tolist()
    kept = [i for i in range(len(views)) if i not in set(lost)]
    proposals = camera_place.propose(meta, root, lost)
    if not proposals:
        return
    others = {**meta, "frames": [meta["frames"][i] for i in kept]}
    bound = bound_of(others, root)
    if bound is None:
        return
    centre, half = np.array(bound["center"]), np.array(bound["half_extents"])
    fitting = [views[i] for i in kept]

    def fits(view: View) -> bool:
        return view_error([*fitting, view], len(fitting), centre, half) <= OFF

    placed, unmoved = {}, set()
    for i in lost:
        if fits(views[i]):  # dropped with its ring, but fine against the others: stays as it is
            unmoved.add(i)
        elif i in proposals:
            view = moved(views[i], meta, meta["frames"][i], proposals[i])
            if fits(view):
                placed[i] = proposals[i]
                views[i] = view
    if not placed and not unmoved:
        return
    dropped = sorted(set(lost) - set(placed) - unmoved)
    remaining = [i for i in range(len(views)) if i not in set(dropped)]
    frames = [
        {**meta["frames"][i], "transform_matrix": placed[i].tolist()}
        if i in placed
        else meta["frames"][i]
        for i in remaining
    ]
    bound = bound_of({**meta, "frames": frames}, root)
    if bound is None:
        return
    after = errors(
        [views[i] for i in remaining], np.array(bound["center"]), np.array(bound["half_extents"])
    )
    everyone = list(range(len(views)))
    gap = max(GAP, widest_gap(views, everyone, centre))
    if passes(after) and widest_gap(views, remaining, centre) <= gap:  # no side may go missing
        verdict.dropped, verdict.after, verdict.placed = dropped, after, placed


def apply(path: Path, meta: dict, verdict: Verdict) -> None:
    """Move the placed cameras and take the dropped frames out of transforms.json, keeping them all
    as they were in transforms.all.json."""
    path.with_name("transforms.all.json").write_text(json.dumps(meta, indent=4), encoding="utf-8")
    path.write_text(json.dumps(repaired(meta, path.parent, verdict), indent=4), encoding="utf-8")


def repaired(meta: dict, root: Path, verdict: Verdict) -> dict:
    """META with VERDICT's cameras and without its dropped frames."""
    frames = [
        {**f, "transform_matrix": verdict.placed[i].tolist()} if i in verdict.placed else f
        for i, f in enumerate(meta["frames"])
        if i not in set(verdict.dropped)
    ]
    meta = {**meta, "frames": frames}
    bound = bound_of(meta, root)
    if bound is not None:
        meta["object_bound"] = bound
    return meta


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
    args = parser.parse_args(argv)
    meta = json.loads(args.transforms.read_text(encoding="utf-8"))
    verdict = check(meta, args.transforms.parent, args.repair == "auto")
    if verdict is None:
        print("[INFO]: Cameras: not checked (no object bound).")
        return
    if verdict.dropped or verdict.placed:
        apply(args.transforms, meta, verdict)
    message = report(verdict, args.transforms.parent)
    print(message)
    note = {
        "off": off_views(verdict.before),
        "dropped": len(verdict.dropped),
        "placed": len(verdict.placed),
        "message": message,
    }
    (args.transforms.parent / "camera_check.json").write_text(json.dumps(note), encoding="utf-8")


if __name__ == "__main__":
    main()
