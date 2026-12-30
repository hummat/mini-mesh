"""Propose new cameras for turntable photos whose pose is wrong.

On a turntable the camera of step s of a ring is the ring's camera turned by s steps about one axis,
and all rings start at the same azimuth. The poses that fit give that axis and the rings. A wrong
camera is then solved from its matches to points triangulated from the fitting views, starting from
its ring's place (or a neighbouring ring's, tilted, when the whole ring is wrong). A solution must
agree with its ring and keep the common azimuth, which a symmetric outline (a round base from above)
cannot tell. Without matches the ring's place is proposed. A proposal that the photo's matches
contradict is withdrawn: the outlines cannot see every wrong camera. camera_check.py then decides by
the outlines.

sfm.sh runs it as a script to add the photos SfM left out to the model, those solved from matches.

Poses here are camera-to-world with OpenCV axes, in the world of transforms.json (of the COLMAP
model in sfm.sh).
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# scipy is imported where it is used: it takes most of a second to load, and a set that is no
# turntable, or has no photo left out, ends before that.

sys.path.insert(0, str(Path(__file__).resolve().parent))
import object_bound  # noqa: E402
import sfm_fallback  # noqa: E402
from pair_prior import image_names  # noqa: E402

from mini_mesh_viewer.colmap_model import ModelCamera, find_model, read_model  # noqa: E402

FLIP = np.diag([1.0, -1.0, -1.0, 1.0])  # between OpenGL and OpenCV camera axes
TOLERANCE = 5.0  # degrees a camera may be off its ring's place, and a lost ring off the others
CENTRE_TOLERANCE = 0.1  # the same for its position, as a share of the distance to the axis
INLIER_PX = 4.0  # on an 800 px photo
MIN_INLIERS = 20
MIN_CHECKED = 8  # matches that can contradict a camera
MIN_AGREEING = 3  # cameras that must agree on a ring that no fitting view shows
TILTS = (0.0, -30.0, 30.0, -60.0, 60.0)  # degrees of elevation tried from a neighbouring ring


class Turntable:
    """The axis and ring places that the fitting cameras give."""

    def __init__(self, poses: dict[str, np.ndarray], layout: sfm_fallback.Layout) -> None:
        from scipy.spatial.transform import Rotation

        self.layout = layout
        rings: dict[int, list[str]] = {}
        for name in poses:
            rings.setdefault(layout.frames[name][0], []).append(name)
        total = np.zeros(3)
        for names in rings.values():
            first = names[0]
            for other in names[1:]:
                angle = self._angle(layout.frames[other][1] - layout.frames[first][1])
                turn = Rotation.from_matrix(poses[other][:3, :3] @ poses[first][:3, :3].T)
                total += turn.as_rotvec() * np.sign(angle)
        if not total.any():
            raise ValueError("no two fitting photos of one ring")
        self.axis = total / np.linalg.norm(total)
        # c = p + Turn (ring centre - p) for every camera: linear in the axis point p and the rings.
        order = sorted(rings)
        rows = np.zeros((3 * len(poses), 3 + 3 * len(order)))
        values = np.zeros(3 * len(poses))
        for k, (name, pose) in enumerate(poses.items()):
            ring, step = layout.frames[name]
            turn = self.turn(step)
            column = 3 + 3 * order.index(ring)
            rows[3 * k : 3 * k + 3, :3] = np.eye(3) - turn
            rows[3 * k : 3 * k + 3, column : column + 3] = turn
            values[3 * k : 3 * k + 3] = pose[:3, 3]
        solution = np.linalg.lstsq(rows, values, rcond=None)[0]
        self.point = solution[:3]
        self.rings = {
            ring: self.mean([self.base(name, poses[name]) for name in rings[ring]])
            for ring in order
        }

    def _angle(self, steps: int) -> float:
        return float(np.angle(np.exp(2j * np.pi * steps / self.layout.steps)))

    def turn(self, step: int) -> np.ndarray:
        from scipy.spatial.transform import Rotation

        return Rotation.from_rotvec(self.axis * 2 * np.pi * step / self.layout.steps).as_matrix()

    def base(self, name: str, pose: np.ndarray) -> np.ndarray:
        """The pose turned back to step 0."""
        back = self.turn(self.layout.frames[name][1]).T
        base = np.eye(4)
        base[:3, :3] = back @ pose[:3, :3]
        base[:3, 3] = self.point + back @ (pose[:3, 3] - self.point)
        return base

    def pose(self, name: str, base: np.ndarray) -> np.ndarray:
        turn = self.turn(self.layout.frames[name][1])
        pose = np.eye(4)
        pose[:3, :3] = turn @ base[:3, :3]
        pose[:3, 3] = self.point + turn @ (base[:3, 3] - self.point)
        return pose

    @staticmethod
    def mean(bases: list[np.ndarray]) -> np.ndarray:
        from scipy.spatial.transform import Rotation

        middle = np.eye(4)
        turns = Rotation.from_matrix(np.stack([b[:3, :3] for b in bases]))
        middle[:3, :3] = turns.mean().as_matrix()
        middle[:3, 3] = np.mean([b[:3, 3] for b in bases], axis=0)
        return middle

    def agrees(self, base: np.ndarray, ring: np.ndarray) -> bool:
        from scipy.spatial.transform import Rotation

        turn = Rotation.from_matrix(base[:3, :3] @ ring[:3, :3].T).magnitude()
        distance = np.linalg.norm(ring[:3, 3] - self.point)
        shift = np.linalg.norm(base[:3, 3] - ring[:3, 3])
        return bool(np.degrees(turn) <= TOLERANCE and shift <= CENTRE_TOLERANCE * distance)

    def azimuth_fits(self, base: np.ndarray) -> bool:
        """Whether BASE's horizontal right vector points as those of the fitting rings do."""
        right = np.mean([b[:3, 0] for b in self.rings.values()], axis=0)
        right -= self.axis * (right @ self.axis)
        mine = base[:3, 0] - self.axis * (base[:3, 0] @ self.axis)
        cosine = right @ mine / (np.linalg.norm(right) * np.linalg.norm(mine))
        return bool(np.degrees(np.arccos(np.clip(cosine, -1, 1))) <= 2 * TOLERANCE)

    def starts(self, name: str) -> list[np.ndarray]:
        """Poses to solve from: the ring's place, and the other rings' tilted up and down."""
        from scipy.spatial.transform import Rotation

        ring = self.layout.frames[name][0]
        found = [self.pose(name, self.rings[ring])] if ring in self.rings else []
        for other in sorted(self.rings, key=lambda r: abs(r - ring)):
            if other == ring:
                continue
            base = self.rings[other]
            for tilt in TILTS:
                turn = Rotation.from_rotvec(base[:3, 0] * np.radians(tilt)).as_matrix()
                tilted = np.eye(4)
                tilted[:3, :3] = turn @ base[:3, :3]
                tilted[:3, 3] = self.point + turn @ (base[:3, 3] - self.point)
                found.append(self.pose(name, tilted))
        return found


def triangulate(
    poses: np.ndarray, frame: np.ndarray, point: np.ndarray, xy: np.ndarray
) -> np.ndarray:
    """A point per track from its observations XY (normalised) of the cameras POSES[FRAME]."""
    projection = np.linalg.inv(poses)[:, :3]
    p = projection[frame]
    rows = xy[:, :, None] * p[:, 2:3] - p[:, :2]
    systems = np.zeros((point.max() + 1, 4, 4))
    np.add.at(systems, point, rows.transpose(0, 2, 1) @ rows)
    solution = np.linalg.eigh(systems)[1][:, :, 0]
    return solution[:, :3] / solution[:, 3:]


def reproject(pose: np.ndarray, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    seen = (
        (points - pose[..., :3, 3]) @ pose[..., :3, :3]
        if pose.ndim == 2
        else np.einsum("ni,nij->nj", points - pose[:, :3, 3], pose[:, :3, :3])
    )
    return seen[:, :2] / seen[:, 2:], seen[:, 2]


def solve(
    starts: Sequence[np.ndarray], points: np.ndarray, xy: np.ndarray, px: float
) -> np.ndarray | None:
    """The pose that most of the 2D-3D matches agree on, started from each of STARTS. XY and PX,
    the size of a pixel of an 800 px photo, are in normalised image coordinates."""
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation

    best, count = None, MIN_INLIERS - 1
    for start in starts:

        def pose_of(x: np.ndarray, start: np.ndarray = start) -> np.ndarray:
            pose = np.eye(4)
            pose[:3, :3] = Rotation.from_rotvec(x[:3]).as_matrix() @ start[:3, :3]
            pose[:3, 3] = start[:3, 3] + x[3:]
            return pose

        fit = least_squares(
            lambda x: (reproject(pose_of(x), points)[0] - xy).ravel() / px,
            np.zeros(6),
            loss="cauchy",
            f_scale=2.0,
            x_scale=[0.1, 0.1, 0.1, 0.3, 0.3, 0.3],
            max_nfev=60,
        )
        pose = pose_of(fit.x)
        seen, depth = reproject(pose, points)
        inliers = int(((np.linalg.norm(seen - xy, axis=1) < INLIER_PX * px) & (depth > 0)).sum())
        if inliers > count:
            best, count = pose, inliers
        if inliers > 0.6 * len(points):
            break
    return best


def track_points(
    known: np.ndarray, frame: np.ndarray, track: np.ndarray, xy: np.ndarray, limit: float
) -> tuple[np.ndarray, np.ndarray]:
    """Points triangulated from the observations in cameras KNOWN[FRAME] (FRAME < 0: no camera),
    and per track the row of its point, or -1 without one that all its cameras see within LIMIT."""
    usable = frame >= 0
    usable &= np.bincount(track[usable], minlength=track.max() + 1)[track] >= 2
    tracks, point = np.unique(track[usable], return_inverse=True)
    points = triangulate(known, frame[usable], point, xy[usable])
    seen, depth = reproject(known[frame[usable]], points[point])
    sound = np.ones(len(tracks), bool)
    np.logical_and.at(
        sound, point, (np.linalg.norm(seen - xy[usable], axis=1) < limit) & (depth > 0)
    )
    where = np.full(track.max() + 1, -1)
    where[tracks[sound]] = np.flatnonzero(sound)
    return points, where


@dataclass
class Matches:
    """The matched keypoints of all photos, one row per observation."""

    names: list[str]  # of the photos
    image: np.ndarray  # index into names
    track: np.ndarray  # the scene point it shows
    xy: np.ndarray  # undistorted, normalised image coordinates
    px: float  # a pixel of an 800 px photo, in those coordinates

    def points(self, poses: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        """Points triangulated in the cameras of POSES, and per track the row of its point, or -1
        without one that all of them see within INLIER_PX."""
        row = {name: i for i, name in enumerate(poses)}
        frame = np.array([row.get(name, -1) for name in self.names])[self.image]
        return track_points(
            np.stack(list(poses.values())), frame, self.track, self.xy, INLIER_PX * self.px
        )

    def of(self, name: str, where: np.ndarray) -> np.ndarray:
        """Which observations of photo NAME have a point by WHERE."""
        return (self.image == self.names.index(name)) & (where[self.track] >= 0)


def read_matches(
    database: Path, layout: sfm_fallback.Layout, camera: ModelCamera
) -> Matches | None:
    """The verified matches of DATABASE between neighbouring turntable photos, seen by CAMERA."""
    names = image_names(database)
    ids = sorted(names)
    obs, _ = sfm_fallback.ring_tracks(
        database, ids, layout, np.array([layout.frames[names[i]] for i in ids])
    )
    if obs is None:
        return None
    fx, fy, cx, cy, rest = camera.intrinsics()
    k1, k2, p1, p2 = [*rest, 0.0, 0.0, 0.0, 0.0][:4]
    k3 = rest[4] if len(rest) > 4 else 0.0
    x, y = object_bound.undistort(
        (obs.uv[:, 0] - cx) / fx, (obs.uv[:, 1] - cy) / fy, (k1, k2, k3, p1, p2)
    )
    px = max(1.0, max(camera.width, camera.height) / 800) / fx
    return Matches([names[i] for i in ids], obs.frame, obs.point, np.stack([x, y], 1), px)


def solve_lost(
    table: Turntable, matches: Matches, good: dict[str, np.ndarray], lost: set[str]
) -> dict[str, np.ndarray]:
    """Poses of the LOST cameras from their matches. Each one that sits where its ring says joins
    the GOOD ones, whose points then reach further, until no more come. A ring that no fitting view
    shows is where most of its solved cameras agree it is."""
    layout = table.layout
    known = dict(good)
    pending = set(lost)
    while pending:
        points, where = matches.points(known)
        solved = {}
        for name in matches.names:
            if name not in pending:
                continue
            mine = matches.of(name, where)
            if mine.sum() >= MIN_INLIERS:
                seen = points[where[matches.track[mine]]]
                pose = solve(table.starts(name), seen, matches.xy[mine], matches.px)
                if pose is not None:
                    solved[name] = pose
        for ring in {layout.frames[n][0] for n in solved} - set(table.rings):
            bases = [table.base(n, p) for n, p in solved.items() if layout.frames[n][0] == ring]
            agreeing = max(([o for o in bases if table.agrees(o, b)] for b in bases), key=len)
            if len(agreeing) >= MIN_AGREEING:
                mean = table.mean(agreeing)
                if table.azimuth_fits(mean):
                    table.rings[ring] = mean
        joined = {
            name: pose
            for name, pose in solved.items()
            if layout.frames[name][0] in table.rings
            and table.agrees(table.base(name, pose), table.rings[layout.frames[name][0]])
        }
        if not joined:
            break
        known.update(joined)
        pending -= set(joined)
    return {name: pose for name, pose in known.items() if name in lost}


def contradicted(
    matches: Matches, good: dict[str, np.ndarray], poses: dict[str, np.ndarray]
) -> set[str]:
    """The POSES whose photo's matches, against points that the GOOD cameras alone give, lie
    further off than a fitting camera's would."""
    points, where = matches.points(good)
    wrong = set()
    for name, pose in poses.items():
        mine = matches.of(name, where)
        if mine.sum() < MIN_CHECKED:
            continue
        seen, _ = reproject(pose, points[where[matches.track[mine]]])
        if np.median(np.linalg.norm(seen - matches.xy[mine], axis=1)) > INLIER_PX * matches.px:
            wrong.add(name)
    return wrong


def register_rest(database: Path, sparse: Path) -> int:
    """Add to the model in SPARSE the turntable photos SfM left out whose matches place them on
    their ring; how many. A model that is no turntable, or has several cameras, stays as it is."""
    names = image_names(database)
    layout = sfm_fallback.ring_layout(sorted(names.values()))
    found = find_model(sparse)
    if layout is None or found is None:
        return 0
    model = read_model(found)
    poses = {image.name: image.c2w for image in model.images}
    lost = set(names.values()) - set(poses)
    turns = {name: pose[:3, :3] for name, pose in poses.items()}
    if not lost or len(model.cameras) != 1 or sfm_fallback.turntable_faults(turns, layout):
        return 0
    try:
        table = Turntable(poses, layout)
    except ValueError:
        return 0
    ((camera_id, camera),) = model.cameras.items()
    matches = read_matches(database, layout, camera)
    solved = solve_lost(table, matches, poses, lost) if matches else {}
    if matches and solved:
        for name in contradicted(matches, poses, solved):
            del solved[name]
    if not solved:
        return 0
    with tempfile.TemporaryDirectory(dir=database.parent, prefix=".sfm-rest.") as folder:
        text, log = Path(folder), Path(folder) / "colmap.log"
        convert = ("model_converter", "--input_path", found, "--output_path", text)
        if sfm_fallback.colmap(log, *convert, "--output_type", "TXT"):
            raise SystemExit(f"[ERROR]: COLMAP could not read the model:\n{log.read_text()}")
        ids = {name: image_id for image_id, name in names.items()}
        with (text / "images.txt").open("a", encoding="utf-8") as images:
            for name, pose in solved.items():
                rotation = pose[:3, :3].T
                values = (*sfm_fallback.quaternion(rotation), *(-rotation @ pose[:3, 3]))
                numbers = " ".join(f"{v:.12g}" for v in values)
                images.write(f"{ids[name]} {numbers} {camera_id} {name}\n\n")
        for extra in ("frames.txt", "rigs.txt"):  # COLMAP makes new ones, with the new photos
            (text / extra).unlink(missing_ok=True)
        convert = ("model_converter", "--input_path", text, "--output_path", found)
        if sfm_fallback.colmap(log, *convert, "--output_type", "BIN"):
            raise SystemExit(f"[ERROR]: COLMAP could not write the model:\n{log.read_text()}")
    return len(solved)


def propose(meta: dict, root: Path, lost: Sequence[int]) -> dict[int, np.ndarray]:
    """New transform_matrix for those frames LOST (indices into META) that the turntable and the
    matches can place; empty when META is no turntable set."""
    database, sparse = root / "database.db", find_model(root / "sparse")
    if not database.is_file() or sparse is None:
        return {}
    names = image_names(database)
    layout = sfm_fallback.ring_layout(sorted(names.values()))
    if layout is None or not all("colmap_im_id" in f for f in meta["frames"]):
        return {}
    name_of = [names[f["colmap_im_id"]] for f in meta["frames"]]
    pose_of = {
        n: np.array(f["transform_matrix"]) @ FLIP
        for n, f in zip(name_of, meta["frames"], strict=True)
    }
    gone = {name_of[i] for i in lost}
    good = {n: pose for n, pose in pose_of.items() if n not in gone}
    if not good or sfm_fallback.turntable_faults({n: p[:3, :3] for n, p in good.items()}, layout):
        return {}
    try:
        table = Turntable(good, layout)
    except ValueError:
        return {}

    matches = read_matches(database, layout, next(iter(read_model(sparse).cameras.values())))
    solved = solve_lost(table, matches, good, gone) if matches else {}
    poses = {
        name: solved.get(name, table.pose(name, table.rings[layout.frames[name][0]]))
        for name in gone
        if layout.frames[name][0] in table.rings
    }
    wrong = contradicted(matches, good, poses) if matches else set()
    return {i: poses[n] @ FLIP for i, n in enumerate(name_of) if n in poses and n not in wrong}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Add the turntable photos SfM left out.")
    parser.add_argument("database", type=Path)
    parser.add_argument("sparse", type=Path)
    args = parser.parse_args(argv)
    added = register_rest(args.database, args.sparse)
    if added:
        print(f"[INFO]: Turntable: placed {added} photos SfM had left out, from their matches.")


if __name__ == "__main__":
    main()
