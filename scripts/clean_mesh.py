#!/usr/bin/env python3
"""Clean an SDF export: drop floating parts, remove solid pieces the masks rule out, cut the mesh
at the table it stood on and carve off what is left of the table.

Works on the textured `mesh.glb` that `sdf-texture-mesh` writes and the run's
`mesh_frame.json` (scripts/mesh_frame.py), and writes `mesh.clean.glb` next to it:

1. Components. A connected part with at least KEEP_SHARE of the surface area
   stays. A smaller one stays only when the training masks support it: of
   SAMPLES points on it, a view sees it when SEEN_SHARE of them are in the image
   and not hidden behind the mesh, and supports it when INSIDE_SHARE of those
   lie in the object mask (grown by MASK_GROW_PX). It stays with at least
   CRUMB_SHARE of the large parts' area (less is a crumb, such as a torn grass blade) and
   MIN_SUPPORT supporting views that are at least HULL_SHARE of the seeing ones;
   a floater in front of the object is inside the mask only where it overlaps
   the object. Runs without masks keep only the large parts.
2. Trim (masked runs; --no-mask-trim skips it). Colour alone can leave solid in front of a plain
   backdrop of its own colour, such as a white block under a base on white. A view contradicts a
   point that lies outside its object mask where the photo shows the backdrop (the median colour
   outside the mask, within TRIM_BACKDROP), by the point's distance from the nearest pixel that
   doesn't: a mask that dropped a base or a sword tip leaves that part in the photo, so its outline
   still counts, and in front of a cluttered background little is far from one. A point violates
   the masks by the distance that at least TRIM_SHARE of the views that have it in their image
   (never fewer than MIN_SUPPORT) contradict it by. A connected piece
   of the solid that violates by more than TRIM_MARGIN and somewhere by more than TRIM_DEPTH goes,
   so a part that is merely a little too thick stays. Nothing goes when that would take more than
   TRIM_MOST of the surface: then the masks or cameras are not the mesh's.
   A film the field stretched across a small gap, painted with the backdrop seen through it, is
   too thin and seen open by too few views for that vote. Where the backdrop is bright, each
   connected patch of faces within FILM_TINT of its colour goes when at least MIN_SUPPORT views
   see, behind FILM_SHARE of it, backdrop that the object encloses, after the steps below. A pale
   part that is a little too thick, such as a blade's tip, has its excess on the open backdrop and
   stays. So does a highlight that a few masks have a hole in: at least FILM_OBJECT of the views
   that see it have it in the object mask, against 0 to 0.61 of them for the films measured.
3. Cut. NeuS closes the object's open bottom with a surface that sags below
   the table. The table is the largest RANSAC plane among the SfM points around
   the mesh (and off it) that has nearly every camera above it (nobody
   photographs through a table) and most of its points outside the object's
   footprint: a table shows around the object, while stray points near the
   surface can line up in a plane through it (26 of them cut a strip off the
   base plate of a NeRF lego, which has no table). The object stands on it, too.
   With masks, the photos tell which surface is the object: of the surface that
   at least MIN_SUPPORT views see and mostly have in the object mask, at most
   SINK_SHARE may lie more than SINK under the plane; without this, 11 stray
   points cut the base off a figure photographed on a turntable. What else lies
   below doesn't count: a floor slab that NeuS built is hidden or outside the
   masks. Without masks, at most BELOW_SHARE of the mesh may lie more than
   BELOW under the plane.
   A plain table has few SfM points, and those on the object or on a cable can
   line up in a plane instead. So with masks, when no plane among the points
   passes, the table is looked for in the mesh itself, in the surface that the
   photos show outside the masks: a RANSAC plane through at least TABLE_AREA of
   the surface, with the cameras above it, the object standing on it, this
   surface all around the object (in TABLE_SECTORS of SECTORS directions) and at
   least TOP_SHARE of it facing up, its normal within FACING of the plane's: a
   table shows its top, while the bowl that NeuS closes a base with faces down.
   Everything below the plane goes. The trimmed pieces and everything below the
   plane are cut away together: marching cubes over the cut signed-distance field
   gives the cap that closes the hole, simplified to triangles about as large as
   those the cut went through; its texture is copied afterwards. The faces on the
   cut are split along it and the rest stay as trained, so the result is the
   trained mesh plus a cap, not a re-extraction.
4. Carve. Without a mask loss (a run on the photos instead of masked frames)
   the field also forms the table around the object. Its uneven surface sits
   partly above the fitted plane, so the cut leaves pieces of it, and the cap
   joins some of them to the base. With masks, a face (kept or cap) within
   CARVE_BAND of the plane goes when at least MIN_SUPPORT views see it and it
   lies outside the grown mask in CARVE_SHARE of them. A piece hidden behind
   other table pieces gets its views once those go, so the vote repeats on
   what is left, up to CARVE_PASSES times. The vote stays inside the band
   because above the base a part the masks miss, such as a sword hilt, would
   go with it.

5. Loose parts (masked runs). The cut and the carve leave flakes of table that
   no longer hang together with the object. The rule of step 1 runs again on
   what is left, and a part of the cap goes unless it touches a kept part
   (within CAP_TOUCH).

The kept faces keep their UVs, normals and material. The cap gets its own UV
chart whose texels copy the textures at the closest point of the kept mesh.

Lengths are fractions of the object's bounding-box diagonal (the parts that
pass the area rule): mini-mesh has no metric scale. The values are the ones
validated in millimetres on benchmark objects of about 50 mm, so 0.002 is
0.1 mm there.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.append(str(Path(__file__).resolve().parents[1] / "viewer" / "backend"))
import events  # noqa: E402
import mesh_frame  # noqa: E402
from mini_mesh_viewer.colmap_model import read_points  # noqa: E402

KEEP_SHARE, CRUMB_SHARE = 0.05, 0.002
SAMPLES = 200
SEEN_SHARE, INSIDE_SHARE, MASK_GROW_PX = 0.25, 0.9, 3
MIN_SUPPORT, HULL_SHARE = 2, 0.9
OCCLUDE_TOL = 4e-4
TRIM_SHARE, TRIM_MARGIN, TRIM_DEPTH = 0.2, 0.005, 0.025
TRIM_VOXEL, TRIM_MOST = 0.004, 0.5
TRIM_BACKDROP, TRIM_FLAT_PX = 8, 2  # of 255, the largest channel difference; pixels around
FILM_TINT, FILM_BRIGHT, FILM_SHARE = 30, 200, 0.15  # of 255, of 255, of a patch's area
FILM_OBJECT = 0.7  # of the views that see a patch
H_MIN, PAD, MAX_VOXELS = 0.002, 0.02, 30e6
TABLE_TOL, FOOTPRINT_MARGIN, OBJECT_GAP = 0.005, 0.25, 0.02
BELOW, BELOW_SHARE = 0.02, 0.25  # a table has under 25% of the mesh more than this below it
# and under 0.5% of what the photos show as the object more than 1% of the diagonal below it;
# measured up to 0.02% for true tables, over 2% for planes through a base
SINK, SINK_SHARE = 0.01, 0.005
SURFACE_SAMPLES = 100_000  # points that the masks are asked about
TABLE_AREA = 0.01  # of the surface, a table in the mesh shows at least this much outside the masks
# and at least a tenth of it faces up, within FACING degrees: measured 25% for a table NeuS built
# only a narrow rim of, none for the bowl under a base
TOP_SHARE, FACING = 0.1, 45
SECTORS, TABLE_SECTORS = 8, 6
AROUND_SHARE = 0.5  # and at least half its points outside the object's footprint on it
EYES_SHARE = 0.9  # and nine in ten cameras above it, which leaves room for a few wrong poses
CARVE_BAND, CARVE_SHARE, CARVE_PASSES = 0.03, 0.5, 4
CAP_TOUCH = 0.006  # three voxels of the cut
PLANE_TRIES, RANSAC_ITERATIONS, RANSAC_BATCH = 5, 2000, 250
GROW_VOXELS = 2
CAP_TEXTURE = 1024
CHUNK = 2_000_000
CAP_MAPS = ("baseColorTexture", "metallicRoughnessTexture", "occlusionTexture")
Height = Callable[[np.ndarray], np.ndarray]
"""Signed height of points (n, 3) above a cut: what lies below 0 goes."""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Drop floating parts of an SDF export, remove what its masks rule out and cut "
        "it at the table it stood on."
    )
    parser.add_argument("mesh", type=Path, help="Textured mesh.glb from sdf-texture-mesh")
    parser.add_argument("--frame", type=Path, required=True, help="mesh_frame.json of the run")
    parser.add_argument("--sparse", type=Path, help="COLMAP model with points3D.bin (table plane)")
    parser.add_argument(
        "--no-mask-trim", action="store_true", help="Keep solid pieces that the masks rule out"
    )
    parser.add_argument("-o", "--output", type=Path, help="Output GLB (default: <mesh>.clean.glb)")
    return parser.parse_args(argv)


# ---- geometry core (numpy only) ----


def components(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    """Connected-component label (0..k-1) per face, vertices welded by position: a textured GLB
    splits them at UV seams."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    weld = np.unique(v, axis=0, return_inverse=True)[1].ravel()
    edges = weld[f[:, [0, 1, 1, 2]].reshape(-1, 2)]
    graph = coo_matrix((np.ones(len(edges), bool), edges.T), shape=(weld.max() + 1,) * 2)
    label = connected_components(graph, directed=False)[1]
    return np.unique(label[weld[f[:, 0]]], return_inverse=True)[1].ravel()


def face_areas(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    return np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1) / 2


def rescued(share: np.ndarray, seeing: np.ndarray, support: np.ndarray) -> np.ndarray:
    """Which small components the masks keep, from their area as a share of the large parts' and
    their seeing and supporting view counts."""
    return (share >= CRUMB_SHARE) & (support >= MIN_SUPPORT) & (support >= HULL_SHARE * seeing)


def sample_surface(v: np.ndarray, f: np.ndarray, n: int, seed: int = 0) -> np.ndarray:
    """N area-weighted uniform samples on the triangles (V, F)."""
    rng = np.random.default_rng(seed)
    tri = v[f]
    area = face_areas(v, f)
    idx = rng.choice(len(f), n, p=area / area.sum())
    a, b = rng.random((2, n, 1))
    flip = a + b > 1
    a, b = np.where(flip, 1 - a, a), np.where(flip, 1 - b, b)
    t = tri[idx]
    return t[:, 0] + a * (t[:, 1] - t[:, 0]) + b * (t[:, 2] - t[:, 0])


def fit_plane(
    xyz: np.ndarray, tol: float, rng: np.random.Generator
) -> tuple[np.ndarray, float, np.ndarray]:
    """RANSAC plane n.x + d = 0 (unit n) through XYZ, refined on its inliers; also the inliers."""
    best = np.zeros(0, np.int64)
    for _ in range(RANSAC_ITERATIONS // RANSAC_BATCH):
        p = xyz[rng.integers(0, len(xyz), (RANSAC_BATCH, 3))]  # repeated picks have no normal
        normal = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
        length = np.linalg.norm(normal, axis=1)
        good = length > 0
        normal = normal[good] / length[good, None]
        offset = -(normal * p[good, 0]).sum(1)
        count = (np.abs(xyz @ normal.T + offset) < tol).sum(0)
        if len(count) and count.max() > len(best):
            i = count.argmax()
            best = np.flatnonzero(np.abs(xyz @ normal[i] + offset[i]) < tol)
    centre = xyz[best].mean(0)
    n = np.linalg.svd(xyz[best] - centre, full_matrices=False)[2][2]
    return n, float(-n @ centre), best


def sunk(shown: np.ndarray, n: np.ndarray, d: float, unit: float) -> float:
    """The share of the points SHOWN, the object by its masks, more than SINK under the plane."""
    return float(np.mean(shown @ n + d < -SINK * unit)) if len(shown) else 0.0


def table_plane(
    xyz: np.ndarray,
    eyes: np.ndarray,
    kept: np.ndarray,
    unit: float,
    shown: np.ndarray | None = None,
    seed: int = 0,
) -> tuple[np.ndarray, float, int] | None:
    """Unit normal N (toward the cameras at EYES), offset D and inlier count of the plane under the
    mesh vertices KEPT: of the SfM points XYZ (already off the mesh), the largest RANSAC plane with
    nearly every camera above it, most of its points around the mesh rather than within its
    footprint and the object on it: at most SINK_SHARE of the points SHOWN in the masks under it,
    or, without masks, BELOW_SHARE of KEPT. None when there is no such plane."""
    rng = np.random.default_rng(seed)
    for _ in range(PLANE_TRIES):
        if len(xyz) < 3:
            return None
        n, d, inliers = fit_plane(xyz, TABLE_TOL * unit, rng)
        if np.median(eyes @ n + d) < 0:
            n, d = -n, -d
        if (
            (shown is not None or np.mean(kept @ n + d < -BELOW * unit) < BELOW_SHARE)
            and np.mean(eyes @ n + d > 0) >= EYES_SHARE
            and np.mean(outside_footprint(xyz[inliers], kept, n)) >= AROUND_SHARE
        ):
            share = 0.0 if shown is None else sunk(shown, n, d, unit)
            if share <= SINK_SHARE:
                return n, d, len(inliers)
            print(
                f"[INFO]: a plane through {len(inliers)} SfM points is no table: "
                f"{share:.1%} of the object in the masks lies under it"
            )
        xyz = np.delete(xyz, inliers, 0)
    return None


def all_around(points: np.ndarray, centre: np.ndarray, n: np.ndarray) -> bool:
    """Whether POINTS lie in TABLE_SECTORS of the SECTORS directions round CENTRE, seen along the
    unit normal N; a direction counts with a fair share of the points, 1 in 100."""
    a = np.cross(n, [1.0, 0.0, 0.0] if abs(n[0]) < 0.9 else [0.0, 1.0, 0.0])
    a /= np.linalg.norm(a)
    rel = points - centre
    angle = np.arctan2(rel @ np.cross(n, a), rel @ a)
    sector = ((angle + np.pi) / (2 * np.pi) * SECTORS).astype(int) % SECTORS
    return (np.bincount(sector, minlength=SECTORS) >= 0.01 * len(points)).sum() >= TABLE_SECTORS


def surface_table(
    bare: np.ndarray,
    normals: np.ndarray,
    shown: np.ndarray,
    eyes: np.ndarray,
    unit: float,
    seed: int = 0,
) -> tuple[np.ndarray, float, int] | None:
    """table_plane's result from the mesh's own surface (see mask_votes): the largest RANSAC plane
    through the points BARE, which the photos show outside the masks, with at least TABLE_AREA of
    all the surface on it, nearly every camera above it, the object in the masks (SHOWN) on it,
    BARE's points on it all around the object and TOP_SHARE of their surface NORMALS facing up.
    None when there is no such plane."""
    rng = np.random.default_rng(seed)
    least = TABLE_AREA * SURFACE_SAMPLES
    for _ in range(PLANE_TRIES):
        if len(bare) < least or not len(shown):
            return None
        n, d, inliers = fit_plane(bare, TABLE_TOL * unit, rng)
        if len(inliers) < least:
            return None
        if np.median(eyes @ n + d) < 0:
            n, d = -n, -d
        if (
            np.mean(eyes @ n + d > 0) >= EYES_SHARE
            and np.mean(normals[inliers] @ n > np.cos(np.radians(FACING))) >= TOP_SHARE
            and sunk(shown, n, d, unit) <= SINK_SHARE
            and all_around(bare[inliers], shown.mean(0), n)
        ):
            return n, d, len(inliers)
        bare, normals = np.delete(bare, inliers, 0), np.delete(normals, inliers, 0)
    return None


def outside_footprint(points: np.ndarray, kept: np.ndarray, n: np.ndarray) -> np.ndarray:
    """Which POINTS lie outside the convex hull of KEPT, both projected along the unit normal N."""
    from scipy.spatial import ConvexHull, Delaunay

    a = np.cross(n, [1.0, 0.0, 0.0] if abs(n[0]) < 0.9 else [0.0, 1.0, 0.0])
    a /= np.linalg.norm(a)
    basis = np.stack([a, np.cross(n, a)], 1)
    flat = kept @ basis
    return Delaunay(flat[ConvexHull(flat).vertices]).find_simplex(points @ basis) < 0


def footprint(xyz: np.ndarray, kept: np.ndarray) -> np.ndarray:
    """The points of XYZ inside the box around KEPT, grown by FOOTPRINT_MARGIN of its diagonal: a
    stool's top rather than the floor under it."""
    lo, hi = kept.min(0), kept.max(0)
    margin = FOOTPRINT_MARGIN * np.linalg.norm(hi - lo)
    return xyz[((xyz >= lo - margin) & (xyz <= hi + margin)).all(1)]


# ---- steps that need open3d / scikit-image / scipy ----


def raycaster(v: np.ndarray, f: np.ndarray):
    import open3d as o3d

    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(v.astype(np.float32)), o3d.core.Tensor(f.astype(np.uint32)))
    return scene


def mask_votes(
    v: np.ndarray, f: np.ndarray, frames: list[dict], unit: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Of SURFACE_SAMPLES points spread over the area of (V, F), those that at least MIN_SUPPORT
    views see: the ones most of them have in the object mask, then the others and the surface's
    normals there."""
    import open3d as o3d

    pts = sample_surface(v, f, SURFACE_SAMPLES)
    scene = raycaster(v, f)
    seen, inside = np.zeros(len(pts), int), np.zeros(len(pts), int)
    for camera in frames:
        ok, hit = seen_in_mask(scene, pts, camera, unit)
        seen[ok] += 1
        inside[ok] += hit
    shown = (seen >= MIN_SUPPORT) & (inside > 0.5 * seen)
    bare = pts[(seen >= MIN_SUPPORT) & ~shown]
    near = scene.compute_closest_points(o3d.core.Tensor(bare.astype(np.float32)))
    return pts[shown], bare, near["primitive_normals"].numpy()


def mask_support(
    v: np.ndarray,
    f: np.ndarray,
    label: np.ndarray,
    small: np.ndarray,
    frames: list[dict],
    unit: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Seeing and supporting view counts of the components SMALL."""
    order = np.argsort(label, kind="stable")
    lo = np.searchsorted(label[order], small)
    hi = np.searchsorted(label[order], small, "right")
    pts = np.concatenate(
        [sample_surface(v, f[order[a:b]], SAMPLES) for a, b in zip(lo, hi, strict=True)]
    )
    owner = np.repeat(np.arange(len(small)), SAMPLES)
    scene = raycaster(v, f)
    seeing, support = np.zeros(len(small), int), np.zeros(len(small), int)
    for camera in frames:
        ok, inside = seen_in_mask(scene, pts, camera, unit)
        n_seen = np.bincount(owner[ok], minlength=len(small))
        n_in = np.bincount(owner[ok], weights=inside, minlength=len(small))
        sees = n_seen >= SEEN_SHARE * SAMPLES
        seeing += sees
        support += sees & (n_in >= INSIDE_SHARE * n_seen)
    return seeing, support


def kept_parts(
    v: np.ndarray, f: np.ndarray, frames: list[dict] | None
) -> tuple[np.ndarray, int, int]:
    """Which faces of (V, F) are in a part that stays (step 1 of the module docstring; FRAMES None:
    no masks), the number of small parts and how many of those stay."""
    label = components(v, f)
    area = np.bincount(label, weights=face_areas(v, f))
    big = area >= KEEP_SHARE * area.sum()
    small = np.flatnonzero(~big & (area > 0))
    keep = big.copy()
    if len(small) and frames is not None:
        unit = float(np.linalg.norm(np.ptp(v[np.unique(f[big[label]])], axis=0)))
        seeing, support = mask_support(v, f, label, small, frames, unit)
        keep[small[rescued(area[small] / area[big].sum(), seeing, support)]] = True
    return keep[label], len(small), int(keep[small].sum())


def touching(
    cv: np.ndarray, cf: np.ndarray, v: np.ndarray, f: np.ndarray, reach: float
) -> np.ndarray:
    """Which faces of the cap (CV, CF) are in a part of it that comes within REACH of (V, F)."""
    import open3d as o3d

    near = raycaster(v, f).compute_distance(o3d.core.Tensor(cv.astype(np.float32))).numpy() < reach
    label = components(cv, cf)
    return (np.bincount(label, weights=near[cf].any(1)) > 0)[label]


def seen_in_mask(
    scene, pts: np.ndarray, camera: dict, unit: float
) -> tuple[np.ndarray, np.ndarray]:
    """Indices of the PTS that CAMERA sees (in its image and not hidden behind the mesh in SCENE),
    and whether each lies in its object mask grown by MASK_GROW_PX."""
    import cv2
    import open3d as o3d

    uv, depth = mesh_frame.project(pts, camera)
    ok = np.flatnonzero((depth > 0) & (uv >= 0).all(1) & (uv < [camera["w"], camera["h"]]).all(1))
    eye = mesh_frame.camera_centre(camera)
    ray = pts[ok] - eye
    dist = np.linalg.norm(ray, axis=1)
    rays = np.hstack([np.broadcast_to(eye, ray.shape), ray / dist[:, None]]).astype(np.float32)
    hit = scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()
    ok = ok[hit >= dist - OCCLUDE_TOL * unit]
    kernel = np.ones((2 * MASK_GROW_PX + 1,) * 2, np.uint8)
    mask = cv2.dilate(mesh_frame.read_mask(camera["mask"]).astype(np.uint8), kernel) > 0
    u, w = np.floor(uv[ok]).astype(int).T
    return ok, mask[w, u]


def backdrop_distance(camera: dict) -> tuple[np.ndarray, np.ndarray]:
    """For each pixel of CAMERA's photo that shows the backdrop outside the object mask, its
    distance in pixels from the nearest pixel that doesn't, which is the object's outline also
    where the mask dropped a part; 0 for every other pixel. And the backdrop's colour, black when
    the mask covers the whole photo."""
    import cv2
    from PIL import Image

    outside = ~mesh_frame.read_mask(camera["mask"])
    if not outside.any():
        return np.zeros(outside.shape, np.float32), np.zeros(3, np.int16)
    with Image.open(camera["image"]) as image:
        rgb = np.asarray(image.convert("RGB"), np.int16)  # keeps the colour behind alpha
    backdrop = np.median(rgb[outside], 0).astype(np.int16)
    empty = (outside & (np.abs(rgb - backdrop).max(-1) <= TRIM_BACKDROP)).astype(np.uint8)
    # Only where the pixels around are backdrop too: a pale part has highlights of that colour, but
    # an outline or shading close by.
    empty = cv2.erode(empty, np.ones((2 * TRIM_FLAT_PX + 1,) * 2, np.uint8))
    distance = cv2.distanceTransform(empty, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    return np.where(empty > 0, distance + TRIM_FLAT_PX, 0), backdrop


def mask_violation(pts: np.ndarray, frames: list[dict], unit: float) -> np.ndarray:
    """For each of PTS, the distance (as a share of UNIT) that at least TRIM_SHARE of the views that
    have it in their image, and at least MIN_SUPPORT of them, see it beyond the object's outline
    against the backdrop; 0 where they don't. Hidden points count too: a part of the object projects
    into its outline even behind another part."""
    away = np.full((len(pts), len(frames)), -1, np.float16)  # -1: not in the view's image
    for i, camera in enumerate(frames):
        uv, depth = mesh_frame.project(pts, camera)
        ok = (depth > 0) & (uv >= 0).all(1) & (uv < [camera["w"], camera["h"]]).all(1)
        pixels = backdrop_distance(camera)[0]
        x, y = np.floor(uv[ok]).astype(int).T
        away[ok, i] = pixels[y, x] * depth[ok] / (camera["fx"] * unit)
    out = np.zeros(len(pts), np.float32)
    for start in range(0, len(pts), CHUNK // 10):
        part = away[start : start + CHUNK // 10]
        seeing = (part >= 0).sum(1)
        need = np.maximum(np.ceil(TRIM_SHARE * seeing).astype(int), MIN_SUPPORT)
        ranked = -np.sort(-part, axis=1)  # largest distance first
        value = ranked[np.arange(len(part)), np.minimum(need, len(frames)) - 1]
        out[start : start + len(part)] = np.where(seeing >= need, value, 0)
    return out


def enclosed(mask: np.ndarray) -> np.ndarray:
    """The pixels outside MASK that the object encloses: no path leads from them to the photo's
    border."""
    import cv2

    label = cv2.connectedComponents((~mask).astype(np.uint8), connectivity=4)[1]
    open_to_border = np.concatenate([label[0], label[-1], label[:, 0], label[:, -1]])
    return ~mask & ~np.isin(label, open_to_border)


def backdrop_film(
    v: np.ndarray, f: np.ndarray, uv: np.ndarray, texture, frames: list[dict], unit: float
) -> np.ndarray:
    """Which faces of (V, F), textured by TEXTURE at the vertex UVs, are a film of backdrop in a
    gap (see the module docstring)."""
    centre = v[f].mean(1)
    hole_behind = np.zeros((len(f), len(frames)), bool)
    backdrops = []
    for i, camera in enumerate(frames):
        pixels, backdrop = backdrop_distance(camera)
        backdrops.append(backdrop)
        at, depth = mesh_frame.project(centre, camera)
        ok = (depth > 0) & (at >= 0).all(1) & (at < [camera["w"], camera["h"]]).all(1)
        x, y = np.floor(at[ok]).astype(int).T
        hole = (pixels > 0) & enclosed(mesh_frame.read_mask(camera["mask"]))
        hole_behind[ok, i] = hole[y, x]
    out = np.zeros(len(f), bool)
    backdrop = np.median(backdrops, 0)
    if backdrop.min() < FILM_BRIGHT:  # a dark part has a dark backdrop's colour
        return out
    image = np.asarray(texture.convert("RGB"), np.int16)
    height, width = image.shape[:2]
    at = uv[f].mean(1)
    colour = image[
        np.clip(((1 - at[:, 1]) * height).astype(int), 0, height - 1),
        np.clip((at[:, 0] * width).astype(int), 0, width - 1),
    ]
    pale = np.flatnonzero(np.abs(colour - backdrop).max(1) <= FILM_TINT)
    if not len(pale):
        return out
    patch = components(v, f[pale])
    areas = face_areas(v, f[pale])
    total = np.bincount(patch, areas)
    votes = np.zeros(len(total), int)
    for i in range(len(frames)):
        votes += np.bincount(patch, areas * hole_behind[pale, i]) >= FILM_SHARE * total
    film = votes >= MIN_SUPPORT
    if film.any():
        label = np.full(len(f), -1)
        label[pale] = patch
        seeing, support = mask_support(v, f, label, np.flatnonzero(film), frames, unit)
        film[film] = (seeing == 0) | (support < FILM_OBJECT * seeing)
    out[pale] = film[patch]
    return out


def mask_trim(v: np.ndarray, f: np.ndarray, frames: list[dict], unit: float) -> Height | None:
    """The cut that removes the solid pieces of (V, F) which the masks rule out as a whole (see the
    module docstring), as a height in mesh units; None when there is no such piece."""
    import open3d as o3d
    from scipy import ndimage

    used = v[np.unique(f)]
    violation = mask_violation(used, frames, unit)
    if not (violation > TRIM_DEPTH).any():
        return None
    h = TRIM_VOXEL * unit
    suspect = used[violation > TRIM_MARGIN]
    origin = suspect.min(0) - PAD * unit
    shape = np.ceil((suspect.max(0) + PAD * unit - origin) / h).astype(int)
    grid = (origin + h * np.indices(shape, np.float32).reshape(3, -1).T).astype(np.float32)
    scene = raycaster(v, f)
    solid = np.concatenate(
        [
            scene.compute_signed_distance(o3d.core.Tensor(grid[i : i + CHUNK])).numpy() < h
            for i in range(0, len(grid), CHUNK)
        ]
    )
    value = np.zeros(len(grid), np.float32)
    value[solid] = mask_violation(grid[solid], frames, unit)
    label = ndimage.label((solid & (value > TRIM_MARGIN)).reshape(shape))[0]
    deep = np.unique(label.ravel()[value > TRIM_DEPTH])
    piece = np.isin(label, deep[deep > 0])
    if not piece.any():
        return None
    # The voxels just outside a piece too, so that the zero crossing lies between measured values.
    band = ndimage.binary_dilation(piece, iterations=GROW_VOXELS).ravel()
    value[band & ~solid] = mask_violation(grid[band & ~solid], frames, unit)
    volume = np.where(band, (TRIM_MARGIN - value) * unit, unit).reshape(shape)

    def height(points: np.ndarray) -> np.ndarray:
        return ndimage.map_coordinates(
            volume, ((points - origin) / h).T, order=1, mode="constant", cval=unit
        )

    return height


def clip(
    v: np.ndarray, f: np.ndarray, height: Height
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(V, F) cut along HEIGHT 0, keeping what lies above: the faces, which index V followed by the
    new points v[i] + t * (v[j] - v[i]), those edges (i, j), their T, and the faces of F the cut
    went through. Splitting the faces on the cut leaves no hole in what stays."""
    above = height(v) >= 0
    count = above[f].sum(1)
    crossing = np.flatnonzero((count == 1) | (count == 2))
    tri = f[crossing]
    one = count[crossing] == 1
    # The vertex alone on its side first, which keeps the winding.
    first = (above[tri] == one[:, None]).argmax(1)
    a, b, c = tri[np.arange(len(tri))[:, None], (first[:, None] + np.arange(3)) % 3].T
    edges = np.concatenate([np.stack([a, b], 1), np.stack([a, c], 1)])
    # From below to above, so the two faces of an edge split it at the same point.
    edges = np.where(above[edges[:, :1]], edges[:, ::-1], edges)
    edges, index = np.unique(edges, axis=0, return_inverse=True)
    ab, ac = len(v) + index.reshape(2, -1)
    # Bisection, since the height need not be linear along an edge.
    low, high = np.zeros(len(edges)), np.ones(len(edges))
    start, step = v[edges[:, 0]], v[edges[:, 1]] - v[edges[:, 0]]
    for _ in range(20):
        mid = (low + high) / 2
        up = height(start + mid[:, None] * step) >= 0
        low, high = np.where(up, low, mid), np.where(up, mid, high)
    two = ~one
    faces = np.concatenate(
        [
            f[count == 3],
            np.stack([a, ab, ac], 1)[one],
            np.stack([ab, b, c], 1)[two],
            np.stack([ab, c, ac], 1)[two],
        ]
    )
    return faces, edges, high, crossing


def simplify(v: np.ndarray, f: np.ndarray, area: float) -> tuple[np.ndarray, np.ndarray]:
    """(V, F) with triangles of about AREA, its boundary held in place."""
    import open3d as o3d

    target = int(np.ceil(face_areas(v, f).sum() / area))
    if target >= len(f):
        return v, f
    mesh = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(v), o3d.utility.Vector3iVector(f)
    ).simplify_quadric_decimation(target, boundary_weight=100.0)
    mesh.remove_unreferenced_vertices()
    return np.asarray(mesh.vertices), np.asarray(mesh.triangles, np.int64)


def cut(
    v: np.ndarray, f: np.ndarray, height: Height, unit: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """What of (V, F) lies above HEIGHT, as clip's faces, edges and t, and the cap (vertices, faces)
    that closes the cut, its triangles about as large as those the cut went through."""
    import open3d as o3d
    from skimage.measure import marching_cubes

    faces, edges, t, crossing = clip(v, f, height)
    no_cap = faces, edges, t, np.zeros((0, 3)), np.zeros((0, 3), np.int64)
    used = v[np.unique(f)]
    origin = used.min(0) - PAD * unit
    top = used.max(0) + PAD * unit
    h = max(H_MIN * unit, float(np.prod(top - origin) / MAX_VOXELS) ** (1 / 3))
    shape = np.ceil((top - origin) / h).astype(int)
    axes = [(origin[i] + h * np.arange(shape[i])).astype(np.float32) for i in range(3)]
    plane = np.stack(np.meshgrid(axes[1], axes[2], indexing="ij"), -1).reshape(-1, 2)
    up = np.empty(shape, np.float32)  # height above the cut per voxel
    for i, x in enumerate(axes[0]):
        points = np.column_stack([np.full(len(plane), x), plane])
        up[i] = height(points).reshape(shape[1:])
    # Only voxels near or below the cut can change; the rest keep a positive stand-in distance,
    # which flips nothing and whose marching-cubes faces fall outside the region below.
    sdf = np.full(shape, h, np.float32)
    near = np.flatnonzero(up.ravel() < (GROW_VOXELS + 3) * h)
    scene = raycaster(v, f)
    for i in range(0, len(near), CHUNK):
        idx = np.unravel_index(near[i : i + CHUNK], tuple(shape))
        pts = np.stack([axes[k][idx[k]] for k in range(3)], -1)
        sdf[idx] = scene.compute_signed_distance(o3d.core.Tensor(pts)).numpy()
    field = np.maximum(sdf, -up)
    flipped = (field > 0) != (sdf > 0)
    if not flipped.any():
        return no_cap
    box = np.argwhere(flipped)
    lo = np.maximum(box.min(0) - 2, 0)
    hi = np.minimum(box.max(0) + 3, shape)
    window = tuple(slice(a, b) for a, b in zip(lo, hi, strict=True))
    if field[window].min() >= 0:  # only parts wholly below the cut: no hole to cap
        return no_cap
    mv, mf, _, _ = marching_cubes(field[window], 0.0, spacing=(h, h, h))
    mv += origin + lo * h
    # The faces on the cut itself; the rest of the level set retraces the trained surface.
    centre = mv[mf].mean(1)
    level = height(centre)
    on_cut = np.flatnonzero(np.abs(level) < h)
    inside = scene.compute_signed_distance(o3d.core.Tensor(centre[on_cut].astype(np.float32)))
    mf = mf[on_cut[-level[on_cut] >= inside.numpy()]]
    if not len(mf):
        return no_cap
    kept, mf = np.unique(mf, return_inverse=True)
    size = face_areas(v, f[crossing]) if len(crossing) else face_areas(v, f)
    cv, cf = simplify(mv[kept], mf.reshape(-1, 3).astype(np.int64), float(np.median(size)))
    return faces, edges, t, cv, cf


def table_carve(
    v: np.ndarray, f: np.ndarray, n: np.ndarray, d: float, frames: list[dict], unit: float
) -> np.ndarray:
    """Which faces of (V, F) are table the cut left: centre within CARVE_BAND of the plane
    n.x + d = 0, seen by at least MIN_SUPPORT views and outside the object mask in CARVE_SHARE of
    them, with the faces an earlier pass took no longer hiding anything."""
    centre = v[f].mean(1)
    near = np.flatnonzero(centre @ n + d < CARVE_BAND * unit)
    out = np.zeros(len(f), bool)
    for _ in range(CARVE_PASSES):
        left = near[~out[near]]
        if not len(left):
            break
        scene = raycaster(v, f[~out])
        seen, outside = np.zeros(len(left), int), np.zeros(len(left), int)
        for camera in frames:
            ok, inside = seen_in_mask(scene, centre[left], camera, unit)
            seen[ok] += 1
            outside[ok] += ~inside
        taken = left[(seen >= MIN_SUPPORT) & (outside >= CARVE_SHARE * seen)]
        if not len(taken):
            break
        out[taken] = True
    return out


def texels(
    uv: np.ndarray, faces: np.ndarray, verts: np.ndarray, height: int, width: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Flat indices of the HEIGHT x WIDTH texels the UV layout covers, their surface points and
    their unit face normals (in the faces' winding)."""
    import open3d as o3d

    scene = raycaster(np.c_[uv, np.zeros(len(uv))], faces)
    jj, ii = np.mgrid[0:height, 0:width]
    origins = np.stack([(ii + 0.5) / width, 1 - (jj + 0.5) / height, np.ones_like(ii, float)], -1)
    origins = origins.reshape(-1, 3)
    rays = np.c_[origins, np.tile([0.0, 0.0, -1.0], (len(origins), 1))].astype(np.float32)
    hit = scene.cast_rays(o3d.core.Tensor(rays))
    tri = hit["primitive_ids"].numpy().astype(np.int64)
    inside = tri != np.iinfo(np.uint32).max
    bary = hit["primitive_uvs"].numpy()[inside]
    corners = verts[faces[tri[inside]]]
    pts = (
        (1 - bary.sum(1, keepdims=True)) * corners[:, 0]
        + bary[:, :1] * corners[:, 1]
        + bary[:, 1:] * corners[:, 2]
    )
    nrm = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
    return np.flatnonzero(inside), pts, nrm


def cap_layout(
    cv: np.ndarray, cf: np.ndarray, n: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """UVs of the cap (CV, CF) on the table plane with normal N, as (index of the vertex of CV each
    UV vertex splits off, faces, UVs in [0, 1]).

    The cap is flat but for a low rim, so no charts have to be searched for: each face is projected
    along the plane's normal or one of two directions in the plane, whichever it faces most, and
    xatlas only packs the connected patches.
    """
    import xatlas

    a = np.cross(n, [1.0, 0.0, 0.0] if abs(n[0]) < 0.9 else [0.0, 1.0, 0.0])
    a /= np.linalg.norm(a)
    local = cv @ np.stack([a, np.cross(n, a), n], 1)
    # In texels, give or take: xatlas lets charts overlap when the coordinates are small.
    local *= CAP_TEXTURE / np.ptp(local, axis=0).max()
    tri = local[cf]
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    axis = np.abs(normal).argmax(1)
    side = 2 * axis + (normal[np.arange(len(cf)), axis] < 0)
    split, faces = np.unique(cf * 6 + side[:, None], return_inverse=True)
    vmap, side = np.divmod(split, 6)
    uv = local[vmap[:, None], np.array([[1, 2], [2, 0], [0, 1]])[side // 2]]
    uv[side % 2 == 1, 0] *= -1  # seen from the side the face looks to, which keeps its winding
    uv[:, 0] += side * 4 * CAP_TEXTURE  # the six directions apart
    atlas = xatlas.Atlas()
    atlas.add_uv_mesh(uv.astype(np.float32), faces.reshape(-1, 3).astype(np.uint32))
    pack = xatlas.PackOptions()
    pack.padding, pack.resolution = 2, CAP_TEXTURE
    atlas.generate(pack_options=pack)
    packed, faces, uv = atlas[0]
    return vmap[packed], faces.astype(np.int64), uv


def cap_mesh(cv: np.ndarray, cf: np.ndarray, n: np.ndarray, src, f: np.ndarray):
    """The cap as a textured mesh: UV charts seen from the table plane's normal N, whose texels copy
    SRC's textures at the closest point of SRC's faces F."""
    import cv2
    import open3d as o3d
    import trimesh
    from PIL import Image
    from scipy.ndimage import map_coordinates

    vmap, idx, uv = cap_layout(cv, cf, n)
    smooth = trimesh.Trimesh(cv, cf, process=False).vertex_normals  # smooth across chart seams
    cap = trimesh.Trimesh(cv[vmap], idx, vertex_normals=smooth[vmap], process=False)
    texel, pts, _ = texels(uv, cap.faces, cap.vertices, CAP_TEXTURE, CAP_TEXTURE)
    v = np.asarray(src.vertices)
    near = raycaster(v, f).compute_closest_points(o3d.core.Tensor(pts.astype(np.float32)))
    tri = near["primitive_ids"].numpy().astype(np.int64)
    b = near["primitive_uvs"].numpy()
    c = src.visual.uv[f[tri]]
    suv = (1 - b.sum(1, keepdims=True)) * c[:, 0] + b[:, :1] * c[:, 1] + b[:, 1:] * c[:, 2]
    empty = np.ones(CAP_TEXTURE * CAP_TEXTURE, np.uint8)
    empty[texel] = 0
    empty = empty.reshape(CAP_TEXTURE, CAP_TEXTURE)
    material = src.visual.material
    maps: dict[str, Image.Image] = {}
    done: dict[int, Image.Image] = {}
    for name in CAP_MAPS:
        image = getattr(material, name, None)
        if image is None:
            continue
        if id(image) not in done:
            tex = np.asarray(image.convert("RGB"), np.float32)
            th, tw = tex.shape[:2]
            rows, cols = (1 - suv[:, 1]) * th - 0.5, suv[:, 0] * tw - 0.5
            rgb = np.stack(
                [
                    map_coordinates(tex[..., k], [rows, cols], order=1, mode="nearest")
                    for k in range(3)
                ],
                -1,
            )
            out = np.zeros((CAP_TEXTURE * CAP_TEXTURE, 3), np.uint8)
            out[texel] = rgb.round().clip(0, 255).astype(np.uint8)
            out = cv2.inpaint(out.reshape(CAP_TEXTURE, CAP_TEXTURE, 3), empty, 3, cv2.INPAINT_TELEA)
            done[id(image)] = Image.fromarray(out)
        maps[name] = done[id(image)]
    cap.visual = trimesh.visual.TextureVisuals(
        uv=uv,
        material=trimesh.visual.material.PBRMaterial(
            baseColorFactor=getattr(material, "baseColorFactor", None),
            metallicFactor=getattr(material, "metallicFactor", None),
            roughnessFactor=getattr(material, "roughnessFactor", None),
            **maps,
        ),
    )
    return cap


def plane_height(n: np.ndarray, d: float) -> Height:
    """Height above the plane n.x + d = 0."""
    return lambda points: points @ n + d


def clean(
    mesh_path: Path, frame_path: Path, sparse: Path | None, output: Path, trim_masks: bool = True
) -> None:
    import trimesh

    frame = mesh_frame.load(frame_path)
    frames = frame["frames"]
    loaded = trimesh.load(mesh_path, process=False)
    geometries = list(loaded.geometry.values()) if isinstance(loaded, trimesh.Scene) else [loaded]
    if len(geometries) != 1:
        raise SystemExit(f"[ERROR]: expected one mesh in {mesh_path}, found {len(geometries)}")
    src = geometries[0]
    v, f = np.asarray(src.vertices), np.asarray(src.faces, np.int64)

    keep, small, saved = kept_parts(v, f, frames if frame["masked"] else None)
    if small and not frame["masked"]:
        print("[WARN]: the run has no masks; dropping every part under 5% of the area")
    fk = f[keep]
    print(
        f"[INFO]: {small} small parts, kept {saved}; {len(f) - len(fk)} of {len(f)} faces dropped"
    )
    kept = v[np.unique(fk)]
    kunit = float(np.linalg.norm(kept.max(0) - kept.min(0)))

    trim, trimmed = None, np.zeros(len(fk), bool)
    if trim_masks and frame["masked"]:
        trim = mask_trim(v, fk, frames, kunit)
        if trim is not None:
            trimmed = trim(v[fk].mean(1)) < 0
            areas = face_areas(v, fk)
            share = areas[trimmed].sum() / areas.sum()
            if share > TRIM_MOST:
                print(
                    f"[WARN]: the masks rule out {share:.0%} of the surface, so they or the "
                    "cameras don't fit the mesh; not trimming"
                )
                events.emit(
                    "notice",
                    text="The masks do not fit the model, so it was not trimmed to them. "
                    "Check the Mask and Cameras steps at the top.",
                )
                trim, trimmed = None, np.zeros(len(fk), bool)
            elif not trimmed.any():
                trim = None
            else:
                print(
                    f"[INFO]: removed {trimmed.sum()} faces ({share:.1%} of the surface) "
                    "that the masks rule out"
                )

    plane, source = None, "SfM points"
    if sparse is None or not sparse.is_dir():
        print("[WARN]: no SfM model; skipping the table cut")
    else:
        xyz = footprint(mesh_frame.sfm_to_mesh(read_points(sparse)[0], frame), kept)
        if len(xyz):
            import open3d as o3d

            gap = raycaster(v, fk).compute_distance(o3d.core.Tensor(xyz.astype(np.float32)))
            xyz = xyz[gap.numpy() > OBJECT_GAP * kunit]
        eyes = np.array([mesh_frame.camera_centre(c) for c in frames])
        votes = mask_votes(v, fk, frames, kunit) if frame["masked"] else None
        plane = table_plane(xyz, eyes, kept, kunit, None if votes is None else votes[0])
        if plane is None and votes is not None:
            shown, bare, normals = votes
            plane = surface_table(bare, normals, shown, eyes, kunit)
            source = "points on the mesh outside the masks"
        if plane is None:
            where = "in the SfM points" if votes is None else "in the SfM points or on the mesh"
            print(f"[WARN]: no table plane around the mesh {where}; skipping the cut")
    parts = {}
    heights = [] if trim is None else [trim]
    if plane is not None:
        n, d, inliers = plane
        # A voxel above the plane: table surface lying in it would stay as a flange round the cut.
        heights.append(plane_height(n, d - H_MIN * kunit))
    else:
        n, d, inliers = np.array([0.0, 0.0, 1.0]), 0.0, 0  # any frame serves the cap's UVs
    if heights:
        faces, edges, t, cv, cf = cut(
            v, fk, lambda p: np.min([height(p) for height in heights], 0), kunit
        )
    else:
        faces, edges, t = fk, np.zeros((0, 2), np.int64), np.zeros(0)
        cv, cf = np.zeros((0, 3)), np.zeros((0, 3), np.int64)

    def split(values: np.ndarray) -> np.ndarray:
        """VALUES per vertex, followed by those of the points the cut put on edges."""
        a, b = values[edges[:, 0]], values[edges[:, 1]]
        return np.concatenate([values, a + t[:, None] * (b - a)])

    points = split(v)
    if plane is not None:
        below = (v[fk].mean(1) @ n + d < 0) & ~trimmed
        print(
            f"[INFO]: table plane from {inliers} {source}; cut {int(below.sum())} faces, "
            f"cap {len(cf)} faces"
        )
        if frame["masked"]:
            out = table_carve(
                np.vstack([points, cv]),
                np.vstack([faces, cf + len(points)]),
                n,
                d,
                frames,
                kunit,
            )
            faces, cf = faces[~out[: len(faces)]], cf[~out[len(faces) :]]
            used, cf = np.unique(cf, return_inverse=True)
            cv, cf = cv[used], cf.reshape(-1, 3)
            print(f"[INFO]: carved {int(out.sum())} faces of table outside the masks")
    uv = split(src.visual.uv)
    if trim_masks and frame["masked"]:
        texture = src.visual.material.baseColorTexture
        film = backdrop_film(points, faces, uv, texture, frames, kunit)
        if film.any():
            faces = faces[~film]
            print(f"[INFO]: removed {int(film.sum())} faces of backdrop film in gaps")
    if heights and frame["masked"]:
        keep, small, saved = kept_parts(points, faces, frames)
        if len(cf):
            cf = cf[touching(cv, cf, points, faces[keep], CAP_TOUCH * kunit)]
            used, cf = np.unique(cf, return_inverse=True)
            cv, cf = cv[used], cf.reshape(-1, 3)
        faces = faces[keep]
        print(f"[INFO]: after the cut {small} loose parts, kept {saved}")
    used, faces = np.unique(faces, return_inverse=True)
    normals = split(src.vertex_normals)[used]
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    parts["mesh"] = trimesh.Trimesh(
        points[used],
        faces.reshape(-1, 3),
        vertex_normals=normals,
        visual=trimesh.visual.TextureVisuals(uv=uv[used], material=src.visual.material),
        process=False,
    )
    if len(cf):
        parts["cap"] = cap_mesh(cv, cf, n, src, fk[~trimmed])
    trimesh.Scene(parts).export(output, include_normals=True)
    print(f"[INFO]: cleaned mesh -> {output}")


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    output = args.output or args.mesh.with_suffix(".clean.glb")
    clean(args.mesh, args.frame, args.sparse, output, not args.no_mask_trim)


if __name__ == "__main__":
    main()
