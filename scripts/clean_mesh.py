#!/usr/bin/env python3
"""Clean an SDF export: drop floating parts, cut the mesh at the table it stood on and carve off
what is left of the table.

Works on the textured `mesh.glb` that `sdf-texture-mesh` writes and the run's
`mesh_frame.json` (scripts/mesh_frame.py), and writes `mesh.clean.glb` next to it:

1. Components. A connected part with at least KEEP_SHARE of the surface area
   stays. A smaller one stays only when the training masks support it: of
   SAMPLES points on it, a view sees it when SEEN_SHARE of them are in the image
   and not hidden behind the mesh, and supports it when INSIDE_SHARE of those
   lie in the object mask (grown by MASK_GROW_PX). It stays with at least
   MIN_SUPPORT supporting views that are at least HULL_SHARE of the seeing ones;
   a floater in front of the object is inside the mask only where it overlaps
   the object. Runs without masks keep only the large parts.
2. Cut. NeuS closes the object's open bottom with a surface that sags below
   the table. The table is the largest RANSAC plane among the SfM points around
   the mesh (and off it) that has most of the mesh and nearly every camera
   above it (nobody photographs through a table) and most of its points
   outside the object's footprint: a table shows around the object,
   while stray points near the surface can line up in a plane through it (26
   of them cut a strip off the base plate of a NeRF lego, which has no table).
   Everything below the plane goes, and marching cubes over the cut
   signed-distance field closes the hole with a cap. Faces stay as trained
   except within GROW_VOXELS voxels of where the cut changed the field, so the
   result is the trained mesh plus a cap, not a re-extraction.
3. Carve. Without a mask loss (a run on the photos instead of masked frames)
   the field also forms the table around the object. Its uneven surface sits
   partly above the fitted plane, so the cut leaves pieces of it, and the cap
   joins some of them to the base. With masks, a face (kept or cap) within
   CARVE_BAND of the plane goes when at least MIN_SUPPORT views see it and it
   lies outside the grown mask in CARVE_SHARE of them. A piece hidden behind
   other table pieces gets its views once those go, so the vote repeats on
   what is left, up to CARVE_PASSES times. The vote stays inside the band
   because above the base a part the masks miss, such as a sword hilt, would
   go with it.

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
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.append(str(Path(__file__).resolve().parents[1] / "viewer" / "backend"))
import mesh_frame  # noqa: E402
from mini_mesh_viewer.colmap_model import read_points  # noqa: E402

KEEP_SHARE = 0.05
SAMPLES = 200
SEEN_SHARE, INSIDE_SHARE, MASK_GROW_PX = 0.25, 0.9, 3
MIN_SUPPORT, HULL_SHARE = 2, 0.9
OCCLUDE_TOL = 4e-4
H_MIN, PAD, MAX_VOXELS = 0.002, 0.02, 30e6
TABLE_TOL, FOOTPRINT_MARGIN, OBJECT_GAP = 0.005, 0.25, 0.02
BELOW, BELOW_SHARE = 0.02, 0.25  # a table has under 25% of the mesh more than this below it
AROUND_SHARE = 0.5  # and at least half its points outside the object's footprint on it
EYES_SHARE = 0.9  # and nine in ten cameras above it, which leaves room for a few wrong poses
CARVE_BAND, CARVE_SHARE, CARVE_PASSES = 0.03, 0.5, 4
PLANE_TRIES, RANSAC_ITERATIONS, RANSAC_BATCH = 5, 2000, 250
GROW_VOXELS = 2
CAP_TEXTURE = 1024
CHUNK = 2_000_000
CAP_MAPS = ("baseColorTexture", "metallicRoughnessTexture", "occlusionTexture")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Drop floating parts of an SDF export and cut it at the table it stood on."
    )
    parser.add_argument("mesh", type=Path, help="Textured mesh.glb from sdf-texture-mesh")
    parser.add_argument("--frame", type=Path, required=True, help="mesh_frame.json of the run")
    parser.add_argument("--sparse", type=Path, help="COLMAP model with points3D.bin (table plane)")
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


def rescued(seeing: np.ndarray, support: np.ndarray) -> np.ndarray:
    """Which small components the masks keep, from their seeing and supporting view counts."""
    return (support >= MIN_SUPPORT) & (support >= HULL_SHARE * seeing)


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


def table_plane(
    xyz: np.ndarray, eyes: np.ndarray, kept: np.ndarray, unit: float, seed: int = 0
) -> tuple[np.ndarray, float, int] | None:
    """Unit normal N (toward the cameras at EYES), offset D and inlier count of the plane under the
    mesh vertices KEPT: of the SfM points XYZ (already off the mesh), the largest RANSAC plane with
    most of the mesh and nearly every camera above it and most of its points around the mesh rather
    than within its footprint. None when there is no such plane."""
    rng = np.random.default_rng(seed)
    for _ in range(PLANE_TRIES):
        if len(xyz) < 3:
            return None
        n, d, inliers = fit_plane(xyz, TABLE_TOL * unit, rng)
        if np.median(eyes @ n + d) < 0:
            n, d = -n, -d
        if (
            np.mean(kept @ n + d < -BELOW * unit) < BELOW_SHARE
            and np.mean(eyes @ n + d > 0) >= EYES_SHARE
            and np.mean(outside_footprint(xyz[inliers], kept, n)) >= AROUND_SHARE
        ):
            return n, d, len(inliers)
        xyz = np.delete(xyz, inliers, 0)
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


def cut(
    v: np.ndarray, f: np.ndarray, n: np.ndarray, d: float, unit: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Indices into F of the faces that stay after cutting (V, F) at the plane n.x + d = 0, and the
    cap (vertices, faces) that closes the cut."""
    import open3d as o3d
    from scipy import ndimage
    from skimage.measure import marching_cubes

    used = v[np.unique(f)]
    origin = used.min(0) - PAD * unit
    top = used.max(0) + PAD * unit
    h = max(H_MIN * unit, float(np.prod(top - origin) / MAX_VOXELS) ** (1 / 3))
    shape = np.ceil((top - origin) / h).astype(int)
    axes = [(origin[i] + h * np.arange(shape[i])).astype(np.float32) for i in range(3)]
    n32 = n.astype(np.float32)
    up = (  # height above the table per voxel
        (axes[0] * n32[0])[:, None, None] + (axes[1] * n32[1])[None, :, None]
    ) + ((axes[2] * n32[2])[None, None, :] + np.float32(d))
    # Only voxels near or below the table can change; the rest keep a positive stand-in distance,
    # which flips nothing and whose marching-cubes faces fall outside the region below.
    sdf = np.full(shape, h, np.float32)
    near = np.flatnonzero(up.ravel() < (GROW_VOXELS + 3) * h)
    scene = raycaster(v, f)
    for i in range(0, len(near), CHUNK):
        idx = np.unravel_index(near[i : i + CHUNK], tuple(shape))
        pts = np.stack([axes[k][idx[k]] for k in range(3)], -1)
        sdf[idx] = scene.compute_signed_distance(o3d.core.Tensor(pts)).numpy()
    field = np.maximum(sdf, -up)
    region = ndimage.binary_dilation((field > 0) != (sdf > 0), iterations=GROW_VOXELS)

    def in_region(p: np.ndarray) -> np.ndarray:
        idx = np.clip(np.round((p - origin) / h).astype(int), 0, shape - 1)
        return region[tuple(idx.T)]

    centre = v[f].mean(1)
    keep = np.flatnonzero(~in_region(centre) & (centre @ n + d >= 0))
    if not region.any():
        return keep, np.zeros((0, 3)), np.zeros((0, 3), np.int64)
    box = np.argwhere(region)
    lo = np.maximum(box.min(0) - 2, 0)
    hi = np.minimum(box.max(0) + 3, shape)
    window = tuple(slice(a, b) for a, b in zip(lo, hi, strict=True))
    if field[window].min() >= 0:  # only parts wholly below the table: no hole to cap
        return keep, np.zeros((0, 3)), np.zeros((0, 3), np.int64)
    mv, mf, _, _ = marching_cubes(field[window], 0.0, spacing=(h, h, h))
    mv += origin + lo * h
    mf = mf[in_region(mv[mf].mean(1))]
    kept, mf = np.unique(mf, return_inverse=True)
    return keep, mv[kept], mf.reshape(-1, 3).astype(np.int64)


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


def clean(mesh_path: Path, frame_path: Path, sparse: Path | None, output: Path) -> None:
    import trimesh

    frame = mesh_frame.load(frame_path)
    frames = frame["frames"]
    loaded = trimesh.load(mesh_path, process=False)
    geometries = list(loaded.geometry.values()) if isinstance(loaded, trimesh.Scene) else [loaded]
    if len(geometries) != 1:
        raise SystemExit(f"[ERROR]: expected one mesh in {mesh_path}, found {len(geometries)}")
    src = geometries[0]
    v, f = np.asarray(src.vertices), np.asarray(src.faces, np.int64)

    label = components(v, f)
    area = np.bincount(label, weights=face_areas(v, f))
    big = area >= KEEP_SHARE * area.sum()
    small = np.flatnonzero(~big & (area > 0))
    big_verts = v[np.unique(f[big[label]])]
    unit = float(np.linalg.norm(big_verts.max(0) - big_verts.min(0)))
    keep_component = big.copy()
    if len(small) and frame["masked"]:
        seeing, support = mask_support(v, f, label, small, frames, unit)
        keep_component[small[rescued(seeing, support)]] = True
    elif len(small):
        print("[WARN]: the run has no masks; dropping every part under 5% of the area")
    kept_faces = np.flatnonzero(keep_component[label])
    print(
        f"[INFO]: {len(small)} small parts, kept {int(keep_component[small].sum())}; "
        f"{len(f) - len(kept_faces)} of {len(f)} faces dropped"
    )
    fk = f[kept_faces]

    plane = None
    if sparse is None or not sparse.is_dir():
        print("[WARN]: no SfM model; skipping the table cut")
    else:
        kept = v[np.unique(fk)]
        kunit = float(np.linalg.norm(kept.max(0) - kept.min(0)))
        xyz = footprint(mesh_frame.sfm_to_mesh(read_points(sparse)[0], frame), kept)
        if len(xyz):
            import open3d as o3d

            gap = raycaster(v, fk).compute_distance(o3d.core.Tensor(xyz.astype(np.float32)))
            xyz = xyz[gap.numpy() > OBJECT_GAP * kunit]
        eyes = np.array([mesh_frame.camera_centre(c) for c in frames])
        plane = table_plane(xyz, eyes, kept, kunit)
        if plane is None:
            print("[WARN]: no table plane around the mesh in the SfM points; skipping the cut")
    parts = {}
    if plane is None:
        keep, cv, cf = np.arange(len(fk)), np.zeros((0, 3)), np.zeros((0, 3), np.int64)
    else:
        n, d, inliers = plane
        keep, cv, cf = cut(v, fk, n, d, kunit)
        print(
            f"[INFO]: table plane from {inliers} SfM points; cut {len(fk) - len(keep)} faces, "
            f"cap {len(cf)} faces"
        )
        if frame["masked"]:
            out = table_carve(
                np.vstack([v, cv]), np.vstack([fk[keep], cf + len(v)]), n, d, frames, kunit
            )
            keep, cf = keep[~out[: len(keep)]], cf[~out[len(keep) :]]
            used, cf = np.unique(cf, return_inverse=True)
            cv, cf = cv[used], cf.reshape(-1, 3)
            print(f"[INFO]: carved {int(out.sum())} faces of table outside the masks")
    used, faces = np.unique(fk[keep], return_inverse=True)
    parts["mesh"] = trimesh.Trimesh(
        v[used],
        faces.reshape(-1, 3),
        vertex_normals=src.vertex_normals[used],
        visual=trimesh.visual.TextureVisuals(uv=src.visual.uv[used], material=src.visual.material),
        process=False,
    )
    if len(cf):
        parts["cap"] = cap_mesh(cv, cf, n, src, fk)
    trimesh.Scene(parts).export(output, include_normals=True)
    print(f"[INFO]: cleaned mesh -> {output}")


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    output = args.output or args.mesh.with_suffix(".clean.glb")
    clean(args.mesh, args.frame, args.sparse, output)


if __name__ == "__main__":
    main()
