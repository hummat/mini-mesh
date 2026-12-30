"""Unit tests for the SDF export cleanup and the mesh-frame camera model."""

from __future__ import annotations

import importlib.util
import json
import struct
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load(name: str) -> ModuleType:
    if str(SCRIPTS) not in sys.path:
        sys.path.insert(0, str(SCRIPTS))
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


clean_mesh = _load("clean_mesh")
mesh_frame = _load("mesh_frame")


def _quad(offset: tuple[float, float, float]) -> tuple[np.ndarray, np.ndarray]:
    """A unit square as two triangles that share no vertex indices, as a GLB split at a UV seam."""
    corners = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], float) + offset
    return corners[[0, 1, 2, 0, 2, 3]], np.arange(6).reshape(2, 3)


def test_components_weld_seam_split_vertices_and_separate_disjoint_parts() -> None:
    va, fa = _quad((0, 0, 0))
    vb, fb = _quad((5, 0, 0))
    labels = clean_mesh.components(np.vstack([va, vb]), np.vstack([fa, fb + len(va)]))
    assert labels[0] == labels[1]
    assert labels[2] == labels[3]
    assert labels[0] != labels[2]


def test_components_join_a_chain_in_one_label() -> None:
    """Label propagation must reach across many faces, not just neighbours."""
    n = 50
    v = np.array([[i, i % 2, 0] for i in range(n + 2)], float)
    f = np.array([[i, i + 1, i + 2] for i in range(n)])
    assert set(clean_mesh.components(v, f)) == {0}


def test_masks_rescue_a_part_only_with_enough_area_and_consistent_support() -> None:
    share = np.array([0.01, 0.01, 0.01, 0.01, 0.01, 0.0005])
    seeing = np.array([10, 10, 1, 0, 20, 10])
    support = np.array([10, 8, 1, 0, 18, 10])
    kept = clean_mesh.rescued(share, seeing, support).tolist()
    assert kept == [True, False, False, False, True, False]


@pytest.mark.parametrize(
    "distractor",
    ["shelf above the object", "stray points within its footprint", "upright through the object"],
)
def test_table_plane_skips_a_larger_plane_that_is_not_the_table(distractor: str) -> None:
    rng = np.random.default_rng(1)
    table = np.c_[rng.uniform(-1, 1, (300, 2)), np.zeros(300)]
    if distractor == "shelf above the object":
        other = np.c_[rng.uniform(-1, 1, (600, 2)), np.full(600, 1.5)]
    elif (
        distractor == "upright through the object"
    ):  # cameras on both sides; it cut a figure in two
        other = np.c_[np.full(600, -0.2), rng.uniform(-1, 1, 600), rng.uniform(0.1, 1, 600)]
    else:  # a plane through the object's base, with too little of the mesh below it to fail on that
        other = np.c_[rng.uniform(-0.25, 0.25, (600, 2)), np.full(600, 0.1)]
    kept = np.c_[rng.uniform(-0.3, 0.3, (200, 2)), rng.uniform(0.0, 1.0, 200)]
    eyes = np.array([[0.0, -2.0, 3.0], [2.0, 0.0, 3.2], [-2.0, 0.0, 3.1]])
    plane = clean_mesh.table_plane(np.vstack([other, table]), eyes, kept, unit=1.0)
    assert plane is not None
    n, d, inliers = plane
    assert n[2] > 0.999  # toward the cameras
    assert abs(d) < 1e-6
    assert inliers >= 295  # the table points on the distractor's plane go with it


def test_fit_plane_refit_stays_linear_in_the_inliers() -> None:
    """A full SVD over the inliers built an inliers-squared matrix: over 20 GB on a scene whose SfM
    points include the room behind the object."""
    import tracemalloc

    rng = np.random.default_rng(0)
    xyz = np.column_stack([rng.random((5000, 2)), np.zeros(5000)])
    tracemalloc.start()
    n, d, inliers = clean_mesh.fit_plane(xyz, 1e-3, rng)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert len(inliers) == 5000
    assert abs(n[2]) == pytest.approx(1.0) and d == pytest.approx(0.0, abs=1e-9)
    assert peak < 100e6, f"{peak / 1e6:.0f} MB: the refit built a 5000 x 5000 matrix"


def test_table_plane_is_none_without_a_support() -> None:
    rng = np.random.default_rng(2)
    above = np.c_[rng.uniform(-1, 1, (100, 2)), np.full(100, 2.0)]
    kept = np.c_[rng.uniform(-0.3, 0.3, (100, 2)), rng.uniform(0.0, 1.0, 100)]
    eyes = np.array([[0.0, 0.0, 5.0]])
    assert clean_mesh.table_plane(above, eyes, kept, unit=1.0) is None


def test_footprint_keeps_points_near_the_object_only() -> None:
    kept = np.array([[0, 0, 0], [1, 1, 1]], float)
    xyz = np.array([[0.5, 0.5, -0.2], [3.0, 0.5, 0.0]])
    assert clean_mesh.footprint(xyz, kept).tolist() == [[0.5, 0.5, -0.2]]


def test_read_points_reads_binary_and_text_models(tmp_path: Path) -> None:
    xyz = np.array([[1.0, 2.0, 3.0], [-4.0, 5.5, 6.25]])
    binary = tmp_path / "bin"
    binary.mkdir()
    blob = struct.pack("<Q", len(xyz))
    for i, (p, track) in enumerate(zip(xyz, (2, 0), strict=True)):
        blob += struct.pack("<Q3d3Bd", i + 1, *p, 0, 0, 0, 0.5)
        blob += struct.pack("<Q", track) + b"\0" * 8 * track
    (binary / "points3D.bin").write_bytes(blob)
    text = tmp_path / "txt"
    text.mkdir()
    (text / "points3D.txt").write_text(
        "# header\n1 1 2 3 0 0 0 0.5 1 2\n2 -4 5.5 6.25 0 0 0 0.5\n", encoding="utf-8"
    )
    np.testing.assert_array_equal(clean_mesh.read_points(binary)[0], xyz)
    np.testing.assert_array_equal(clean_mesh.read_points(text)[0], xyz)


def test_cut_removes_the_part_below_the_plane_and_caps_it() -> None:
    pytest.importorskip("open3d")
    pytest.importorskip("scipy")
    pytest.importorskip("skimage")
    trimesh = pytest.importorskip("trimesh")
    sphere = trimesh.creation.icosphere(subdivisions=4)
    v, f = np.asarray(sphere.vertices), np.asarray(sphere.faces, np.int64)
    n, d = np.array([0.0, 0.0, 1.0]), 0.5  # z = -0.5
    faces, edges, t, cv, cf = clean_mesh.cut(v, f, clean_mesh.plane_height(n, d), unit=1.0)
    points = np.vstack([v, v[edges[:, 0]] + t[:, None] * (v[edges[:, 1]] - v[edges[:, 0]])])
    height = points[np.unique(faces)] @ n + d
    assert height.min() == pytest.approx(0.0, abs=1e-5), "the faces end on the plane"
    assert height.min() > -1e-9
    assert 0 < len(cf) < len(f), "the cap's triangles are no smaller than the mesh's"
    # The cap closes the cut: it reaches the plane and spans the sphere's section there.
    assert np.abs(cv @ n + d).min() < 0.01
    radius = np.sqrt(1 - 0.5**2)
    assert np.linalg.norm(cv[:, :2], axis=1).max() == pytest.approx(radius, abs=0.05)


def test_cap_layout_shows_every_face_of_the_cap_on_texels_of_its_own() -> None:
    pytest.importorskip("open3d")
    pytest.importorskip("scipy")
    pytest.importorskip("skimage")
    pytest.importorskip("xatlas")
    trimesh = pytest.importorskip("trimesh")
    sphere = trimesh.creation.icosphere(subdivisions=4)
    v, f = np.asarray(sphere.vertices), np.asarray(sphere.faces, np.int64)
    n = np.array([0.0, 0.0, 1.0])
    *_, cv, cf = clean_mesh.cut(v, f, clean_mesh.plane_height(n, 0.5), unit=1.0)

    vmap, faces, uv = clean_mesh.cap_layout(cv, cf, n)

    np.testing.assert_array_equal(cv[vmap][faces], cv[cf], err_msg="the same triangles")
    assert uv.min() >= 0 and uv.max() <= 1
    size = clean_mesh.CAP_TEXTURE
    a, b, c = (uv[faces[:, k]] * size for k in range(3))
    drawn = np.abs(np.cross(b - a, c - a)) / 2
    covered = len(clean_mesh.texels(uv, faces, cv[vmap], size, size)[0])
    assert covered == pytest.approx(drawn.sum(), rel=0.02), "no face lies under another"
    # the flat bottom of the cut is drawn true to shape, at one scale
    tri = cv[cf]
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = np.linalg.norm(normal, axis=1) / 2
    flat = (normal[:, 2] < -0.99 * 2 * area) & (area > 0.1 * area.mean())
    scale = np.sqrt(drawn[flat] / area[flat])
    assert np.percentile(scale, 99) < 1.05 * np.percentile(scale, 1)


def test_cut_drops_a_part_wholly_below_the_plane_without_a_cap() -> None:
    pytest.importorskip("open3d")
    pytest.importorskip("scipy")
    pytest.importorskip("skimage")
    trimesh = pytest.importorskip("trimesh")
    body = trimesh.creation.icosphere(subdivisions=3)
    speck = trimesh.creation.icosphere(subdivisions=2, radius=0.1)
    speck.apply_translation([0.0, 0.0, -1.2])
    v = np.vstack([body.vertices, speck.vertices])
    f = np.vstack([body.faces, speck.faces + len(body.vertices)]).astype(np.int64)
    below = clean_mesh.plane_height(np.array([0.0, 0.0, 1.0]), 1.05)  # z = -1.05
    faces, edges, _, cv, cf = clean_mesh.cut(v, f, below, unit=1.0)
    np.testing.assert_array_equal(faces, f[: len(body.faces)], "only the part below the table goes")
    assert len(edges) == 0
    assert len(cv) == 0 and len(cf) == 0, "nothing crosses the table, so there is no hole to cap"


def test_table_carve_takes_table_outside_the_masks_and_spares_the_object(tmp_path: Path) -> None:
    """A run without a mask loss leaves pieces of the table above the fitted plane. The vote takes
    a piece the masks put outside the object, and keeps the box (its bottom is in the band) and a
    part above the band that sticks out of every mask, as a sword hilt the masks miss would."""
    pytest.importorskip("open3d")
    cv2 = pytest.importorskip("cv2")
    trimesh = pytest.importorskip("trimesh")
    box = trimesh.creation.box(extents=[1.0, 1.0, 1.0])
    box.apply_translation([0.0, 0.0, 0.5])  # standing on the table z = 0
    table, quad = _quad((1.5, -0.5, 0.005))
    hilt = _quad((0, 0, 0))[0] * [0.2, 0.2, 0] + [1.2, -0.1, 0.9]  # beside the box, high up
    nb = len(box.faces)
    v = np.vstack([box.vertices, table, hilt])
    f = np.vstack([box.faces, quad + len(box.vertices), quad + len(box.vertices) + 6])
    frames = []
    for i, eye in enumerate([[3, 3, 4], [-3, 3, 4], [-3, -3, 4], [3, -3, 4], [0, 0, 5]]):
        z = np.asarray(eye, float) / np.linalg.norm(eye)  # OpenGL: the camera looks down -z
        x = np.cross([0.0, 1.0, 0.0] if i == 4 else [0.0, 0.0, 1.0], z)
        x /= np.linalg.norm(x)
        c2w = np.column_stack([x, np.cross(z, x), z, eye]).tolist()
        camera = _camera(c2w=c2w, fx=200.0, fy=200.0, cx=100.0, cy=100.0, w=200, h=200)
        uv, _ = mesh_frame.project(box.vertices, camera)
        mask = np.zeros((200, 200), np.uint8)
        cv2.fillConvexPoly(mask, cv2.convexHull(uv.round().astype(np.int32)), 255)
        camera["mask"] = str(tmp_path / f"{i}.png")
        cv2.imwrite(camera["mask"], mask)
        frames.append(camera)
    out = clean_mesh.table_carve(v, f, np.array([0.0, 0.0, 1.0]), 0.0, frames, unit=np.sqrt(3))
    assert out[nb : nb + 2].all(), "the table piece is outside every mask"
    assert not out[:nb].any(), "the box's bottom is in the band, but inside every mask"
    assert not out[nb + 2 :].any(), "the part outside the masks is above the band"


def _standing_object(tmp_path: Path, mask_drops_below: float | None):
    """A box (z 0..0.6) with a rod out of its side, photographed from three heights on a white
    backdrop; the masks miss what lies below z = MASK_DROPS_BELOW, which the photos still show."""
    cv2 = pytest.importorskip("cv2")
    trimesh = pytest.importorskip("trimesh")

    def part(mesh, at):
        mesh.apply_translation(at)
        return mesh

    body = part(trimesh.creation.box(extents=[1.0, 1.0, 0.6]), [0.0, 0.0, 0.3])
    rod = trimesh.creation.cylinder(radius=0.02, height=0.6, sections=16)
    rod.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [0, 1, 0]))
    rod = part(rod, [0.8, 0.0, 0.4])
    frames = []
    for i, (azimuth, elevation) in enumerate(
        (a, e) for e in (8, 30, 60) for a in range(0, 360, 45)
    ):
        a, e = np.radians(azimuth), np.radians(elevation)
        z = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])  # OpenGL: looks -z
        x = np.cross([0.0, 0.0, 1.0], z)
        x /= np.linalg.norm(x)
        c2w = np.column_stack([x, np.cross(z, x), z, 4 * z]).tolist()
        camera = _camera(c2w=c2w, fx=600.0, fy=600.0, cx=200.0, cy=200.0, w=400, h=400)
        photo = np.full((400, 400), 255, np.uint8)
        mask = np.zeros((400, 400), np.uint8)
        for piece in (body, rod):
            uv, _ = mesh_frame.project(piece.vertices, camera)
            cv2.fillConvexPoly(photo, cv2.convexHull(uv.round().astype(np.int32)), 60)
            shown = piece.vertices.copy()
            if mask_drops_below is not None:
                shown[:, 2] = np.maximum(shown[:, 2], mask_drops_below)
            uv, _ = mesh_frame.project(shown, camera)
            cv2.fillConvexPoly(mask, cv2.convexHull(uv.round().astype(np.int32)), 255)
        camera["image"], camera["mask"] = str(tmp_path / f"{i}.png"), str(tmp_path / f"{i}m.png")
        cv2.imwrite(camera["image"], photo)
        cv2.imwrite(camera["mask"], mask)
        frames.append(camera)
    return body, rod, frames


def test_mask_trim_removes_a_block_under_the_base_but_not_a_thick_rod(tmp_path: Path) -> None:
    """A block that only the backdrop's colour put under the object goes and the cut is capped; a
    rod half as thick again as its mask stays."""
    pytest.importorskip("open3d")
    pytest.importorskip("scipy")
    pytest.importorskip("skimage")
    trimesh = pytest.importorskip("trimesh")
    _, rod, frames = _standing_object(tmp_path, mask_drops_below=None)
    solid = trimesh.creation.box(extents=[1.0, 1.0, 0.9])  # the object and 0.3 of block under it
    solid.apply_translation([0.0, 0.0, 0.15])
    thick = trimesh.creation.cylinder(radius=0.03, height=0.6, sections=16)
    thick.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [0, 1, 0]))
    thick.apply_translation(rod.centroid)
    solid, thick = solid.subdivide().subdivide().subdivide(), thick.subdivide().subdivide()
    v = np.vstack([solid.vertices, thick.vertices])
    f = np.vstack([solid.faces, thick.faces + len(solid.vertices)]).astype(np.int64)
    unit = float(np.linalg.norm(np.ptp(v, axis=0)))

    height = clean_mesh.mask_trim(v, f, frames, unit)

    assert height is not None
    faces, edges, t, cv, cf = clean_mesh.cut(v, f, height, unit)
    points = np.vstack([v, v[edges[:, 0]] + t[:, None] * (v[edges[:, 1]] - v[edges[:, 0]])])
    assert points[np.unique(faces)][:, 2].min() > -0.1, "the block goes"
    whole = {tuple(face) for face in faces.tolist()}
    above = f[v[f][:, :, 2].min(1) > 0.05]
    assert all(tuple(face) in whole for face in above.tolist()), "the object and the rod stay"
    # Cameras above the object cannot see under its middle, so the cap sags a little there.
    assert -0.15 < cv[:, 2].mean() < 0, "a cap closes the cut under the object"
    assert len(cf) < len(f), "its triangles are no smaller than the mesh's"


def test_mask_trim_keeps_a_base_the_masks_dropped(tmp_path: Path) -> None:
    """Masks that miss a part in every view leave it in the photos, so it is not ruled out."""
    pytest.importorskip("open3d")
    pytest.importorskip("scipy")
    body, rod, frames = _standing_object(tmp_path, mask_drops_below=0.3)
    body, rod = body.subdivide().subdivide().subdivide(), rod.subdivide().subdivide()
    v = np.vstack([body.vertices, rod.vertices])
    f = np.vstack([body.faces, rod.faces + len(body.vertices)]).astype(np.int64)
    assert clean_mesh.mask_trim(v, f, frames, float(np.linalg.norm(np.ptp(v, axis=0)))) is None


def test_backdrop_film_removes_a_white_film_in_a_gap_only(tmp_path: Path) -> None:
    """Photos look through the hole of a square frame on white. A white film across it goes; a grey
    part in the same hole, a white part standing out past the frame and a highlight on the frame
    that two of the masks have a hole in stay."""
    cv2 = pytest.importorskip("cv2")
    pytest.importorskip("open3d")
    pytest.importorskip("scipy")
    image = pytest.importorskip("PIL.Image")

    def square(x0: float, x1: float, y0: float, y1: float) -> np.ndarray:
        return np.array([[x0, y0, 0], [x1, y0, 0], [x1, y1, 0], [x0, y1, 0]])

    frames = []
    highlight = square(0.27, 0.43, -0.08, 0.08)
    for i, x in enumerate(np.linspace(0.0, 0.2, 8)):
        c2w = [[1, 0, 0, x], [0, 1, 0, 0], [0, 0, 1, 4]]
        camera = _camera(c2w=c2w, fx=600.0, fy=600.0, cx=200.0, cy=200.0, w=400, h=400)
        mask = np.zeros((400, 400), np.uint8)
        for half, value in ((0.5, 255), (0.2, 0)):
            uv, _ = mesh_frame.project(square(-half, half, -half, half), camera)
            cv2.fillConvexPoly(mask, uv.round().astype(np.int32), value)
        if i < 2:
            uv, _ = mesh_frame.project(highlight, camera)
            cv2.fillConvexPoly(mask, uv.round().astype(np.int32), 0)
        camera["image"], camera["mask"] = str(tmp_path / f"{i}.png"), str(tmp_path / f"{i}m.png")
        cv2.imwrite(camera["image"], np.where(mask > 0, 60, 255).astype(np.uint8))
        cv2.imwrite(camera["mask"], mask)
        frames.append(camera)
    parts = [
        (square(-0.2, 0.0, -0.2, 0.2), 0.25),  # white film in the left half of the hole
        (square(0.05, 0.2, -0.2, 0.2), 0.75),  # grey part in the right half
        (square(0.7, 0.8, -0.05, 0.05), 0.25),  # white, on the open backdrop
        (highlight, 0.25),
    ]
    v = np.vstack([corners for corners, _ in parts])
    uv = np.vstack([np.tile([u, 0.5], (4, 1)) for _, u in parts])
    quad = np.array([[0, 1, 2], [0, 2, 3]])
    f = np.vstack([quad + 4 * i for i in range(len(parts))])
    texture = image.fromarray(np.array([[255, 90]], np.uint8))

    film = clean_mesh.backdrop_film(v, f, uv, texture, frames, unit=1.0)

    assert film.tolist() == [True, True, False, False, False, False, False, False]


def test_clean_keeps_a_base_that_stray_points_would_cut_off(tmp_path: Path) -> None:
    """Points around an object on a turntable can line up in a plane through its base; the photos
    show the object under that plane, so it is no table and nothing is cut."""
    pytest.importorskip("open3d")
    pytest.importorskip("scipy")
    body, rod, frames = _standing_object(tmp_path, mask_drops_below=None)
    body, rod = body.subdivide().subdivide().subdivide(), rod.subdivide().subdivide()
    angle = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    stray = np.c_[0.8 * np.cos(angle), 0.8 * np.sin(angle), np.full(40, 0.15)]

    out = _cleaned(tmp_path, [body, rod], frames, stray)

    assert out.vertices[:, 2].min() < 0.01


def _cleaned(tmp_path: Path, parts: list, frames: list[dict], points: np.ndarray, **options):
    """What clean makes of the mesh of PARTS, seen by the masked FRAMES, with the SfM POINTS."""
    trimesh = pytest.importorskip("trimesh")
    image = pytest.importorskip("PIL.Image")
    mesh = trimesh.util.concatenate(parts)
    mesh.visual = trimesh.visual.TextureVisuals(
        uv=np.zeros((len(mesh.vertices), 2)),
        material=trimesh.visual.material.PBRMaterial(
            baseColorTexture=image.new("RGB", (4, 4), (60, 60, 60))
        ),
    )
    mesh.export(tmp_path / "mesh.glb")
    identity = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]]
    frame = {"transform": identity, "scale_factor": 1, "masked": True, "frames": frames}
    (tmp_path / "mesh_frame.json").write_text(json.dumps(frame), encoding="utf-8")
    (tmp_path / "points3D.txt").write_text(
        "".join(f"{i} {x} {y} {z} 0 0 0 0.5\n" for i, (x, y, z) in enumerate(points, 1)),
        encoding="utf-8",
    )
    clean_mesh.clean(
        tmp_path / "mesh.glb",
        tmp_path / "mesh_frame.json",
        tmp_path,
        tmp_path / "out.glb",
        **options,
    )
    return trimesh.load(tmp_path / "out.glb", force="mesh")


def _on_floor(tmp_path: Path, width: float, depth: float):
    """The standing box and rod on a floor slab WIDTH across and DEPTH thick below z = 0, which no
    mask covers."""
    trimesh = pytest.importorskip("trimesh")
    body, rod, frames = _standing_object(tmp_path, mask_drops_below=None)
    floor = trimesh.creation.box(extents=[width, width, depth])
    floor.apply_translation([0.0, 0.0, -depth / 2])
    parts = [
        body.subdivide().subdivide().subdivide(),
        rod.subdivide().subdivide(),
        floor.subdivide().subdivide().subdivide().subdivide(),
    ]
    return parts, frames


def test_clean_cuts_a_floor_that_neus_built_thick(tmp_path: Path) -> None:
    """The floor under an object comes out as a slab with much of the mesh below its top; it is the
    table all the same, since none of that is in the masks."""
    pytest.importorskip("open3d")
    pytest.importorskip("scipy")
    pytest.importorskip("skimage")
    pytest.importorskip("xatlas")
    parts, frames = _on_floor(tmp_path, width=2.0, depth=0.3)
    angle = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    floor = np.c_[1.5 * np.cos(angle), 1.5 * np.sin(angle), np.zeros(40)]

    out = _cleaned(tmp_path, parts, frames, floor, trim_masks=False)

    assert out.vertices[:, 2].min() > -0.02, "the slab goes"
    assert out.vertices[:, 2].max() == pytest.approx(0.6, abs=0.01), "the object stays"


def test_clean_finds_a_plain_table_in_the_mesh(tmp_path: Path) -> None:
    """A plain table has no SfM points; those on the object line up in a tilted plane through its
    base. The table is the surface around the object outside the masks."""
    pytest.importorskip("open3d")
    pytest.importorskip("scipy")
    pytest.importorskip("skimage")
    pytest.importorskip("xatlas")
    parts, frames = _on_floor(tmp_path, width=1.6, depth=0.1)
    angle = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    tilted = np.c_[np.cos(angle), np.sin(angle), 0.2 + 0.15 * np.cos(angle)]

    out = _cleaned(tmp_path, parts, frames, tilted, trim_masks=False)

    z = out.vertices[:, 2]
    assert z.min() > -0.02, "the table goes"
    assert z.min() < 0.02, "and the object's base stays whole"


def test_clean_drops_a_flake_of_table_that_the_cut_sets_loose(tmp_path: Path) -> None:
    """A lump of the table stands above the cut and the carve's band; without the table it hangs
    in the air, outside every mask. The rod, a part of its own that the masks show, stays."""
    pytest.importorskip("open3d")
    pytest.importorskip("scipy")
    pytest.importorskip("skimage")
    pytest.importorskip("xatlas")
    parts, frames = _on_floor(tmp_path, width=2.0, depth=0.3)
    floor = parts[-1]
    lump = np.linalg.norm(floor.vertices[:, :2] - [0.75, 0.75], axis=1) < 0.1  # one grid node
    floor.vertices[lump & (floor.vertices[:, 2] > -0.01), 2] = 0.4  # its faces clear the band
    angle = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    ring = np.c_[1.5 * np.cos(angle), 1.5 * np.sin(angle), np.zeros(40)]

    out = _cleaned(tmp_path, parts, frames, ring, trim_masks=False)

    assert not (out.vertices[:, :2] > 0.55).all(1).any(), "the lump goes"
    assert out.vertices[:, 0].max() == pytest.approx(1.1, abs=0.01), "the rod stays"


@pytest.mark.parametrize("facing", [1.0, -1.0], ids=["table top", "bowl under a base"])
def test_surface_table_takes_a_surface_that_faces_up(facing: float) -> None:
    """NeuS closes a base with a bowl that shows outside the masks; its flat parts face down."""
    pytest.importorskip("scipy")
    rng = np.random.default_rng(0)
    bare = np.c_[rng.uniform(-1, 1, (4000, 2)), np.zeros(4000)]
    normals = np.tile([0.0, 0.0, facing], (4000, 1))
    shown = np.c_[rng.uniform(-0.3, 0.3, (1000, 2)), rng.uniform(0.0, 1.0, 1000)]
    eyes = np.array([[0.0, -2.0, 3.0], [2.0, 0.0, 3.2], [-2.0, 0.0, 3.1]])

    plane = clean_mesh.surface_table(bare, normals, shown, eyes, unit=1.0)

    assert (plane is not None) == (facing > 0)


def _camera(**extra: object) -> dict:
    camera = {
        "c2w": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]],
        "fx": 100.0,
        "fy": 200.0,
        "cx": 50.0,
        "cy": 40.0,
        "w": 100,
        "h": 80,
        "distortion": [0, 0, 0, 0, 0, 0],
    }
    camera.update(extra)
    return camera


def test_project_uses_opengl_camera_axes_and_corner_pixel_origin() -> None:
    points = np.array([[0.0, 0.0, -2.0], [1.0, 0.0, -2.0], [0.0, 1.0, -2.0], [0.0, 0.0, 2.0]])
    uv, depth = mesh_frame.project(points, _camera())
    np.testing.assert_allclose(uv[:3], [[50, 40], [100, 40], [50, -60]])  # y up is image up
    np.testing.assert_allclose(depth, [2, 2, 2, -2])


def test_project_applies_opencv_distortion() -> None:
    point = np.array([[0.2, -0.1, -1.0]])
    uv, _ = mesh_frame.project(point, _camera(distortion=[0.1, 0, 0, 0, 0, 0]))
    radial = 1 + 0.1 * (0.2**2 + 0.1**2)
    np.testing.assert_allclose(uv[0], [50 + 100 * 0.2 * radial, 40 + 200 * 0.1 * radial])


def test_sfm_points_map_into_the_mesh_frame() -> None:
    frame = {"transform": [[0, -1, 0, 1], [1, 0, 0, 0], [0, 0, 1, -2]], "scale_factor": 0.5}
    np.testing.assert_allclose(
        mesh_frame.sfm_to_mesh(np.array([[1.0, 0.0, 3.0]]), frame), [[0.5, 0.5, 0.5]]
    )
