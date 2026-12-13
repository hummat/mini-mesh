"""Benchmark scorer: alignment, metrics and the Blender camera model (scripts/benchmark.py).

A wrong camera convention or alignment would shift every reported number without failing a run,
so these check the scorer against closed-form answers.
"""

from __future__ import annotations

import importlib.util
import math
import shutil
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest


def _load_module() -> ModuleType:
    module_path = Path(__file__).resolve().parents[1] / "scripts" / "benchmark.py"
    spec = importlib.util.spec_from_file_location("benchmark", module_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


bench = _load_module()


def _rotation(seed: int) -> np.ndarray:
    q, r = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
    q = q * np.sign(np.diag(r))
    return q if np.linalg.det(q) > 0 else -q


def _figure(n: int, seed: int) -> np.ndarray:
    """Points on an asymmetric figure: base disc, body, head pushed forward, one arm out."""
    rng = np.random.default_rng(seed)
    k = n // 4
    t = rng.uniform(0, 2 * np.pi, (4, k))
    base = np.column_stack(
        [
            12 * np.sqrt(rng.random(k)) * np.cos(t[0]),
            12 * np.sqrt(rng.random(k)) * np.sin(t[0]),
            np.zeros(k),
        ]
    )
    body = np.column_stack([5 * np.cos(t[1]), 3 * np.sin(t[1]), rng.uniform(0, 22, k)])
    head = rng.normal(size=(k, 3))
    head = 3 * head / np.linalg.norm(head, axis=1, keepdims=True) + [0, -2, 26]
    arm = np.column_stack([rng.uniform(5, 14, k), np.cos(t[3]), 17 + np.sin(t[3])])
    return np.concatenate([base, body, head, arm])


def test_register_recovers_similarity_despite_extra_geometry() -> None:
    pytest.importorskip("open3d")
    pytest.importorskip("scipy")
    ref = _figure(8000, seed=0)
    true = bench.similarity(0.037, _rotation(1), np.array([3.0, -1.0, 0.5]))
    pred = bench.apply(true, _figure(40000, seed=1))
    rng = np.random.default_rng(2)
    table = bench.apply(
        true, np.column_stack([rng.uniform(-40, 40, (8000, 2)), np.full(8000, -0.5)])
    )
    floaters = bench.apply(true, rng.uniform(-30, 30, (500, 3)) + [0, 0, 15])
    to_ref, residual = bench.register(ref, np.concatenate([pred, table, floaters]))
    err = np.linalg.norm(bench.apply(to_ref @ true, ref) - ref, axis=1)
    assert err.max() < 0.3, f"recovered transform is off by up to {err.max():.3f} mm"
    assert residual < 0.3


def test_register_survives_a_start_with_one_correspondence() -> None:
    """Regression: a NeuS mesh in its unit field frame touched the reference in mm at one point
    from the identity start; scaled ICP on one correspondence returns a NaN pose, which crashed
    scoring."""
    pytest.importorskip("open3d")
    pytest.importorskip("scipy")
    ref = _figure(2000, seed=0)  # under register's sample sizes, so every point is kept
    true = bench.similarity(0.037, _rotation(1), np.array([200.0, -1.0, 0.5]))
    pred = bench.apply(true, _figure(8000, seed=1))
    ref[0] = pred[0]
    to_ref, _ = bench.register(ref, pred)
    err = np.linalg.norm(bench.apply(to_ref @ true, ref[1:]) - ref[1:], axis=1)
    assert err.max() < 0.5, f"recovered transform is off by up to {err.max():.3f} mm"


def test_register_keeps_pose_when_prediction_lacks_a_thin_part() -> None:
    """Regression: a Pixal3D mesh already in the reference frame but missing the polearm came back
    24x too large, because scaled ICP at wide distances let the polearm's points shrink the fit."""
    pytest.importorskip("open3d")
    pytest.importorskip("scipy")
    rng = np.random.default_rng(3)
    s = rng.uniform(0, 1, 3000)
    t = rng.uniform(0, 2 * np.pi, 3000)
    pole = np.column_stack([8 + 0.4 * np.cos(t) - 6 * s, -4 + 0.4 * np.sin(t), -2 + 48 * s])
    ref = np.concatenate([_figure(8000, seed=0), pole])
    to_ref, _ = bench.register(ref, _figure(40000, seed=1))
    body = ref[:8000]
    err = np.linalg.norm(bench.apply(to_ref, body) - body, axis=1)
    assert err.max() < 0.5, f"a prediction already in place moved by up to {err.max():.3f} mm"


def test_check_registration_stops_a_pose_that_misses_the_silhouettes() -> None:
    """Regression: a mesh with extra geometry registered at 2.3 times its true scale with a small
    residual and was scored as if aligned."""
    cv2 = pytest.importorskip("cv2")
    figure = _figure(40000, seed=1)
    frames, masks = [], {}
    for k in range(6):
        eye = np.array([80 * np.cos(k), 80 * np.sin(k), 30.0])
        c2w = bench.look_at(eye, np.array([0, 0, 13.0]), np.array([0, 0, 1.0]))
        frame = {"name": f"{k:04d}", "w": 320, "h": 320, "fx": 400.0, "fy": 400.0, "cx": 160.0,
                 "cy": 160.0, "c2w": c2w.tolist()}  # fmt: skip
        u, v = np.floor(bench.project(_figure(40000, seed=0), frame)[0]).astype(int).T
        mask = np.zeros((320, 320), np.uint8)
        mask[v, u] = 1
        masks[frame["name"]] = cv2.dilate(mask, np.ones((5, 5), np.uint8)) > 0
        frames.append(frame)

    iou = bench.check_registration(figure, frames, masks)
    assert iou > 0.75, f"a correct pose matches the masks at IoU {iou:.2f} only"
    centre = figure.mean(0)
    too_large = bench.similarity(2.3, np.eye(3), centre - 2.3 * centre)
    with pytest.raises(SystemExit, match="registration failed"):
        bench.check_registration(bench.apply(too_large, figure), frames, masks)


@pytest.mark.parametrize("offset, chamfer, f01, f025", [(0.0, 0.0, 1.0, 1.0), (0.2, 0.2, 0.0, 1.0)])
def test_geometry_metrics_match_sphere_offset(
    offset: float, chamfer: float, f01: float, f025: float
) -> None:
    o3d = pytest.importorskip("open3d")
    sphere = o3d.geometry.TriangleMesh.create_sphere(radius=10.0, resolution=80)
    verts, faces = np.asarray(sphere.vertices), np.asarray(sphere.triangles)
    m = bench.geometry_metrics((verts, faces), (verts * (10 + offset) / 10, faces), n=20000)
    assert m["chamfer_mm"] == pytest.approx(chamfer, abs=0.01)
    assert m["fscore_0.1mm"] == pytest.approx(f01, abs=0.01)
    assert m["fscore_0.25mm"] == pytest.approx(f025, abs=0.01)


def test_normal_consistency_flags_noise_the_fscore_misses() -> None:
    """±0.1 mm radial noise stays inside F@0.25 but tilts the normals; flipped faces do not."""
    o3d = pytest.importorskip("open3d")
    sphere = o3d.geometry.TriangleMesh.create_sphere(radius=10.0, resolution=80)
    verts, faces = np.asarray(sphere.vertices), np.asarray(sphere.triangles)
    noise = np.random.default_rng(0).uniform(-0.01, 0.01, (len(verts), 1))
    flipped = bench.geometry_metrics((verts, faces), (verts, faces[:, ::-1]), n=20000)
    noisy = bench.geometry_metrics((verts, faces), (verts * (1 + noise), faces), n=20000)
    assert flipped["normal_consistency"] > 0.999, "face orientation must not count"
    assert noisy["fscore_0.25mm"] > 0.99
    assert noisy["normal_consistency"] < 0.97, noisy["normal_consistency"]


def test_visible_fscore_drops_a_cap_no_camera_sees() -> None:
    """NeuS closes the open underside of a GT base below the table, where no camera looks; the
    visible F-score must drop that cap and still count a sunken top that the cameras see."""
    o3d = pytest.importorskip("open3d")
    pytest.importorskip("scipy")

    def cylinder(bottom: float, top: float, open_bottom: bool = False):
        m = o3d.geometry.TriangleMesh.create_cylinder(10.0, 1.0, resolution=64, split=1)
        verts, faces = np.asarray(m.vertices).copy(), np.asarray(m.triangles)
        low = verts[:, 2] < 0
        verts[:, 2] = np.where(low, bottom, top)
        return verts, faces[~low[faces].all(1)] if open_bottom else faces

    frames = []
    for k in range(8):
        eye = np.array([80 * np.cos(k * np.pi / 4), 80 * np.sin(k * np.pi / 4), 60.0])
        c2w = bench.look_at(eye, np.array([0, 0, 10.0]), np.array([0, 0, 1.0]))
        frames.append(
            {"w": 1000, "h": 1000, "fx": 800.0, "fy": 800.0, "cx": 500.0, "cy": 500.0,
             "c2w": c2w.tolist()}
        )  # fmt: skip
    gt = cylinder(0, 20, open_bottom=True)
    capped = bench.geometry_metrics(gt, cylinder(-1, 20), frames, n=20000)
    sunken = bench.geometry_metrics(gt, cylinder(0, 19.5), frames, n=20000)
    assert capped["fscore_0.25mm"] < 0.92, "the cap is off the GT, so it counts over all samples"
    assert capped["fscore_0.25mm_visible"] > 0.99, capped["fscore_0.25mm_visible"]
    assert sunken["fscore_0.25mm_visible"] < 0.85, sunken["fscore_0.25mm_visible"]


def test_pose_model_holds_the_given_cameras(tmp_path: Path) -> None:
    """validate.sh --poses given trains on this model, so COLMAP must read back the same pinhole
    intrinsics and world-to-camera poses that cameras.json holds."""
    pycolmap = pytest.importorskip("pycolmap")
    pytest.importorskip("scipy")
    frames = []
    for k in range(3):
        eye = np.array([100 * np.cos(k), 100 * np.sin(k), 40.0])
        c2w = bench.look_at(eye, np.zeros(3), np.array([0, 0, 1.0]))
        frames.append(
            {"name": f"{k:04d}", "w": 1080, "h": 1440, "fx": 2000.0 + k, "fy": 2001.0,
             "cx": 540.0, "cy": 720.5, "c2w": c2w.tolist()}
        )  # fmt: skip
    bench.write_pose_model([(k + 1, k + 1, f) for k, f in enumerate(frames)], tmp_path)
    rec = pycolmap.Reconstruction(str(tmp_path))
    by_name = {f"{f['name']}.png": f for f in frames}
    assert sorted(img.name for img in rec.images.values()) == sorted(by_name)
    for img in rec.images.values():
        f = by_name[img.name]
        cam_from_world = img.cam_from_world().matrix()
        np.testing.assert_allclose(cam_from_world, np.linalg.inv(f["c2w"])[:3], atol=1e-9)
        cam = rec.cameras[img.camera_id]
        assert (cam.width, cam.height) == (f["w"], f["h"])
        np.testing.assert_allclose(cam.params, [f["fx"], f["fy"], f["cx"], f["cy"]])


def test_real_scene_trains_on_black_background_cutouts(tmp_path: Path) -> None:
    """sdfstudio drops a cutout's alpha, so a real scene's training cutouts must be black outside
    the mask (aragorn trained on the table when they were not); held-out frames keep the photo."""
    import argparse
    import struct

    for module in ("cv2", "open3d", "pycolmap", "scipy"):
        pytest.importorskip(module)
    from PIL import Image

    cap = tmp_path / "capture"
    frames = []
    for k in range(4):
        eye = np.array([10 * np.cos(k), 10 * np.sin(k), 4.0])
        c2w = bench.look_at(eye, np.zeros(3), np.array([0, 0, 1.0]))
        frames.append(
            {"name": f"{k:04d}", "w": 64, "h": 48, "fx": 60.0, "fy": 60.0, "cx": 32.0,
             "cy": 24.0, "c2w": c2w.tolist()}
        )  # fmt: skip
    bench.write_pose_model([(k + 1, k + 1, f) for k, f in enumerate(frames)], cap / "sparse")
    # One SfM point at the object's centre, which every camera looks at; empty track.
    point = struct.pack("<QQ3d3BdQ", 1, 1, 0.0, 0.0, 0.0, 0, 0, 0, 0.0, 0)
    (cap / "sparse" / "points3D.bin").write_bytes(point)
    photo = np.full((48, 64, 3), 200, np.uint8)
    alpha = np.zeros((48, 64), np.uint8)
    alpha[16:32, 24:40] = 255
    for d in ("images", "masks"):
        (cap / d).mkdir()
    for f in frames:
        Image.fromarray(photo).save(cap / "images" / f"{f['name']}.png")
        Image.fromarray(np.dstack([photo, alpha])).save(cap / "masks" / f"{f['name']}.png")

    out = tmp_path / "scene"
    bench.prepare_real(
        argparse.Namespace(capture=cap, out=out, max_side=64, holdout_every=4, gt_mesh=None)
    )

    cutout = np.array(Image.open(out / "input" / "masks" / "0000.png"))
    outside = cutout[..., 3] == 0
    assert outside.any() and (cutout[outside, :3] == 0).all(), "background left in the cutout"
    assert (cutout[20:28, 28:36, :3] == 200).all(), "object colour changed"
    held = np.array(Image.open(out / "reference" / "heldout" / "0002.png"))
    assert (held[..., :3] == 200).all(), "held-out reference must keep straight alpha"
    assert not (out / "input" / "masks" / "0002.png").exists()


def test_image_metrics_for_shifted_square() -> None:
    pytest.importorskip("skimage")
    gt = np.zeros((100, 100, 4), np.uint8)
    gt[30:70, 20:60] = (128, 128, 128, 255)
    pred = np.roll(gt, 10, axis=1)
    same = bench.image_metrics(gt, gt)
    assert same["iou"] == 1.0 and same["ssim"] == pytest.approx(1.0)
    m = bench.image_metrics(gt, pred)
    assert m["iou"] == pytest.approx(30 * 40 / (50 * 40))
    # A quarter of the GT mask is uncovered, where pred is black and GT is 128/255 grey.
    assert m["psnr"] == pytest.approx(-10 * math.log10(0.25 * (128 / 255) ** 2))


def _coverage(poly: np.ndarray, w: int, h: int, ss: int = 8) -> np.ndarray:
    """Per-pixel area fraction of a counter-clockwise convex polygon in COLMAP pixel coords."""
    x, y = np.meshgrid((np.arange(w * ss) + 0.5) / ss, (np.arange(h * ss) + 0.5) / ss)
    inside = np.ones(x.shape, bool)
    for a, b in zip(poly, np.roll(poly, -1, axis=0), strict=True):
        inside &= (b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0]) >= 0
    return inside.reshape(h, ss, w, ss).mean(axis=(1, 3))


@pytest.mark.skipif(shutil.which("blender") is None, reason="Blender not on PATH")
def test_blender_render_matches_pinhole_projection(tmp_path: Path) -> None:
    """A cube's silhouette is the convex hull of its projected corners, so the render must match
    it for non-square pixels, an off-centre principal point and a moved mesh."""
    spatial = pytest.importorskip("scipy.spatial")
    from PIL import Image

    corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
    faces = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    ply = tmp_path / "cube.ply"
    ply.write_text(
        "\n".join(
            [
                "ply",
                "format ascii 1.0",
                "element vertex 8",
                "property float x",
                "property float y",
                "property float z",
                "element face 6",
                "property list uchar int vertex_indices",
                "end_header",
                *(" ".join(map(str, c)) for c in corners),
                *("4 " + " ".join(map(str, f)) for f in faces),
            ]
        )
        + "\n"
    )
    move = bench.similarity(1.5, _rotation(3), np.array([0.4, -0.3, 0.2]))
    c2w = bench.look_at(
        np.array([2.0, -9.0, 4.0]), np.array([0.8, 0.3, 0.0]), np.array([0.0, 0.0, 1.0])
    )
    frame = {
        "name": "view",
        "w": 160,
        "h": 120,
        "fx": 120.0,
        "fy": 140.0,
        "cx": 71.3,
        "cy": 66.8,
        "c2w": c2w.tolist(),
    }
    bench.render(ply, [frame], tmp_path / "out", matrix=move)
    alpha = np.asarray(Image.open(tmp_path / "out" / "view.png"))[..., 3] / 255.0
    uv, _ = bench.project(bench.apply(move, corners), frame)
    expected = _coverage(uv[spatial.ConvexHull(uv).vertices], 160, 120)

    def centroid(a: np.ndarray) -> np.ndarray:
        y, x = np.indices(a.shape)
        return np.array([(a * x).sum(), (a * y).sum()]) / a.sum()

    shift = np.linalg.norm(centroid(alpha) - centroid(expected))
    assert shift < 0.15, f"silhouette centroid off by {shift:.2f} px"
    assert np.abs(alpha - expected).sum() / expected.sum() < 0.04
