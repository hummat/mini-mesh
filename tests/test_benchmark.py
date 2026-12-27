"""Benchmark scorer: alignment, metrics and the Blender camera model (scripts/benchmark.py).

A wrong camera convention or alignment would shift every reported number without failing a run,
so these check the scorer against closed-form answers.
"""

from __future__ import annotations

import importlib.util
import io
import json
import math
import shutil
import struct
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


def test_known_frame_places_an_sdf_mesh_and_rejects_another_runs_frame(tmp_path: Path) -> None:
    """`score --frame`: a mesh in the field frame s (A p + t), imported by Blender's glTF reader
    (y up turned z up), lands exactly on the scene; a frame whose cameras are not the scene's stops
    scoring instead of placing the mesh wrongly."""
    a, t, s = _rotation(5), np.array([0.3, -0.2, -15.6]), 0.042
    frame = {"transform": np.column_stack([a, t]).tolist(), "scale_factor": s, "frames": []}
    scene_pts = _figure(4000, seed=0)
    glb = (s * (scene_pts @ a.T + t)) @ bench.GLTF_TO_BLENDER.T
    np.testing.assert_allclose(bench.apply(bench.frame_to_scene(frame), glb), scene_pts, atol=1e-9)

    (tmp_path / "input/images").mkdir(parents=True)
    rng = np.random.default_rng(0)
    cams = []
    for k in range(4):
        (tmp_path / "input/images" / f"{k + 1:04d}.png").touch()
        c2w = np.eye(4)
        c2w[:3, 3] = rng.normal(scale=80, size=3)
        cams.append({"name": f"{k + 1:04d}", "c2w": c2w.tolist()})
    (tmp_path / "input/cameras.json").write_text(json.dumps({"frames": cams}))
    for k in (2, 0, 3):  # the training split, in any order; masks on a pod that is gone
        c2w = np.eye(4)[:3]
        c2w[:, 3] = s * (a @ np.asarray(cams[k]["c2w"])[:3, 3] + t)
        frame["frames"].append(
            {
                "image": f"/pod/images/frame_{k + 1:05d}.png",
                "mask": "/pod/gone.png",
                "c2w": c2w.tolist(),
            }
        )
    assert bench.check_frame(tmp_path, frame) < 1e-9
    with pytest.raises(SystemExit, match="does not match the scene"):
        bench.check_frame(tmp_path, frame | {"scale_factor": 1.01 * s})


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


def test_real_scene_trains_on_black_outside_the_mask(tmp_path: Path) -> None:
    """sdfstudio drops a masked photo's alpha, so a real scene's training photos must be black
    outside the mask (a figure capture trained on the table when they were not); held-out frames
    keep the photo."""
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

    masked = np.array(Image.open(out / "input" / "masks" / "0000.png"))
    outside = masked[..., 3] == 0
    assert outside.any() and (masked[outside, :3] == 0).all(), "background left outside the mask"
    assert (masked[20:28, 28:36, :3] == 200).all(), "object colour changed"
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


def _darker(srgb: np.ndarray, gain: float) -> np.ndarray:
    """uint8 sRGB colours with their linear values times GAIN."""
    return (bench.linear_to_srgb(bench.srgb_to_linear(srgb / 255) * gain) * 255).round()


def test_material_metrics_score_covered_gt_pixels_and_forgive_a_uniform_gain() -> None:
    """Pixels the run leaves uncovered, or the GT lacks, must not count; a base colour darker by
    one linear gain is a lighting ambiguity, which the scaled PSNR forgives."""
    shape = (6, 8, 4)
    gt_albedo = np.zeros(shape, np.uint8)
    gt_albedo[...] = (200, 120, 60, 255)
    gt_mr = np.zeros(shape, np.uint8)
    gt_mr[...] = (0, 51, 255, 255)  # roughness 0.2, metallic 1
    gt_mr[0, 0, 3] = 0  # outside the GT foreground
    albedo = np.zeros(shape, np.uint8)
    albedo[:, :4, :3] = _darker(gt_albedo[:, :4, :3], 0.5)
    albedo[:, :4, 3] = 255
    albedo[:, 4:] = (255, 0, 255, 0)  # uncovered, whatever colour it holds
    mr = np.zeros(shape, np.uint8)
    mr[...] = (0, 153, 0, 255)  # roughness 0.6, metallic 0
    m = bench.material_metrics({"a": gt_albedo}, {"a": gt_mr}, {"a": albedo}, {"a": mr})
    assert m["pixels"] == 6 * 4 - 1
    assert m["coverage"] == pytest.approx((6 * 4 - 1) / (6 * 8 - 1))
    assert m["roughness_mae"] == pytest.approx(0.4)
    assert m["metallic_mae"] == pytest.approx(1.0)
    assert m["albedo_scale"] == pytest.approx(2.0, rel=0.02)
    assert m["albedo_psnr"] < 20 and m["albedo_psnr_scaled"] > 40
    # Without materials a run predicts glTF's default roughness 1 and metallic 1.
    bare = bench.material_metrics({"a": gt_albedo}, {"a": gt_mr}, {"a": albedo}, None)
    assert bare["roughness_mae"] == pytest.approx(0.8) and bare["metallic_mae"] == 0


def test_relit_metrics_fit_one_scale_over_every_hdri() -> None:
    pytest.importorskip("skimage")
    gt, pred = {}, {}
    for hdri, colour in (("sun", (200, 150, 90)), ("studio", (90, 140, 210))):
        g = np.zeros((40, 40, 4), np.uint8)
        g[10:30, 10:30] = (*colour, 255)
        p = g.copy()
        p[..., :3] = _darker(g[..., :3], 0.5)
        gt[hdri], pred[hdri] = {"v": g}, {"v": p}
    m = bench.relit_metrics(gt, pred)
    assert m["scale"] == pytest.approx(2.0, rel=0.02)
    for row in m["hdris"].values():
        assert row["iou"] == 1.0
        assert row["psnr_scaled"] > row["psnr"] + 15


def test_image_scores_separate_a_gain_a_blur_and_baked_shading() -> None:
    """A uniform gain is the light-albedo ambiguity, which the scaled scores forgive; a blur keeps
    the detail where the GT has it but loses its amplitude; shading baked into the colour leaves
    the detail band alone and breaks the low band."""
    pytest.importorskip("skimage")
    ndimage = pytest.importorskip("scipy.ndimage")
    yy, xx = np.mgrid[:120, :120].astype(np.float64)
    albedo = 0.45 + 0.15 * np.sin(xx / 2.5) * np.sin(yy / 3.0) + 0.15 * np.sin(yy / 25.0)
    gt = np.zeros((120, 120, 4), np.uint8)
    gt[..., :3] = (albedo[..., None] * (255, 200, 150)).round()
    gt[..., 3] = 255 * ((xx - 60) ** 2 + (yy - 60) ** 2 < 50**2)
    shading = 0.3 + 0.7 * (xx / 119)  # a light from the right, in linear RGB
    preds = {"gain": _darker(gt[..., :3], 0.5)}
    preds["blur"] = ndimage.gaussian_filter(gt[..., :3].astype(np.float64), (3, 3, 0)).round()
    preds["shaded"] = _darker(gt[..., :3], shading[..., None])
    m = {}
    for name, rgb in preds.items():
        p = gt.copy()
        p[..., :3] = rgb
        m[name] = bench.frame_metrics({"v": gt}, {"v": p}, bench.light_scale([(gt, p)]))["v"]
    gain, blur, shaded = m["gain"], m["blur"], m["shaded"]
    assert gain["psnr_scaled"] > gain["psnr"] + 15
    assert gain["detail_corr"] > 0.99 and gain["detail_amp_scaled"] == pytest.approx(1, abs=0.02)
    assert blur["detail_corr"] > 0.8 and blur["detail_amp_scaled"] < 0.5, "a blur loses amplitude"
    assert blur["low_corr"] > 0.95, "a blur keeps the low band"
    # The blur and the shading cost about the same scaled PSNR here, which cannot tell them apart.
    assert shaded["detail_corr"] > 0.95 and shaded["detail_amp_scaled"] > 0.9
    assert shaded["low_corr"] < 0.9, "baked shading breaks the low band"


def test_relief_score_sees_lost_bumps_that_leave_the_surface_in_place() -> None:
    """Bumps of 0.05 mm are far inside F@0.1 but are what a viewer sees shaded."""
    o3d = pytest.importorskip("open3d")
    pytest.importorskip("trimesh")
    sphere = o3d.geometry.TriangleMesh.create_sphere(radius=10.0, resolution=300)
    verts, faces = np.asarray(sphere.vertices), np.asarray(sphere.triangles)
    unit = verts / 10
    bumps = np.sin(30 * unit[:, 0]) * np.sin(30 * unit[:, 1]) * np.sin(30 * unit[:, 2])
    gt = (verts + 0.05 * bumps[:, None] * unit, faces)
    camera = {"c2w": bench.look_at(np.array([0.0, -40, 0]), np.zeros(3), np.array([0.0, 0, 1])),
              "fx": 800.0, "fy": 800.0, "cx": 200.0, "cy": 200.0}  # fmt: skip
    views = [(camera, (400, 400))]
    same, smooth = (
        bench.relief_metrics(gt, gt, views),
        bench.relief_metrics(gt, (verts, faces), views),
    )
    assert same["relief_corr"] > 0.99 and same["relief_amount"] == pytest.approx(1, abs=0.01)
    assert smooth["relief_amount"] < 0.5, smooth
    assert smooth["relief_err_deg"] > same["relief_err_deg"] + 3, smooth


def test_fine_band_loses_amplitude_before_the_detail_band_does() -> None:
    ndimage = pytest.importorskip("scipy.ndimage")
    gt = np.random.default_rng(0).uniform(0.2, 0.8, (96, 96))[..., None].repeat(3, -1)
    gt = ndimage.gaussian_filter(gt, (0.7, 0.7, 0))
    soft = ndimage.gaussian_filter(gt, (1.0, 1.0, 0))
    m = bench.band_metrics(gt, soft, np.ones((96, 96), bool))
    assert m["fine_amp"] < 0.7 * m["detail_amp"], m


def test_material_detail_scores_only_a_map_that_has_detail() -> None:
    """A constant roughness map has no detail to recover; a textured one that a run flattened
    scores zero amplitude."""
    pytest.importorskip("scipy.ndimage")
    stripes = np.zeros((64, 64, 4), np.uint8)
    stripes[..., 1] = np.where((np.arange(64) // 3) % 2, 200, 60)[None]
    stripes[..., 2] = 128
    stripes[..., 3] = 255
    flat = stripes.copy()
    flat[..., 1] = 130
    albedo = stripes.copy()
    m = bench.material_metrics({"v": albedo}, {"v": stripes}, {"v": albedo}, {"v": flat})
    assert m["roughness_detail_amp"] < 0.05, m
    assert math.isnan(m["metallic_detail_amp"]), "a flat GT map has no detail to score"


def test_photo_scores_align_a_small_pose_error_away_and_keep_the_plain_numbers() -> None:
    pytest.importorskip("cv2")
    pytest.importorskip("skimage")
    ndimage = pytest.importorskip("scipy.ndimage")
    noise = ndimage.gaussian_filter(np.random.default_rng(1).uniform(0, 1, (160, 160)), 2)
    noise = (noise - noise.min()) / np.ptp(noise)
    photo = (255 * noise).round().astype(np.uint8)[..., None].repeat(3, -1)
    render = ndimage.shift(photo.astype(np.float64), (1.5, -1.5, 0), order=3, mode="nearest")
    m = bench.photo_metrics(photo, render.clip(0, 255).round().astype(np.uint8))
    assert m["psnr_aligned"] > m["psnr"] + 8, m


def test_training_points_come_from_training_photos_alone(tmp_path: Path) -> None:
    """A method must not start from a point, or a colour, that a held-out photo helped to make."""
    pycolmap = pytest.importorskip("pycolmap")
    pytest.importorskip("scipy")
    from PIL import Image

    frames = []
    for k in range(5):
        eye = np.array([10 * np.cos(0.3 * k), 10 * np.sin(0.3 * k), 4.0])
        c2w = bench.look_at(eye, np.zeros(3), np.array([0, 0, 1.0]))
        frames.append(
            {"name": f"{k:04d}", "w": 640, "h": 480, "fx": 600.0, "fy": 600.0, "cx": 320.0,
             "cy": 240.0, "c2w": c2w.tolist()}
        )  # fmt: skip
    model = tmp_path / "sparse"
    bench.write_pose_model([(k + 1, k + 1, f) for k, f in enumerate(frames)], model)
    rec = pycolmap.Reconstruction(str(model))
    ids = {image.name: i for i, image in rec.images.items()}
    held = "0004.png"
    # Seen by three training photos and the held-out one; by two and the held-out one; by one.
    xyz = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.0, 0.5, 0.0]])
    seen = [("0000", "0001", "0002", "0004"), ("0000", "0001", "0004"), ("0000", "0004")]
    keypoints: dict[int, list] = {i: [] for i in ids.values()}
    tracks = []
    for point, views in zip(xyz, seen, strict=True):
        track = pycolmap.Track()
        for view in views:
            image = rec.images[ids[f"{view}.png"]]
            cam = image.cam_from_world().matrix() @ np.append(point, 1)
            track.add_element(image.image_id, len(keypoints[image.image_id]))
            keypoints[image.image_id].append(
                pycolmap.Point2D(rec.cameras[image.camera_id].img_from_cam(cam))
            )
        tracks.append(track)
    for i, points in keypoints.items():
        rec.images[i].points2D = pycolmap.Point2DList(points)
    for point, track in zip(xyz, tracks, strict=True):
        # The stored position is off, as one that a held-out photo pulled would be.
        rec.add_point3D(point + 0.05, track, np.array([200, 0, 0], np.uint8))
    rec.write_binary(str(model))
    images = tmp_path / "images"
    images.mkdir()
    for name in ids:
        colour = (200, 0, 0) if name == held else (0, 90, 0)
        Image.new("RGB", (640, 480), colour).save(images / name)
    train = tmp_path / "train.json"
    train.write_text(json.dumps([n for n in ids if n != held]))

    bench.main(
        ["train-points", str(model), str(images), str(tmp_path / "out"), "--train", str(train)]
    )

    out = pycolmap.Reconstruction(str(tmp_path / "out"))
    assert len(out.points3D) == 1
    point = next(iter(out.points3D.values()))
    assert {out.images[e.image_id].name for e in point.track.elements} == {
        "0000.png",
        "0001.png",
        "0002.png",
    }
    np.testing.assert_allclose(point.xyz, xyz[0], atol=1e-3)
    assert point.color.tolist() == [0, 90, 0]
    assert not any(p.has_point3D() for p in out.images[ids[held]].points2D)


@pytest.mark.parametrize("found", [["a"], ["a", "b", "c"]])
def test_photos_are_scored_on_exactly_the_held_out_set(tmp_path: Path, found: list[str]) -> None:
    """A method that renders only the easy views must not be scored on those."""
    pytest.importorskip("PIL")
    for folder, names in (("gt", ["a", "b"]), ("rgb", found)):
        (tmp_path / folder).mkdir()
        for name in names:
            (tmp_path / folder / f"{name}.png").touch()
    split = tmp_path / "transforms.json"
    split.write_text(json.dumps({"test_filenames": ["images/a.jpg", "images/b.jpg"]}))
    with pytest.raises(SystemExit, match="exactly the 2 held-out"):
        bench.main(
            ["photos", str(tmp_path / "gt"), str(tmp_path / "rgb"), "--split", str(split),
             "--out", str(tmp_path / "score")]
        )  # fmt: skip


def test_an_all_black_render_keeps_its_place() -> None:
    pytest.importorskip("cv2")
    pytest.importorskip("scipy")
    photo = np.random.default_rng(2).uniform(0, 1, (96, 96, 3))
    out, shift = bench.small_align(np.zeros_like(photo), photo)
    assert not out.any() and not shift.any()


def test_report_shows_the_scores_of_photos(tmp_path: Path) -> None:
    path = tmp_path / "metrics.json"
    metrics = {"scene": "garden", "method": {"name": "splat"}, "images": {"psnr": 27.125}}
    path.write_text(json.dumps(metrics))
    assert "| garden | splat | 27.125 |" in bench.report([path])


def _glb(gltf: dict, binary: bytes) -> bytes:
    js = json.dumps(gltf).encode()
    js += b" " * (-len(js) % 4)
    binary += b"\0" * (-len(binary) % 4)
    body = struct.pack("<II", len(js), 0x4E4F534A) + js
    body += struct.pack("<II", len(binary), 0x004E4942) + binary
    return b"glTF" + struct.pack("<II", 2, 12 + len(body)) + body


def test_metal_rough_as_base_colour_applies_factors(tmp_path: Path) -> None:
    """glTF multiplies each metallicRoughness channel by its factor; a material without the
    texture shows its factors, encoded so that the unlit sRGB render reads them back."""
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(np.full((2, 2, 3), (0, 200, 100), np.uint8)).save(buf, "PNG")
    png = buf.getvalue()
    gltf = {
        "asset": {"version": "2.0"},
        "buffers": [{"byteLength": len(png)}],
        "bufferViews": [{"buffer": 0, "byteLength": len(png)}],
        "images": [{"bufferView": 0, "mimeType": "image/png"}],
        "textures": [{"source": 0}],
        "materials": [
            {
                "pbrMetallicRoughness": {
                    "metallicRoughnessTexture": {"index": 0},
                    "roughnessFactor": 0.5,
                },
                "occlusionTexture": {"index": 0},
            },
            {"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "roughnessFactor": 0.25}},
        ],
    }
    src = tmp_path / "mesh.glb"
    src.write_bytes(_glb(gltf, png))
    out = tmp_path / "out" / "mesh_mr.glb"
    assert bench.metal_rough_as_base_colour(src, out) == "factors+metallicRoughness"
    mats = bench.read_glb(out)[0]["materials"]
    baked = mats[0]["pbrMetallicRoughness"]
    assert "metallicRoughnessTexture" not in baked and "occlusionTexture" not in mats[0]
    image = bench.read_glb(out)[0]["images"][-1]["uri"]
    assert baked["baseColorTexture"]["index"] == 1
    assert np.asarray(Image.open(out.parent / image))[0, 0].tolist() == [0, 100, 100]
    constant = mats[1]["pbrMetallicRoughness"]
    assert "baseColorTexture" not in constant
    shown = bench.linear_to_srgb(np.array(constant["baseColorFactor"][1:3]))
    np.testing.assert_allclose(shown, [0.25, 1.0])
    bare = tmp_path / "bare.glb"
    bare.write_bytes(_glb({"asset": {"version": "2.0"}}, b""))
    assert bench.metal_rough_as_base_colour(bare, tmp_path / "bare_mr.glb") is None


def test_best_shift_recovers_sub_pixel_shift_of_a_silhouette() -> None:
    pytest.importorskip("scipy")

    def disc(cx: float, cy: float, r: float = 9.0, ss: int = 8) -> np.ndarray:
        x, y = np.meshgrid((np.arange(48 * ss) + 0.5) / ss, (np.arange(40 * ss) + 0.5) / ss)
        inside = ((x - cx) ** 2 + 0.6 * (y - cy) ** 2 < r**2).astype(float)
        return inside.reshape(40, ss, 48, ss).mean(axis=(1, 3))

    shift = np.array([2.3, -1.6])
    found = bench.best_shift(disc(22.0, 20.0), disc(22.0 + shift[0], 20.0 + shift[1]))
    np.testing.assert_allclose(found, shift, atol=0.05)


def test_separate_shifts_flags_the_camera_off_the_global_move() -> None:
    """A moved mesh shifts every view by its projection Jacobian; one camera's own error is left
    as its residual and flagged."""
    centre = np.zeros(3)
    frames = []
    for k in range(16):
        a = 2 * math.pi * k / 16
        eye = np.array([10 * math.cos(a), 10 * math.sin(a), 4.0])
        c2w = bench.look_at(eye, centre, np.array([0.0, 0.0, 1.0]))
        frames.append({"name": f"{k:02d}", "fx": 800.0, "fy": 800.0, "c2w": c2w.tolist()})
    move = np.array([0.02, -0.01, 0.015])
    views = [{"shift": (bench.projection_jacobian(centre, f) @ move).tolist()} for f in frames]
    views[5]["shift"][0] += 4.0
    fit = bench.separate_shifts(views, frames, centre)
    np.testing.assert_allclose(fit["centre_move"], move, atol=1e-6)
    assert [v["flagged"] for v in views] == [k == 5 for k in range(16)]
    assert views[5]["residual_px"] == pytest.approx(4.0, abs=1e-6)


def test_fetch_unpacks_a_packed_scene_without_host_paths(tmp_path: Path) -> None:
    scene = tmp_path / "build" / "toy"
    (scene / "reference" / "gt_backup" / "old").mkdir(parents=True)
    (scene / "input" / "images").mkdir(parents=True)
    (scene / "input" / "images" / "0001.png").write_bytes(b"png")
    (scene / "reference" / "gt_backup" / "old" / "gt_mesh.npz").write_bytes(b"old")
    meta = {"tier": "real", "source": "/home/someone/captures/toy", "gt_mesh": "/data/gt/toy.ply"}
    (scene / "reference" / "scene.json").write_text(json.dumps(meta))
    tar = tmp_path / "dist" / "toy.tar"
    digest = bench.pack_scene(scene, tar)
    assert bench.pack_scene(scene, tmp_path / "again" / "toy.tar") == digest
    table = tmp_path / "scenes.tsv"

    def write_table(sha: str) -> None:
        table.write_text(f"scene\turl\tsha256\tbytes\ntoy\t{tar.as_uri()}\t{sha}\t3\n")

    write_table("0" * 64)
    with pytest.raises(SystemExit, match="sha256"):
        bench.fetch_scenes(table, tmp_path / "root")
    write_table(digest)
    bench.fetch_scenes(table, tmp_path / "root")
    got = tmp_path / "root" / "scenes" / "toy"
    assert (got / "input" / "images" / "0001.png").read_bytes() == b"png"
    assert not (got / "reference" / "gt_backup").exists()
    fetched = json.loads((got / "reference" / "scene.json").read_text())
    assert fetched == {"tier": "real", "source": "toy", "gt_mesh": "toy.ply"}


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
