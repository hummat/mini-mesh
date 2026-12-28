"""The viewer's coordinate frames: every layer must land on the pixels it was made from.

A dropped scale, a swapped axis or an inverted edge shows a plausible scene in the wrong place, so
these tests go through the fixture's files, whose frames all differ (viewer/fixture/make.py).
"""

from __future__ import annotations

import json
import shutil
import struct
from pathlib import Path

import numpy as np
import pytest
from mini_mesh_viewer import colmap_model
from mini_mesh_viewer.artifacts import geometry_frame
from mini_mesh_viewer.datasets import Library, find_datasets
from mini_mesh_viewer.frames import transforms_camera, transforms_edges, turn_up
from mini_mesh_viewer.protocol import Artifact, Camera, CompareManifest, PrepScene, SfmScene
from PIL import Image

from tests.test_clean_mesh import _load

REPO = Path(__file__).resolve().parents[1]
FIXTURE = REPO / "viewer" / "fixture" / "data"
STATUE = FIXTURE / "statue"
RUN = STATUE / ".mini-mesh/runs/20261221T120000Z-0f1c7e5a/attempts/1"

mesh_frame = _load("mesh_frame")


@pytest.fixture(autouse=True)
def _cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))


def _matrix(values: list[float]) -> np.ndarray:
    return np.reshape(values, (4, 4))


def _move(matrix: np.ndarray, points: np.ndarray) -> np.ndarray:
    return points @ matrix[:3, :3].T + matrix[:3, 3]


def _pixels(points: np.ndarray, camera: Camera) -> np.ndarray:
    """OpenCV projection, as the browser does it."""
    x, y, z = _move(np.linalg.inv(_matrix(camera.c2w)), points).T
    assert (z > 0).all()
    x, y = x / z, y / z
    if camera.distortion:
        k1, k2, p1, p2, k3, _ = camera.distortion.params
        r2 = x * x + y * y
        radial = 1 + k1 * r2 + k2 * r2**2 + k3 * r2**3
        x, y = (
            x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x),
            y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y,
        )
    return np.stack([camera.fx * x + camera.cx, camera.fy * y + camera.cy], -1)


def _vertices(glb: Path) -> np.ndarray:
    data = glb.read_bytes()
    length = struct.unpack_from("<I", data, 12)[0]
    accessor = json.loads(data[20 : 20 + length])["accessors"][0]
    return np.frombuffer(data, "<f4", accessor["count"] * 3, 28 + length).reshape(-1, 3)


def _assert_covers_mask(points: np.ndarray, camera: Camera, mask: Path) -> None:
    """The POINTS, corners of the object's boxes, span the object's outline in CAMERA."""
    with Image.open(mask) as image:
        rows, cols = np.nonzero(np.asarray(image) > 127)
    uv = _pixels(points, camera)
    np.testing.assert_allclose(uv.min(0), [cols.min(), rows.min()], atol=1.5)
    np.testing.assert_allclose(uv.max(0), [cols.max() + 1, rows.max() + 1], atol=1.5)


def _scan() -> list[Artifact]:
    dataset = next(d for d in find_datasets({"data": FIXTURE}) if d.relpath == "statue")
    return Library({"data": FIXTURE}, REPO).scan(dataset)[0].artifacts


def test_meshes_and_cameras_meet_in_every_frame(tmp_path: Path) -> None:
    artifacts = _scan()
    edges = {(e.from_, e.to): _matrix(e.matrix) for a in artifacts for e in a.edges}
    to_train = edges["sfm/final", "train/statue/neus-facto"]
    mesh = _vertices(STATUE / "train/statue/neus-facto/run/mesh.clean.glb")
    in_sfm = _move(np.linalg.inv(to_train), mesh)
    in_data = _move(edges["sfm/final", "data"], in_sfm)

    sfm_json = next((tmp_path / "cache").rglob("sfm.json"))
    sfm = {c.name: c for c in SfmScene.model_validate_json(sfm_json.read_bytes()).cameras}
    prep_json = RUN / "artifacts/prep/prep.json"
    prep = {f.name: f.camera for f in PrepScene.model_validate_json(prep_json.read_bytes()).frames}
    assert prep["frame_00007"] is None and "0007.png" not in sfm
    for name in ("0001", "0009", "0020"):
        mask = STATUE / "masks" / f"{name}.png"
        _assert_covers_mask(in_sfm, sfm[f"{name}.png"], mask)
        camera = prep[f"frame_{int(name):05d}"]
        assert camera is not None
        _assert_covers_mask(in_data, camera, mask)

    # On screen the object stands on its block: +Y is up for both ways to get there.
    for frame, points in (("sfm/final", in_sfm), ("data", in_data)):
        shown = _move(edges[frame, "display"], points)
        base, top = shown[:20, 1], shown[24:, 1]  # block, tower
        assert top.max() > base.max()
        assert np.ptp(shown[:, 1]) > 0.9 * np.linalg.norm(points.max(0) - points.min(0)) / 2


def test_a_model_scaled_to_real_size_still_meets_the_cameras(tmp_path: Path) -> None:
    """round_base.py --diameter records the scale in the GLB; the cameras keep the old one."""
    run = tmp_path / "scan/train/scan/neus-grid/run"
    run.mkdir(parents=True)
    transform = np.eye(4)[:3].tolist()
    (run / "mesh_frame.json").write_text(json.dumps({"transform": transform, "scale_factor": 2.0}))

    def placed(name: str, extras: dict) -> np.ndarray:
        doc = json.dumps({"asset": {"version": "2.0", "extras": extras}}).encode()
        doc += b" " * (-len(doc) % 4)
        head = struct.pack("<4sII", b"glTF", 2, 20 + len(doc))
        (run / name).write_bytes(head + struct.pack("<I4s", len(doc), b"JSON") + doc)
        relpath = f"train/scan/neus-grid/run/{name}"
        frame, edges = geometry_frame(relpath, tmp_path / "scan", [tmp_path])
        point, at = np.array([[1.0, 2.0, 3.0]]), frame
        while at != "sfm/final":
            step = next(e for e in edges if at in (e.from_, e.to))
            edges.remove(step)
            forward = step.from_ == at
            matrix = _matrix(step.matrix)
            point = _move(matrix if forward else np.linalg.inv(matrix), point)
            at = step.to if forward else step.from_
        return point

    plain = placed("mesh.clean.glb", {})
    np.testing.assert_allclose(placed("mesh.round.glb", {"mini_mesh_scale": 0.25}), plain * 4)


def test_comparison_places_a_run_on_the_ground_truth() -> None:
    folder = FIXTURE / "comparison"
    scene = CompareManifest.model_validate_json((folder / "manifest.json").read_bytes()).assets[0]
    panes = {p.name: p for p in scene.panes}
    assert [p.gt for p in scene.panes] == [True, False, False]
    box = {name: _move(_matrix(p.matrix), _vertices(folder / p.mesh)) for name, p in panes.items()}
    for bound in (np.min, np.max):
        np.testing.assert_allclose(bound(box["mini-mesh"], 0), bound(box["GT"], 0), atol=1e-3)
    assert panes["mini-mesh"].scores["F@0.25"] == 0.91


def test_transforms_json_with_distortion_scale_and_frame_intrinsics() -> None:
    pose = np.eye(4)
    pose[:3, :3] = turn_up(np.array([0.3, 0.5, -0.8]))
    pose[:3, 3] = [0.5, -2, 1]
    lens = {"k1": 0.1, "k2": -0.02, "k3": 0.005, "p1": 0.01, "p2": -0.004}
    frame = {"file_path": "images/a.png", "transform_matrix": pose.tolist(), "cx": 81.0, "w": 170}
    meta = {
        "w": 160, "h": 120, "fl_x": 150, "fl_y": 140, "cx": 70, "cy": 65, **lens,
        "applied_transform": [[1, 0, 0, 1], [0, 0, 1, 2], [0, -1, 0, 3]],
        "applied_scale": 0.5,
        "frames": [frame],
    }  # fmt: skip
    camera = transforms_camera(meta, frame)
    assert (camera.width, camera.height, camera.cx) == (170, 120, 81)
    points = pose[:3, 3] + np.array([[0.4, 0.3, -2], [-0.5, 0.2, -3]]) @ pose[:3, :3].T
    old = {
        "c2w": pose[:3], "fx": 150, "fy": 140, "cx": 81, "cy": 65,
        "distortion": [lens["k1"], lens["k2"], lens["k3"], 0, lens["p1"], lens["p2"]],
    }  # fmt: skip
    np.testing.assert_allclose(_pixels(points, camera), mesh_frame.project(points, old)[0])

    to_data = next(e for e in transforms_edges(meta) if e.to == "data")
    moved = _move(_matrix(to_data.matrix), np.array([[1.0, 2, 3]]))
    np.testing.assert_allclose(moved, [[0.5 * (1 + 1), 0.5 * (3 + 2), 0.5 * (-2 + 3)]])
    assert to_data.scale == pytest.approx(0.5)


@pytest.mark.parametrize("up", [[0, 1, 0], [0, -1, 0], [1, 0, 0], [0.2, -0.7, 0.9]])
def test_any_camera_up_turns_onto_y(up: list[float]) -> None:
    rotation = turn_up(np.array(up, float))
    np.testing.assert_allclose(rotation @ up / np.linalg.norm(up), [0, 1, 0], atol=1e-12)
    np.testing.assert_allclose(rotation @ rotation.T, np.eye(3), atol=1e-12)
    assert np.linalg.det(rotation) == pytest.approx(1)


def test_text_model_reads_like_the_binary_one_and_a_cut_off_model_is_refused(
    tmp_path: Path,
) -> None:
    binary = STATUE / "sparse" / "0"
    model = colmap_model.read_model(binary)
    lens = model.cameras[1]
    params = " ".join(map(str, lens.params))
    (tmp_path / "cameras.txt").write_text(f"# c\n1 {lens.model} 160 120 {params}\n")
    raw = (binary / "images.bin").read_bytes()
    count, offset, lines = struct.unpack_from("<Q", raw)[0], 8, ["# images"]
    for _ in range(count):
        values = struct.unpack_from("<i7di", raw, offset)
        end = raw.index(b"\0", offset + 64)
        lines += [" ".join(map(str, values)) + " " + raw[offset + 64 : end].decode(), ""]
        offset = end + 9
    (tmp_path / "images.txt").write_text("\n".join(lines) + "\n")
    rows = [
        f"{i} {' '.join(map(repr, p))} {' '.join(map(str, c))} 0.5"
        for i, (p, c) in enumerate(zip(model.points.tolist(), model.colours.tolist(), strict=True))
    ]
    (tmp_path / "points3D.txt").write_text("\n".join(rows) + "\n")
    text = colmap_model.read_model(tmp_path)
    assert [i.name for i in text.images] == [i.name for i in model.images]
    np.testing.assert_allclose([i.c2w for i in text.images], [i.c2w for i in model.images])
    np.testing.assert_array_equal(text.points, model.points)
    np.testing.assert_array_equal(text.colours, model.colours)

    broken = tmp_path / "broken"
    shutil.copytree(binary, broken)
    (broken / "images.bin").write_bytes(raw[: len(raw) // 2])
    with pytest.raises(ValueError):
        colmap_model.read_model(broken)
