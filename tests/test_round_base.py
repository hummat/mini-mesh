"""Behaviour tests of the round-base replacement on a small synthetic figure."""

from __future__ import annotations

import importlib.util
import io
import json
import sys
from dataclasses import replace
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
from PIL import Image, ImageDraw

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load(name: str) -> ModuleType:
    if str(SCRIPTS) not in sys.path:
        sys.path.insert(0, str(SCRIPTS))
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclasses look their module up
    spec.loader.exec_module(module)
    return module


round_base = _load("round_base")

LOWER, UPPER, HEIGHT, AROUND = 1.0, 0.9, 0.3, 72


def _part(name: str, vertices: np.ndarray, faces: np.ndarray, material: int | None):
    attributes = {"POSITION": vertices.astype(np.float32)}
    return round_base.Part(name, attributes, faces, material, set(), np.eye(4), vertices)


def _revolve(line: list[tuple[float, float]]) -> tuple[np.ndarray, np.ndarray]:
    """The (radius, height) LINE turned round z, faces looking away from the axis."""
    angle = np.linspace(0, 2 * np.pi, AROUND, endpoint=False)
    v = np.array([[r * np.cos(a), r * np.sin(a), h] for r, h in line for a in angle])
    j, row = np.arange(AROUND), np.arange(len(line) - 1)[:, None] * AROUND
    a, b = row + j, row + (j + 1) % AROUND
    f = np.concatenate(
        [np.stack([a, b, b + AROUND], -1), np.stack([a, b + AROUND, a + AROUND], -1)]
    ).reshape(-1, 3)
    return v, f


def _rows(a: tuple[float, float], b: tuple[float, float], n: int) -> list[tuple[float, float]]:
    return [(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t) for t in np.linspace(0, 1, n)]


def _figure(path: Path) -> np.ndarray:
    """A figure on a base with holes in its rim, and a flap that hangs over the edge; returns the
    flap's vertices beyond the rim."""
    plinth = _revolve(
        _rows((0.001, 0), (LOWER, 0), 8)
        + _rows((LOWER, 0), (UPPER, HEIGHT), 7)[1:]
        + _rows((UPPER, HEIGHT), (0.001, HEIGHT), 8)[1:]
    )
    v, f = plinth
    centre = v[f].mean(1)
    wall = (np.hypot(*centre[:, :2].T) > 0.88) & (centre[:, 2] > 0.02) & (centre[:, 2] < 0.28)
    around = np.degrees(np.arctan2(centre[:, 1], centre[:, 0]))
    holes = wall & ((np.abs(around - 20) < 15) | (np.abs(around + 100) < 20))
    f = f[~holes]
    body = _revolve([(0.001, HEIGHT), (0.25, HEIGHT), (0.25, 2.0), (0.001, 2.0)])

    # a flap from the body out over the rim, ending below the top of the base
    xs, ys = np.linspace(0.25, 1.35, 23), np.linspace(-0.15, 0.15, 5)
    heights = np.interp(xs, [0.25, 1.0, 1.35], [0.9, 0.42, 0.12])
    flap_v = np.array([[x, y, z] for x, z in zip(xs, heights, strict=True) for y in ys])
    cell = np.arange(22)[:, None] * 5 + np.arange(4)
    flap_f = np.concatenate(
        [np.stack([cell, cell + 5, cell + 6], -1), np.stack([cell, cell + 6, cell + 1], -1)]
    ).reshape(-1, 3)

    parts = []
    for i, (name, (vertices, faces)) in enumerate(
        {"plinth": (v, f), "body": body, "flap": (flap_v, flap_f)}.items()
    ):
        used, packed = np.unique(faces, return_inverse=True)
        parts.append(_part(name, vertices[used], packed.reshape(-1, 3), int(i > 0)))
    tan = {"pbrMetallicRoughness": {"baseColorFactor": [0.3, 0.2, 0.1, 1], "metallicFactor": 0}}
    red = {"pbrMetallicRoughness": {"baseColorFactor": [0.6, 0.0, 0.0, 1]}}
    round_base.write_glb(path, {"asset": {"version": "2.0"}}, b"", parts, [tan, red])
    return flap_v[flap_v[:, 0] > LOWER + 0.05]


def _read(path: Path) -> dict:
    return {p.name: p for p in round_base.parts_of(*round_base.read_glb(path))}


@pytest.mark.slow
def test_torn_rim_is_replaced_and_what_hangs_over_it_stays(tmp_path: Path) -> None:
    hanging = _figure(tmp_path / "in.glb")

    done = round_base.round_base(tmp_path / "in.glb", tmp_path / "out.glb")

    assert np.allclose([done.base.lower, done.base.upper], [LOWER, UPPER], atol=0.02)
    assert abs(done.base.height - HEIGHT) < 0.02
    assert done.closed or not done.input_closed
    assert done.top_kept > 0.99
    out = _read(tmp_path / "out.glb")
    assert round_base.closed([out["base"]])
    # what is left of the old rim lies inside the new one, so none of its edges or spikes shows
    old = out["plinth"].position
    assert (np.hypot(old[:, 0], old[:, 1]) <= done.base.radius(old[:, 2]) + 1e-3).all()
    flap = out["flap"].position
    for point in hanging:
        assert np.linalg.norm(flap - point, axis=1).min() < 1e-5


def _highest(path: Path, x: float, y: float) -> float:
    """Height of the topmost surface of the model at PATH above the point (X, Y)."""
    found = []
    for part in _read(path).values():
        t = part.position[part.faces]
        u, v, p = t[:, 1, :2] - t[:, 0, :2], t[:, 2, :2] - t[:, 0, :2], (x, y) - t[:, 0, :2]
        det = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
        flat = np.abs(det) > 1e-12  # walls seen from above are lines
        a = (p[:, 0] * v[:, 1] - p[:, 1] * v[:, 0])[flat] / det[flat]
        b = (u[:, 0] * p[:, 1] - u[:, 1] * p[:, 0])[flat] / det[flat]
        hit = (a >= -1e-9) & (b >= -1e-9) & (a + b <= 1 + 1e-9)
        h = t[flat, :, 2]
        found += list((h[:, 0] + a * (h[:, 1] - h[:, 0]) + b * (h[:, 2] - h[:, 0]))[hit])
    return max(found)


def test_ground_that_dips_inside_the_rim_stays_on_top_and_its_holes_stay_closed(
    tmp_path: Path,
) -> None:
    low = 0.3 * HEIGHT
    v, f = _revolve(
        _rows((0.001, 0), (LOWER, 0), 8)
        + _rows((LOWER, 0), (UPPER, HEIGHT), 7)[1:]
        + _rows((UPPER, HEIGHT), (0.7, HEIGHT), 4)[1:]
        + _rows((0.7, HEIGHT), (0.55, low), 3)[1:]
        + _rows((0.55, low), (0.001, low), 8)[1:]
    )
    centre = v[f].mean(1)
    hole = (np.abs(centre[:, 0] - 0.4) < 0.1) & (np.abs(centre[:, 1]) < 0.1)
    f = f[~(hole & (centre[:, 2] > 0.5 * low))]
    used, packed = np.unique(f, return_inverse=True)
    ground = _part("plinth", v[used], packed.reshape(-1, 3), 0)
    body = _part("body", *_revolve([(0.001, low), (0.25, low), (0.25, 2.0), (0.001, 2.0)]), 0)
    tan = {"pbrMetallicRoughness": {"baseColorFactor": [0.3, 0.2, 0.1, 1]}}
    asset = {"asset": {"version": "2.0"}}
    round_base.write_glb(tmp_path / "in.glb", asset, b"", [ground, body], [tan])

    done = round_base.round_base(tmp_path / "in.glb", tmp_path / "out.glb")

    assert abs(done.base.height - HEIGHT) < 0.02
    for x, y in ((-0.4, 0.01), (0.01, 0.45), (-0.01, -0.5)):
        assert abs(_highest(tmp_path / "out.glb", x, y) - low) < 1e-3
    # through the hole: the new base, under the ground
    assert 0 < _highest(tmp_path / "out.glb", 0.4, 0.01) < 0.5 * low


@pytest.mark.slow
def test_a_base_the_photos_show_smaller_still_gets_the_old_rim_colour(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _figure(tmp_path / "in.glb")
    monkeypatch.setattr(
        round_base,
        "refine",
        lambda base, frame: replace(base, lower=0.94 * base.lower, upper=0.94 * base.upper),
    )

    done = round_base.round_base(
        tmp_path / "in.glb", tmp_path / "out.glb", frame=tmp_path / "mesh_frame.json"
    )

    assert abs(done.base.lower - 0.94 * LOWER) < 0.02
    out = _read(tmp_path / "out.glb")
    doc, _ = round_base.read_glb(tmp_path / "out.glb")
    rim = doc["materials"][out["base"].material]["pbrMetallicRoughness"]["baseColorFactor"]
    assert np.allclose(rim[:3], [0.3, 0.2, 0.1], atol=0.01)
    old = out["plinth"].position
    assert (np.hypot(old[:, 0], old[:, 1]) <= done.base.radius(old[:, 2]) + 1e-3).all()


@pytest.mark.parametrize(
    ("degrees", "higher"), [(1.4, 0), (3.5, 0), (0, 0.03)], ids=["tilted", "very", "cameras low"]
)
def test_a_base_seen_almost_level_keeps_its_size_and_stands_upright(
    tmp_path: Path, degrees: float, higher: float
) -> None:
    """Measured at a tilt of DEGREES, and photographed from a little HIGHER than the cameras say."""
    ring = np.linspace(0, 2 * np.pi, 180, endpoint=False)
    circle = np.stack([np.cos(ring), np.sin(ring), 0 * ring], 1)
    rims = np.vstack([LOWER * circle, UPPER * circle + [0, 0, HEIGHT]])

    def pose(turn: float, up: float) -> list[list[float]]:
        back = np.array([np.cos(turn), np.sin(turn), up]) / np.hypot(1, up)
        right = np.array([-np.sin(turn), np.cos(turn), 0.0])
        return np.stack([right, np.cross(back, right), back, 30 * back], 1).tolist()

    frames = []
    for i, turn in enumerate(np.linspace(0, 2 * np.pi, 24, endpoint=False)):
        # almost level with the base, where a tilt looks most like another size
        camera = {"c2w": pose(turn, 0.03), "fx": 4500, "fy": 4500, "cx": 200, "cy": 150}
        camera["distortion"] = [0.0] * 6
        seen = {**camera, "c2w": pose(turn, 0.03 + higher)}
        uv = round_base.mesh_frame.project(rims, seen)[0]
        outline = uv[round_base.ConvexHull(uv).vertices]
        picture = Image.new("L", (400, 300))
        ImageDraw.Draw(picture).polygon([tuple(p) for p in outline], fill=255)
        picture.save(tmp_path / f"{i}.png")
        frames.append({**camera, "mask": str(tmp_path / f"{i}.png")})
    frame = tmp_path / "mesh_frame.json"
    frame.write_text(json.dumps({"frames": frames}), encoding="utf-8")
    tilt = np.radians(degrees)
    axis = np.array([np.sin(tilt), 0, np.cos(tilt)])
    base = round_base.Base(axis, np.zeros(3), HEIGHT, LOWER, UPPER, 1.0, 0.0)

    found = round_base.refine(base, frame)

    assert found.lower == LOWER, "the tilt or the deeper bow was read as another size"
    assert np.degrees(np.arccos(min(1.0, found.axis[2]))) < 0.5, "the base was left tilted"


@pytest.mark.slow
def test_rim_colour_is_read_through_integer_uvs(tmp_path: Path) -> None:
    _figure(tmp_path / "in.glb")
    doc, blob = round_base.read_glb(tmp_path / "in.glb")
    parts = round_base.parts_of(doc, blob)
    # a texture that is green on the right half, where the UVs point, and red in the corner
    # that raw integers wrap to
    texture = np.zeros((4, 4, 3), np.uint8)
    texture[:, :2], texture[:, 2:] = (200, 0, 0), (0, 200, 0)
    png = io.BytesIO()
    Image.fromarray(texture).save(png, "PNG")
    plinth = next(p for p in parts if p.name == "plinth")
    uv = np.full((len(plinth.position), 2), 3 * 65535 // 4, np.uint16)
    plinth.attributes["TEXCOORD_0"] = uv
    plinth.normalized.add("TEXCOORD_0")
    source = {
        "asset": {"version": "2.0"},
        "images": [{"mimeType": "image/png", "bufferView": 0}],
        "textures": [{"source": 0}],
        "bufferViews": [{"byteOffset": 0, "byteLength": len(png.getvalue())}],
    }
    materials = doc["materials"]
    materials[0] = {"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}
    round_base.write_glb(tmp_path / "uv.glb", source, png.getvalue(), parts, materials)

    round_base.round_base(tmp_path / "uv.glb", tmp_path / "out.glb")

    out_doc, _ = round_base.read_glb(tmp_path / "out.glb")
    out = _read(tmp_path / "out.glb")
    rim = out_doc["materials"][out["base"].material]["pbrMetallicRoughness"]["baseColorFactor"]
    assert rim[1] > 0.5 and rim[0] < 0.01
    assert out["plinth"].attributes["TEXCOORD_0"].dtype == np.uint16


@pytest.mark.slow
def test_diameter_gives_the_base_its_real_size(tmp_path: Path) -> None:
    _figure(tmp_path / "in.glb")

    round_base.round_base(tmp_path / "in.glb", tmp_path / "out.glb", diameter=25)

    base = _read(tmp_path / "out.glb")["base"].position
    assert abs(np.ptp(base[:, 0]) - 0.025) < 0.0003
    # the picture sheet undoes the scale to lay the run's cameras over the model
    scale = round_base.read_glb(tmp_path / "out.glb")[0]["asset"]["extras"]["mini_mesh_scale"]
    before = _read(tmp_path / "in.glb")["plinth"].position
    after = _read(tmp_path / "out.glb")["plinth"].position
    assert abs(np.ptp(after[:, 1]) / scale - np.ptp(before[:, 1])) < 0.1 * np.ptp(before[:, 1])


@pytest.mark.slow
def test_a_model_without_a_round_base_is_left_alone(tmp_path: Path) -> None:
    v, f = _revolve([(np.sin(a), 1 - np.cos(a)) for a in np.linspace(0.01, np.pi - 0.01, 40)])
    ball = _part("ball", v, f, None)
    mesh = tmp_path / "ball.glb"
    round_base.write_glb(mesh, {"asset": {"version": "2.0"}}, b"", [ball], [])
    before = mesh.read_bytes()

    assert round_base.main([str(mesh)]) == round_base.REFUSED

    assert mesh.read_bytes() == before
    assert not (tmp_path / "ball.round.glb").exists()
