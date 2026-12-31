"""Tests for creating a model from pictures (scripts/create.py), with a stand-in generator."""

from __future__ import annotations

import fcntl
import json
import runpy
import struct
import sys
import types
from pathlib import Path

import httpx
import numpy as np
import pytest
from PIL import Image

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import create  # noqa: E402
import create_cameras as cameras  # noqa: E402

# An L-shaped block: no two of its sides look alike.
BLOCK = [((-0.5, -0.5, -0.2), (0.1, 0.5, 0.2)), ((0.1, -0.5, -0.2), (0.4, -0.1, 0.5))]


def _photo(path: Path, azimuth: float, elevation: float = 0.0, shift: int = 0) -> Path:
    """The block on a transparent ground, from AZIMUTH, SHIFT pixels off the picture's middle."""
    points = np.concatenate(
        [
            np.stack(
                np.meshgrid(*(np.linspace(a, b, 60) for a, b in zip(low, high, strict=True))), -1
            ).reshape(-1, 3)
            for low, high in BLOCK
        ]
    )
    axes, focal = cameras.rotation(azimuth, elevation), 700.0
    eye = 5 * axes[:, 2]
    p = (points - eye) @ axes
    u = (focal * p[:, 0] / -p[:, 2] + 150 + shift).round().astype(int)
    v = (-focal * p[:, 1] / -p[:, 2] + 120).round().astype(int)
    rgba = np.zeros((240, 300, 4), np.uint8)
    for du in range(3):
        for dv in range(3):
            rgba[v + dv, u + du] = (180, 90, 40, 255)
    Image.fromarray(rgba).save(path)
    return path


METAL = {"metallicFactor": 1.0, "metallicRoughnessTexture": {"index": 0}}


def _glb(path: Path) -> None:
    document = {"asset": {"version": "2.0"}, "scenes": [{"nodes": [0]}], "nodes": [{}]}
    document["materials"] = [{"pbrMetallicRoughness": METAL, "alphaMode": "BLEND"}]
    text = json.dumps(document).encode()
    text += b" " * (-len(text) % 4)
    path.write_bytes(
        struct.pack("<4sII", b"glTF", 2, 28 + len(text) + 4)
        + struct.pack("<I4s", len(text), b"JSON")
        + text
        + struct.pack("<I4s", 4, b"BIN\0")
        + b"mesh"
    )


def _document(glb: Path) -> dict:
    data = glb.read_bytes()
    return json.loads(data[20 : 20 + struct.unpack_from("<I", data, 12)[0]])


@pytest.fixture
def generator(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    """An installed generator that writes an empty mesh, and an image model that draws the block;
    the list collects the jobs they got."""
    home = tmp_path / "home"
    (home / "pixal3d").mkdir(parents=True)
    (home / "pixal3d" / "installed.json").write_text("{}")
    monkeypatch.setenv("MINI_MESH_CREATE_HOME", str(home))
    jobs: list[dict] = []

    def run(command: list, log: Path | None, allow: tuple = ()) -> int:
        words = [str(word) for word in command]
        words = words[3:] if words[0] == "uv" else words[1:]
        if words[0].endswith("generate.py"):
            jobs.append(json.loads(Path(words[1]).read_text()))
            out = Path(jobs[-1]["output"])
            if jobs[-1].get("backend") == "nano-banana":
                _photo(out, create.SIDES[out.stem])
            else:
                _glb(out)
            result = {"models": ["m@1"], "settings": {}, "times": {}, "gpu_gib": 1, "ram_gib": 1}
            (Path(words[1]).parent / "result.json").write_text(json.dumps(result))
        elif words[0].endswith("clean_mesh.py"):
            Path(words[-1]).write_bytes(Path(words[1]).read_bytes())
        elif words[0].endswith("round_base.py"):
            _glb(Path(words[3]))
            jobs.append({"round_base": words[4:]})
        elif not words[0].endswith(("web_copy.py", "sheet.py")):
            raise AssertionError(f"unexpected command {words}")
        return 0

    monkeypatch.setattr(create, "run", run)
    monkeypatch.setattr(create, "card_image", lambda: False)
    return jobs


def _state(project: Path, capsys: pytest.CaptureFixture[str]) -> dict:
    capsys.readouterr()
    assert create.main(["status", str(project), "--json"]) == 0
    return json.loads(capsys.readouterr().out)


def test_a_base_diameter_gives_an_exact_base_of_that_size(
    tmp_path: Path, generator: list[dict], capsys: pytest.CaptureFixture[str]
) -> None:
    project, photo = tmp_path / "block", _photo(tmp_path / "a.png", 0)
    assert create.main(["new", str(project), str(photo)]) == 0

    assert create.main(["model", str(project), "--base-diameter", "25"]) == 0

    assert generator[-1] == {"round_base": ["--diameter", "25.0"]}
    result = _state(project, capsys)["models"][0]
    assert result["settings"]["round_base"] == {"diameter_mm": 25.0}


def test_a_photo_of_a_scan_names_the_scan(tmp_path: Path, generator: list[dict]) -> None:
    scan = tmp_path / "scan"
    (scan / "images").mkdir(parents=True)
    (scan / "transforms.json").write_text("{}")
    for name, photo in (
        ("of-scan", _photo(scan / "images" / "a.png", 0)),
        ("alone", _photo(tmp_path / "b.png", 0)),
    ):
        assert create.main(["new", str(tmp_path / "models" / name), str(photo)]) == 0
    states = {
        p.name: json.loads((p / "create.json").read_text()) for p in (tmp_path / "models").iterdir()
    }
    assert states["of-scan"]["scan"] == "../../scan"
    assert "scan" not in states["alone"]


def test_a_mounted_figure_is_asked_for_in_front_of_and_behind_its_mount(
    tmp_path: Path, generator: list[dict]
) -> None:
    project, photo = tmp_path / "block", _photo(tmp_path / "a.png", 270)
    assert create.main(["new", str(project), f"right={photo}", "--mounted"]) == 0

    assert create.main(["views", str(project)]) == 0

    wanted = json.loads((project / "views" / "requests.json").read_text())
    assert [w["side"] for w in wanted] == ["left", "front", "back"]
    assert "in front of the mount" in wanted[1]["prompt"] or (
        "in front of the mount" in (project / wanted[1]["prompt"]).read_text()
    )
    assert wanted[1]["attach"] == ["pictures/right.png", "views/left.png"]


def test_one_picture_becomes_a_labelled_model(
    tmp_path: Path, generator: list[dict], capsys: pytest.CaptureFixture[str]
) -> None:
    project, photo = tmp_path / "block", _photo(tmp_path / "a.png", 0)
    assert create.main(["new", str(project), str(photo)]) == 0
    assert create.main(["model", str(project), "--seed", "7"]) == 0
    assert generator[0]["seed"] == 7 and len(generator[0]["views"]) == 1
    result = _state(project, capsys)["models"][0]
    glb = project / result["file"]
    assert ".generated." in glb.name
    data = glb.read_bytes()
    length = struct.unpack_from("<I", data, 12)[0]
    extras = json.loads(data[20 : 20 + length])["asset"]["extras"]["mini_mesh"]
    assert extras["generated"] is True and extras["models"] == ["m@1"] and extras["seed"] == 7
    assert struct.unpack_from("<I", data, 8)[0] == len(data) and data.endswith(b"BIN\0mesh")
    assert (project / "pictures" / "front.png").read_bytes() == photo.read_bytes()
    assert extras["views"][0]["sha256"] == create.digest(photo)


def test_a_generated_side_is_used_only_once_accepted(
    tmp_path: Path,
    generator: list[dict],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(cameras, "fit", lambda found, _: found)  # slow, and tested below
    project = tmp_path / "block"
    create.main(["new", str(project), str(_photo(tmp_path / "a.png", 0)), "--about", "a block"])
    assert create.main(["views", str(project)]) == 0
    wanted = json.loads((project / "views" / "requests.json").read_text())
    assert [w["side"] for w in wanted] == ["back", "left", "right"]
    assert "a block" in (project / wanted[0]["prompt"]).read_text()

    _photo(project / wanted[1]["save_as"], 90)
    assert _state(project, capsys)["views"][2]["state"] == "proposed"
    assert create.main(["model", str(project)]) == 1  # undecided
    assert not generator

    assert create.main(["review", str(project), "left", "redo", "--note", "longer arm"]) == 0
    assert "longer arm" in (project / "views" / "left.txt").read_text()
    assert (project / "views" / "rejected" / "left-1.png").is_file()
    _photo(project / wanted[1]["save_as"], 90)
    assert create.main(["review", str(project), "left", "accept", "--by", "tool x"]) == 0
    other = _photo(tmp_path / "b.png", 180)
    assert create.main(["review", str(project), "back", "replace", "--picture", str(other)]) == 0
    assert create.main(["model", str(project)]) == 0
    assert [v["name"] for v in generator[0]["views"]] == ["front", "back", "left"]
    views = _state(project, capsys)["models"][0]["views"]
    assert [v["origin"] for v in views] == ["given", "generated", "generated"]
    assert views[2]["by"] == "tool x"
    decisions = [h["decision"] for h in _state(project, capsys)["views"][2]["history"]]
    assert decisions == ["redo", "accept"]


def test_one_photo_is_drawn_back_first_and_built_only_after_a_look(
    tmp_path: Path,
    generator: list[dict],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    answers = iter(["yes", "no", "yes"])  # order the drawings; not these; now build
    monkeypatch.setattr("sys.stdin.isatty", lambda: True, raising=False)
    monkeypatch.setattr("builtins.input", lambda *_: next(answers))
    monkeypatch.setenv("FAL_KEY", "k")
    project, photo = tmp_path / "block", _photo(tmp_path / "a.png", 0)
    detail = _photo(tmp_path / "face.png", 20)
    command = ["photo", str(project), str(photo), "--detail", str(detail)]

    assert create.main(command) == 0  # waiting for another drawing is no failure
    drawn = [
        (Path(j["output"]).stem, [Path(i["image"]).name for i in j["images"]]) for j in generator
    ]
    assert drawn == [
        ("back", ["front.png", "detail-1.png"]),
        ("left", ["front.png", "back.png", "left.png"]),  # the last one is the mannequin
        ("right", ["front.png", "back.png", "right.png"]),
    ]
    assert "halfway" in generator[1]["prompt"] and "LEFT shoulder" in generator[1]["prompt"]
    assert not (project / "models").exists()

    assert create.main(command) == 0  # the same drawings, not drawn and paid again
    assert [v["name"] for v in generator[3]["views"]] == ["front", "left", "back", "right"]
    assert len(generator) == 4
    booked = (project / "costs.jsonl").read_text().splitlines()
    total = 3 * create.DRAWING.usd + create.SERVICES["tripo"].usd
    assert sum(json.loads(line)["usd"] for line in booked) == pytest.approx(total)
    views = _state(project, capsys)["models"][0]["views"]
    assert [v["origin"] for v in views] == ["given", "generated", "generated", "generated"]

    assert create.main([*command, "--max-usd", "9"]) == 0  # finished: nothing more is bought
    assert len(generator) == 4
    assert create.main(["review", str(project), "left", "redo"]) == 0
    answers = iter(["yes"])  # build from the new drawing
    assert create.main([*command, "--max-usd", "9"]) == 0
    assert len(generator) == 6  # the redrawn side and a new model


def test_a_side_left_out_is_neither_drawn_again_nor_sent_to_tripo(
    tmp_path: Path,
    generator: list[dict],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr("sys.stdin.isatty", lambda: False, raising=False)
    monkeypatch.setenv("FAL_KEY", "k")
    project, photo = tmp_path / "block", _photo(tmp_path / "a.png", 0)
    command = ["photo", str(project), str(photo), "--max-usd", "9"]
    assert create.main(command) == 0  # draws three sides and waits for a look

    for side, decision in (("back", "accept"), ("left", "accept"), ("right", "skip")):
        assert create.main(["review", str(project), side, decision]) == 0
    assert create.main(command) == 0

    order = generator[-1]
    assert [v["name"] for v in order["views"]] == ["front", "left", "back"]
    assert len(generator) == 4
    state = _state(project, capsys)
    assert [v["state"] for v in state["views"]] == ["accepted", "accepted", "accepted", "skipped"]
    assert create.main(command) == 0  # the model of these pictures is finished
    assert len(generator) == 4

    # Asked for again, it is drawn once more.
    assert create.main(["review", str(project), "right", "redo"]) == 0
    assert create.main(command) == 0
    assert Path(generator[-1]["output"]).stem == "right" and len(generator) == 5


def test_a_drawing_with_the_front_s_outline_is_pointed_out(
    tmp_path: Path, generator: list[dict], capsys: pytest.CaptureFixture[str]
) -> None:
    project = tmp_path / "block"
    create.main(["new", str(project), str(_photo(tmp_path / "a.png", 0))])
    assert create.main(["views", str(project)]) == 0
    _photo(project / "views" / "left.png", 0, shift=20)  # the front again, drawn off the middle
    _photo(project / "views" / "right.png", 270)

    views = {v["side"]: v for v in _state(project, capsys)["views"]}

    assert views["left"]["looks_like_front"] and not views["right"]["looks_like_front"]


@pytest.mark.parametrize("decision", ["accept", "skip"])
def test_a_redrawn_front_replaces_the_photo_only_once_accepted(
    tmp_path: Path,
    generator: list[dict],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    decision: str,
) -> None:
    monkeypatch.setattr("sys.stdin.isatty", lambda: False, raising=False)
    monkeypatch.setenv("FAL_KEY", "k")
    project, photo = tmp_path / "block", _photo(tmp_path / "a.png", 0, shift=10)
    command = ["photo", str(project), str(photo), "--redraw-front", "--max-usd"]
    three = 3 * create.DRAWING.usd + create.SERVICES["tripo"].usd
    assert create.main([*command, str(three)]) == 1  # the redraw costs extra
    assert not generator

    assert create.main([*command, "9"]) == 0  # draws four and waits for a look
    front = next(j for j in generator if Path(j["output"]).stem == "front")
    assert [Path(i["image"]).name for i in front["images"]] == ["front.png"]
    redraw = create.digest(project / "views" / "front.png")
    assert redraw != create.digest(photo)
    for side in ("back", "left", "right"):
        assert create.main(["review", str(project), side, "accept"]) == 0
    model = ["model", str(project), "--backend", "tripo", "--max-usd", "9"]
    assert create.main(model) == 1  # the front is undecided
    assert _state(project, capsys)["views"][0]["redraw"]["state"] == "proposed"
    assert len(generator) == 4

    assert create.main(["review", str(project), "front", decision]) == 0
    assert create.main([*command, "9"]) == 0
    assert len(generator) == 5
    assert (project / "pictures" / "front.png").read_bytes() == photo.read_bytes()
    used = redraw if decision == "accept" else create.digest(photo)
    assert create.digest(Path(generator[-1]["views"][0]["image"])) == used  # an own mask
    origin, by = ("redrawn", "m@1") if decision == "accept" else ("given", None)
    state = _state(project, capsys)
    for front in (state["views"][0], state["models"][0]["views"][0]):
        assert (front["origin"], front.get("by"), front["sha256"]) == (origin, by, used)
    assert create.main([*command, "9"]) == 0  # finished: nothing more is bought
    assert len(generator) == 5

    if decision == "accept":  # keeping the photo after all brings it back
        assert create.main(["review", str(project), "front", "skip"]) == 0
        front = _state(project, capsys)["views"][0]
        assert (front["origin"], front["sha256"]) == ("given", create.digest(photo))
        assert (project / front["masked"]).is_file()
    else:
        assert create.main(["review", str(project), "front", "accept"]) == 1  # nothing to take


@pytest.mark.parametrize("predicted, kept", [((0, 90), "estimate"), ((0, 40), "sides")])
def test_photos_get_the_cameras_that_explain_their_outlines(
    tmp_path: Path,
    generator: list[dict],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    predicted: tuple[float, ...],
    kept: str,
) -> None:
    def estimated(_project: Path, given: list[dict], _out: Path) -> tuple[list, list[float]]:
        return [cameras.rotation(a, 0) for a in predicted], [20.0] * len(given)

    fits = {90: 0.9, 40: 0.5}

    def agreement(found: list[dict], _masks: list) -> float:
        azimuth = round(cameras.angles(np.array(found[1]["c2w"])[:3, :3])[0])
        return fits.get(azimuth, 0.7)

    monkeypatch.setattr(create, "estimated", estimated)
    monkeypatch.setattr(cameras, "fit", lambda found, _: found)
    monkeypatch.setattr(cameras, "agreement", agreement)
    project = tmp_path / "block"
    photos = [_photo(tmp_path / "a.png", 0), _photo(tmp_path / "b.png", 90)]
    named = [f"front={photos[0]}", f"front-left={photos[1]}"]
    assert create.main(["new", str(project), *named]) == 0
    assert create.main(["model", str(project)]) == 0
    result = _state(project, capsys)["models"][0]
    assert result["settings"]["cameras"] == kept


@pytest.mark.parametrize(
    ("pictures", "message"),
    [
        (["front={a}", "front={a}"], "Two pictures for front"),
        (["inside={a}"], "is no side"),
        (["{missing}"], "No picture at"),
        (["{text}"], "cannot be read"),
        (["{a}"] * 17, "at most 16"),
    ],
)
def test_unusable_pictures_are_refused_and_leave_no_project(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], pictures: list[str], message: str
) -> None:
    text = tmp_path / "text.png"
    text.write_text("no picture")
    names = {"a": _photo(tmp_path / "a.png", 0), "missing": tmp_path / "no.png", "text": text}
    given = [p.format(**names) for p in pictures]
    assert create.main(["new", str(tmp_path / "project"), *given]) == 1
    assert message in capsys.readouterr().err
    assert not (tmp_path / "project").exists()


def test_nothing_is_installed_without_accepting_the_licences(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("MINI_MESH_CREATE_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(create, "run", lambda *_: pytest.fail("installed"))
    monkeypatch.setattr("sys.stdin.isatty", lambda: False, raising=False)
    assert create.main(["install"]) == 1
    shown = capsys.readouterr().out
    assert "European Union" in shown and "no commercial use" in shown
    assert not (tmp_path / "home").exists()


def test_an_online_model_is_ordered_once_and_only_for_the_confirmed_price(
    tmp_path: Path,
    generator: list[dict],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr("sys.stdin.isatty", lambda: False, raising=False)
    monkeypatch.delenv("FAL_KEY", raising=False)
    project, price = tmp_path / "block", create.SERVICES["tripo"].usd
    angles = {"back": 180, "right": 270, "front": 0, "left": 90}
    photos = [f"{side}={_photo(tmp_path / f'{side}.png', a)}" for side, a in angles.items()]
    assert create.main(["new", str(project), *photos]) == 0
    order = ["model", str(project), "--backend", "tripo"]
    assert create.main([*order, "--max-usd", "9"]) == 1
    assert "FAL_KEY" in capsys.readouterr().err
    monkeypatch.setenv("FAL_KEY", "k")
    assert create.main(order) == 1  # not confirmed
    assert create.main([*order, "--max-usd", str(price - 0.01)]) == 1
    assert create.main([*order, "--max-usd", "9", "--drop", "front"]) == 1  # others without front
    assert not generator and not (project / "models").exists()
    assert not (project / "costs.jsonl").exists()

    finish = create.run

    def cut_off(command: list, _log: Path | None) -> None:
        (Path(command[-2]).parent / "request.json").write_text('{"request_id": "r"}')
        raise create.Problem("connection lost")

    monkeypatch.setattr(create, "run", cut_off)
    assert create.main([*order, "--max-usd", str(price)]) == 1
    monkeypatch.setattr(create, "run", finish)
    assert create.main(order) == 0  # the ordered one, without asking for money again
    assert [v["name"] for v in generator[0]["views"]] == ["front", "left", "back", "right"]
    assert create.main([*order, "--seed", "1"]) == 1  # another model, another price
    assert create.main([*order, "--seed", "1", "--max-usd", str(price), "--no-matte"]) == 0
    assert len((project / "costs.jsonl").read_text().splitlines()) == 2
    models = _state(project, capsys)["models"]
    assert [m["seed"] for m in models] == [0, 1] and models[0]["backend"] == "tripo"
    assert [v["azimuth"] for v in models[0]["views"]] == [0, 90, 180, 270]
    matte, metal = (_document(project / m["file"])["materials"] for m in models)
    assert "alphaMode" not in matte[0] and "alphaMode" not in metal[0]  # solid either way
    paint = [m["pbrMetallicRoughness"] for m in matte]
    assert paint == [{"metallicFactor": 0.0, "roughnessFactor": 0.72}]
    assert metal == [{"pbrMetallicRoughness": METAL}]
    assert (project / models[0]["file"]).read_bytes().endswith(b"BIN\0mesh")


@pytest.fixture
def fal(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """fal.ai behind the real generate.py scripts, which run in this process. The list collects the
    endpoints of the orders it received."""
    orders: list[str] = []
    client = types.ModuleType("fal_client")
    completed = type("Completed", (), {"error": None})
    client.__dict__.update(
        Completed=completed,
        FalClientHTTPError=type("FalClientHTTPError", (Exception,), {}),
        StorageSettings=lambda **_: None,
        upload_file=lambda path, lifecycle: f"https://fal.test/{Path(path).name}",
        status=lambda *_: completed(),
        result=lambda endpoint, _: {"model_mesh": {"url": "glb"}, "images": [{"url": "png"}]},
    )
    monkeypatch.setitem(sys.modules, "fal_client", client)
    monkeypatch.delitem(sys.modules, "fal_order", raising=False)

    def post(url: str, **_: object) -> httpx.Response:
        orders.append(url.removeprefix("https://queue.fal.run/"))
        return httpx.Response(200, json={"request_id": "r"}, request=httpx.Request("POST", url))

    def download(url: str, target: Path) -> None:
        if url == "glb":
            _glb(Path(target))
        else:
            _photo(Path(target).parent / "drawn.png", 90).replace(target)

    def run(command: list, _log: Path | None, allow: tuple = ()) -> int:
        # The finished model's web copy and picture sheet need more than the tests have
        if str(command[0]) != "uv" or Path(command[3]).name == "sheet.py":
            return 0
        monkeypatch.setattr(sys, "argv", [str(word) for word in command[3:]])
        try:
            runpy.run_path(str(command[3]), run_name="__main__")
        except SystemExit as stop:
            raise create.Problem(str(stop)) from None
        return 0

    monkeypatch.setattr(httpx, "post", post)
    monkeypatch.setattr("urllib.request.urlretrieve", download)
    monkeypatch.setattr(create, "run", run)
    monkeypatch.setattr("sys.stdin.isatty", lambda: False, raising=False)
    monkeypatch.setenv("FAL_KEY", "k")
    return orders


def _paid(project: Path) -> int:
    return len((project / "costs.jsonl").read_text().splitlines())


def test_a_model_fetched_before_an_interruption_is_finished_and_not_bought_again(
    tmp_path: Path, fal: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    project = tmp_path / "block"
    assert create.main(["new", str(project), str(_photo(tmp_path / "a.png", 0))]) == 0
    order = ["model", str(project), "--backend", "tripo"]
    label = create.label

    def die(*_: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(create, "label", die)
    with pytest.raises(KeyboardInterrupt):
        create.main([*order, "--max-usd", "1"])
    monkeypatch.setattr(create, "label", label)
    assert create.main(order) == 0  # no terminal and no --max-usd: it cannot have paid
    assert len(fal) == 1 and _paid(project) == 1
    assert len(list(project.glob("models/*/*.generated.json"))) == 1


def test_an_order_without_a_number_is_repeated_only_when_the_user_says_so(
    tmp_path: Path, fal: list[str], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    project = tmp_path / "block"
    assert create.main(["new", str(project), str(_photo(tmp_path / "a.png", 0))]) == 0
    order = ["model", str(project), "--backend", "tripo", "--max-usd", "1"]
    answered = httpx.post

    def dropped(url: str, **kwargs: object) -> httpx.Response:
        answered(url, **kwargs)  # fal.ai has the order
        raise httpx.ReadError("connection reset")

    monkeypatch.setattr(httpx, "post", dropped)
    assert create.main(order) == 1
    monkeypatch.setattr(httpx, "post", answered)
    capsys.readouterr()
    assert create.main(order) == 1
    said = capsys.readouterr().err
    assert "tripo3d/h3.5/image-to-3d" in said and "$0.65" in said and "--order-again" in said
    assert len(fal) == 1

    with (project / ".lock").open("a") as other:  # a second command at the same time
        fcntl.flock(other, fcntl.LOCK_EX)
        assert create.main([*order, "--order-again"]) == 1
    assert len(fal) == 1
    assert create.main([*order, "--order-again"]) == 0
    assert len(fal) == 2 and _paid(project) == 2


def test_photo_refuses_views_tripo_cannot_take_before_anything_is_paid(
    tmp_path: Path, fal: list[str]
) -> None:
    project, photo = tmp_path / "block", _photo(tmp_path / "a.png", 0)
    other = _photo(tmp_path / "b.png", 45)
    assert create.main(["new", str(project), str(photo), f"front-left={other}"]) == 0
    assert create.main(["photo", str(project), str(photo), "--max-usd", "1"]) == 1
    assert not fal and not (project / "costs.jsonl").exists()


@pytest.mark.slow
def test_cameras_fit_pictures_of_different_framing(tmp_path: Path) -> None:
    """Pictures with the object off their middle end up around one object of the right size."""
    sides = [0, 90, 180, 270]
    paths = [_photo(tmp_path / f"{a}.png", a, 20, 5 * i) for i, a in enumerate(sides)]
    masks = [np.asarray(Image.open(p).getchannel("A")) > 127 for p in paths]
    right = cameras.place([cameras.rotation(a, 20) for a in sides], masks, [20.0] * 4)
    assert cameras.agreement(right, masks) > 0.93
    found = cameras.bounds(right, masks)
    assert found["size"] == pytest.approx(1, abs=0.12)
    assert 0.45 < found["reach"] < 0.8


def test_predicted_cameras_are_stood_upright() -> None:
    turn = np.linalg.qr(np.random.default_rng(0).normal(size=(3, 3)))[0]
    turn *= np.linalg.det(turn)
    truth = [(0, 40), (100, 30), (190, 50), (275, 20)]
    axes = cameras.upright([turn @ cameras.rotation(*t) for t in truth], 0)
    np.testing.assert_allclose(axes, [cameras.rotation(*t) for t in truth], atol=1e-6)
    single = cameras.upright([turn @ cameras.rotation(70, 40)], 40)
    np.testing.assert_allclose(cameras.angles(single[0])[1], 40, atol=1e-6)
