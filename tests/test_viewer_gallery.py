"""The gallery API: what it lists and says about settings, and what may be written."""

from __future__ import annotations

import fcntl
import io
import sys
from pathlib import Path

import pytest
from mini_mesh_viewer import app as web
from mini_mesh_viewer import runs
from PIL import Image
from starlette.testclient import TestClient

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "viewer" / "fixture"))
from make_gallery import FAILED, FIRST, SCORED, own, write_gallery  # noqa: E402

ORIGIN = "http://127.0.0.1:8008"
PNG = {"Content-Type": "image/png"}


@pytest.fixture(scope="module")
def catalogue():
    return runs.load_catalogue(REPO)


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    write_gallery(tmp_path / "data")
    own(tmp_path / "data", SCORED)
    return tmp_path / "data"


@pytest.fixture
def client(root: Path, catalogue) -> TestClient:
    access = web.Access([ORIGIN])
    client = TestClient(web.create_app({"data": root}, REPO, catalogue, access), base_url=ORIGIN)
    session = client.get("/api/session", params={"token": access.token})
    client.headers.update({"Origin": ORIGIN, "X-CSRF-Token": session.json()["csrf"]})
    return client


def captures(client: TestClient) -> dict[str, dict]:
    return {c["name"]: c for c in client.get("/api/gallery").json()["captures"]}


def cards(client: TestClient) -> dict[str, dict]:
    return {card["name"]: card for c in captures(client).values() for card in c["runs"]}


def strip(views: int = 12, side: int = 64, kind: str = "PNG") -> bytes:
    out = io.BytesIO()
    Image.new("RGBA", (views * side, side)).save(out, kind)
    return out.getvalue()


def files(folder: Path) -> set[Path]:
    return set(folder.rglob("*"))


def found_splat(client: TestClient) -> dict:
    """The splat that no run of the app made; like a run, it goes by its scan's name."""
    runs = captures(client)["statue"]["runs"]
    (splat,) = [card for card in runs if card["run"] is None and card["kind"] == "splat"]
    assert splat["name"] == "statue"
    return splat


def test_the_listing_groups_runs_and_results_by_capture(client: TestClient) -> None:
    found = captures(client)
    assert set(found) == {"statue", "bust", "unscanned", "comparison", "rider"}
    assert found["comparison"]["kind"] == "comparison"
    assert found["unscanned"]["runs"] == []
    assert client.get(found["unscanned"]["photo"]).headers["content-type"] == "image/jpeg"

    by_name = cards(client)
    scored = by_name["statue-b"]
    assert (scored["run"], scored["status"], scored["kind"]) == (SCORED, "done", "mesh")
    assert scored["scores"] == {"chamfer_mm": 0.42, "psnr": 24.1, "ssim": 0.91}
    failed = by_name["statue-c"]
    assert (failed["status"], failed["stage"], failed["problem"]) == (
        "failed",
        "train",
        "out of memory (made up)",
    )
    assert found_splat(client)["settings"] == "partial"
    assert by_name["mesh.glb"]["settings"] == "unknown"
    # The run's own experiment is not listed a second time as a found result.
    assert [c["run"] for c in found["statue"]["runs"] if c["kind"] == "mesh"].count(None) == 0


def test_a_model_made_from_pictures_is_listed_and_opens(client: TestClient, root: Path) -> None:
    capture = captures(client)["rider"]
    (card,) = capture["runs"]  # neither raw.glb nor the record's folder is a result of its own
    assert (card["route"], card["kind"], card["preset"]) == ("created", "mesh", "Tripo")
    with Image.open(io.BytesIO(client.get(capture["photo"]).content)) as photo:
        red, green, _ = photo.convert("RGB").getpixel((32, 32))  # type: ignore[misc]
    assert green > red + 50, "the front stands for the project"
    detail = client.get(f"/api/datasets/{capture['dataset']}").json()
    (model,) = [a for a in detail["artifacts"] if a["role"] == "mesh"]
    assert (model["id"], model["status"]) == (card["artifact"], "ok")

    remove = f"/api/datasets/{capture['dataset']}/remove"
    with (root / "rider" / ".lock").open("a") as lock:  # as create.py holds it while it orders
        fcntl.flock(lock, fcntl.LOCK_EX)
        assert client.post(remove).status_code == 409
    assert (root / "rider" / "create.json").is_file()
    assert client.post(remove).status_code == 200
    assert "rider" not in captures(client)


def test_a_generated_model_joins_the_scan_its_pictures_are_from(
    client: TestClient, root: Path
) -> None:
    project = captures(client)["rider"]["dataset"]
    (root / "rider" / "create.json").write_text('{"views": [], "scan": "../statue"}')
    found = captures(client)
    assert "rider" not in found, "it would be listed twice"
    (model,) = [c for c in found["statue"]["runs"] if c["route"] == "created"]
    assert model["dataset"] == project, "its files are still opened in its own project"
    assert client.get(f"/api/datasets/{project}").status_code == 200

    (root / "rider" / "create.json").write_text('{"views": [], "scan": "../gone"}')
    assert "rider" in captures(client), "without the scan it stands for itself"


def test_a_nerf_is_told_from_a_surface_and_opens_its_film(client: TestClient, root: Path) -> None:
    for name, method in (("field", "nerfacto"), ("shape", "neus-facto")):
        folder = root / "bust" / "train" / name / method / "run"
        (folder / "nerfstudio_models").mkdir(parents=True)
        (folder / "nerfstudio_models" / "step-000000999.ckpt").touch()
        (folder / "config.yml").write_text(f"method_name: {method}\nmax_num_iterations: 1000\n")
    (root / "bust" / "train" / "field" / "nerfacto" / "run" / "camera_path.mp4").write_bytes(
        b"film"
    )
    bust = captures(client)["bust"]
    by_kind = {card["kind"]: card for card in bust["runs"]}
    assert set(by_kind) == {"mesh", "nerf", "field"}
    detail = client.get(f"/api/datasets/{bust['dataset']}").json()
    (film,) = [a for a in detail["artifacts"] if a["role"] == "video"]
    assert film["id"] == by_kind["nerf"]["artifact"]


def test_settings_and_their_differences(client: TestClient) -> None:
    by_name = cards(client)
    rows = client.get(f"/api/runs/{SCORED}/settings").json()["values"]
    faces = next(r for r in rows if r["flag"] == "--target-num-faces")
    assert (faces["value"], faces["default"], faces["changed"]) == (20000, 0, True)

    diff = client.get("/api/settings/diff", params={"a": SCORED, "b": FAILED}).json()
    assert [(r["flag"], r["a"], r["b"]) for r in diff["rows"]] == [
        ("--target-num-faces", 20000, 90000)
    ]
    assert diff["unknown_a"] == diff["unknown_b"] == []

    splat = found_splat(client)["result"]
    diff = client.get("/api/settings/diff", params={"a": FIRST, "b": splat}).json()
    assert {r["flag"] for r in diff["rows"]} == {"--model", "--steps"}
    assert "Preset" in diff["unknown_b"] and diff["unknown_a"] == []
    bust = client.get(f"/api/results/{by_name['mesh.glb']['result']}/settings").json()
    assert bust["values"] == [] and bust["command"] is None


def test_a_picture_is_stored_and_dropped_when_the_result_changes(
    client: TestClient, root: Path
) -> None:
    by_name = cards(client)
    for name in ("statue-b", "mesh.glb"):
        card = by_name[name]
        assert card["upload"] and card["picture"] is None
        url = f"/api/results/{card['result']}/picture"
        assert client.put(url, content=strip(), headers=PNG).status_code == 201
        stored = cards(client)[name]
        assert stored["frames"] == 12
        assert client.get(stored["picture"]).content == strip()
    # A found result's picture stays out of the dataset.
    assert not list((root / "bust").rglob("picture*"))

    mesh = root / "statue" / "train" / "statue-b" / "neus-facto" / "run" / "mesh.clean.glb"
    mesh.write_bytes(mesh.read_bytes() + b"    ")
    assert cards(client)["statue-b"]["picture"] != cards(client)["mesh.glb"]["picture"]


@pytest.mark.parametrize(
    "content_type, body, status",
    [
        ("text/plain", strip(), 415),
        ("image/webp", strip(), 400),  # a PNG under another name
        ("image/png", b"\x89PNG\r\n\x1a\n" + b"junk", 400),
        ("image/png", strip(views=37), 400),
        ("image/png", strip(side=32), 400),
        ("image/png", strip()[:-40], 400),
        ("image/png", bytes(9 << 20), 413),
    ],
    ids=["type", "other-format", "junk", "too-wide", "too-small", "truncated", "too-large"],
)
def test_a_bad_picture_writes_nothing(
    client: TestClient, root: Path, content_type: str, body: bytes, status: int
) -> None:
    url = f"/api/results/{SCORED}/picture"
    cards(client)
    before = files(root)
    response = client.put(url, content=body, headers={"Content-Type": content_type})
    assert response.status_code == status
    assert files(root) == before


def test_who_may_not_store_a_picture(client: TestClient, root: Path) -> None:
    by_name = cards(client)
    before = files(root)
    url = f"/api/results/{SCORED}/picture"
    assert client.put(url, content=strip(), headers=PNG | {"X-CSRF-Token": ""}).status_code == 403
    cross = PNG | {"Origin": "http://evil.example"}
    assert client.put(url, content=strip(), headers=cross).status_code == 403
    # Every run of the fixture was started elsewhere unless this machine holds its record.
    refused = client.put(f"/api/results/{FIRST}/picture", content=strip(), headers=PNG)
    assert (refused.status_code, refused.json()["error"]) == (409, "imported")
    assert not by_name["statue-c"]["upload"]
    # The second leaves /api, where a built client answers only GET.
    for id in ("0" * 20, "..%2F..%2Fstate"):
        assert client.put(f"/api/results/{id}/picture", content=strip()).status_code in (
            404,
            405,
            415,
        )
    assert files(root) == before


def test_links_lead_no_write_or_read_out_of_the_roots(
    client: TestClient, root: Path, tmp_path: Path
) -> None:
    outside = tmp_path / "outside.png"
    outside.write_bytes(b"private")
    card = cards(client)["mesh.glb"]
    url = f"/api/results/{card['result']}/picture"
    assert client.put(url, content=strip(), headers=PNG).status_code == 201
    stored = next((tmp_path / "cache").rglob("picture-*"))
    stored.unlink()
    stored.symlink_to(outside)
    assert client.get(url).status_code == 404
    assert client.put(url, content=strip(), headers=PNG).status_code == 201
    assert outside.read_bytes() == b"private" and not stored.is_symlink()

    for image in (root / "unscanned" / "images").iterdir():
        image.unlink()
        image.symlink_to(outside)
    assert captures(client)["unscanned"]["photo"] is None
