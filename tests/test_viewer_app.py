"""The viewer's web service on the fixture: who is let in, what is served, and what is not."""

from __future__ import annotations

import asyncio
import base64
import json
import re
import shutil
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
import uvicorn
from mini_mesh_viewer import app as web
from mini_mesh_viewer import artifacts, export
from mini_mesh_viewer.protocol import ArtifactOffer, ExportRequest
from mini_mesh_viewer.service import Service
from starlette.testclient import TestClient

REPO = Path(__file__).resolve().parents[1]
FIXTURE = REPO / "viewer" / "fixture" / "data"
RUN = "20261221T120000Z-0f1c7e5a"
ORIGIN = "http://127.0.0.1:8008"


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A copy of the fixture that a test may change."""
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    return shutil.copytree(FIXTURE, tmp_path / "data")


@pytest.fixture
def access() -> web.Access:
    return web.Access([ORIGIN])


@pytest.fixture
def client(root: Path, access: web.Access) -> TestClient:
    """A browser that opened the start-up address."""
    client = TestClient(web.create_app({"data": root}, REPO, [], access), base_url=ORIGIN)
    session = client.get("/api/session", params={"token": access.token})
    client.headers.update({"Origin": ORIGIN, "X-CSRF-Token": session.json()["csrf"]})
    return client


def _attempt(root: Path) -> Path:
    return root / "statue" / ".mini-mesh" / "runs" / RUN / "attempts" / "1"


def _artifact(client: TestClient, role: str) -> dict[str, Any]:
    found = client.get(f"/api/runs/{RUN}").json()["state"]["artifacts"]
    return [a for a in found if a["role"] == role][-1]


def _url(artifact: dict[str, Any], name: str | None = None) -> str:
    name = name or artifact["resources"][0]["name"]
    return f"/artifacts/{artifact['id']}/{artifact['rev']}/{name}"


# ---- security ----

FOREIGN = "http://evil.example"
REFUSALS = {
    "rebound host": ({"Host": "evil.example:8008"}, 421),
    "foreign origin": ({"Origin": FOREIGN}, 403),
    "same host, other port": ({"Origin": "http://127.0.0.1:9000"}, 403),
    "embedded by another site": ({"Sec-Fetch-Site": "cross-site"}, 403),
    "no session": ({"Cookie": ""}, 401),
    "guessed session": ({"Cookie": "mini_mesh_8008=guess"}, 401),
}


@pytest.mark.parametrize("path", ["/api/runs", f"/api/runs/{RUN}/events", "/artifacts/x/1/a.html"])
@pytest.mark.parametrize("reason", REFUSALS)
def test_reads_are_refused(client: TestClient, path: str, reason: str) -> None:
    headers, status = REFUSALS[reason]
    response = client.get(path, headers=headers)
    assert response.status_code == status
    assert response.json()["message"]


@pytest.mark.parametrize("reason", [*REFUSALS, "no origin"])
def test_websocket_handshakes_are_refused(client: TestClient, reason: str) -> None:
    def close_code(change: dict[str, str]) -> int:
        cookie = "; ".join(f"{k}={v}" for k, v in client.cookies.items())
        headers = {"Host": "127.0.0.1:8008", "Origin": ORIGIN, "Cookie": cookie, **change}
        raw = [(k.lower().encode(), v.encode()) for k, v in headers.items()]
        scope = {"type": "websocket", "path": "/api/runs/x/live", "headers": raw}
        sent = []

        async def receive() -> dict[str, str]:
            return {"type": "websocket.connect"}

        async def send(message: Any) -> None:
            sent.append(message)

        asyncio.run(client.app(scope, receive, send))
        return sent[0]["code"]

    assert close_code({}) == 1000  # let in; there is nothing at the address
    assert close_code(REFUSALS[reason][0] if reason in REFUSALS else {"Origin": ""}) == 4403


@pytest.mark.parametrize(
    "headers",
    [
        *(h for h, _ in REFUSALS.values()),
        {"Origin": ""},
        {"X-CSRF-Token": ""},
        {"X-CSRF-Token": "x"},
    ],
)
def test_commands_are_refused_before_they_act(
    client: TestClient, root: Path, headers: dict[str, str]
) -> None:
    query = {"root": "data", "name": "clip.mp4"}
    response = client.post("/api/uploads", params=query, content=b"video", headers=headers)
    assert response.status_code in (401, 403, 421)
    assert sorted(p.name for p in root.iterdir()) == ["comparison", "statue"]


def test_only_the_start_up_token_opens_a_session(client: TestClient, access: web.Access) -> None:
    stranger = TestClient(client.app, base_url=ORIGIN)
    assert stranger.get("/api/session", params={"token": "guess"}).status_code == 401
    assert not stranger.cookies
    response = stranger.get("/api/session", params={"token": access.token})
    cookie = response.headers["set-cookie"].lower()
    assert "httponly" in cookie and "samesite=strict" in cookie
    assert stranger.get("/api/runs").status_code == 200  # a plain navigation sends no Origin
    assert stranger.get("/api/session").json()["csrf"] == access.csrf  # after a reload


# ---- what is shown ----


def test_index_run_and_datasets(client: TestClient) -> None:
    index = client.get("/api/runs").json()
    assert [r["id"] for r in index["runs"]] == [RUN]
    assert {(d["path"], d["kind"]) for d in index["datasets"]} == {
        ("statue", "dataset"),
        ("comparison", "benchmark"),
    }
    detail = client.get(f"/api/runs/{RUN}").json()
    assert detail["state"]["status"] == "succeeded"
    artifacts = detail["state"]["artifacts"]
    assert {a["status"] for a in artifacts} == {"ok"}
    preferred = [a["meta"]["label"] for a in artifacts if a["meta"].get("preferred")]
    assert preferred == ["mesh.clean.glb"]

    id = index["runs"][0]["dataset_id"]
    dataset = client.get(f"/api/datasets/{id}").json()
    assert [a["role"] for a in dataset["artifacts"]] == [
        "frames", "masks", "sfm_model", "transforms",
        "mesh", "mesh", "mesh", "mesh", "orbit_frames", "point_cloud", "splat",
    ]  # fmt: skip
    assert dataset["prep"] == "missing"
    client.post(f"/api/datasets/{id}/prep", json={})
    deadline = time.monotonic() + 30
    while (dataset := client.get(f"/api/datasets/{id}").json())["prep"] == "building":
        assert time.monotonic() < deadline
        time.sleep(0.05)
    assert dataset["prep"] == "ready", dataset["prep_problem"]
    prep = next(a for a in dataset["artifacts"] if a["role"] == "prep")
    flagged = [f["name"] for f in client.get(_url(prep)).json()["frames"] if f["flags"]]
    assert flagged == ["frame_00012", "frame_00004", "frame_00018", "frame_00007"]


def test_artifact_bytes_ranges_and_thumbnails(client: TestClient, root: Path) -> None:
    mesh = _artifact(client, "mesh")
    data = (root / "statue/train/statue/neus-facto/run/mesh.clean.glb").read_bytes()
    whole = client.get(_url(mesh))
    assert whole.content == data
    assert whole.headers["x-content-type-options"] == "nosniff"
    for header, part in (
        ("bytes=10-19", data[10:20]),
        ("bytes=-7", data[-7:]),
        (f"bytes={len(data) - 3}-", data[-3:]),
    ):
        response = client.get(_url(mesh), headers={"Range": header})
        assert (response.status_code, response.content) == (206, part)
    past = client.get(_url(mesh), headers={"Range": f"bytes={len(data)}-"})
    assert past.status_code == 416
    again = client.get(_url(mesh), headers={"If-None-Match": whole.headers["etag"]})
    assert again.status_code == 304

    thumb = client.get(_url(_artifact(client, "frames")), params={"thumb": 64})
    assert thumb.headers["content-type"] == "image/jpeg" and len(thumb.content) < 5000


def test_only_registered_names_are_served(client: TestClient) -> None:
    mesh = _artifact(client, "mesh")
    for name in ("../../../run.json", "%2e%2e/1/mesh.clean.glb", "/etc/passwd", "mesh.glb"):
        assert client.get(f"/artifacts/{mesh['id']}/1/{name}").status_code == 404


def test_a_rewritten_file_is_gone_and_the_journal_hears_of_it(
    client: TestClient, root: Path
) -> None:
    journal = _attempt(root) / "journal.jsonl"
    lines = journal.read_text().splitlines(keepends=True)
    journal.write_text("".join(lines[:-1]))  # the attempt goes on
    mesh = _artifact(client, "mesh")
    assert client.get(_url(mesh)).status_code == 200
    kept = _attempt(root) / "artifacts" / mesh["id"] / "1" / "mesh.clean.glb"
    kept.write_bytes(kept.read_bytes()[::-1])  # the same size
    for _ in range(2):
        response = client.get(_url(mesh))
        assert response.status_code == 410
        assert response.json()["error"] == "superseded"
    (records,) = (_attempt(root) / "producers").glob("web.*.jsonl")
    (record,) = map(json.loads, records.read_text().splitlines())
    assert record["type"] == "artifact.superseded"
    assert record["data"] == {"id": mesh["id"], "rev": 1}


def test_a_file_swapped_for_a_link_out_of_the_roots_is_not_served(
    client: TestClient, root: Path, tmp_path: Path
) -> None:
    mesh = _artifact(client, "mesh")
    kept = _attempt(root) / "artifacts" / mesh["id"] / "1" / "mesh.clean.glb"
    outside = tmp_path / "outside.glb"
    kept.rename(outside)  # the very file that was registered, so only its place is wrong
    kept.symlink_to(outside)
    assert client.get(_url(mesh)).status_code == 410


def test_browse_stays_inside_the_root(client: TestClient, root: Path, tmp_path: Path) -> None:
    (tmp_path / "secret").mkdir()
    (root / "way-out").symlink_to(tmp_path / "secret")
    (root / "clip.mp4").write_bytes(b"x")
    entries = client.get("/api/browse", params={"root": "data", "path": ""}).json()["entries"]
    assert [(e["name"], e["kind"]) for e in entries] == [
        ("clip.mp4", "video"),
        ("comparison", "directory"),
        ("statue", "directory"),
    ]
    inner = client.get("/api/browse", params={"root": "data", "path": "statue"}).json()["entries"]
    assert ("images", "images", 24) in [(e["name"], e["kind"], e["count"]) for e in inner]
    for path in ("..", "way-out", "/etc"):
        response = client.get("/api/browse", params={"root": "data", "path": path})
        assert response.status_code == 403


def test_upload_makes_a_new_dataset(
    client: TestClient, root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def send(name: str) -> httpx.Response:
        query = {"root": "data", "name": name}
        return client.post("/api/uploads", params=query, content=b"0123456789")

    assert send("../My clip.MP4").json() == {"root": "data", "input": "My-clip/My-clip.mp4"}
    assert send("My clip.mp4").json()["input"] == "My-clip-2/My-clip-2.mp4"
    assert (root / "My-clip" / "My-clip.mp4").read_bytes() == b"0123456789"
    before = sorted(root.iterdir())
    assert send("run.sh").status_code == 400
    monkeypatch.setattr(web, "UPLOAD_LIMIT", 9)
    assert send("large.mp4").status_code == 413
    assert sorted(root.iterdir()) == before


# ---- streams ----


@pytest.fixture
def address(client: TestClient) -> Iterator[str]:
    """The service on a real socket: the test client cannot read endless responses."""
    config = uvicorn.Config(client.app, port=0, log_level="error", timeout_graceful_shutdown=1)  # type: ignore[arg-type]
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run)
    thread.start()
    while not server.started:
        time.sleep(0.01)
    port = server.servers[0].sockets[0].getsockname()[1]
    yield f"http://127.0.0.1:{port}"
    server.should_exit = True
    thread.join()


def _follow(address: str, client: TestClient, path: str, count: int, **headers: str) -> list:
    """The first COUNT messages of an event stream, as (id, data)."""
    cookie = "; ".join(f"{k}={v}" for k, v in client.cookies.items())
    sent = {"Host": "127.0.0.1:8008", "Cookie": cookie, **headers}
    found, id = [], None
    with httpx.stream("GET", address + path, headers=sent, timeout=10) as response:
        for line in response.iter_lines():
            if line.startswith("id: "):
                id = line[4:]
            elif line.startswith("data: "):
                found.append((id, json.loads(line[6:])))
                if len(found) == count:
                    break
    return found


def test_events_resume_where_the_browser_left_off_and_go_on_live(
    client: TestClient, root: Path, address: str
) -> None:
    path = f"/api/runs/{RUN}/events"
    journal = _attempt(root) / "journal.jsonl"
    committed = [json.loads(line) for line in journal.read_text().splitlines()]
    replay = _follow(address, client, path, len(committed))
    assert [id for id, _ in replay] == [f"1:{e['seq']}" for e in committed]
    text = json.dumps([data for _, data in replay])
    assert '"src"' not in text and 'relpath": "' not in text

    last = len(committed)
    timer = threading.Timer(
        0.3, lambda: journal.open("a").write(json.dumps({**committed[-1], "seq": last + 1}) + "\n")
    )
    timer.start()
    resumed = _follow(address, client, f"{path}?since=2", 3, **{"Last-Event-ID": f"1:{last - 2}"})
    assert [id for id, _ in resumed] == [f"1:{last - 1}", f"1:{last}", f"1:{last + 1}"]


def test_log_stream_gives_byte_positions(client: TestClient, root: Path, address: str) -> None:
    text = (_attempt(root) / "log.txt").read_text()
    path = f"/api/runs/{RUN}/log"
    ((id, delta),) = _follow(address, client, path, 1)
    assert (delta["from"], delta["to"], delta["text"]) == (0, len(text), text)
    first = text.index("\n") + 1
    ((_, rest),) = _follow(address, client, path, 1, **{"Last-Event-ID": str(first)})
    assert rest["text"] == text[first:] and id == str(len(text))


# ---- registration ----


def _register(root: Path, name: str, previous: artifacts.Artifact | None = None):
    offer = ArtifactOffer(role="mesh", files=[name])
    return artifacts.register(offer, root / "statue", _attempt(root), RUN, 1, previous)


def test_a_new_revision_leaves_the_old_bytes_alone(root: Path) -> None:
    name = "train/statue/neus-facto/run/mesh.glb"
    source = root / "statue" / name
    old = source.read_bytes()
    first = _register(root, name)
    source.write_bytes((source.parent / "mesh.clean.glb").read_bytes())
    second = _register(root, name, first)
    assert (second.id, second.rev) == (first.id, 2)
    for artifact, data in ((first, old), (second, source.read_bytes())):
        with artifacts.from_journal(artifact, root / "statue").open("mesh.glb") as f:
            assert f.read() == data


@pytest.mark.parametrize("reference", ["../../../../secret.png", "https://evil.example/a.png"])
def test_a_mesh_that_refers_outside_its_directory_is_broken(root: Path, reference: str) -> None:
    (root / "secret.png").write_bytes(b"x")
    mesh = root / "statue" / "a.gltf"
    mesh.write_text(json.dumps({"asset": {"version": "2.0"}, "images": [{"uri": reference}]}))
    artifact = _register(root, "a.gltf")
    assert artifact.status == "broken" and artifact.resources == []
    assert artifact.problem and reference in artifact.problem
    assert _register(root, "../secret.png").status == "broken"


# ---- the one-file export ----


@pytest.fixture
def template(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "export.html"
    path.write_text(f"<html><body>{export.SLOT}</body></html>")
    monkeypatch.setattr(export, "TEMPLATE", path)


def _page(client: TestClient, **request: Any) -> tuple[dict, dict[str, bytes]]:
    result = client.post("/api/exports", json={"source": RUN, **request})
    assert result.status_code == 200, result.text
    response = client.get(_url(result.json()["artifact"]))
    assert "attachment" in response.headers["content-disposition"]
    assert len(response.content) == result.json()["bytes"]
    scripts = re.findall(r'<script type="[^"]+" id="([^"]+)">([^<]*)</script>', response.text)
    (id, manifest), *blobs = scripts
    assert id == "mm-manifest"
    return json.loads(manifest), {id: base64.b64decode(data) for id, data in blobs}


def test_export_embeds_the_results_and_nothing_private(
    client: TestClient, root: Path, template: None
) -> None:
    manifest, blobs = _page(client)
    artifacts = manifest["detail"]["state"]["artifacts"] + manifest["dataset_artifacts"]
    for artifact in artifacts:
        for entry in artifact["resources"]:
            blob = blobs[f"mm-blob:{artifact['id']}:{artifact['rev']}:{entry['name']}"]
            assert len(blob) == entry["size"]
    mesh = next(a for a in artifacts if a["role"] == "mesh")
    original = root / "statue/train/statue/neus-facto/run/mesh.clean.glb"
    assert blobs[f"mm-blob:{mesh['id']}:1:mesh.clean.glb"] == original.read_bytes()
    assert {"sfm/final", "data"} <= {e["from"] for a in artifacts for e in a["edges"]}
    assert "scores" not in {a["role"] for a in artifacts}
    text = json.dumps(manifest) + "".join(b.decode(errors="ignore") for b in blobs.values())
    private = (str(root), "/opt/mini-mesh", "/data/statue", "scripts/run.sh", "4242.jsonl")
    assert [word for word in private if word in text] == []

    shared, _ = _page(client, with_gt=True)
    assert "scores" in {a["role"] for a in shared["detail"]["state"]["artifacts"]}


def test_export_refuses_to_exceed_its_size_limit(client: TestClient, template: None) -> None:
    response = client.post("/api/exports", json={"source": RUN, "max_mb": 0.001})
    assert response.status_code == 409
    assert "prep" in response.json()["message"]  # says what takes the room


def test_comparison_export_needs_consent_to_ground_truth(
    client: TestClient, template: None
) -> None:
    datasets = client.get("/api/runs").json()["datasets"]
    comparison = next(d["id"] for d in datasets if d["kind"] == "benchmark")
    response = client.post("/api/exports", json={"source": comparison})
    assert response.status_code == 409 and "with_gt" in response.json()["message"]


def test_inputs_only_export_leaves_results_out(root: Path, tmp_path: Path, template: None) -> None:
    service = Service({"data": root}, REPO, [])
    _, sections = export.write_page(
        service, ExportRequest(source=RUN), tmp_path / "prep.html", results=False
    )
    assert {s.name for s in sections} == {"app", "sharpness", "prep", "sfm_model"}
