"""The viewer's web service on the fixture: who is let in, what is served, and what is not."""

from __future__ import annotations

import asyncio
import base64
import errno
import hashlib
import json
import os
import re
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any

import httpx
import pytest
import uvicorn
from mini_mesh_viewer import app as web
from mini_mesh_viewer import artifacts, export, registry, removal, runs
from mini_mesh_viewer.datasets import Library, cache_dir, find_datasets
from mini_mesh_viewer.protocol import (
    ArtifactEvent,
    ArtifactOffer,
    AttemptData,
    DatasetDetail,
    ExportRequest,
    RunSpec,
    dump,
    parse_event,
)
from mini_mesh_viewer.removal import Removals
from mini_mesh_viewer.service import Problem, Service
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

REPO = Path(__file__).resolve().parents[1]
FIXTURE = REPO / "viewer" / "fixture" / "data"
RUN = "20261221T120000Z-0f1c7e5a"
ORIGIN = "http://127.0.0.1:8008"
LIVE = f"ws://127.0.0.1:8008/api/runs/{RUN}/live"


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A copy of the fixture that a test may change."""
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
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


def test_the_form_is_told_about_masks_of_the_users_own(client: TestClient, root: Path) -> None:
    (root / "vase" / "images").mkdir(parents=True)
    (root / "vase" / "images" / "0001.png").write_bytes(b"photo")
    spec = {"root": "data", "input": "vase/images", "mode": "local", "preset": "object"}
    assert client.post("/api/runs/own-masks", json=spec).json() == {"own": False}
    (root / "vase" / "masks").mkdir()
    (root / "vase" / "masks" / "0001.png").write_bytes(b"mask")
    assert client.post("/api/runs/own-masks", json=spec).json() == {"own": True}


def test_photos_are_uploaded_into_one_scan(client: TestClient, root: Path) -> None:
    def send(name: str, **query: str) -> httpx.Response:
        params = {"root": "data", "name": name, **query}
        return client.post("/api/uploads", params=params, content=b"photo")

    first = send("a.jpg", scan="my vase").json()["input"]
    assert first == "my-vase/images"
    assert send("a.jpg", folder="my-vase").json()["input"] == first
    assert sorted(p.name for p in (root / first).iterdir()) == ["a-2.jpg", "a.jpg"]
    assert send("a.jpg", folder="statue").status_code == 409  # not an upload of photos


def _attempt(root: Path) -> Path:
    return root / "statue" / ".mini-mesh" / "runs" / RUN / "attempts" / "1"


def _started_here(root: Path, dataset: str = "statue") -> None:
    """Record the fixture's run, which counts as imported, as one of this machine that goes on."""
    fields = json.loads((_attempt(root) / "attempt.json").read_text())
    spec = json.loads((_attempt(root).parents[1] / "run.json").read_text())["spec"]
    own = {"dataset": str(root / dataset), "spec": spec, "roots": [str(root)], "token": "t"}
    registry.save(registry.Launch.model_validate(fields | own | {"experiment": "train"}))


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
    def answers(change: dict[str, str]) -> list[tuple[str, int | None]]:
        cookie = "; ".join(f"{k}={v}" for k, v in client.cookies.items())
        headers = {"Host": "127.0.0.1:8008", "Origin": ORIGIN, "Cookie": cookie, **change}
        raw = [(k.lower().encode(), v.encode()) for k, v in headers.items()]
        scope = {"type": "websocket", "path": "/api/runs/x/live", "headers": raw}
        sent: list[Any] = []

        async def receive() -> dict[str, str]:
            return {"type": "websocket.connect"}

        async def send(message: Any) -> None:
            sent.append(message)

        asyncio.run(client.app(scope, receive, send))
        return [(message["type"], message.get("code")) for message in sent]

    # Let in, and then told that there is no such run.
    assert answers({}) == [("websocket.accept", None), ("websocket.close", 4404)]
    refused = answers(REFUSALS[reason][0] if reason in REFUSALS else {"Origin": ""})
    assert refused == [("websocket.close", 4403)]


@pytest.fixture
def trainer(monkeypatch: pytest.MonkeyPatch) -> Iterator[socket.socket]:
    """The listening end of the live preview, as the hook in the trainer has it."""
    with tempfile.TemporaryDirectory() as folder, socket.socket(socket.AF_UNIX) as server:
        server.settimeout(10)
        server.bind(f"{folder}/live.sock")
        server.listen()
        monkeypatch.setattr(runs, "live_dir", lambda run, attempt: Path(folder))
        yield server


def test_live_messages_pass_between_browser_and_trainer(
    client: TestClient, trainer: socket.socket
) -> None:
    with client.websocket_connect(LIVE, headers={"Origin": ORIGIN}) as browser:
        connection, _ = trainer.accept()
        with connection, connection.makefile("rb") as commands:
            browser.send_text('{"type": "credit"}')
            assert json.loads(commands.readline()) == {"type": "credit"}
            for message in (b"first", b"\0" * 100_000):
                connection.sendall(struct.pack("<I", len(message)) + message)
            assert browser.receive_bytes() == b"first"
            assert len(browser.receive_bytes()) == 100_000
        with pytest.raises(WebSocketDisconnect) as closed:
            browser.receive_bytes()
        assert closed.value.code == 1000


def test_a_bad_live_command_ends_the_connection(client: TestClient, trainer: socket.socket) -> None:
    with client.websocket_connect(LIVE, headers={"Origin": ORIGIN}) as browser:
        connection, _ = trainer.accept()
        with connection, connection.makefile("rb") as commands:
            browser.send_text('{"type": "field.pause", "ttl_s": 1e9}')
            with pytest.raises(WebSocketDisconnect) as closed:
                browser.receive_bytes()
            assert closed.value.code == 4400
            assert commands.read() == b""  # the trainer never saw it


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


@pytest.mark.slow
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
    _started_here(root)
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


def test_an_imported_run_takes_no_commands(client: TestClient, root: Path) -> None:
    journal = _attempt(root) / "journal.jsonl"
    lines = journal.read_text().splitlines(keepends=True)
    journal.write_text("".join(lines[:-1]))
    run = client.get(f"/api/runs/{RUN}").json()["run"]
    assert (run["imported"], run["resumable"], run["status"]) == (True, False, "unfinished")
    for command, body in (("stop", {"attempt": 1}), ("resume", {})):
        response = client.post(f"/api/runs/{RUN}/{command}", json=body)
        assert (response.status_code, response.json()["error"]) == (409, "imported")
    assert client.post(f"/api/runs/{RUN}/stop").status_code == 400  # it names no attempt


def test_damaged_runs_do_not_hide_the_others(client: TestClient, root: Path) -> None:
    run_dir = _attempt(root).parents[1]
    for number, text in enumerate(("[]", "{}", '{"seq": 1}', '{"seq": 1, "type": "stage"}')):
        damaged = run_dir.with_name(f"20250101T000000Z-0000000{number}")
        shutil.copytree(run_dir, damaged)
        (damaged / "attempts" / "1" / "journal.jsonl").write_text(text + "\n")
    assert [r["id"] for r in client.get("/api/runs").json()["runs"]] == [RUN]
    assert client.get(f"/artifacts/{'0' * 20}/1/x.glb").status_code == 404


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


def test_the_printed_address_opens_at_once(root: Path) -> None:
    with socket.create_server(("127.0.0.1", 0)) as free:
        port = free.getsockname()[1]
    command = [sys.executable, "-m", "mini_mesh_viewer", "--root", str(root), "--port", str(port)]
    env = os.environ | {"PYTHONPATH": str(REPO / "viewer" / "backend")}
    service = subprocess.Popen(command, cwd=REPO, env=env, stdout=subprocess.PIPE, text=True)
    try:
        assert service.stdout
        next(line for line in service.stdout if "token=" in line)
        # A bare connection: an HTTP client takes so long to start that it hides the race.
        socket.create_connection(("127.0.0.1", port)).close()
    finally:
        service.terminate()
        service.communicate(timeout=10)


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


@pytest.mark.parametrize(
    ("document", "said"),
    [
        ("[]", "glTF"),
        ('{"images": 3}', "images"),
        ('{"images": [3]}', "images"),
        ('{"buffers": [{"uri": 5}]}', "URI"),
        ('{"materials": [{"pbrMetallicRoughness": []}]}', "material"),
        ('{"images": [{"uri": "https:\\ud800"}]}', "outside"),
        pytest.param("[" * 100_000, "a.gltf", id="nested"),
    ],
)
def test_a_malformed_mesh_becomes_a_broken_artifact(
    root: Path, client: TestClient, document: str, said: str
) -> None:
    (root / "statue" / "a.gltf").write_text(document)
    artifact = _register(root, "a.gltf")
    assert artifact.status == "broken" and said in (artifact.problem or "")
    parse_event(  # what the journal says of it can be read again
        dump(ArtifactEvent(run=RUN, attempt=1, seq=1, t=0, producer="x", src=None, data=artifact))
    )
    listed = _dataset(client)["artifacts"]  # and the other results still show
    assert [a["status"] for a in listed if a["problem"]] == ["broken"]
    assert len(listed) == 12


def test_offers_with_unusable_names_or_numbers_are_broken(root: Path) -> None:
    assert _register(root, "nul\0.glb").status == "broken"
    run = root / "statue/train/statue/neus-facto/run"
    frame = json.loads((run / "mesh_frame.json").read_text())
    (run / "mesh_frame.json").write_text(json.dumps({**frame, "scale_factor": float("nan")}))
    assert _register(root, "train/statue/neus-facto/run/mesh.glb").status == "broken"


# ---- files outside the roots ----

SECRET = b"nobody may see this"


@pytest.fixture
def secret(tmp_path: Path) -> Path:
    """A directory next to the roots with a picture, a mesh and a model of its own."""
    folder = tmp_path / "secret"
    shutil.copytree(FIXTURE / "statue" / "sparse" / "0", folder / "0")
    shutil.copy(FIXTURE / "statue" / "images" / "frame_00001.png", folder)
    shutil.copy(FIXTURE / "statue" / "sparse_pc.ply", folder)
    (folder / "secret.txt").write_bytes(SECRET)
    return folder


def _dataset(client: TestClient, kind: str = "dataset") -> dict[str, Any]:
    datasets = client.get("/api/runs").json()["datasets"]
    id = next(d["id"] for d in datasets if d["kind"] == kind)
    return client.get(f"/api/datasets/{id}").json()


def test_comparisons_copy_and_show_nothing_from_outside(
    root: Path, client: TestClient, secret: Path
) -> None:
    listing = root / "comparison" / "files.json"
    files = json.loads(listing.read_text())
    offer = ArtifactOffer(role="scores", files=["scores/manifest.json", "scores/files.json"])
    scores = root / "statue" / "scores"
    for target in (str(secret / "secret.txt"), "link.txt"):
        listing.write_text(json.dumps({**files, "extra.txt": target}))
        (root / "comparison" / "link.txt").unlink(missing_ok=True)
        (root / "comparison" / "link.txt").symlink_to(secret / "secret.txt")
        shutil.rmtree(scores, ignore_errors=True)
        shutil.copytree(root / "comparison", scores, symlinks=True)
        artifact = artifacts.register(offer, root / "statue", _attempt(root), RUN, 1)
        assert artifact.status == "broken" and "extra.txt" in (artifact.problem or "")
        copies = _attempt(root) / "artifacts" / artifact.id
        assert SECRET not in [p.read_bytes() for p in copies.rglob("*") if p.is_file()]
        (shown,) = _dataset(client, "benchmark")["artifacts"]
        assert shown["status"] == "broken" and "--root" in shown["problem"]


@pytest.mark.parametrize("uri", ["https://evil.example/a.png", "https:/evil.example/a.png"])
def test_a_comparison_mesh_refers_only_to_what_is_listed(
    root: Path, client: TestClient, uri: str
) -> None:
    folder = root / "comparison"
    files = json.loads((folder / "files.json").read_text())
    mesh = next(name for name in files if name.startswith("runs/"))
    target = (folder / files[mesh]).with_suffix(".gltf")
    (target.parent / "https:" / "evil.example").mkdir(parents=True)  # so that the path exists
    (target.parent / "https:" / "evil.example" / "a.png").touch()
    target.write_text(json.dumps({"asset": {"version": "2.0"}, "images": [{"uri": uri}]}))
    files[str(Path(mesh).with_suffix(".gltf"))] = str(target.relative_to(folder))
    (folder / "files.json").write_text(json.dumps(files))
    (shown,) = _dataset(client, "benchmark")["artifacts"]
    assert shown["status"] == "broken" and uri in shown["problem"]


def test_a_linked_sfm_model_is_not_converted(root: Path, client: TestClient, secret: Path) -> None:
    model = root / "statue" / "sparse" / "0"
    shutil.rmtree(model)
    model.symlink_to(secret / "0")
    (shown,) = [a for a in _dataset(client)["artifacts"] if a["role"] == "sfm_model"]
    assert shown["status"] == "broken" and shown["resources"] == []
    offer = ArtifactOffer(role="sfm_model", files=["m/cameras.bin", "m/images.bin"])
    (root / "statue" / "m").mkdir()
    for name in ("cameras.bin", "images.bin"):
        shutil.copy(secret / "0" / name, root / "statue" / "m")
    (root / "statue" / "m" / "points3D.bin").symlink_to(secret / "0" / "points3D.bin")
    artifact = artifacts.register(offer, root / "statue", _attempt(root), RUN, 1)
    assert artifact.status == "broken" and "points3D.bin" in (artifact.problem or "")


@pytest.mark.slow
def test_narrower_roots_hide_what_wider_ones_converted(root: Path, client: TestClient) -> None:
    photo = root / "statue" / "images" / sorted(os.listdir(root / "statue" / "images"))[0]
    elsewhere = root.parent / "elsewhere"
    elsewhere.mkdir()
    linked = shutil.move(photo, elsewhere)
    photo.symlink_to(linked)

    def preview(*roots: Path) -> DatasetDetail:
        labelled = {folder.name: folder for folder in roots}
        library = Library(labelled, REPO)
        statue = next(d for d in find_datasets(labelled) if d.path.name == "statue")
        library.build_prep(statue, wait=True)
        return library.scan(statue)[0]

    assert preview(root, elsewhere).prep == "ready"
    assert preview(root).prep == "failed"


@pytest.mark.parametrize("way", ["frame", "link", "unposed", "points", "transforms"])
def test_the_data_preview_reads_nothing_from_outside(
    root: Path, client: TestClient, secret: Path, way: str
) -> None:
    transforms, images = root / "statue" / "transforms.json", root / "statue" / "images"
    meta = json.loads(transforms.read_text())
    if way == "frame":
        meta["frames"][0]["file_path"] = str(secret / "frame_00001.png")
    elif way in ("link", "unposed"):
        picture = images / ("frame_00001.png" if way == "link" else "frame_00007.png")
        picture.unlink()
        picture.symlink_to(secret / "frame_00001.png")
    elif way == "points":
        meta["ply_file_path"] = "../../secret/sparse_pc.ply"
    transforms.write_text(json.dumps(meta))
    if way == "transforms":
        transforms.rename(secret / "transforms.json")
        transforms.symlink_to(secret / "transforms.json")
    service = Service({"data": root}, REPO, [])
    dataset = next(d for d in find_datasets(service.roots) if d.kind == "dataset")
    service.library.build_prep(dataset, wait=True)
    detail, _ = service.dataset_detail(dataset.id)
    assert detail.prep == "failed" and "lies outside" in (detail.prep_problem or "")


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


def test_export_refuses_a_draco_model_it_could_not_show(
    client: TestClient, root: Path, template: None
) -> None:
    text = json.dumps({"extensionsUsed": ["KHR_draco_mesh_compression"]}).encode()
    text += b" " * (-len(text) % 4)
    head = struct.pack("<4sIII4s", b"glTF", 2, 20 + len(text), len(text), b"JSON")
    (root / "squeezed" / ".mini-mesh").mkdir(parents=True)
    (root / "squeezed" / "model.glb").write_bytes(head + text)
    response = client.post("/api/exports", json={"source": _scan(client, "squeezed")})
    assert response.status_code == 409 and "Draco-compressed" in response.json()["message"]


def test_export_shows_the_training_and_on_request_all_of_its_images_and_meshes(
    client: TestClient, template: None
) -> None:
    def steps(role: str, **request: Any) -> list[int]:
        state = _page(client, **request)[0]["detail"]["state"]
        assert state["scalars"], "the curves are always in"
        return sorted(a["meta"]["step"] for a in state["artifacts"] if a["role"] == role)

    assert (steps("eval_image"), steps("mesh_snapshot")) == ([10000], [])
    assert steps("eval_image", with_snapshots=True) == [2500, 5000, 7500, 10000]
    assert steps("mesh_snapshot", with_snapshots=True) == [2500, 5000, 10000]


def test_a_run_is_exported_whatever_its_dataset_is_called(
    client: TestClient, root: Path, template: None
) -> None:
    _started_here(root, "train")
    (root / "statue").rename(root / "train")  # a name that a scan for datasets skips
    manifest, _ = _page(client)
    assert manifest["dataset_artifacts"]
    listed = client.get("/api/runs").json()
    assert listed["runs"][0]["dataset_id"] in [d["id"] for d in listed["datasets"]]


def test_export_embeds_only_what_a_download_would_give(
    client: TestClient, root: Path, tmp_path: Path, template: None
) -> None:
    kept = _attempt(root) / "artifacts" / _artifact(client, "mesh")["id"] / "1" / "mesh.clean.glb"
    kept.write_bytes(kept.read_bytes()[::-1])  # the same size
    response = client.post("/api/exports", json={"source": RUN})
    assert response.status_code == 409 and "mesh.clean.glb" in response.json()["message"]


def test_export_writes_under_names_of_its_own(
    client: TestClient, root: Path, tmp_path: Path, template: None
) -> None:
    """The SfM model says how its arrays are called; that must not become a path."""
    journal = _attempt(root) / "journal.jsonl"
    events = [json.loads(line) for line in journal.read_text().splitlines()]
    victim = tmp_path / "victim"
    for event in events:
        if event["type"] != "artifact" or event["data"]["role"] != "sfm_model":
            continue
        entries = {r["name"]: r for r in event["data"]["resources"]}
        path = root / "statue" / entries["sfm.json"]["relpath"]
        scene = json.loads(path.read_text())
        scene["points"]["name"] = entries["points.f32"]["name"] = str(victim)
        path.write_text(json.dumps(scene))
        with path.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        entries["sfm.json"] |= {"identity": f"sha256:{digest}", "size": path.stat().st_size}
    journal.write_text("".join(json.dumps(e) + "\n" for e in events))
    _, blobs = _page(client)
    assert not victim.exists()
    assert any(id.endswith(":points.f32") for id in blobs)


def test_the_size_limit_counts_the_whole_page(client: TestClient, template: None) -> None:
    """The manifest alone takes some hundred kB, which the limit once left out."""
    size = client.post("/api/exports", json={"source": RUN}).json()["bytes"]
    for limit, status in ((size - 1, 409), (size + 1000, 200)):
        asked = {"source": RUN, "max_mb": limit / 2**20}
        assert client.post("/api/exports", json=asked).status_code == status


def test_the_same_export_asked_for_twice_at_once(client: TestClient, template: None) -> None:
    with ThreadPoolExecutor(4) as pool:
        asked = [pool.submit(client.post, "/api/exports", json={"source": RUN}) for _ in range(4)]
        results = [a.result().json() for a in asked]
    assert len({r["artifact"]["rev"] for r in results}) == 4
    for result in results:
        page = client.get(_url(result["artifact"]))
        assert (page.status_code, len(page.content)) == (200, result["bytes"])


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


# ---- removing a scan ----


def _files(folder: Path) -> dict[str, str]:
    """Every file under FOLDER by name, with its content's hash."""
    return {
        str(path.relative_to(folder)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in folder.rglob("*")
        if path.is_file()
    }


def _scan(client: TestClient, path: str = "statue") -> str:
    found = client.get("/api/runs").json()["datasets"]
    return next(d["id"] for d in found if d["path"] == path)


def _remove(client: TestClient, path: str = "statue") -> httpx.Response:
    return client.post(f"/api/datasets/{_scan(client, path)}/remove", json={})


def _listed(client: TestClient) -> set[str]:
    index = client.get("/api/runs").json()
    gallery = client.get("/api/gallery").json()["captures"]
    browsed = client.get("/api/browse", params={"root": "data"}).json()["entries"]
    return (
        {d["path"] for d in index["datasets"]}
        | {r["path"] for r in index["runs"]}
        | {c["name"] for c in gallery}
        | {e["path"] for e in browsed}
    )


def test_a_removed_scan_is_gone_until_the_removal_is_undone(client: TestClient, root: Path) -> None:
    id = _scan(client)
    before = _files(root / "statue")
    run_artifact = _url(_artifact(client, "mesh"))
    detail = client.get(f"/api/datasets/{id}").json()
    converted = _url(next(a for a in detail["artifacts"] if a["role"] == "sfm_model"))
    result = client.get("/api/gallery").json()["captures"]
    result = next(c for c in result if c["name"] == "statue")["runs"][0]["result"]
    assert client.get(converted).status_code == 200

    removed = client.post(f"/api/datasets/{id}/remove", json={})

    assert removed.status_code == 200, removed.text
    assert removed.json()["folder"] == "data/.removed/statue"
    assert not (root / "statue").exists()
    assert _files(root / ".removed" / "statue") == before
    assert not {"statue", ".removed", ".removed/statue"} & _listed(client)
    for gone in (
        f"/api/datasets/{id}",
        f"/api/datasets/{id}/photo",
        f"/api/runs/{RUN}",
        f"/api/results/{result}/settings",
        run_artifact,
        converted,
    ):
        assert client.get(gone).status_code == 404, gone
    for path in (".removed", ".removed/statue"):
        browsed = client.get("/api/browse", params={"root": "data", "path": path})
        assert browsed.status_code == 404
    spec = {"root": "data", "input": ".removed/statue/images", "mode": "local", "preset": "x"}
    assert "removed scans" in client.post("/api/runs/preview", json=spec).json()["message"]

    undone = client.post(f"/api/removals/{removed.json()['removal']}/undo", json={})

    assert undone.status_code == 200, undone.text
    assert _files(root / "statue") == before
    assert client.get(f"/api/runs/{RUN}").status_code == 200
    assert client.get(run_artifact).status_code == 200
    assert "statue" in _listed(client)
    again = client.post(f"/api/removals/{removed.json()['removal']}/undo", json={})
    assert again.status_code == 404


def test_a_link_into_the_removed_scans_is_not_browsed(client: TestClient, root: Path) -> None:
    assert _remove(client).status_code == 200
    (root / "back").symlink_to(root / ".removed" / "statue")

    assert "back" not in _listed(client)


def test_removing_never_writes_over_what_is_there(client: TestClient, root: Path) -> None:
    (root / ".removed" / "statue").mkdir(parents=True)  # empty, which a bare rename replaces
    (root / ".removed" / "statue-2").write_text("kept")
    taken = (root / ".removed" / "statue").stat().st_ino

    removed = _remove(client)

    assert removed.json()["folder"] == "data/.removed/statue-3"
    assert (root / ".removed" / "statue").stat().st_ino == taken
    assert not list((root / ".removed" / "statue").iterdir())
    assert (root / ".removed" / "statue-2").read_text() == "kept"


@pytest.mark.parametrize("in_the_way", ["folder", "file", "link"])
def test_undo_is_refused_when_something_else_is_there(
    client: TestClient, root: Path, in_the_way: str
) -> None:
    removal = _remove(client).json()["removal"]
    place = root / "statue"
    if in_the_way == "folder":
        place.mkdir()
    elif in_the_way == "file":
        place.write_text("new")
    else:
        place.symlink_to("nowhere")

    refused = client.post(f"/api/removals/{removal}/undo", json={})

    assert refused.status_code == 409
    assert "Something else is at statue now" in refused.json()["message"]
    assert (root / ".removed" / "statue" / "transforms.json").is_file()
    assert place.is_symlink() or place.exists()


def test_undo_is_refused_when_another_folder_took_the_removed_ones_name(
    client: TestClient, root: Path
) -> None:
    removal = _remove(client).json()["removal"]
    (root / ".removed" / "statue").rename(root / "kept-elsewhere")
    (root / ".removed" / "statue").mkdir()

    refused = client.post(f"/api/removals/{removal}/undo", json={})

    assert refused.status_code == 409
    assert not (root / "statue").exists()


def test_a_scan_that_a_run_uses_stays(client: TestClient, root: Path) -> None:
    _started_here(root)  # no outcome: starting, running or being stopped

    refused = _remove(client)

    assert refused.status_code == 409
    assert refused.json()["error"] == "busy"
    assert RUN in refused.json()["message"]
    assert (root / "statue").is_dir() and not (root / ".removed").exists()

    launch = registry.load(RUN, 1)
    launch.outcome = AttemptData(state="cancelled")
    registry.save(launch)
    supervisor = registry.try_lock(launch.control("lock"))  # still writing the end
    assert supervisor is not None
    assert _remove(client).json()["error"] == "busy"
    os.close(supervisor)
    assert _remove(client).status_code == 200
    assert client.get("/api/runs").json()["runs"] == []


def test_a_scene_that_a_run_is_scored_on_stays(client: TestClient, root: Path) -> None:
    _started_here(root, "other")
    launch = registry.load(RUN, 1)
    launch.score_scene = str(root / "statue")
    registry.save(launch)

    assert _remove(client).json()["error"] == "busy"


def test_a_run_does_not_bring_back_a_scan_that_was_just_removed(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    admission = runs._admission

    @contextmanager
    def removed_first() -> Iterator[None]:
        (root / "statue").rename(root / "gone")  # between the check and the lock
        with admission():
            yield

    monkeypatch.setattr(runs, "_admission", removed_first)
    spec = RunSpec(root="data", input="statue/images", mode="local", preset="unmasked", name="new")

    with pytest.raises(runs.SpecError, match="just now"):
        runs.create_run(spec, {"data": root}, REPO, runs.load_catalogue(REPO))

    assert not (root / "statue").exists()


@pytest.mark.parametrize(
    ("work", "said"),
    [("export", "export is being made"), ("preview", "are being checked")],
)
def test_a_scan_that_is_being_read_stays(
    client: TestClient, root: Path, work: str, said: str
) -> None:
    service: Service = client.app.state.service  # type: ignore[attr-defined]
    id = _scan(client)
    claim = service.using(id) if work == "export" else nullcontext()
    if work == "preview":
        service.library.builds[cache_dir() / id / "prep-x"] = None

    with claim:
        refused = client.post(f"/api/datasets/{id}/remove", json={})

    assert refused.status_code == 409 and said in refused.json()["message"]
    assert (root / "statue").is_dir()


def test_an_export_claims_its_scan(
    client: TestClient, root: Path, template: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    service: Service = client.app.state.service  # type: ignore[attr-defined]
    id = _scan(client)
    write_page, seen = export.write_page, []

    def watched(*args: Any, **kwargs: Any) -> Any:
        seen.append(client.post(f"/api/datasets/{id}/remove", json={}).status_code)
        return write_page(*args, **kwargs)

    monkeypatch.setattr(export, "write_page", watched)

    export.for_browser(service, ExportRequest(source=RUN))

    assert seen == [409] and not service.used[id]
    assert _remove(client).status_code == 200


def test_the_root_itself_is_not_removed(root: Path, access: web.Access) -> None:
    client = TestClient(
        web.create_app({"data": root / "statue"}, REPO, [], access), base_url=ORIGIN
    )
    session = client.get("/api/session", params={"token": access.token})
    client.headers.update({"Origin": ORIGIN, "X-CSRF-Token": session.json()["csrf"]})

    refused = _remove(client, ".")

    assert refused.status_code == 409 and "app was opened on" in refused.json()["message"]
    assert (root / "statue" / "transforms.json").is_file()
    assert not (root / "statue" / ".removed").exists()


def test_a_scan_that_holds_a_root_is_not_removed(root: Path, access: web.Access) -> None:
    roots = {"data": root, "inner": root / "statue" / "train"}
    removals = Removals(Service(roots, REPO, []))
    id = next(d.id for d in removals.service.datasets() if d.relpath == "statue")

    with pytest.raises(Problem, match="inside this scan"):
        removals.remove(id)


def test_scans_within_scans_are_not_removed(client: TestClient, root: Path) -> None:
    inner = root / "statue" / "extra" / "inner"
    (inner / "images").mkdir(parents=True)

    assert "holds another scan, extra/inner" in _remove(client).json()["message"]

    # A run of the inner one makes it a scan of its own in the gallery.
    run = inner / ".mini-mesh" / "runs" / "20261221T130000Z-00000000"
    shutil.copytree(_attempt(root).parents[1], run)
    shutil.rmtree(_attempt(root).parents[1])
    refused = _remove(client, "statue/extra/inner")
    assert "lies inside another scan, statue" in refused.json()["message"]
    assert inner.is_dir() and not (root / ".removed").exists()


def test_a_rename_that_fails_moves_nothing(
    client: TestClient, root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def across(*_: object) -> None:
        raise OSError(errno.EXDEV, os.strerror(errno.EXDEV))

    id, before = _scan(client), _files(root / "statue")
    monkeypatch.setattr(os, "rename", across)

    refused = client.post(f"/api/datasets/{id}/remove", json={})

    assert refused.status_code == 409 and "cross-device" in refused.json()["message"]
    assert _files(root / "statue") == before
    assert not list((root / ".removed").iterdir())


def test_a_linked_removed_folder_is_refused(client: TestClient, root: Path, tmp_path: Path) -> None:
    (tmp_path / "outside").mkdir()
    (root / ".removed").symlink_to(tmp_path / "outside")

    refused = _remove(client)

    assert refused.status_code == 409 and "is a link" in refused.json()["message"]
    assert (root / "statue").is_dir() and not list((tmp_path / "outside").iterdir())


def test_a_link_moves_only_while_it_still_points_at_its_target(tmp_path: Path) -> None:
    """The catalogue lists no linked folder, so this is the mover's own guard."""
    (tmp_path / "real").mkdir()
    removed = tmp_path / "root" / ".removed"
    removed.mkdir(parents=True)
    relative, absolute = tmp_path / "root" / "relative", tmp_path / "root" / "absolute"
    relative.symlink_to("../real")
    absolute.symlink_to(tmp_path / "real")

    with pytest.raises(Problem, match="point nowhere"):
        removal._move(relative, removed)
    moved = removal._move(absolute, removed)

    assert relative.is_symlink() and moved.is_symlink() and moved.samefile(tmp_path / "real")
