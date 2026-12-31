"""The one-photo page's service: what it asks of create.py, and what it refuses."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import pytest
from mini_mesh_viewer import app as web
from starlette.testclient import TestClient

REPO = Path(__file__).resolve().parents[1]
ORIGIN = "http://127.0.0.1:8008"

# Stands in for scripts/create.py: it writes down what it was asked and takes a moment.
FAKE = """
import json, sys, time
from pathlib import Path
args = sys.argv[1:]
if args[0] == "status":
    print(json.dumps(json.loads((Path(args[1]) / "create.json").read_text()) | {"models": []}))
else:
    with open(Path(__file__).with_name("asked.jsonl"), "a") as out:
        out.write(json.dumps(args) + "\\n")
    time.sleep(1)
"""


@pytest.fixture
def studio(tmp_path: Path) -> tuple[TestClient, Path]:
    fake = tmp_path / "fake.py"
    fake.write_text(FAKE)
    project = tmp_path / "data" / "rider"
    project.mkdir(parents=True)
    view = {"side": "front", "state": "accepted", "origin": "given"}
    (project / "create.json").write_text(json.dumps({"views": [view]}))
    (tmp_path / "data" / "secret.png").write_bytes(b"not of this project")
    access = web.Access([ORIGIN])
    app = web.create_app(
        {"data": tmp_path / "data"}, REPO, [], access, create=[sys.executable, str(fake)]
    )
    client = TestClient(app, base_url=ORIGIN)
    session = client.get("/api/session", params={"token": access.token})
    client.headers.update({"Origin": ORIGIN, "X-CSRF-Token": session.json()["csrf"]})
    return client, tmp_path / "asked.jsonl"


def _asked(log: Path, count: int) -> list[list[str]]:
    deadline = time.monotonic() + 10
    while not log.is_file() or len(log.read_text().splitlines()) < count:
        assert time.monotonic() < deadline, "create.py was not run"
        time.sleep(0.05)
    return [json.loads(line) for line in log.read_text().splitlines()]


def test_paid_steps_carry_the_shown_price_and_never_run_twice_at_once(
    studio: tuple[TestClient, Path],
) -> None:
    client, log = studio
    draw = {"max_usd": 0.27, "redraw_front": True}
    assert client.post("/api/photo/data/rider/draw", json=draw).status_code == 202
    assert client.post("/api/photo/data/rider/draw", json={"max_usd": 0.27}).status_code == 409
    assert client.get("/api/photo/data/rider").json()["job"]["running"]
    (draw,) = _asked(log, 1)
    assert draw[0] == "views" and draw[-3:] == ["--redraw-front", "--max-usd", "0.27"]

    deadline = time.monotonic() + 10
    while client.get("/api/photo/data/rider").json()["job"]["running"]:
        assert time.monotonic() < deadline
        time.sleep(0.05)
    order = {"max_usd": 0.65, "base_diameter": 25}
    assert client.post("/api/photo/data/rider/order", json=order).status_code == 202
    args = _asked(log, 2)[1]
    assert args[0] == "model" and "--base-diameter" in args
    assert args[args.index("--max-usd") + 1] == "0.65"


def test_a_drawing_made_again_under_its_name_has_a_new_address(
    studio: tuple[TestClient, Path],
) -> None:
    client, log = studio
    project = log.parent / "data" / "rider"
    view = {"side": "back", "state": "proposed", "origin": "generated", "proposal": "views/b.png"}
    (project / "create.json").write_text(json.dumps({"views": [view]}))
    drawing = project / "views" / "b.png"
    drawing.parent.mkdir()
    addresses = []
    for drawn in (1000, 2000):
        drawing.write_bytes(b"drawing")
        os.utime(drawing, (drawn, drawn))
        addresses.append(client.get("/api/photo/data/rider").json()["views"][0]["picture"])
    assert addresses[0] != addresses[1]
    assert client.get(f"/api/photo/data/rider/files/{addresses[1]}").content == b"drawing"


def test_a_redrawn_front_is_offered_beside_the_photo_it_would_replace(
    studio: tuple[TestClient, Path],
) -> None:
    client, log = studio
    project = log.parent / "data" / "rider"
    view: dict = {"side": "front", "state": "accepted", "origin": "given"}
    view["picture"] = "pictures/front.png"
    assert client.get("/api/photo/data/rider").json()["can_redraw"]
    view["redraw"] = {"state": "proposed", "proposal": "views/front.png"}
    (project / "create.json").write_text(json.dumps({"views": [view]}))
    found = client.get("/api/photo/data/rider").json()
    assert not found["can_redraw"] and found["redraw"]["state"] == "proposed"
    assert found["redraw"]["picture"] == "views/front.png"
    assert found["views"][0]["picture"] == "pictures/front.png"

    # Accepted, the view holds the redrawn picture; the photo stays the one shown as yours.
    view["photo"] = {"picture": "pictures/front.png"}
    view |= {"origin": "redrawn", "picture": "pictures/front-redrawn.png"}
    view["redraw"] = {"state": "accepted"}
    (project / "create.json").write_text(json.dumps({"views": [view]}))
    found = client.get("/api/photo/data/rider").json()
    assert found["views"][0]["picture"] == "pictures/front.png"
    assert found["redraw"]["picture"] == "pictures/front-redrawn.png"


def test_an_order_without_a_price_and_a_file_outside_the_project_are_refused(
    studio: tuple[TestClient, Path],
) -> None:
    client, log = studio
    assert client.post("/api/photo/data/rider/order", json={}).status_code == 400
    assert client.get("/api/photo/data/rider/files/..%2Fsecret.png").status_code == 404
    assert client.get("/api/photo/data/rider/files/create.json").status_code == 404
    assert not log.exists()
