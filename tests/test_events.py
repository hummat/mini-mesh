"""What the pipeline tells the viewer (scripts/events.py, events.sh and the stage scripts)."""

from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
from pathlib import Path

import pytest
from mini_mesh_viewer.journal import Sequencer, snapshot
from mini_mesh_viewer.protocol import Sharpness, parse_producer

from tests.test_scripts_cli import TestRunScript as RunScript
from tests.test_scripts_cli import _run_script

REPO = Path(__file__).resolve().parents[1]
EVENTS = REPO / "scripts" / "events.py"


def _attempt(dataset: Path) -> Path:
    attempt = dataset / ".mini-mesh" / "runs" / "r" / "attempts" / "1"
    attempt.mkdir(parents=True)
    return attempt


def _records(attempt: Path, producer: str) -> list:
    """The records of all processes of PRODUCER; parse_producer refuses what breaks the schema."""
    files = sorted((attempt / "producers").glob(f"{producer}.*.jsonl"))
    return [parse_producer(line) for f in files for line in f.read_bytes().splitlines()]


def _model(folder: Path, images: int, points: int = 3) -> None:
    """A COLMAP binary model of IMAGES frames that each see every one of the POINTS."""
    folder.mkdir(parents=True)
    camera = struct.pack("<iiQQ4d", 1, 1, 64, 48, 50, 50, 32, 24)
    (folder / "cameras.bin").write_bytes(struct.pack("<Q", 1) + camera)
    data = struct.pack("<Q", images)
    for i in range(images):
        data += struct.pack("<i7di", i + 1, 1, 0, 0, 0, i, 0, 0, 1) + f"{i:04d}.jpg".encode()
        data += b"\0" + struct.pack("<Q", points)
        data += b"".join(struct.pack("<ddq", 1, 2, p) for p in range(points))
    (folder / "images.bin").write_bytes(data)
    data = struct.pack("<Q", points)
    for p in range(points):
        data += struct.pack("<QdddBBBdQ", p, p, 1, 2, 9, 9, 9, 0.5, images)
        data += b"".join(struct.pack("<ii", i + 1, p) for i in range(images))
    (folder / "points3D.bin").write_bytes(data)


def _run(attempt: Path | None, *args: object) -> subprocess.CompletedProcess[str]:
    env = {k: v for k, v in os.environ.items() if k != "MINI_MESH_ATTEMPT_DIR"}
    if attempt is not None:
        env["MINI_MESH_ATTEMPT_DIR"] = str(attempt)
    command = ["python3", str(EVENTS), *map(str, args)]
    return subprocess.run(command, env=env, capture_output=True, text=True, check=False)


def _pipeline(tmp_path: Path, attempt: Path | None, *args: str) -> subprocess.CompletedProcess[str]:
    """run.sh on two frames with every external tool stubbed."""
    images = tmp_path / "scene" / "images"
    RunScript._make_images(images, 2)
    bin_dir = tmp_path / "bin"
    RunScript()._make_pipeline_stubs(bin_dir, tmp_path / "stub.log")
    env = {"PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}"}
    if attempt is not None:
        env["MINI_MESH_ATTEMPT_DIR"] = str(attempt)
    return _run_script(REPO, "scripts/run.sh", [str(images), *args], env)


def test_records_survive_a_torn_line_and_keep_their_numbers(tmp_path: Path) -> None:
    attempt = _attempt(tmp_path)
    _run(attempt, "emit", "a.sh", 7, "stage", "stage=sfm", "state=running")
    path = attempt / "producers" / "a.sh.7.jsonl"
    with path.open("ab") as file:
        file.write(b'{"pv":1,"prod')  # the disk was full
    _run(attempt, "emit", "a.sh", 7, "exit", "code:=3")
    lines = path.read_bytes().splitlines()
    assert len(lines) == 3
    last = parse_producer(lines[2])
    assert (last.pseq, last.type, last.data.model_dump()) == (2, "exit", {"code": 3})


def test_run_sh_reports_every_stage_and_ends_with_the_exit_code(tmp_path: Path) -> None:
    attempt = _attempt(tmp_path / "scene")
    args = ["train", "--model", "neus-facto", "export", "--mesh-only"]
    result = _pipeline(tmp_path, attempt, *args)
    assert result.returncode == 0, result.stderr
    assert "viewer event" not in result.stderr
    records = _records(attempt, "run.sh")
    stages = [(r.data.stage, r.data.state) for r in records if r.type == "stage"]
    done = [
        (s, state) for s in ("sfm", "process", "train", "export") for state in ("running", "done")
    ]
    assert stages == [("video", "skipped"), *done]
    assert (records[-1].type, records[-1].data.code) == ("exit", 0)
    assert any(r.type == "artifact" and r.data.role == "transforms" for r in records)


def test_a_warning_reaches_the_result_until_a_run_without_the_problem(tmp_path: Path) -> None:
    scene = tmp_path / "scene"
    args = ["train", "--model", "neus-facto", "export", "--mesh-only"]
    assert _pipeline(tmp_path, None, *args).returncode == 0

    def rerun(number: int, message: str) -> list[str]:
        (scene / "camera_check.json").write_text(json.dumps({"message": message}))
        attempt = scene / ".mini-mesh" / "runs" / "r" / "attempts" / str(number)
        attempt.mkdir(parents=True)
        assert _pipeline(tmp_path, attempt, *args).returncode == 0
        sequencer = Sequencer(attempt, "r", scene)
        sequencer.poll(final=True)
        sequencer.close()
        return snapshot("r", attempt).notices

    said = "[INFO]: Masks: gave 3 photos back a part.\n[WARN]: Cameras: too many to leave out."
    assert rerun(1, said) == ["Cameras: too many to leave out."]
    assert rerun(2, "[INFO]: Cameras: the outlines of 2 of 2 photos fit.") == []


def test_run_sh_names_the_stage_that_failed(tmp_path: Path) -> None:
    attempt = _attempt(tmp_path / "scene")
    result = _pipeline(tmp_path, attempt, "train", "--model", "neus-facto", "--resume")
    assert result.returncode != 0
    *_, failed, last = _records(attempt, "run.sh")
    assert (failed.data.stage, failed.data.state) == ("train", "failed")
    assert (last.type, last.data.code) == ("exit", result.returncode)


def test_run_sh_that_refuses_its_arguments_fails_without_a_stage(tmp_path: Path) -> None:
    attempt = _attempt(tmp_path / "scene")
    result = _pipeline(tmp_path, attempt, "train", "--preset", "no-such-preset")
    failed, last = _records(attempt, "run.sh")
    assert (failed.data.stage, failed.data.state) == (None, "failed")
    assert last.data.code == result.returncode != 0


def test_the_viewer_changes_nothing_about_the_commands_run(tmp_path: Path) -> None:
    """Without the viewer nothing is written; with it the tools get the same arguments."""
    args = ["train", "--model", "neus-facto", "export", "--mesh-only"]
    logs = []
    for viewer in (False, True):
        base = tmp_path / str(viewer)
        attempt = _attempt(base / "scene") if viewer else None
        assert _pipeline(base, attempt, *args).returncode == 0
        log = (base / "stub.log").read_text().replace(str(base), "")
        # What the viewer asks of COLMAP besides: its version and whether it writes snapshots.
        extra = ("colmap help", "colmap mapper -h")
        logs.append([line for line in log.splitlines() if not line.endswith(extra)])
    assert logs[0] == logs[1]
    assert not (tmp_path / "False" / "scene" / ".mini-mesh").exists()


def test_snapshots_are_offered_once_they_are_complete(tmp_path: Path) -> None:
    """The fake mapper writes one whole model, one cut off in points3D.bin, and a final log line."""
    attempt = _attempt(tmp_path)
    snapshots = attempt / "snapshots"
    _model(snapshots / "100", images=2)
    _model(snapshots / "200", images=4)
    points = snapshots / "200" / "points3D.bin"
    whole = points.read_bytes()
    points.write_bytes(whole[:-1])
    script = tmp_path / "mapper.sh"
    script.write_text(
        "echo 'Registering image #4 (num_reg_frames=4)' >&2\n"
        # Go on once the first model was offered, so the second is seen half-written.
        f"until ls {attempt}/producers/events.*.jsonl 2> /dev/null"
        f" && grep -q sfm_model {attempt}/producers/events.*.jsonl; do sleep 0.02; done\n"
        f"printf '\\0' >> {points}\n"
        "exit 3\n"
    )
    assert whole.endswith(b"\0")
    result = _run(
        attempt, "watch-colmap", "mapping", "--total", 9, "--snapshots", snapshots,
        "--", "bash", script,
    )  # fmt: skip
    assert result.returncode == 3  # the mapper's own status
    assert "num_reg_frames=4" in result.stdout
    records = _records(attempt, "events")
    progress = [r.data for r in records if r.type == "progress"]
    assert [(p.task, p.done, p.total) for p in progress] == [("mapping", 4, 9)]
    models = [r.data for r in records if r.type == "artifact"]
    assert [m.meta["registered"] for m in models] == [2, 4]
    assert {m.key for m in models} == {"sfm"}
    assert models[0].files[0] == ".mini-mesh/runs/r/attempts/1/snapshots/100/cameras.bin"


def test_finished_frames_are_offered_in_batches_without_repeats(tmp_path: Path) -> None:
    attempt = _attempt(tmp_path)
    images = tmp_path / "images"
    images.mkdir()
    script = tmp_path / "ffmpeg.sh"
    script.write_text(
        f"touch {images}/0001.jpg {images}/0002.jpg {images}/0003.jpg\n"
        f"until ls {attempt}/producers/* > /dev/null 2>&1; do sleep 0.02; done\n"
        f"touch {images}/0004.jpg\n"
    )
    result = _run(attempt, "watch-files", "video", "frames", images, "--", "bash", script)
    assert result.returncode == 0
    offers = [r.data for r in _records(attempt, "events") if r.type == "artifact"]
    # The third frame may still be open while it is the last one.
    assert offers[0].files == ["images/0001.jpg", "images/0002.jpg"]
    files = [f for o in offers for f in o.files]
    assert files == [f"images/000{i}.jpg" for i in range(1, 5)]
    assert len({o.key for o in offers}) == len(offers)


@pytest.mark.parametrize("inside", [True, False])
def test_docker_gets_the_attempt_as_the_container_sees_it(tmp_path: Path, inside: bool) -> None:
    from tests.test_docker_wrappers import _run_wrapper

    dataset = tmp_path / "scene"
    attempt = _attempt(dataset if inside else tmp_path / "elsewhere")
    video = dataset / "input.mp4"
    dataset.mkdir(exist_ok=True)
    video.touch()
    env = {
        "MINI_MESH_IMAGE": "test",
        "MINI_MESH_ATTEMPT_DIR": str(attempt),
        "MINI_MESH_DOCKER_CIDFILE": str(attempt / "cidfile"),
        "MINI_MESH_DOCKER_LABEL": "mini-mesh.run=r.1",
    }
    result, args, _ = _run_wrapper(REPO, "run.sh", [str(video)], tmp_path, env_overrides=env)
    if not inside:
        assert result.returncode != 0 and "must lie under" in result.stderr
        return
    assert "MINI_MESH_ATTEMPT_DIR=/data/.mini-mesh/runs/r/attempts/1" in args
    assert args[args.index("--cidfile") + 1] == str(attempt / "cidfile")
    assert args[args.index("--label") + 1] == "mini-mesh.run=r.1"


def test_sharp_frames_hands_over_its_scores(tmp_path: Path, monkeypatch, capsys) -> None:
    monkeypatch.syspath_prepend(REPO / "scripts")
    import sharp_frames

    attempt = _attempt(tmp_path)
    monkeypatch.setenv("MINI_MESH_ATTEMPT_DIR", str(attempt))
    monkeypatch.setattr(sys, "argv", ["sharp_frames.py"])
    monkeypatch.setattr(sharp_frames, "frame_scores", lambda *_: [1.0, 5.0, 2.0, 3.0, 9.0, 4.0])
    monkeypatch.setattr(sharp_frames, "frame_rate", lambda _: 30.0)
    out = attempt / "artifacts" / "sharpness.json"
    sharp_frames.main(["video.mp4", "--windows", "2", "--scores", str(out)])
    assert capsys.readouterr().out == "1\n4\n"  # ffmpeg.sh reads the picks from stdout
    found = Sharpness.model_validate_json(out.read_text())
    assert (found.windows, found.picks, found.fps) == ([[0, 3], [3, 6]], [1, 4], 30.0)
    (record,) = _records(attempt, "sharp_frames")
    assert record.data.files == [str(out.relative_to(tmp_path))]
