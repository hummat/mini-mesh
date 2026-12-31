"""The life of a run: real supervisors around a fake pipeline, killed and stopped at every phase."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import zipfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
from mini_mesh_viewer import nerf, registry, runs, supervise
from mini_mesh_viewer.journal import read_events, read_log, snapshot
from mini_mesh_viewer.protocol import Preset, RunSpec
from mini_mesh_viewer.service import Service

pytestmark = pytest.mark.slow

REPO = Path(__file__).resolve().parents[1]
STAGES = ("video", "sfm", "process", "train", "export")

# Reports like run.sh. With `hold` naming a stage in the dataset it waits in that stage, with a
# child in a session of its own, until the file is gone.
PIPELINE = f"""#!/usr/bin/env bash
set -e
source {REPO}/scripts/events.sh
dataset=$(dirname "$1")
trap 'code=$?; emit exit "code:=$code"' EXIT
trap 'exit 143' TERM
echo "pipeline $*"
echo "live directory: ${{MINI_MESH_LIVE_DIR:-none}}"
for stage in {" ".join(STAGES)}; do
  emit stage stage=$stage state=running
  if [ $stage = video ]; then
    [ ! -e "$dataset/bad.gltf" ] || offer mesh "$dataset/bad.gltf"
    [ ! -e "$dataset/bad-producer" ] || mkdir "$MINI_MESH_ATTEMPT_DIR/producers/a.jsonl"
  fi
  if [ $stage = train ]; then
    run="$dataset/train/scene/$(cat "$dataset/model")/run"
    mkdir -p "$run/sdfstudio_models"
    echo "max_num_iterations: 100" > "$run/config.yml"
    touch "$run/mesh.glb" "$run/mesh.round.glb"
    echo mesh.round.glb > "$run/final_mesh.txt"
    cp "$dataset/checkpoint" "$run/sdfstudio_models/step-000000040.ckpt" 2> /dev/null || true
    cp "$dataset/cut-off" "$run/sdfstudio_models/step-000000080.ckpt" 2> /dev/null || true
  fi
  if [ "$(cat "$dataset/hold" 2> /dev/null)" = $stage ]; then
    setsid sleep 300 &
    touch "$dataset/held"
    while [ -e "$dataset/hold" ]; do sleep 0.05; done
    kill $!
  fi
  if [ -e "$dataset/fail-$stage" ]; then
    emit stage stage=$stage state=failed
    exit 9
  fi
  emit stage stage=$stage state=done
done
"""

# Keeps one container per state directory: `run` starts the pipeline in the background, without
# the client's environment, and waits for it, as the Docker client does.
DOCKER = """#!/usr/bin/env bash
state=$FAKE_DOCKER
[ ! -e "$state/down" ] || { echo "no daemon" >&2; exit 1; }
case "$1" in
  run)
    while [ $# -gt 0 ]; do
      case "$1" in
        --cidfile) cidfile=$2 ;;
        --label) echo "$2" > "$state/label" ;;
      esac
      shift
    done
    sleep "${FAKE_DOCKER_DELAY:-0}"
    ( # nothing of the client's, not even its open files
      for fd in /proc/self/fd/*; do [ "${fd##*/}" -le 2 ] || eval "exec ${fd##*/}>&-"; done
      exec env -i setsid sleep 300 < /dev/null > /dev/null 2>&1
    ) &
    echo $! > "$state/container"
    echo c0ffee > "$cidfile"
    touch "$state/started"
    wait $!
    ;;
  ps)
    [ ! -e "$state/container" ] || [ "label=$(cat "$state/label")" != "${@: -1}" ] || echo c0ffee
    ;;
  stop) kill "$(cat "$state/container")" ;;
  rm) rm "$state/container" ;;
esac
"""


class Runs:
    def __init__(self, tmp_path: Path, catalogue: list[Preset]) -> None:
        self.dataset = tmp_path / "root" / "scene"
        self.dataset.mkdir(parents=True)
        (self.dataset / "video.mp4").touch()
        self.roots = {"root": tmp_path / "root"}
        self.repo = tmp_path / "repo"
        (self.repo / "scripts").mkdir(parents=True)
        script = self.repo / "scripts" / "run.sh"
        script.write_text(PIPELINE)
        script.chmod(0o755)
        # A start over an earlier training asks it whether the settings still match.
        (self.repo / "scripts" / "run_record.py").symlink_to(REPO / "scripts" / "run_record.py")
        self.catalogue = catalogue
        model = next(p.model for p in catalogue if p.name == "object")
        (self.dataset / "model").write_text(model)
        self.experiment = self.dataset / "train" / "scene" / model / "run"

    def spec(self, **fields: Any) -> RunSpec:
        base = {"root": "root", "input": "scene/video.mp4", "mode": "local", "preset": "object"}
        overrides = {"process": {"mask": "rembg"}}
        return RunSpec.model_validate(base | {"overrides": overrides} | fields)

    def start(self, **fields: Any) -> Path:
        repo = REPO if fields.get("mode") == "docker" else self.repo
        run_dir, number = runs.create_run(self.spec(**fields), self.roots, repo, self.catalogue)
        return run_dir / "attempts" / str(number)

    def resumable(self, run_dir: Path) -> bool:
        return runs.resumable(run_dir, self.roots, self.repo, self.catalogue)

    def resume(self, run_dir: Path) -> int:
        return runs.resume_run(run_dir, self.roots, self.repo, self.catalogue)

    def hold(self, stage: str) -> None:
        (self.dataset / "hold").write_text(stage)

    def wait_held(self) -> None:
        until((self.dataset / "held").exists)

    def release(self) -> None:
        (self.dataset / "hold").unlink()


@pytest.fixture(scope="module")
def catalogue() -> list[Preset]:
    return runs.load_catalogue(REPO)


@pytest.fixture
def fake(tmp_path: Path, monkeypatch, catalogue: list[Preset]) -> Iterator[Runs]:
    (tmp_path / "runtime").mkdir()
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "runtime"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    yield Runs(tmp_path, catalogue)
    for pid in processes(tmp_path):
        os.kill(pid, signal.SIGKILL)


def processes(marker: Path | str) -> list[int]:
    """Processes that name MARKER in their arguments or environment, other than this one."""
    found = []
    for entry in Path("/proc").glob("[0-9]*"):
        try:
            text = (entry / "cmdline").read_bytes() + (entry / "environ").read_bytes()
        except OSError:
            continue
        if f"{marker}".encode() in text and int(entry.name) != os.getpid():
            found.append(int(entry.name))
    return found


def until(condition: Callable[[], object], timeout: float = 20) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.02)


def finish(attempt: Path) -> None:
    until(lambda: status(attempt) not in ("starting", "running", "cleaning"))
    until(lambda: snapshot("r", attempt).status == status(attempt))


def status(attempt: Path) -> str:
    return runs.settle(snapshot("r", attempt), attempt).status


def stop(attempt: Path, timeout: float = 90) -> str:
    return runs.stop_run(attempt.parents[1].name, int(attempt.name), timeout)


def launch(attempt: Path) -> registry.Launch:
    found = registry.find(attempt)
    assert found is not None
    return found


def unlocked(path: Path) -> bool:
    fd = registry.try_lock(path)
    if fd is None:
        return False
    os.close(fd)
    return True


def kill_supervisor(attempt: Path) -> None:
    for pid in processes("mini_mesh_viewer.supervise"):
        if launch(attempt).run.encode() in Path(f"/proc/{pid}/cmdline").read_bytes():
            os.kill(pid, signal.SIGKILL)
    # The lock is free once the process is gone.
    until(lambda: unlocked(launch(attempt).control("lock")))


def fake_docker(tmp_path: Path, monkeypatch, delay: int = 0) -> Path:
    """Put DOCKER on the PATH; the directory where it keeps its container."""
    state = tmp_path / "docker"
    (tmp_path / "bin").mkdir()
    state.mkdir()
    docker = tmp_path / "bin" / "docker"
    docker.write_text(DOCKER)
    docker.chmod(0o755)
    monkeypatch.setenv("PATH", f"{docker.parent}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("FAKE_DOCKER", str(state))
    monkeypatch.setenv("FAKE_DOCKER_DELAY", str(delay))
    return state


def kill_client(attempt: Path) -> None:
    for pid in processes(f"MINI_MESH_ATTEMPT_DIR={attempt}"):
        os.kill(pid, signal.SIGKILL)


def assert_complete(attempt: Path) -> None:
    """Every event of a successful run is in the journal, once and in order."""
    events = read_events(attempt)
    assert [e["seq"] for e in events] == list(range(1, len(events) + 1))
    states = [(e["data"].get("stage"), e["data"]["state"]) for e in events]
    stages = [(stage, state) for stage in STAGES for state in ("running", "done")]
    assert states == [(None, "started"), *stages, (None, "succeeded")]
    assert read_log(attempt)[0].count("pipeline ") == 1  # it was started once


def test_a_run_executes_its_command_and_reports_a_failure(fake: Runs) -> None:
    (fake.dataset / "fail-process").touch()
    attempt = fake.start()
    finish(attempt)
    state = snapshot("r", attempt)
    assert (state.status, state.exit_code) == ("failed", 9)
    assert [s.state for s in state.stages[:4]] == ["done", "done", "failed", "pending"]
    command = f"pipeline {fake.dataset}/video.mp4 process --mask rembg train --preset"
    assert command in read_log(attempt)[0]


@pytest.mark.parametrize("folder", ["ours", "open to others", "a link"])
def test_the_live_preview_needs_a_folder_that_is_ours_alone(
    fake: Runs, tmp_path: Path, folder: str
) -> None:
    """Without XDG_RUNTIME_DIR the folder is in /tmp, where another user may have made it first."""
    parent = tmp_path / "runtime" / "mini-mesh"
    if folder == "open to others":
        parent.mkdir()
        parent.chmod(0o777)
    elif folder == "a link":
        (tmp_path / "elsewhere").mkdir(mode=0o700)
        parent.symlink_to(tmp_path / "elsewhere")
    fake.hold("sfm")
    attempt = fake.start()
    fake.wait_held()
    live = runs.live_dir(attempt.parents[1].name, 1)  # where the web service connects
    log = read_log(attempt)[0]
    if folder == "ours":
        assert live is not None and f"live directory: {live}\n" in log
        assert [path.stat().st_mode & 0o777 for path in (parent, live)] == [0o700, 0o700]
    else:
        assert live is None and "live directory: none\n" in log and not list(parent.iterdir())
        assert f"No live preview: {parent} is not" in log
    fake.release()
    finish(attempt)
    assert_complete(attempt)
    assert not list(parent.iterdir())


def test_a_stage_transition_is_committed_within_a_second(fake: Runs) -> None:
    fake.hold("sfm")
    attempt = fake.start()
    fake.wait_held()
    until(lambda: snapshot("r", attempt).stages[1].state == "running", timeout=1)
    fake.release()
    finish(attempt)


def test_a_run_survives_the_death_of_the_web_service(fake: Runs) -> None:
    fake.hold("sfm")
    code = (
        "import sys, time\nfrom pathlib import Path\n"
        "from mini_mesh_viewer import runs\nfrom mini_mesh_viewer.protocol import RunSpec\n"
        "spec = RunSpec.model_validate_json(sys.argv[1])\n"
        "roots = {'root': Path(sys.argv[2])}\n"
        "catalogue = runs.load_catalogue(Path(sys.argv[4]))\n"
        "print(runs.create_run(spec, roots, Path(sys.argv[3]), catalogue)[0], flush=True)\n"
        "time.sleep(300)\n"
    )
    arguments = [fake.spec().model_dump_json(), fake.roots["root"], fake.repo, REPO]
    service = subprocess.Popen(
        [sys.executable, "-c", code, *map(str, arguments)],
        stdout=subprocess.PIPE, text=True, start_new_session=True,
    )  # fmt: skip
    assert service.stdout is not None
    attempt = Path(service.stdout.readline().strip()) / "attempts" / "1"
    fake.wait_held()
    os.killpg(service.pid, signal.SIGKILL)
    service.wait()
    runs.ensure_supervisors()  # what the next service does; this one still has one
    fake.release()
    finish(attempt)
    assert_complete(attempt)


@pytest.mark.parametrize("ends_alone", [False, True])
def test_a_run_survives_the_death_of_its_supervisor(fake: Runs, ends_alone: bool) -> None:
    fake.hold("sfm")
    attempt = fake.start()
    fake.wait_held()
    kill_supervisor(attempt)
    with pytest.raises(runs.Busy):  # the attempt keeps the GPU until it is over
        fake.start()
    if ends_alone:
        fake.release()
        until(lambda: not processes(f"MINI_MESH_ATTEMPT_DIR={attempt}"))
        runs.ensure_supervisors()
    else:
        runs.ensure_supervisors()
        until(lambda: snapshot("r", attempt).stages[1].state == "running")
        fake.release()
    finish(attempt)
    assert_complete(attempt)


def test_a_supervisor_that_dies_before_the_pipeline_starts_is_replaced(
    fake: Runs, monkeypatch
) -> None:
    with monkeypatch.context() as patch:
        patch.setattr(runs, "_supervise", lambda *_: None)
        attempt = fake.start()
    assert snapshot("r", attempt).status == "starting"
    runs.ensure_supervisors()
    finish(attempt)
    assert_complete(attempt)


@pytest.mark.parametrize("supervised", [True, False])
@pytest.mark.parametrize("stage", ["video", "train", "export"])
def test_stop_leaves_no_process_behind(fake: Runs, stage: str, supervised: bool) -> None:
    fake.hold(stage)
    attempt = fake.start()
    fake.wait_held()
    if not supervised:
        kill_supervisor(attempt)
    assert stop(attempt) == "cancelled"
    until(lambda: not processes(attempt), timeout=2)
    state = snapshot("r", attempt)
    assert state.stages[STAGES.index(stage)].state == "running"  # it neither ended nor failed
    fake.release()
    after = fake.start()  # the GPU is free again
    finish(after)
    assert_complete(after)


def test_stop_before_the_pipeline_starts_never_starts_it(fake: Runs, monkeypatch) -> None:
    with monkeypatch.context() as patch:
        patch.setattr(runs, "_supervise", lambda *_: None)
        attempt = fake.start()
    assert stop(attempt) == "cancelled"
    assert not (attempt / "log.txt").exists()


def test_stop_kills_what_ignores_the_request(fake: Runs) -> None:
    script = fake.repo / "scripts" / "run.sh"
    script.write_text(PIPELINE.replace("setsid sleep 300", "(trap '' TERM; sleep 300; :)"))
    fake.hold("sfm")
    attempt = fake.start()
    fake.wait_held()
    assert stop(attempt) == "cancelled"
    until(lambda: not processes(attempt), timeout=2)


@pytest.mark.parametrize("fails", ["", "score", "comparison"])
def test_a_run_bound_to_a_benchmark_scene_is_scored(
    fake: Runs, tmp_path: Path, monkeypatch, fails: str
) -> None:
    reference = tmp_path / "root" / "scenes" / "figure" / "reference"
    reference.mkdir(parents=True)
    (reference / "scene.json").write_text("{}")
    (tmp_path / "bin").mkdir()
    # Stands for `uv run benchmark.py score` and `uv run benchmark_viewer.py`.
    tools = {
        "uv": f'echo "uv $*"\nout="${{@: -1}}"\nmkdir -p "$out"\n[ "{fails}" != score ] || exit 4\n'
        'echo "{}" > "$out/manifest.json"\ncp "$FILES" "$out/files.json"\n',
        "blender": "",
    }
    for name, body in tools.items():
        (tmp_path / "bin" / name).write_text(f"#!/usr/bin/env bash\n{body}")
        (tmp_path / "bin" / name).chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path / 'bin'}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.delenv("BLENDER", raising=False)
    # What benchmark_viewer.py lists when it skipped the run, or showed it.
    shown = {} if fails == "comparison" else {"runs/figure/0/mesh.glb": "mesh.glb"}
    monkeypatch.setenv("FILES", str(tmp_path / "files.json"))
    (tmp_path / "files.json").write_text(json.dumps(shown))
    # A better mesh of the same name from another preset's model.
    other = fake.dataset / "train" / "scene" / "other-model" / "run"
    other.mkdir(parents=True)
    (other / "mesh.clean.glb").touch()
    with pytest.raises(runs.SpecError, match="no root holds"):
        fake.start(benchmark={"scene": "other"})
    with pytest.raises(runs.SpecError, match="no GLB mesh"):  # it exports a PLY
        fake.start(benchmark={"scene": "figure"}, preset="splat", overrides={})

    for name in ("events.py", "events.sh", "score_run.sh"):
        (fake.repo / "scripts" / name).symlink_to(REPO / "scripts" / name)
    attempt = fake.start(benchmark={"scene": "figure"})
    finish(attempt)
    state = snapshot("r", attempt)
    assert state.stages[4].state == "done"
    if fails:
        assert (state.status, state.exit_code) == ("failed", 4 if fails == "score" else 1)
        assert state.stages[5].state == "failed"
        return
    assert (state.status, state.stages[5].state) == ("succeeded", "done")
    assert [a.role for a in state.artifacts] == ["scores"]
    log = read_log(attempt)[0]
    assert f"score {reference.parent} {fake.experiment}/mesh.round.glb" in log


def test_only_one_run_at_a_time(fake: Runs) -> None:
    fake.hold("video")
    attempt = fake.start()
    with pytest.raises(runs.Busy):
        fake.start()
    assert runs.find_runs(fake.roots | {"again": fake.dataset}) == [attempt.parents[1]]
    fake.wait_held()
    stop(attempt)


def test_resume_continues_a_stopped_run_from_its_checkpoint(fake: Runs) -> None:
    fake.hold("train")
    with zipfile.ZipFile(fake.dataset / "checkpoint", "w") as archive:
        archive.writestr("weights", "x")
    # A save that was cut off is no checkpoint.
    (fake.dataset / "cut-off").write_bytes(b"PK\x03\x04 cut off")
    attempt = fake.start(overwrite=["sfm"])
    run_dir = attempt.parents[1]
    fake.wait_held()
    with pytest.raises((runs.Busy, runs.ResumeError)):
        fake.resume(run_dir)
    stop(attempt)
    assert fake.resumable(run_dir)
    fake.release()
    assert fake.resume(run_dir) == 2
    second = run_dir / "attempts" / "2"
    finish(second)
    record = runs.read_attempt(second)
    assert (record.parent_attempt, record.resumed_from_step) == (1, 40)
    assert "--resume-step 40" in " ".join(record.argv)
    assert "sfm" not in record.argv
    assert_complete(second)
    assert not fake.resumable(run_dir)


def test_resume_refuses_what_it_cannot_continue(fake: Runs) -> None:
    fake.hold("sfm")
    attempt = fake.start()
    run_dir = attempt.parents[1]
    fake.wait_held()
    stop(attempt)
    with pytest.raises(runs.ResumeError, match="did not reach training"):
        fake.resume(run_dir)

    (fake.dataset / "fail-export").touch()
    fake.release()
    failed = fake.start()
    finish(failed)
    assert fake.resumable(failed.parents[1])  # only the export is left
    config = fake.experiment / "config.yml"
    os.utime(config)
    with pytest.raises(runs.ResumeError, match="belongs to a later run"):
        fake.resume(failed.parents[1])


@pytest.mark.parametrize("phase", ["starting", "running", "adopted"])
def test_stop_removes_the_container(fake: Runs, tmp_path: Path, monkeypatch, phase: str) -> None:
    """The real docker/run.sh with a fake Docker, whose container outlives its client."""
    state = fake_docker(tmp_path, monkeypatch, delay=1 if phase == "starting" else 0)
    attempt = fake.start(mode="docker")
    if phase == "starting":
        until((state / "label").exists)
        assert stop(attempt) == "cancelled"
        assert not (state / "container").exists()
        return
    until((state / "started").exists)
    container = int((state / "container").read_text())
    if phase == "adopted":
        kill_supervisor(attempt)
        kill_client(attempt)  # the client died too; the container works on
        with pytest.raises(runs.Busy):
            fake.start()
        runs.ensure_supervisors()
        time.sleep(0.5)
        assert snapshot("r", attempt).status == "running"
        with pytest.raises(runs.Busy):
            fake.start()
    assert stop(attempt) == "cancelled"
    assert not (state / "container").exists()
    until(lambda: not Path(f"/proc/{container}").exists(), timeout=2)
    until(lambda: not processes(attempt), timeout=2)


def test_a_stop_that_docker_cannot_confirm_keeps_the_gpu(
    fake: Runs, tmp_path: Path, monkeypatch
) -> None:
    state = fake_docker(tmp_path, monkeypatch, delay=60)  # the container is not there yet
    attempt = fake.start(mode="docker")
    until((state / "label").exists)
    (state / "down").touch()
    assert stop(attempt) == "cleaning"
    shown = snapshot("r", attempt)
    assert (shown.status, "no daemon" in (shown.reason or "")) == ("cleaning", True)
    with pytest.raises(runs.Busy):
        fake.start()
    (state / "down").unlink()
    finish(attempt)
    assert status(attempt) == "cancelled"


def import_run(fake: Runs, folder: str = "elsewhere") -> Path:
    """The attempt of a run that came with a dataset and claims to be going on."""
    fake.hold("video")
    attempt = fake.start()
    fake.wait_held()
    target = fake.roots["root"] / folder
    shutil.copytree(attempt.parents[1], target / runs.RUNS / attempt.parents[1].name)
    stop(attempt)
    fake.release()
    shutil.rmtree(attempt.parents[1])
    return target / runs.RUNS / attempt.parents[1].name / "attempts" / "1"


@contextmanager
def stranger() -> Iterator[subprocess.Popen[bytes]]:
    """A process that is none of the pipeline's."""
    process = subprocess.Popen(["sleep", "300"], start_new_session=True)
    try:
        yield process
    finally:
        process.kill()
        process.wait()


def forge(attempt: Path, process: subprocess.Popen[bytes], **fields: Any) -> None:
    """Name PROCESS as the pipeline in the record that lies in the dataset."""
    record = json.loads((attempt / "attempt.json").read_text())
    start = int(Path(f"/proc/{process.pid}/stat").read_text().split(") ")[1].split()[19])
    record |= {"pid": process.pid, "pid_start": start} | fields
    (attempt / "attempt.json").write_text(json.dumps(record))


@pytest.mark.parametrize("started", [False, True])
def test_an_imported_run_is_only_shown(fake: Runs, started: bool) -> None:
    attempt = import_run(fake)
    if not started:
        (attempt / "log.txt").unlink()
    mark = fake.roots["root"] / "mark"
    with stranger() as other:
        forge(attempt, other, argv=["/usr/bin/touch", str(mark)])
        runs.ensure_supervisors()
        time.sleep(1)
        service = Service(fake.roots, fake.repo, fake.catalogue)
        with pytest.raises(runs.Imported):
            service.stop(attempt.parents[1].name, 1)
        assert not mark.exists()
        assert other.poll() is None
    with pytest.raises(runs.Imported):
        fake.resume(attempt.parents[1])
    assert status(attempt) == "unfinished"
    assert runs.find_runs(fake.roots) == [attempt.parents[1]]


def test_a_changed_record_in_the_dataset_redirects_no_stop(fake: Runs) -> None:
    fake.hold("video")
    attempt = fake.start()
    fake.wait_held()
    with stranger() as other:
        kill_supervisor(attempt)
        forge(attempt, other)
        assert stop(attempt) == "cancelled"
        until(lambda: not processes(attempt), timeout=2)
        assert other.poll() is None
    assert launch(attempt).token not in (attempt / "attempt.json").read_text()


@pytest.mark.parametrize("linked", ["log.txt", "journal.jsonl", "producers", "."])
def test_a_run_with_links_is_not_shown(fake: Runs, tmp_path: Path, linked: str) -> None:
    attempt = import_run(fake)
    outside = tmp_path / "outside"
    shutil.move(attempt / linked, outside)
    (attempt / linked).symlink_to(outside)
    assert runs.find_runs(fake.roots) == []


def test_no_run_starts_through_a_linked_directory(fake: Runs, tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (fake.dataset / ".mini-mesh").symlink_to(outside)
    with pytest.raises(runs.SpecError, match="link"):
        fake.start()
    assert not list(outside.iterdir())


@pytest.mark.parametrize("name", ["images-figure", "train"])
def test_a_run_is_found_whatever_its_dataset_is_called(fake: Runs, name: str) -> None:
    fake.dataset = fake.dataset.rename(fake.dataset.with_name(name))
    fake.hold("video")
    attempt = fake.start(input=f"{name}/video.mp4")
    fake.wait_held()
    kill_supervisor(attempt)
    assert runs.find_runs(fake.roots) == [attempt.parents[1]]
    runs.ensure_supervisors()
    fake.release()
    finish(attempt)
    assert_complete(attempt)


@pytest.mark.parametrize("trouble", ["bad.gltf", "bad-producer"])
def test_stop_works_whatever_a_producer_offers(fake: Runs, trouble: str) -> None:
    (fake.dataset / trouble).write_text("[]")
    fake.hold("video")
    attempt = fake.start()
    fake.wait_held()
    time.sleep(0.5)  # for the supervisor to meet it
    assert stop(attempt, timeout=20) == "cancelled"
    until(lambda: not processes(attempt), timeout=2)
    if trouble == "bad.gltf":
        assert [a.status for a in snapshot("r", attempt).artifacts] == ["broken"]


def test_what_a_dying_service_left_behind_is_ignored(fake: Runs) -> None:
    (fake.dataset / "fail-export").touch()
    attempt = fake.start()
    finish(attempt)
    run_dir = attempt.parents[1]
    # Stopped after creating the directory of a new run, and of a new attempt.
    empty = run_dir.with_name("20990101T000000Z-00000000")
    empty.mkdir()
    shutil.copy(run_dir / "run.json", empty)
    (run_dir / "attempts" / "2").mkdir()
    assert runs.find_runs(fake.roots) == [run_dir]
    assert runs.attempts(run_dir) == [1]
    (fake.dataset / "fail-export").unlink()
    fake.resume(run_dir)
    second = run_dir / "attempts" / str(runs.attempts(run_dir)[-1])
    finish(second)
    assert_complete(second)
    with pytest.raises(runs.Stale):
        stop(attempt)


def test_resume_loads_only_checkpoints_the_run_wrote(fake: Runs) -> None:
    fake.hold("train")
    with zipfile.ZipFile(fake.dataset / "checkpoint", "w") as archive:
        archive.writestr("weights", "x")
    attempt = fake.start()
    fake.wait_held()
    stop(attempt)
    run_dir = attempt.parents[1]
    saved = fake.experiment / "sdfstudio_models"
    with pytest.raises(runs.ResumeError, match="no checkpoint of step 80"):
        runs.resume_run(run_dir, fake.roots, fake.repo, fake.catalogue, 80)
    other = {"other": fake.roots["root"].parent / "repo"}
    with pytest.raises(runs.ResumeError, match="none of the folders"):
        runs.resume_run(run_dir, other, fake.repo, fake.catalogue)
    assert fake.resumable(run_dir)
    # The export would load the last one, whichever the training continued from.
    foreign = saved / "step-000000080.ckpt"
    shutil.copy2(saved / "step-000000040.ckpt", foreign)
    assert not fake.resumable(run_dir)
    foreign.unlink()
    assert fake.resumable(run_dir)
    shutil.copy2(fake.dataset / "checkpoint", saved / "step-000000040.ckpt")
    assert not fake.resumable(run_dir)


def test_an_export_loads_no_foreign_checkpoint(fake: Runs) -> None:
    (fake.dataset / "checkpoint").write_bytes(b"PK")
    (fake.dataset / "fail-export").touch()
    attempt = fake.start()
    finish(attempt)
    run_dir = attempt.parents[1]
    assert fake.resumable(run_dir)
    checkpoint = fake.experiment / "sdfstudio_models" / "step-000000040.ckpt"
    checkpoint.write_bytes(b"foreign")
    with pytest.raises(runs.ResumeError, match="step-000000040.ckpt was not written by"):
        fake.resume(run_dir)


# Opens its socket like nerf_view.py, and stays until it is ended.
NERF_VIEW = """
import socket, sys, time
server = socket.socket(socket.AF_UNIX)
server.bind(sys.argv[sys.argv.index("--socket") + 1])
time.sleep(300)
"""


def test_a_finished_nerf_is_shown_until_a_run_needs_the_card(
    fake: Runs, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(nerf, "WATCH", 0.05)
    short = tempfile.TemporaryDirectory()  # the path of a socket holds 107 bytes
    monkeypatch.setenv("XDG_RUNTIME_DIR", short.name)
    script = fake.repo / "scripts" / "nerf_view.py"
    script.write_text(NERF_VIEW)
    (fake.dataset / "model").write_text("nerfacto")
    attempt = fake.start(preset="nerf", overrides={})
    finish(attempt)
    run = attempt.parents[1].name

    async def scenario() -> None:
        view = nerf.NerfView(Service(fake.roots, fake.repo, fake.catalogue))
        first = await view.open(run)
        assert first.exists() and processes(script), "the model is loaded"
        assert await view.open(run) == first and len(processes(script)) == 1

        fake.hold("sfm")
        other = await asyncio.to_thread(fake.start, name="other")
        await asyncio.to_thread(until, lambda: not processes(script))
        with pytest.raises(runs.Busy):
            await view.open(run)
        assert not processes(script)
        fake.release()
        await asyncio.to_thread(finish, other)

        config = fake.dataset / "train" / "scene" / "nerfacto" / "run" / "config.yml"
        config.write_text("foreign")
        with pytest.raises(runs.Refused):
            await view.open(run)
        assert not processes(script), "loading it could run foreign code"
        await view.close()

    with short:
        asyncio.run(scenario())


def test_a_new_run_uses_no_foreign_training(fake: Runs) -> None:
    finish(fake.start())
    finish(fake.start())  # a training from here may be used again
    (fake.experiment / "config.yml").write_text("foreign")
    with pytest.raises(runs.SpecError, match="choose another name, or overwrite"):
        fake.start()
    for fields in ({"skip": ["train", "export"]}, {"name": "other"}, {"overwrite": ["train"]}):
        finish(fake.start(**fields))


@pytest.mark.parametrize("name", ["train", "masks", "masks/0.png"])
def test_no_run_writes_through_a_link_out_of_the_roots(
    fake: Runs, tmp_path: Path, name: str
) -> None:
    (fake.dataset / "masks").mkdir()
    link = fake.dataset / name
    if link.is_dir():
        link.rmdir()
    link.symlink_to(tmp_path / "outside")
    with pytest.raises(runs.SpecError, match="out of the configured roots"):
        fake.start()
    link.unlink()
    (fake.roots["root"] / "elsewhere").mkdir()
    link.symlink_to(fake.roots["root"] / "elsewhere")
    runs.preview(fake.spec(), fake.roots, fake.repo, fake.catalogue)  # inside is fine


def test_no_scene_from_outside_the_roots_is_scored(fake: Runs, tmp_path: Path) -> None:
    reference = tmp_path / "outside" / "reference"
    reference.mkdir(parents=True)
    (reference / "scene.json").write_text("{}")
    (fake.roots["root"] / "statue").symlink_to(reference.parent)
    with pytest.raises(runs.SpecError, match="statue"):
        fake.start(benchmark={"scene": "statue"})


def test_a_run_goes_on_while_its_record_cannot_be_written(fake: Runs, monkeypatch) -> None:
    with monkeypatch.context() as patch:
        patch.setattr(runs, "_supervise", lambda *_: None)
        attempt = fake.start()
    fake.hold("sfm")
    write = registry.save
    refused = []

    def full_disk(record: registry.Launch) -> None:
        after = "outcome" if record.outcome else "pid" if record.pid else None
        if after and refused.count(after) < 2:
            refused.append(after)
            raise OSError("No space left on device")
        write(record)

    monkeypatch.setattr(registry, "save", full_disk)
    supervisor = threading.Thread(target=supervise.Supervisor(launch(attempt)).run)
    supervisor.start()
    fake.wait_held()
    until(lambda: launch(attempt).pid)
    with pytest.raises(runs.Busy):
        fake.start()
    fake.release()
    supervisor.join(20)
    assert refused == ["pid", "pid", "outcome", "outcome"]
    assert status(attempt) == "succeeded"
    assert_complete(attempt)


def test_an_unreadable_record_keeps_the_gpu(fake: Runs) -> None:
    fake.hold("sfm")
    attempt = fake.start()
    fake.wait_held()
    record = launch(attempt).control("json")
    kept = record.read_bytes()
    record.write_bytes(b"{")
    with pytest.raises(runs.Busy, match=str(record)):
        fake.start()
    record.write_bytes(kept)
    assert stop(attempt) == "cancelled"


@pytest.mark.parametrize("damage", ["attempt.json", "journal.jsonl", "attempts", "dataset"])
def test_stop_works_whatever_became_of_the_run_directory(
    fake: Runs, tmp_path: Path, damage: str
) -> None:
    fake.hold("sfm")
    attempt = fake.start()
    fake.wait_held()
    if damage == "attempt.json":
        (attempt / damage).unlink()
    elif damage == "journal.jsonl":
        (attempt / damage).write_text("{\n{\n")
    else:
        moved = fake.dataset if damage == "dataset" else attempt.parent
        moved.rename(tmp_path / "moved")
        moved.symlink_to(tmp_path / "moved")
    service = Service(fake.roots, fake.repo, fake.catalogue)
    run = attempt.parents[1].name
    (shown,) = service.index().runs
    assert (shown.id, shown.status) == (run, "running")
    assert service.stop(run, 1) == "cancelled"
    until(lambda: not processes(attempt), timeout=2)


def test_an_adopted_cleanup_goes_on(fake: Runs, tmp_path: Path, monkeypatch) -> None:
    state = fake_docker(tmp_path, monkeypatch)
    attempt = fake.start(mode="docker")
    until((state / "started").exists)
    kill_supervisor(attempt)
    # As it is once the supervisor began to clean up after a stop and its marker is gone.
    registry.save(launch(attempt).model_copy(update={"problem": "no daemon"}))
    runs.ensure_supervisors()
    finish(attempt)
    assert not (state / "container").exists()


def test_an_adoption_that_fails_can_be_tried_again(fake: Runs, monkeypatch) -> None:
    fake.hold("sfm")
    attempt = fake.start()
    fake.wait_held()
    kill_supervisor(attempt)

    def fail(*_: object) -> None:
        raise OSError("no more processes")

    with monkeypatch.context() as patch:
        patch.setattr(runs, "_supervise", fail)
        with pytest.raises(OSError, match="no more processes"):
            runs.ensure_supervisors()
    runs.ensure_supervisors()
    fake.release()
    finish(attempt)


def test_an_interrupted_start_does_not_block_the_next_resume(fake: Runs, monkeypatch) -> None:
    (fake.dataset / "fail-export").touch()
    attempt = fake.start()
    finish(attempt)
    run_dir = attempt.parents[1]

    def die(*_: object) -> None:
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(registry, "save", die)
        patch.setattr(shutil, "rmtree", lambda *_, **__: None)
        with pytest.raises(KeyboardInterrupt):
            fake.resume(run_dir)
    assert fake.resume(run_dir) == 2
    finish(run_dir / "attempts" / "2")


def test_the_journal_gets_an_outcome_its_supervisor_could_not_tell(fake: Runs) -> None:
    attempt = fake.start()
    finish(attempt)
    until(lambda: unlocked(launch(attempt).control("lock")))
    journal = attempt / "journal.jsonl"
    journal.write_text("".join(journal.read_text().splitlines(keepends=True)[:-1]))
    registry.save(launch(attempt).model_copy(update={"told": False}))
    runs.ensure_supervisors()
    until(lambda: snapshot("r", attempt).status == "succeeded")
    assert_complete(attempt)
