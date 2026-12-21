"""The life of a run: real supervisors around a fake pipeline, killed and stopped at every phase."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
import zipfile
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from mini_mesh_viewer import runs
from mini_mesh_viewer.journal import read_events, read_log, snapshot
from mini_mesh_viewer.protocol import Preset, RunSpec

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
for stage in {" ".join(STAGES)}; do
  emit stage stage=$stage state=running
  if [ $stage = train ]; then
    run="$dataset/train/scene/$(cat "$dataset/model")/run"
    mkdir -p "$run/sdfstudio_models"
    echo "max_num_iterations: 100" > "$run/config.yml"
    touch "$run/mesh.glb"
    cp "$dataset/checkpoint" "$run/sdfstudio_models/step-000000040.ckpt" 2> /dev/null || true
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
    env -i setsid sleep 300 < /dev/null > /dev/null 2>&1 &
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
        self.catalogue = catalogue
        model = next(p.model for p in catalogue if p.name == "object")
        (self.dataset / "model").write_text(model)
        self.experiment = self.dataset / "train" / "scene" / model / "run"

    def spec(self, **fields: Any) -> RunSpec:
        base = {"root": "root", "input": "scene/video.mp4", "mode": "local", "preset": "object"}
        overrides = {"process": {"mask": "sam3"}}
        return RunSpec.model_validate(base | {"overrides": overrides} | fields)

    def start(self, **fields: Any) -> Path:
        repo = REPO if fields.get("mode") == "docker" else self.repo
        run_dir, number = runs.create_run(self.spec(**fields), self.roots, repo, self.catalogue)
        return run_dir / "attempts" / str(number)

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
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "runtime"))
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
    until(lambda: snapshot("r", attempt).status not in ("starting", "running"))


def unlocked(path: Path) -> bool:
    fd = runs.try_lock(path)
    if fd is None:
        return False
    os.close(fd)
    return True


def kill_supervisor(attempt: Path) -> None:
    for pid in processes("mini_mesh_viewer.supervise"):
        if str(attempt).encode() in Path(f"/proc/{pid}/cmdline").read_bytes():
            os.kill(pid, signal.SIGKILL)
    # The lock is free once the process is gone.
    until(lambda: unlocked(attempt / "supervisor.lock"))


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
    command = f"pipeline {fake.dataset}/video.mp4 process --mask sam3 train --preset"
    assert command in read_log(attempt)[0]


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
    runs.ensure_supervisors(fake.roots)  # what the next service does; this one still has one
    fake.release()
    finish(attempt)
    assert_complete(attempt)


@pytest.mark.parametrize("ends_alone", [False, True])
def test_a_run_survives_the_death_of_its_supervisor(fake: Runs, ends_alone: bool) -> None:
    fake.hold("sfm")
    attempt = fake.start()
    fake.wait_held()
    kill_supervisor(attempt)
    with pytest.raises(runs.Busy):  # the pipeline itself keeps the GPU
        fake.start()
    if ends_alone:
        fake.release()
        until(lambda: not processes(f"MINI_MESH_ATTEMPT_DIR={attempt}"))
        runs.ensure_supervisors(fake.roots)
    else:
        runs.ensure_supervisors(fake.roots)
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
    runs.ensure_supervisors(fake.roots)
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
    assert runs.stop_attempt(attempt) == "cancelled"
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
    assert runs.stop_attempt(attempt) == "cancelled"
    assert not (attempt / "log.txt").exists()


def test_stop_kills_what_ignores_the_request(fake: Runs) -> None:
    script = fake.repo / "scripts" / "run.sh"
    script.write_text(PIPELINE.replace("setsid sleep 300", "(trap '' TERM; sleep 300; :)"))
    fake.hold("sfm")
    attempt = fake.start()
    fake.wait_held()
    assert runs.stop_attempt(attempt) == "cancelled"
    until(lambda: not processes(attempt), timeout=2)


@pytest.mark.parametrize("fails", [False, True])
def test_a_run_bound_to_a_benchmark_scene_is_scored(
    fake: Runs, tmp_path: Path, monkeypatch, fails: bool
) -> None:
    reference = tmp_path / "root" / "scenes" / "figure" / "reference"
    reference.mkdir(parents=True)
    (reference / "scene.json").write_text("{}")
    (tmp_path / "bin").mkdir()
    # Stands for `uv run benchmark.py score` and `uv run benchmark_viewer.py`.
    tools = {
        "uv": f'echo "uv $*"\nout="${{@: -1}}"\nmkdir -p "$out"\n[ {fails:d} = 0 ] || exit 4\n'
        'echo "{}" > "$out/manifest.json"\necho "{}" > "$out/files.json"\n',
        "blender": "",
    }
    for name, body in tools.items():
        (tmp_path / "bin" / name).write_text(f"#!/usr/bin/env bash\n{body}")
        (tmp_path / "bin" / name).chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path / 'bin'}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.delenv("BLENDER", raising=False)
    with pytest.raises(runs.SpecError, match="no root holds"):
        fake.start(benchmark={"scene": "other"})

    for name in ("events.py", "events.sh", "score_run.sh"):
        (fake.repo / "scripts" / name).symlink_to(REPO / "scripts" / name)
    attempt = fake.start(benchmark={"scene": "figure"})
    finish(attempt)
    state = snapshot("r", attempt)
    assert state.stages[4].state == "done"
    if fails:
        assert (state.status, state.exit_code) == ("failed", 4)
        assert state.stages[5].state == "failed"
        return
    assert (state.status, state.stages[5].state) == ("succeeded", "done")
    assert [(a.role, a.status) for a in state.artifacts] == [("scores", "ok")]
    log = read_log(attempt)[0]
    assert f"score {reference.parent} {fake.experiment}/mesh.glb" in log


def test_only_one_run_at_a_time(fake: Runs) -> None:
    fake.hold("video")
    attempt = fake.start()
    with pytest.raises(runs.Busy):
        fake.start()
    assert runs.find_runs(fake.roots | {"again": fake.dataset}) == [attempt.parents[1]]
    fake.wait_held()
    runs.stop_attempt(attempt)


def test_resume_continues_a_stopped_run_from_its_checkpoint(fake: Runs) -> None:
    fake.hold("train")
    with zipfile.ZipFile(fake.dataset / "checkpoint", "w") as archive:
        archive.writestr("weights", "x")
    attempt = fake.start(overwrite=["sfm"])
    run_dir = attempt.parents[1]
    fake.wait_held()
    with pytest.raises((runs.Busy, runs.ResumeError)):
        runs.resume_run(run_dir, fake.repo, fake.catalogue)
    runs.stop_attempt(attempt)
    assert runs.resumable(run_dir, fake.catalogue)
    # A save that was cut off is no checkpoint.
    saved = fake.experiment / "sdfstudio_models"
    (saved / "step-000000080.ckpt").write_bytes(b"PK\x03\x04 cut off")

    fake.release()
    assert runs.resume_run(run_dir, fake.repo, fake.catalogue) == 2
    second = run_dir / "attempts" / "2"
    finish(second)
    record = runs.read_attempt(second)
    assert (record.parent_attempt, record.resumed_from_step) == (1, 40)
    assert "--resume-step 40" in " ".join(record.argv)
    assert "sfm" not in record.argv
    assert_complete(second)
    assert not runs.resumable(run_dir, fake.catalogue)


def test_resume_refuses_what_it_cannot_continue(fake: Runs) -> None:
    fake.hold("sfm")
    attempt = fake.start()
    run_dir = attempt.parents[1]
    fake.wait_held()
    runs.stop_attempt(attempt)
    with pytest.raises(runs.ResumeError, match="did not reach training"):
        runs.resume_run(run_dir, fake.repo, fake.catalogue)

    (fake.dataset / "fail-export").touch()
    fake.release()
    failed = fake.start()
    finish(failed)
    assert runs.resumable(failed.parents[1], fake.catalogue)  # only the export is left
    config = fake.experiment / "config.yml"
    later = time.time() + 60
    os.utime(config, (later, later))
    with pytest.raises(runs.ResumeError, match="belongs to a later run"):
        runs.resume_run(failed.parents[1], fake.repo, fake.catalogue)


@pytest.mark.parametrize("phase", ["starting", "running", "adopted"])
def test_stop_removes_the_container(fake: Runs, tmp_path: Path, monkeypatch, phase: str) -> None:
    """The real docker/run.sh with a fake Docker, whose container outlives its client."""
    state = tmp_path / "docker"
    (tmp_path / "bin").mkdir()
    state.mkdir()
    docker = tmp_path / "bin" / "docker"
    docker.write_text(DOCKER)
    docker.chmod(0o755)
    monkeypatch.setenv("PATH", f"{docker.parent}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("FAKE_DOCKER", str(state))
    monkeypatch.setenv("FAKE_DOCKER_DELAY", "1" if phase == "starting" else "0")
    attempt = fake.start(mode="docker")
    if phase == "starting":
        until((state / "label").exists)
        assert runs.stop_attempt(attempt) == "cancelled"
        assert not (state / "container").exists()
        return
    until((state / "started").exists)
    container = int((state / "container").read_text())
    if phase == "adopted":
        kill_supervisor(attempt)
        for pid in processes(f"MINI_MESH_ATTEMPT_DIR={attempt}"):
            os.kill(pid, signal.SIGKILL)  # the client died too; the container works on
        runs.ensure_supervisors(fake.roots)
        time.sleep(0.5)
        assert snapshot("r", attempt).status == "running"
    assert runs.stop_attempt(attempt) == "cancelled"
    assert not (state / "container").exists()
    until(lambda: not Path(f"/proc/{container}").exists(), timeout=2)
    until(lambda: not processes(attempt), timeout=2)  # the supervisor leaves last
