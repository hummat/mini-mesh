"""Runs: a browser's RunSpec checked against the preset catalogue, turned into a run.sh command,
and started, stopped and resumed through detached supervisors (supervise.py).

A run is one configuration, an attempt one invocation of run.sh for it:

    <dataset>/.mini-mesh/runs/<run>/run.json                 the spec as submitted
    <dataset>/.mini-mesh/runs/<run>/attempts/<n>/            attempt.json, journal.jsonl, log.txt,
                                                             producers/, artifacts/

Who may act on an attempt is decided by file locks, which the kernel releases when their holders
die: `supervisor.lock` in the attempt, and one lock per user for the GPU.
"""

from __future__ import annotations

import fcntl
import json
import math
import os
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import get_args

from .journal import ended, now, snapshot, write_atomic
from .protocol import (
    AttemptRecord,
    AttemptStatus,
    Name,
    Override,
    Preset,
    RunRecord,
    RunSpec,
    dump,
)

RUNS = Path(".mini-mesh") / "runs"
CONTEXTS = ("video", "sfm", "process", "train", "export")  # run.sh's, in its order
IMAGES = {".jpg", ".jpeg", ".png"}
CHECKPOINT = re.compile(r"step-(\d+)\.ckpt")
NAME = re.compile(get_args(Name)[1].metadata[0].pattern)
TEXT = re.compile(r"[^-\x00-\x1f\x7f][^\x00-\x1f\x7f]{0,199}")


class SpecError(ValueError):
    """A RunSpec that cannot run; `field` names the part at fault, dotted."""

    def __init__(self, field: str, message: str) -> None:
        super().__init__(message)
        self.field = field


class Busy(RuntimeError):
    """Another run holds the GPU."""


class ResumeError(ValueError):
    """The run has nothing to continue from."""


# ---- RunSpec to argv ----


def load_catalogue(repo: Path) -> list[Preset]:
    command = [str(repo / "scripts" / "run.sh"), "--list-presets", "--json"]
    out = subprocess.run(command, capture_output=True, text=True, check=True).stdout
    return [Preset.model_validate(entry) for entry in json.loads(out)]


def find_preset(catalogue: Sequence[Preset], name: str) -> Preset:
    for preset in catalogue:
        if preset.name == name:
            return preset
    raise SpecError("preset", f"there is no preset {name}")


def _flag(override: Override, value: object, field: str) -> list[str]:
    """The arguments that set OVERRIDE to VALUE."""
    if override.type == "bool":
        if not isinstance(value, bool):
            raise SpecError(field, "must be true or false")
        return [override.flag] if value else []
    if override.type == "choice":
        if value not in (override.choices or []):
            raise SpecError(field, f"must be one of {', '.join(override.choices or [])}")
        return [override.flag, str(value)]
    if override.type == "string_list":
        if not isinstance(value, list) or not value:
            raise SpecError(field, "must be a list of texts")
        for text in value:
            if not TEXT.fullmatch(text):
                raise SpecError(field, "each text needs 1 to 200 characters, the first not a dash")
        return [part for text in value for part in (override.flag, text)]
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise SpecError(field, "must be a number")
    if override.type == "int" and value != int(value):
        raise SpecError(field, "must be a whole number")
    if override.min is not None and value < override.min:
        raise SpecError(field, f"must be at least {override.min:g}")
    if override.max is not None and value > override.max:
        raise SpecError(field, f"must be at most {override.max:g}")
    return [override.flag, str(int(value) if value == int(value) else value)]


def build_argv(
    spec: RunSpec,
    catalogue: Sequence[Preset],
    repo: Path,
    input_path: Path,
    resume_step: int | None = None,
    resume: bool = False,
) -> list[str]:
    """The command that runs SPEC: the one place where a spec becomes arguments. Whatever the
    catalogue does not list raises SpecError.

    A RESUMEd run overwrites no stage but the export, whose files may be from an earlier step, and
    with RESUME_STEP continues training from that checkpoint.
    """
    preset = find_preset(catalogue, spec.preset)
    allowed = {(o.context, o.name): o for o in preset.overrides}
    parts: dict[str, list[str]] = {context: [] for context in CONTEXTS}
    for context, values in spec.overrides.items():
        for name, value in values.items():
            field = f"overrides.{context}.{name}"
            override = allowed.get((context, name))
            if override is None:
                raise SpecError(field, f"preset {preset.name} has no such setting")
            for other in override.excludes:
                if other in values:
                    raise SpecError(field, f"cannot be combined with {other}")
            for other, needed in override.requires.items():
                if values.get(other) != needed:
                    raise SpecError(field, f"needs {other} set to {needed}")
            parts[context] += _flag(override, value, field)

    name = spec.name or input_path.parent.name
    if not NAME.fullmatch(name):
        raise SpecError("name", f"{name!r} cannot name an experiment: use letters, digits, . _ -")
    train = ["--preset", preset.name]
    if spec.steps is not None:
        train += ["--steps", str(spec.steps)]
    parts["train"] = [*train, "--name", name, *parts["train"]]
    if resume_step is not None:
        parts["train"] += ["--resume-step", str(resume_step)]

    for field in ("overwrite", "skip"):
        for stage in getattr(spec, field):
            if stage not in CONTEXTS:
                raise SpecError(field, f"run.sh has no stage {stage}")
    for stage in CONTEXTS:
        if stage in spec.skip:
            if stage in spec.overwrite:
                raise SpecError("skip", f"{stage} cannot be both skipped and overwritten")
            parts[stage].append("--skip")
        elif stage == "export" if resume else stage in spec.overwrite:
            parts[stage].append("--overwrite")

    script = repo / ("docker" if spec.mode == "docker" else "scripts") / "run.sh"
    argv = [str(script), str(input_path)]
    for context in CONTEXTS:
        if parts[context]:
            argv += [context, *parts[context]]
    return argv


def _resolve_input(spec: RunSpec, roots: Mapping[str, Path]) -> Path:
    """The input with its symlinks resolved; its directory, which run.sh writes into, must lie
    inside the root."""
    if spec.root not in roots:
        raise SpecError("root", f"there is no root {spec.root}")
    root = roots[spec.root].resolve()
    path = (root / spec.input).resolve()
    if not path.is_relative_to(root) or not path.parent.is_relative_to(root):
        raise SpecError("input", "lies outside the root, or its directory does")
    if not path.exists():
        raise SpecError("input", f"{spec.input} does not exist")
    if path.is_dir():
        if path.name != "images":
            raise SpecError("input", "a directory of photos must be called images")
        if not any(f.suffix.lower() in IMAGES for f in path.iterdir()):
            raise SpecError("input", f"{spec.input} holds no images")
    if not os.access(path.parent, os.W_OK):
        raise SpecError("input", "its directory is not writable")
    return path


def _score_scene(spec: RunSpec, roots: Mapping[str, Path], preset: Preset) -> Path | None:
    """The directory of the benchmark scene the run is scored on."""
    if spec.benchmark is None:
        return None
    if preset.trainer == "splat":
        raise SpecError("benchmark", "a splat has no mesh to score")
    if "export" in spec.skip:
        raise SpecError("benchmark", "scoring needs the export")
    for tool in (os.environ.get("BLENDER", "blender"), "uv"):
        if shutil.which(tool) is None:
            raise SpecError("benchmark", f"scoring needs {tool} on this machine")
    name = spec.benchmark.scene
    for root in roots.values():
        for scene in (root / "scenes" / name, root / name):
            if (scene / "reference" / "scene.json").is_file():
                return scene.resolve()
    raise SpecError("benchmark.scene", f"no root holds the benchmark scene {name}")


def _check(
    spec: RunSpec, roots: Mapping[str, Path], repo: Path, catalogue: Sequence[Preset]
) -> tuple[Path, list[str], Path | None]:
    path = _resolve_input(spec, roots)
    argv = build_argv(spec, catalogue, repo, path)
    preset = find_preset(catalogue, spec.preset)
    # run.sh takes the masks of an earlier run from transforms.json; without one it would refuse.
    if (
        preset.needs_masks
        and "mask" not in spec.overrides.get("process", {})
        and not (path.parent / "transforms.json").is_file()
    ):
        raise SpecError("overrides.process.mask", f"preset {preset.name} needs masks")
    if spec.mode == "docker" and shutil.which("docker") is None:
        raise SpecError("mode", "docker is not installed")
    return path, argv, _score_scene(spec, roots, preset)


def preview(
    spec: RunSpec, roots: Mapping[str, Path], repo: Path, catalogue: Sequence[Preset]
) -> list[str]:
    """The command SPEC would run, after every check that starting it makes."""
    return _check(spec, roots, repo, catalogue)[1]


# ---- locks ----


def gpu_lock_path() -> Path:
    base = os.environ.get("XDG_RUNTIME_DIR")
    if base:
        return Path(base) / "mini-mesh" / "gpu.lock"
    return Path(tempfile.gettempdir()) / f"mini-mesh-{os.getuid()}" / "gpu.lock"


def try_lock(path: Path) -> int | None:
    """A descriptor that holds the lock PATH, or None while another process does."""
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        return None
    return fd


# ---- starting ----


def _describe(repo: Path) -> str:
    command = ["git", "-C", str(repo), "describe", "--always", "--dirty", "--tags"]
    found = subprocess.run(command, capture_output=True, text=True, check=False)
    return found.stdout.strip() or "unknown"


def _supervise(attempt_dir: Path, lock: int, gpu: int | None = None) -> None:
    """Start a supervisor that outlives this process and takes over the locks."""
    command = [sys.executable, "-m", "mini_mesh_viewer.supervise", str(attempt_dir), str(lock)]
    held = [lock] if gpu is None else [lock, gpu]
    with (attempt_dir / "supervisor.log").open("ab") as log:
        subprocess.Popen(
            [*command, *map(str, held[1:])],
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=log,
            cwd="/",
            start_new_session=True,
            pass_fds=held,
        )


def _start(run_dir: Path, gpu: int, argv: list[str], spec: RunSpec, repo: Path, **fields) -> int:
    """Create the run's next attempt and its supervisor, which receives the GPU lock."""
    number = max(attempts(run_dir), default=0) + 1
    attempt_dir = run_dir / "attempts" / str(number)
    attempt_dir.mkdir(parents=True)
    lock = try_lock(attempt_dir / "supervisor.lock")
    assert lock is not None
    try:
        image = os.environ.get("MINI_MESH_IMAGE") or "hummat/mini-mesh:latest"
        record = AttemptRecord(
            run=run_dir.name,
            attempt=number,
            created=now(),
            argv=argv,
            mode=spec.mode,
            dataset=str(dataset_of(run_dir)),
            repo=str(repo),
            mini_mesh=_describe(repo),
            image=image if spec.mode == "docker" else None,
            **fields,
        )
        # Its presence tells ensure_supervisors that the attempt is complete enough to adopt.
        write_atomic(attempt_dir / "attempt.json", dump(record))
        _supervise(attempt_dir, lock, gpu)
    finally:
        os.close(lock)
    return number


def _claim_gpu() -> int:
    gpu = try_lock(gpu_lock_path())
    if gpu is None:
        raise Busy("another run is using the GPU")
    return gpu


def create_run(
    spec: RunSpec, roots: Mapping[str, Path], repo: Path, catalogue: Sequence[Preset]
) -> tuple[Path, int]:
    """Check SPEC and start it as a new run; its directory and the attempt's number."""
    path, argv, scene = _check(spec, roots, repo, catalogue)
    gpu = _claim_gpu()
    try:
        run_id = f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{secrets.token_hex(4)}"
        run_dir = path.parent / RUNS / run_id
        run_dir.mkdir(parents=True)
        write_atomic(run_dir / "run.json", dump(RunRecord(run=run_id, created=now(), spec=spec)))
        score = str(scene) if scene else None
        return run_dir, _start(run_dir, gpu, argv, spec, repo, score_scene=score)
    finally:
        os.close(gpu)


# ---- looking up ----


def dataset_of(run_dir: Path) -> Path:
    return run_dir.parents[2]


def find_runs(roots: Mapping[str, Path]) -> list[Path]:
    """The run directories under ROOTS, newest first; one that several roots reach comes once."""
    found = set()
    for root in roots.values():
        for folder, folders, _ in os.walk(root):
            if RUNS.parts[0] in folders:
                runs = (Path(folder) / RUNS).glob("*/run.json")
                found.update(path.parent.resolve() for path in runs)
            # Stage outputs hold thousands of files and no runs of their own.
            folders[:] = [
                f
                for f in folders
                if not f.startswith((".", "images", "masks", "sparse")) and f != "train"
            ]
    return sorted(found, key=lambda path: path.name, reverse=True)


def attempts(run_dir: Path) -> list[int]:
    folders = (run_dir / "attempts").glob("[0-9]*")
    return sorted(int(path.name) for path in folders)


def read_run(run_dir: Path) -> RunRecord:
    return RunRecord.model_validate_json((run_dir / "run.json").read_bytes())


def read_attempt(attempt_dir: Path) -> AttemptRecord:
    return AttemptRecord.model_validate_json((attempt_dir / "attempt.json").read_bytes())


def _open_attempts(run_dir: Path) -> list[Path]:
    """The attempts without a recorded outcome."""
    found = []
    for number in attempts(run_dir):
        attempt_dir = run_dir / "attempts" / str(number)
        if (attempt_dir / "attempt.json").exists() and ended(attempt_dir) is None:
            found.append(attempt_dir)
    return found


def _ensure_supervisor(attempt_dir: Path) -> None:
    lock = try_lock(attempt_dir / "supervisor.lock")
    if lock is not None:  # its supervisor is dead
        _supervise(attempt_dir, lock)
        os.close(lock)


def ensure_supervisors(roots: Mapping[str, Path]) -> None:
    """Give every unfinished attempt whose supervisor died a new one."""
    for run_dir in find_runs(roots):
        for attempt_dir in _open_attempts(run_dir):
            _ensure_supervisor(attempt_dir)


# ---- stopping and resuming ----


def stop_attempt(attempt_dir: Path, timeout: float = 90) -> AttemptStatus:
    """Stop an attempt and wait until its processes and container are gone; its final status, or
    `running` if that took longer than TIMEOUT seconds."""
    run_dir = attempt_dir.parents[1]
    deadline = time.monotonic() + timeout
    if attempt_dir in _open_attempts(run_dir):
        # A file, not a message: the request also reaches a supervisor that starts later.
        (attempt_dir / "stop").touch()
        while attempt_dir in _open_attempts(run_dir) and time.monotonic() < deadline:
            _ensure_supervisor(attempt_dir)
            time.sleep(0.2)
    return snapshot(run_dir.name, attempt_dir).status


def _find_checkpoint(run_dir: Path, preset: Preset, step: int | None) -> int | None:
    """The step training continues from (STEP, or the last usable checkpoint), or None when it is
    already done; ResumeError when there is none."""
    windows = []
    trained = False
    for number in attempts(run_dir):
        attempt_dir = run_dir / "attempts" / str(number)
        state = snapshot(run_dir.name, attempt_dir)
        train = next(s for s in state.stages if s.stage == "train")
        if train.started is not None:
            windows.append((train.started, train.ended or ended(attempt_dir) or now()))
            trained = train.state == "done"
    if not windows:
        raise ResumeError("this run did not reach training; start a new run instead")
    argv = read_attempt(run_dir / "attempts" / str(attempts(run_dir)[-1])).argv
    name = argv[argv.index("--name") + 1]
    # run.sh's experiment_model_dir_name and training_checkpoint_dir
    model = "splatfacto" if preset.model == "splatfacto-mcmc" else preset.model
    experiment = dataset_of(run_dir) / "train" / name / model / "run"
    try:
        written = (experiment / "config.yml").stat().st_mtime_ns / 1e6
    except FileNotFoundError:
        raise ResumeError("this run's training left no configuration") from None
    if not any(start <= written <= end + 1000 for start, end in windows):
        raise ResumeError(f"train/{name}/{model} belongs to a later run")
    if trained and step is None:
        return None
    kind = "sdfstudio_models" if preset.trainer == "sdf" else "nerfstudio_models"
    found = {}
    for path in (experiment / kind).glob("step-*.ckpt"):
        # A checkpoint is a zip archive whose directory is written last: a cut-off one has none.
        if (match := CHECKPOINT.fullmatch(path.name)) and zipfile.is_zipfile(path):
            found[int(match[1])] = path
    if not found:
        raise ResumeError("training was stopped before its first checkpoint")
    if step is not None and step not in found:
        raise ResumeError(f"there is no checkpoint of step {step}")
    return max(found) if step is None else step


def resumable(run_dir: Path, catalogue: Sequence[Preset]) -> bool:
    """Whether resume_run would find a stopped or failed run and something to continue from."""
    try:
        _plan_resume(run_dir, catalogue, None)
    except (ResumeError, SpecError):
        return False
    return True


def _plan_resume(
    run_dir: Path, catalogue: Sequence[Preset], step: int | None
) -> tuple[AttemptRecord, RunSpec, int | None]:
    if _open_attempts(run_dir):
        raise ResumeError("the run is still running")
    last = run_dir / "attempts" / str(attempts(run_dir)[-1])
    if snapshot(run_dir.name, last).status == "succeeded":
        raise ResumeError("the run is complete")
    spec = read_run(run_dir).spec
    found = _find_checkpoint(run_dir, find_preset(catalogue, spec.preset), step)
    return read_attempt(last), spec, found


def resume_run(
    run_dir: Path, repo: Path, catalogue: Sequence[Preset], step: int | None = None
) -> int:
    """Continue a stopped or failed run from its last checkpoint, or that of STEP, as a new
    attempt; the attempt's number."""
    gpu = _claim_gpu()
    try:
        last, spec, found = _plan_resume(run_dir, catalogue, step)
        argv = build_argv(spec, catalogue, repo, Path(last.argv[1]), found, resume=True)
        return _start(
            run_dir, gpu, argv, spec, repo,
            score_scene=last.score_scene,
            parent_attempt=last.attempt,
            resumed_from_step=found,
        )  # fmt: skip
    finally:
        os.close(gpu)
