"""Runs: a browser's RunSpec checked against the preset catalogue, turned into a run.sh command,
and started, stopped and resumed through detached supervisors (supervise.py).

A run is one configuration, an attempt one invocation of run.sh for it:

    <dataset>/.mini-mesh/runs/<run>/run.json                 the spec as submitted
    <dataset>/.mini-mesh/runs/<run>/attempts/<n>/            attempt.json, journal.jsonl, log.txt,
                                                             producers/, artifacts/

Those files are for display. What may be supervised, stopped and resumed, and which run holds the
GPU, is in the private records of registry.py.
"""

from __future__ import annotations

import fcntl
import itertools
import json
import math
import os
import re
import secrets
import shutil
import stat
import subprocess
import sys
import time
import zipfile
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import cast, get_args

from . import registry
from .artifacts import IMAGES
from .journal import now, open_plain, write_atomic
from .paths import REMOVED, inside
from .protocol import (
    AttemptRecord,
    AttemptState,
    AttemptStatus,
    Name,
    Override,
    Preset,
    RunRecord,
    RunSpec,
    dump,
)
from . import records
from .registry import RUNS, Launch

CONTEXTS = ("video", "sfm", "process", "train", "export")  # run.sh's, in its order
CHECKPOINT = re.compile(r"step-(\d+)\.ckpt")
RUN = re.compile(r"\d{8}T\d{6}Z-[0-9a-f]{8}")
ATTEMPT = re.compile(r"[1-9]\d{0,5}")
NAME = re.compile(get_args(Name)[1].metadata[0].pattern)
TEXT = re.compile(r"[^-\x00-\x1f\x7f][^\x00-\x1f\x7f]{0,199}")


class SpecError(ValueError):
    """A RunSpec that cannot run; `field` names the part at fault, dotted, and `suggestion` a value
    that would do."""

    def __init__(self, field: str, message: str, suggestion: str | None = None) -> None:
        super().__init__(message)
        self.field = field
        self.suggestion = suggestion


class Refused(RuntimeError):
    """What the state of a run does not allow; `code` tells the cases apart."""

    code = "refused"


class Busy(Refused):
    """Another run holds the GPU."""

    code = "busy"


class ResumeError(Refused):
    """The run has nothing to continue from."""

    code = "resume"


class Imported(Refused):
    """The run was not started here, or its directory was moved or copied since."""

    code = "imported"

    def __init__(self) -> None:
        super().__init__("this run was started elsewhere, or moved since: it can only be viewed")


class Stale(Refused):
    """The request is about an attempt that a later one has followed."""

    code = "stale"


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
        if value:
            return [override.flag]
        return [override.off_flag] if override.off_flag else []
    if override.type == "choice":
        if value not in (override.choices or []):
            raise SpecError(field, f"must be one of {', '.join(override.choices or [])}")
        return [override.flag, str(value)]
    if override.type == "string_list":
        if not isinstance(value, list) or not value:
            raise SpecError(field, "must be a list of texts")
        for text in value:
            if not TEXT.fullmatch(text):
                raise SpecError(
                    field, "each name needs 1 to 200 characters and must not start with a dash"
                )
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
            if (context, name) == ("video", "sharpest"):
                continue  # saved by v0.9.0; run.sh takes the sharpest frames by default now
            field = f"overrides.{context}.{name}"
            override = allowed.get((context, name))
            if override is None:
                raise SpecError(field, f"preset {preset.name} has no such setting")
            for other in override.excludes:
                if other in values:
                    raise SpecError(field, f"not together with “{allowed[context, other].label}”")
            for other, needed in override.requires.items():
                if values.get(other) != needed:
                    label = allowed[context, other].label
                    raise SpecError(field, f"needs “{label}” set to {needed}")
            parts[context] += _flag(override, value, field)

    name = spec.name or project_dir(input_path).name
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


def project_dir(path: Path) -> Path:
    """Where run.sh puts what it makes of the input at PATH: a folder of photos under any other
    name than images is a project of its own."""
    return path if path.is_dir() and path.name != "images" else path.parent


def _photos(folder: Path) -> bool:
    """Whether FOLDER holds photos; camera_check.jpg and prep.jpg are the pipeline's."""
    return any(
        f.suffix.lower() in IMAGES
        and f.name not in ("camera_check.jpg", "prep.jpg")
        and f.is_file()
        for f in folder.iterdir()
    )


def _resolve_input(spec: RunSpec, roots: Mapping[str, Path]) -> Path:
    """The input with its symlinks resolved; its project folder, which run.sh writes into, must
    lie inside the root."""
    if spec.root not in roots:
        raise SpecError("root", f"The app was not opened on a folder {spec.root}.")
    root = roots[spec.root].resolve()
    path = (root / spec.input).resolve()
    outside = f"{spec.input} lies outside the folder that the app was opened on."
    if not path.is_relative_to(root) or not project_dir(path).is_relative_to(root):
        raise SpecError("input", outside)
    if REMOVED in path.relative_to(root).parts:
        raise SpecError("input", f"{spec.input} is among the removed scans.")
    if not path.exists():
        raise SpecError("input", f"{spec.input} does not exist.")
    if path.is_dir() and path.name != "images":
        if not _photos(path):
            if not (path / "images").is_dir():
                raise SpecError("input", f"{spec.input} holds no photos.")
            path = (path / "images").resolve()  # a dataset stands for its photos
            if not path.parent.is_relative_to(root):
                raise SpecError("input", outside)
        elif not (path / ".mini-mesh-photos").is_file() and (
            (path / "images").is_dir() or (path / "images_orig").is_dir()
        ):
            raise SpecError(
                "input",
                f"{spec.input} holds photos and an images folder. Choose its images folder, or "
                "move the photos to a folder of their own.",
            )
    if path.is_dir() and path.name == "images" and not _photos(path):
        raise SpecError("input", f"{spec.input} holds no photos.")
    if not os.access(project_dir(path), os.W_OK):
        raise SpecError("input", f"The app may not write into the folder of {spec.input}.")
    return path


def _score_scene(spec: RunSpec, roots: Mapping[str, Path], preset: Preset) -> Path | None:
    """The directory of the benchmark scene the run is scored on."""
    if spec.benchmark is None:
        return None
    if preset.trainer != "sdf":  # the comparison shows GLB meshes, which only these export
        raise SpecError("benchmark", f"Preset {preset.name} exports no GLB mesh to score.")
    if "export" in spec.skip:
        raise SpecError("benchmark", "The scores need the Model step, which is set to never run.")
    name = spec.benchmark.scene
    resolved = [root.resolve() for root in roots.values()]
    scenes = (path for root in roots.values() for path in (root / "scenes" / name, root / name))
    found = next(
        (s for s in scenes if inside(s, resolved) and (s / "reference" / "scene.json").is_file()),
        None,
    )
    if found is None:
        raise SpecError("benchmark.scene", f"no root holds the benchmark scene {name}")
    for tool in (os.environ.get("BLENDER", "blender"), "uv"):
        if shutil.which(tool) is None:
            raise SpecError("benchmark", f"The scores need {tool} on this computer.")
    return found.resolve()


def _masks_with_sam3(spec: RunSpec, path: Path) -> bool:
    """Whether the run of SPEC on the input at PATH makes masks with SAM 3."""
    return spec.overrides.get("process", {}).get("mask") == "sam3" and (
        "process" in spec.overwrite or not (project_dir(path) / "transforms.json").is_file()
    )


def _refuse_locked_sam3(repo: Path) -> None:
    """SAM 3's weights need an accepted licence and a login. Where this computer cannot tell (no
    huggingface_hub outside the container), run.sh asks before its first stage."""
    check = ["python", str(repo / "scripts" / "sam3_masks.py"), "--check-access"]
    try:
        done = subprocess.run(check, capture_output=True, text=True, check=False, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return
    for line in done.stderr.splitlines():
        if done.returncode and line.startswith("[ERROR]: "):
            raise SpecError("overrides.process.mask", line.removeprefix("[ERROR]: "))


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
        and not (project_dir(path) / "transforms.json").is_file()
    ):
        raise SpecError("overrides.process.mask", f"preset “{preset.label}” needs masks")
    # run.sh stops too: only the miniature presets know what SAM 3 is to look for.
    if (
        _masks_with_sam3(spec, path)
        and preset.name not in ("miniature", "miniature-best")
        and not spec.overrides["process"].get("mask_prompt")
    ):
        raise SpecError(
            "overrides.process.mask_prompt",
            "SAM 3 needs to know the object: name it, such as coffee pot, or choose rembg.",
        )
    if spec.mode == "docker" and shutil.which("docker") is None:
        raise SpecError("mode", "Docker is not installed on this computer")
    # export.sh would refuse too, but only after the training.
    if (
        spec.mode == "local"
        and spec.overrides.get("export", {}).get("retopo") == "instant"
        and shutil.which("instant-meshes") is None
    ):
        raise SpecError(
            "overrides.export.retopo", "instant-meshes is not installed on this computer"
        )
    return path, argv, _score_scene(spec, roots, preset)


def _refuse_links_out(field: str, folder: Path, roots: Mapping[str, Path]) -> None:
    """No link below FOLDER may lead out of the ROOTS: the stages write into its directories, over
    its files, and remove them. Links that stay inside are followed. Runs are checked elsewhere."""
    resolved = [root.resolve() for root in roots.values()]
    queue, seen = [folder], set()
    while queue:
        real = queue.pop().resolve()
        if real in seen:
            continue
        seen.add(real)
        with os.scandir(real) as entries:
            for entry in entries:
                path = Path(entry.path)
                if entry.is_symlink() and not inside(path, resolved):
                    raise SpecError(
                        field,
                        f"{path.name} in {real.name} is a link out of the configured roots; "
                        f"replace it, or add --root {path.resolve().parent}",
                    )
                if entry.is_dir() and entry.name != RUNS.parts[0]:
                    queue.append(path)


def _foreign(dataset: Path, experiment: str) -> list[str]:
    """The files of EXPERIMENT that no training started here wrote. Loading a configuration or a
    checkpoint runs code that it names."""
    # By identity, not name: run.sh moves a training aside and back.
    known = {
        tuple(seen)
        for launch in registry.launches(skip=True)
        if launch.dataset == str(dataset)
        for seen in launch.trained.values()
    }
    names = registry.training_files(dataset, experiment)
    return [name for name in names if tuple(registry.identity(dataset / name)) not in known]


def own_masks(spec: RunSpec, roots: Mapping[str, Path], repo: Path) -> bool:
    """Whether masks/ of SPEC's input holds masks the pipeline did not make, as run.sh's
    own_masks has it."""
    project = project_dir(_resolve_input(spec, roots))
    if not any(not path.name.startswith(".") for path in (project / "masks").glob("*")):
        return False
    return not records.of(repo).mine(project, "masks")


def _refuse_other_settings(
    spec: RunSpec, repo: Path, preset: Preset, argv: Sequence[str], dataset: Path
) -> None:
    """run.sh stops before a finished training is taken for one with other settings, or for one
    of data that is made again; say so before the start, with a name that is free."""
    if "train" in spec.skip or "train" in spec.overwrite:
        return
    experiment = _experiment(argv, preset)
    run_dir = dataset / experiment
    record = records.of(repo)
    if not record.finished(run_dir):
        return
    _, name, _, _ = experiment.split("/")
    reason = None
    if any(stage in spec.overwrite for stage in ("video", "sfm", "process")):
        reason = "was trained on data that this start makes again"
    else:
        try:
            record.same_data(run_dir, dataset)
        except SystemExit:
            reason = "was trained on data that has been processed again since, or not to the end"
    if reason is None:
        # The train arguments beside preset, steps and name, which build_argv puts first.
        train = argv[argv.index("train") : argv.index("export") if "export" in argv else None]
        steps = "" if spec.steps is None else str(spec.steps)
        rest = train[train.index("--name") + 2 :]
        # As run.sh asks: a preset by its name, and no model beside it.
        if differences := record.compare(run_dir, preset.name, "", steps, rest):
            reason = f"is finished with other settings ({'; '.join(differences)})"
    if reason is None:
        return
    base = re.sub(r"-\d+$", "", name)
    names = (f"{base}-{n}" for n in itertools.count(2))
    free = next(n for n in names if not (dataset / "train" / n).exists())
    raise SpecError(
        "name",
        f"{name} {reason}. Choose another name, such as {free}, or set “When to run” under Shape "
        "to always, which replaces it.",
        free,
    )


def _check_new(
    spec: RunSpec, roots: Mapping[str, Path], repo: Path, catalogue: Sequence[Preset]
) -> tuple[Path, list[str], Path | None]:
    """What `_check` gives, if a new run may also use what already lies in the dataset."""
    path, argv, scene = _check(spec, roots, repo, catalogue)
    project = project_dir(path)
    _refuse_other_settings(spec, repo, find_preset(catalogue, spec.preset), argv, project)
    _refuse_links_out("input", project, roots)
    if scene is not None:
        _refuse_links_out("benchmark.scene", scene, roots)
    experiment = _experiment(argv, find_preset(catalogue, spec.preset))
    loads = not {"train", "export"} <= set(spec.skip)
    if loads and "train" not in spec.overwrite and _foreign(project, experiment):
        raise SpecError(
            "name",
            f"{experiment} holds a training that the app did not start. Loading it could run "
            "foreign code, so choose another name, or overwrite the training.",
        )
    return path, argv, scene


def preview(
    spec: RunSpec, roots: Mapping[str, Path], repo: Path, catalogue: Sequence[Preset]
) -> list[str]:
    """The command SPEC would run, after every check that starting it makes."""
    return _check_new(spec, roots, repo, catalogue)[1]


# ---- the live preview ----


def live_parent() -> Path:
    """The folder of the live directories: outside the datasets, and short, since the path of a
    socket holds 107 bytes."""
    base = os.environ.get("XDG_RUNTIME_DIR")
    return Path(base) / "mini-mesh" if base else Path(f"/tmp/mini-mesh-{os.getuid()}")


def live_dir(run: str, attempt: int, create: bool = False) -> Path | None:
    """Where the trainer of an attempt puts its socket live.sock; exists while the attempt runs,
    whose supervisor CREATEs it. None unless only this user can get into the folder above: anyone
    may have made that one in /tmp."""
    parent = live_parent()
    folder = parent / f"{run}-{attempt}"
    try:
        if create:
            with suppress(FileExistsError):
                parent.mkdir(mode=0o700)
        found = parent.lstat()
        if not stat.S_ISDIR(found.st_mode) or found.st_uid != os.getuid() or found.st_mode & 0o077:
            return None
        if create:
            folder.mkdir(mode=0o700, exist_ok=True)
    except OSError:
        return None
    return folder


@dataclass
class Shown:
    """The process that shows a finished NeRF, the socket it opens once it has loaded, and its
    output."""

    process: subprocess.Popen[bytes]
    socket: Path
    log: Path

    def problem(self) -> str:
        """Why the process ended before it opened its socket."""
        if "out of memory" in self.log.read_text(errors="replace"):
            return "The graphics card has too little free memory to show this NeRF."
        return f"The NeRF did not load. Its output is in {self.log}."


def show_nerf(run_dir: Path, repo: Path, catalogue: Sequence[Preset]) -> Shown:
    """Start scripts/nerf_view.py for the NeRF that RUN_DIR trained; Refused while a run goes on,
    or when this app did not train it: loading a checkpoint runs code that it names."""
    known = registry.launches_of(run_dir)
    if not known:
        raise Imported
    last = known[-1]
    preset = find_preset(catalogue, last.spec.preset)
    if preset.trainer != "nerf":
        raise Refused("This run trained no NeRF.")
    with _admission():
        # Any run of this app may have trained it: one that only exports again skips the training.
        experiment = Path(last.dataset) / last.experiment
        if experiment.resolve() != experiment or not (experiment / "config.yml").is_file():
            raise Refused("The NeRF of this run is gone.")
        if foreign := _foreign(Path(last.dataset), last.experiment):
            raise Refused(f"{Path(foreign[0]).name} was not written by a training of this app.")
        folder = live_dir(f"nerf-{last.run}", last.attempt, create=True)
        if folder is None:
            raise Refused(f"{live_parent()} is not a directory that only you can access.")
        socket = folder / "live.sock"
        socket.unlink(missing_ok=True)
        dataset, inner, seen = Path(last.dataset), Path(last.dataset), socket
        command, script = ["python"], repo / "scripts" / "nerf_view.py"
        environment = dict(os.environ)
        if last.mode == "docker":
            # start.sh mounts the folder of the file it is given as /data.
            start = repo / "docker" / "start.sh"
            command = [str(start), str(dataset / "transforms.json"), "python"]
            image = environment.get("MINI_MESH_DOCKER_APP") == "image"
            script = Path("/opt/mini-mesh" if image else "/app") / "scripts" / "nerf_view.py"
            inner, seen = Path("/data"), Path("/run/mini-mesh/live.sock")
            more = environment.get("MINI_MESH_DOCKER_ARGS", "")
            environment |= {
                "MINI_MESH_DOCKER_ARGS": f"{more} -v {folder}:/run/mini-mesh",
                "MINI_MESH_DOCKER_PORT": "none",
                "MINI_MESH_DOCKER_TTY": "off",
            }
        command += [str(script), "--load-config", str(inner / last.experiment / "config.yml")]
        command += ["--data", str(inner), "--socket", str(seen)]
        path = registry.state_dir() / "nerf.log"
        with path.open("wb") as log:
            process = subprocess.Popen(
                command,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                cwd=repo,
                env=environment,
                start_new_session=True,
            )
    return Shown(process, socket, path)


def gpu_in_use() -> bool:
    """Whether a run is unfinished, here or in another app of this user."""
    return any(launch.outcome is None for launch in registry.launches(skip=True))


# ---- starting ----


def _describe(repo: Path) -> str:
    command = ["git", "-C", str(repo), "describe", "--always", "--dirty", "--tags"]
    found = subprocess.run(command, capture_output=True, text=True, check=False)
    return found.stdout.strip() or "unknown"


@contextmanager
def _launch_lock() -> Iterator[None]:
    with (registry.state_dir() / "launch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


@contextmanager
def at_rest(folder: Path) -> Iterator[None]:
    """Hold off every start and supervisor while FOLDER is moved; Busy while a run uses it, as
    its dataset or as the scene to score on."""
    with _launch_lock():
        held: list[int] = []
        try:
            try:
                known = registry.launches()
            except registry.Unreadable as error:
                raise Busy(str(error)) from error
            for launch in known:
                used = (launch.dataset, launch.score_scene)
                if not any(path and Path(path).is_relative_to(folder) for path in used):
                    continue
                # A supervisor holds its lock until it has written the end of the attempt.
                lock = None
                if launch.outcome is not None:
                    lock = registry.try_lock(launch.control("lock"))
                if lock is None:
                    raise Busy(
                        f"A run is using this scan: {launch.run}. Wait for it to end, or stop "
                        "it, then remove the scan."
                    )
                held.append(lock)
            yield
        finally:
            for lock in held:
                os.close(lock)


@contextmanager
def _admission() -> Iterator[None]:
    """Hold the launch lock once no attempt is unfinished. An attempt keeps the GPU until its
    supervisor has seen its processes and its container gone, whoever has died meanwhile."""
    with _launch_lock():
        try:
            known = registry.launches()
        except registry.Unreadable as error:
            raise Busy(str(error)) from error
        for launch in known:
            if launch.outcome is None:
                where = Path(launch.dataset).name
                raise Busy(f"Another run is using the GPU: {launch.run} in {where}.")
        yield


def _supervise(launch: Launch, lock: int) -> None:
    """Start a supervisor that outlives this process and takes over the LOCK."""
    command = [sys.executable, "-m", "mini_mesh_viewer.supervise"]
    with launch.control("log").open("ab") as log:
        subprocess.Popen(
            [*command, launch.run, str(launch.attempt), str(lock)],
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=log,
            cwd="/",
            start_new_session=True,
            pass_fds=[lock],
        )


def _experiment(argv: Sequence[str], preset: Preset) -> str:
    """Where ARGV trains, as run.sh's experiment_model_dir_name has it, relative to the dataset."""
    model = "splatfacto" if preset.model == "splatfacto-mcmc" else preset.model
    return f"train/{argv[argv.index('--name') + 1]}/{model}/run"


def _start(launch: Launch) -> None:
    """Create the attempt LAUNCH and its supervisor. A new directory appears in the dataset under
    its name only once it is complete; the private record exists before that, so an attempt that
    was cut off here ends as failed instead of looking like an imported one."""
    first = launch.attempt == 1
    target = launch.run_dir if first else launch.attempt_dir
    # What an interrupted start left behind must not be in the way of the next one.
    staged = target.with_name(f".{target.name}.{launch.token[:8]}")
    attempt_dir = staged / "attempts" / "1" if first else staged
    attempt_dir.mkdir(parents=True)
    if first:
        record = RunRecord(run=launch.run, created=launch.created, spec=launch.spec)
        write_atomic(staged / "run.json", dump(record))
    shown = launch.model_dump(include=set(AttemptRecord.model_fields))
    write_atomic(attempt_dir / "attempt.json", dump(AttemptRecord.model_validate(shown)))
    lock = registry.try_lock(launch.control("lock"))
    assert lock is not None
    try:
        registry.save(launch)
        staged.rename(target)
        _supervise(launch, lock)
    finally:
        os.close(lock)


def _launch(
    spec: RunSpec,
    roots: Mapping[str, Path],
    repo: Path,
    preset: Preset,
    argv: list[str],
    scene: Path | None,
    **fields,
) -> Launch:
    image = os.environ.get("MINI_MESH_IMAGE") or "hummat/mini-mesh:latest"
    launch = Launch(
        created=now(),
        argv=argv,
        mode=spec.mode,
        dataset=str(project_dir(Path(argv[1]))),
        repo=str(repo),
        mini_mesh=_describe(repo),
        image=image if spec.mode == "docker" else None,
        score_scene=str(scene) if scene else None,
        spec=spec,
        roots=[str(root.resolve()) for root in roots.values()],
        experiment=_experiment(argv, preset),
        token=secrets.token_hex(16),
        **fields,
    )
    _start(launch)
    return launch


def create_run(
    spec: RunSpec, roots: Mapping[str, Path], repo: Path, catalogue: Sequence[Preset]
) -> tuple[Path, int]:
    """Check SPEC and start it as a new run; its directory and the attempt's number."""
    path, argv, scene = _check_new(spec, roots, repo, catalogue)
    preset = find_preset(catalogue, spec.preset)
    if _masks_with_sam3(spec, path):
        _refuse_locked_sam3(repo)
    runs_dir = project_dir(path) / RUNS
    if runs_dir.resolve() != runs_dir:
        raise SpecError(
            "input", f"{RUNS} next to {spec.input} is a link. Replace it with a folder."
        )
    with _admission():
        # A scan may have been removed since the check; starting would make its folder again.
        if not path.exists() or (scene is not None and not scene.is_dir()):
            raise SpecError("input", f"{spec.input} was moved or removed just now.")
        run_id = f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{secrets.token_hex(4)}"
        launch = _launch(spec, roots, repo, preset, argv, scene, run=run_id, attempt=1)
    return launch.run_dir, launch.attempt


# ---- looking up ----


def dataset_of(run_dir: Path) -> Path:
    return run_dir.parents[2]


def sound(run_dir: Path) -> bool:
    """Whether RUN_DIR is what a run writes: no part of it is a link that leads elsewhere."""
    if run_dir.resolve() != run_dir or not RUN.fullmatch(run_dir.name):
        return False
    folder = run_dir / "attempts"
    if folder.is_symlink() or not folder.is_dir() or (run_dir / "run.json").is_symlink():
        return False
    names = ("attempt.json", "journal.jsonl", "log.txt", "producers", "artifacts", "stop")
    return not any(
        attempt_dir.is_symlink() or any((attempt_dir / name).is_symlink() for name in names)
        for attempt_dir in folder.iterdir()
    )


def find_runs(roots: Mapping[str, Path]) -> list[Path]:
    """The run directories under ROOTS, newest first: those started here wherever they are, and
    those a scan finds. One that several roots reach comes once, and a copy of a run is left out
    while the original is there. An unfinished one stays, whatever became of its directory."""
    resolved = [root.resolve() for root in roots.values()]
    known = registry.launches(skip=True)
    started = {launch.run_dir for launch in known}
    found = [path for path in started if any(path.is_relative_to(root) for root in resolved)]
    active = {launch.run_dir for launch in known if launch.outcome is None}
    for root in resolved:
        for folder, folders, _ in os.walk(root):
            if RUNS.parts[0] in folders:
                found += [path.parent for path in (Path(folder) / RUNS).glob("*/run.json")]
            # Stage outputs hold thousands of files and no runs of their own.
            folders[:] = [
                f
                for f in folders
                if not f.startswith((".", "images", "masks", "sparse")) and f != "train"
            ]
    by_id: dict[str, Path] = {}
    for path in found:
        if path.name not in by_id and (path in active or (sound(path) and _folders(path))):
            by_id[path.name] = path
    return [by_id[id] for id in sorted(by_id, reverse=True)]


def _folders(run_dir: Path) -> set[int]:
    """The numbers of the attempts in RUN_DIR. A directory without attempt.json is what a service
    that died left behind."""
    return {
        int(path.name)
        for path in (run_dir / "attempts").glob("[0-9]*")
        if ATTEMPT.fullmatch(path.name) and (path / "attempt.json").is_file()
    }


def attempts(run_dir: Path) -> list[int]:
    """The numbers of the run's attempts."""
    known = registry.launches_of(run_dir)
    return [launch.attempt for launch in known] if known else sorted(_folders(run_dir))


def _read(path: Path) -> bytes:
    with open_plain(path) as file:
        return file.read()


def read_run(run_dir: Path) -> RunRecord:
    if known := registry.launches_of(run_dir):
        return RunRecord(run=run_dir.name, created=known[0].created, spec=known[0].spec)
    return RunRecord.model_validate_json(_read(run_dir / "run.json"))


def read_attempt(attempt_dir: Path) -> AttemptRecord:
    launch = registry.find(attempt_dir)
    return launch or AttemptRecord.model_validate_json(_read(attempt_dir / "attempt.json"))


def imported(run_dir: Path) -> bool:
    return not registry.launches_of(run_dir)


def settle(state: AttemptState, attempt_dir: Path) -> AttemptState:
    """STATE, which a journal tells, with the status that the private record has, or `unfinished`
    when there is none and nobody here can tell how the attempt went on."""
    launch = registry.find(attempt_dir)
    if launch is None:
        if state.status in ("starting", "running", "cleaning"):
            return state.model_copy(update={"status": "unfinished"})
    elif launch.outcome is not None:
        done = launch.outcome
        update = {"status": done.state, "exit_code": done.exit_code, "reason": done.reason}
        return state.model_copy(update=update)
    elif launch.problem is not None:
        return state.model_copy(update={"status": "cleaning", "reason": launch.problem})
    return state


def _ensure_supervisor(launch: Launch) -> None:
    lock = registry.try_lock(launch.control("lock"))
    if lock is not None:  # its supervisor is dead
        try:
            _supervise(launch, lock)
        finally:
            os.close(lock)


def ensure_supervisors() -> None:
    """Give every attempt whose supervisor died too early a new one, in whatever root it is."""
    for launch in registry.launches(skip=True):
        if launch.outcome is None or not launch.told:
            _ensure_supervisor(launch)


# ---- stopping and resuming ----


def stop_run(id: str, attempt: int, timeout: float = 90) -> AttemptStatus:
    """Stop the run's ATTEMPT and wait until its processes and container are gone; its final
    status, or `running` if that took longer than TIMEOUT seconds, or `cleaning` if it cannot be
    confirmed. The supervisor goes on with either. Only the private records matter here, not what
    became of the run's directory."""
    known = registry.launches(id)
    launch = next((launch for launch in known if launch.attempt == attempt), None)
    if launch is None:
        raise Imported
    if launch is not known[-1]:
        raise Stale(f"Attempt {launch.attempt} was followed by attempt {known[-1].attempt}.")
    if launch.outcome is None:
        # A file, not a message: the request also reaches a supervisor that starts later.
        launch.control("stop").touch()
    deadline = time.monotonic() + timeout
    while launch.outcome is None and launch.problem is None and time.monotonic() < deadline:
        _ensure_supervisor(launch)
        time.sleep(0.2)
        launch = registry.load(id, attempt)
    if launch.outcome is not None:
        return cast(AttemptStatus, launch.outcome.state)
    return "running" if launch.problem is None else "cleaning"


def _find_checkpoint(known: Sequence[Launch], preset: Preset, step: int | None) -> int | None:
    """The step training continues from (STEP, or the last usable checkpoint), or None when it is
    already done; ResumeError when there is none. A checkpoint runs code when it is loaded, so only
    files that this run's own training wrote count."""
    reached = [launch for launch in known if launch.train is not None]
    if not reached:
        raise ResumeError("This run did not reach training. Start a new run instead.")
    trained = {name: seen for launch in reached for name, seen in launch.trained.items()}
    dataset, experiment = Path(known[0].dataset), known[0].experiment

    def own(name: str) -> bool:
        path = dataset / name
        return path.is_file() and trained.get(name) == registry.identity(path)

    config = f"{experiment}/config.yml"
    if not (dataset / config).exists():
        raise ResumeError("This run's training left no config.yml. Start a new run instead.")
    if (dataset / experiment).resolve() != dataset / experiment or not own(config):
        raise ResumeError(f"{experiment} belongs to a later run or was changed.")
    if foreign := _foreign(dataset, experiment):  # the export loads the last checkpoint there is
        raise ResumeError(f"{foreign[0]} was not written by a training that the app started.")
    if reached[-1].train == "done" and step is None:
        return None
    kind = "sdfstudio_models" if preset.trainer == "sdf" else "nerfstudio_models"
    found = set()
    for name in trained:
        # A checkpoint is a zip archive whose directory is written last: a cut-off one has none.
        if (
            Path(name).parent == Path(experiment) / kind
            and (match := CHECKPOINT.fullmatch(Path(name).name))
            and own(name)
            and zipfile.is_zipfile(dataset / name)
        ):
            found.add(int(match[1]))
    if not found:
        raise ResumeError("Training stopped before its first checkpoint. Start a new run instead.")
    if step is not None and step not in found:
        raise ResumeError(f"There is no checkpoint of step {step}.")
    return max(found) if step is None else step


def _plan_resume(
    run_dir: Path,
    roots: Mapping[str, Path],
    repo: Path,
    catalogue: Sequence[Preset],
    step: int | None,
) -> tuple[Launch, Path | None, int | None]:
    """The last attempt, the scene to score on and the step to continue from."""
    known = registry.launches_of(run_dir)
    if not known:
        raise Imported
    last = known[-1]
    if last.outcome is None:
        raise ResumeError("The run has not ended.")
    if last.outcome.state == "succeeded":
        raise ResumeError("The run is finished.")
    if not sound(run_dir):
        raise ResumeError("The run's folder was replaced.")
    found = _find_checkpoint(known, find_preset(catalogue, last.spec.preset), step)
    # The roots may be others now, or be called otherwise, so the spec is checked again.
    source = Path(last.argv[1])
    for label, root in roots.items():
        if source.is_relative_to(root.resolve()):
            input = str(source.relative_to(root.resolve()))
            spec = last.spec.model_copy(update={"root": label, "input": input})
            path, _, scene = _check(spec, roots, repo, catalogue)
            if path != source:
                raise ResumeError("The input is now a link to another one.")
            return last, scene, found
    raise ResumeError("The input is in none of the folders that the app was opened on.")


def resumable(
    run_dir: Path, roots: Mapping[str, Path], repo: Path, catalogue: Sequence[Preset]
) -> bool:
    """Whether resume_run would find a stopped or failed run and something to continue from."""
    try:
        _plan_resume(run_dir, roots, repo, catalogue, None)
    except (Refused, SpecError):
        return False
    return True


def resume_run(
    run_dir: Path,
    roots: Mapping[str, Path],
    repo: Path,
    catalogue: Sequence[Preset],
    step: int | None = None,
) -> int:
    """Continue a stopped or failed run from its last checkpoint, or that of STEP, as a new
    attempt; the attempt's number."""
    with _admission():
        last, scene, found = _plan_resume(run_dir, roots, repo, catalogue, step)
        _refuse_links_out("input", Path(last.dataset), roots)
        if scene is not None:
            _refuse_links_out("benchmark.scene", scene, roots)
        argv = build_argv(last.spec, catalogue, repo, Path(last.argv[1]), found, resume=True)
        preset = find_preset(catalogue, last.spec.preset)
        return _launch(
            last.spec, roots, repo, preset, argv, scene,
            run=last.run,
            attempt=max(last.attempt, *attempts(run_dir)) + 1,
            parent_attempt=last.attempt,
            resumed_from_step=found,
        ).attempt  # fmt: skip
