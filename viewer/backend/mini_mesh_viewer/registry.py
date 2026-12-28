"""What this installation started: the records that supervising, stopping and resuming go by.

A dataset may come from anywhere, with run directories in it. Whatever acts on a process, a
container or a command therefore reads only the private state directory, $XDG_STATE_HOME/mini-mesh:

    runs/<run>/<n>.json     the attempt's Launch
    runs/<run>/<n>.lock     held by its supervisor
    runs/<run>/<n>.stop     exists once a stop was requested
    runs/<run>/<n>.cid      the container ID, which the Docker client writes
    runs/<run>/<n>.log      what its supervisors print
    launch.lock             held while a run is admitted

The run directory in the dataset is for display. A run without a Launch, or that lies elsewhere than
its Launch says, was imported: it is only shown.
"""

from __future__ import annotations

import fcntl
import logging
import os
from pathlib import Path

from .journal import write_atomic
from .protocol import AttemptData, AttemptRecord, RunSpec, dump

RUNS = Path(".mini-mesh") / "runs"

log = logging.getLogger("mini_mesh_viewer")


class Launch(AttemptRecord):
    """One attempt. Whoever holds its lock is the only writer after its creation."""

    spec: RunSpec
    roots: list[str]  # the directories the service was given
    experiment: str  # where training writes, relative to the dataset
    token: str  # marks the attempt's processes and container; never leaves this machine
    spawned: bool = False  # the pipeline was started, or was about to be
    pid: int | None = None
    pid_start: int | None = None  # start time in clock ticks, which tells a reused PID apart
    problem: str | None = None  # why the attempt's end cannot be confirmed
    outcome: AttemptData | None = None
    told: bool = False  # the journal has the outcome too
    train: str | None = None  # the state its training stage ended in; None if not reached
    # What its training wrote, relative to the dataset, as `identity` saw it when it ended.
    trained: dict[str, list[int]] = {}

    @property
    def run_dir(self) -> Path:
        return Path(self.dataset) / RUNS / self.run

    @property
    def attempt_dir(self) -> Path:
        return self.run_dir / "attempts" / str(self.attempt)

    @property
    def label(self) -> str:
        return f"mini-mesh.run={self.run}.{self.attempt}.{self.token}"

    def control(self, kind: str) -> Path:
        return state_dir() / "runs" / self.run / f"{self.attempt}.{kind}"


def state_dir() -> Path:
    path = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local" / "state") / "mini-mesh"
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    path.chmod(0o700)
    return path


def save(launch: Launch) -> None:
    path = launch.control("json")
    path.parent.mkdir(exist_ok=True, parents=True)
    write_atomic(path, dump(launch))


def load(run: str, attempt: int) -> Launch:
    path = state_dir() / "runs" / run / f"{attempt}.json"
    return Launch.model_validate_json(path.read_bytes())


class Unreadable(ValueError):
    """A record that is damaged, or of another version."""

    def __init__(self, path: Path) -> None:
        super().__init__(
            f"the record {path} cannot be read, so its run may still use the GPU; repair it, or "
            "delete it once no process and no container of that run is left"
        )


def launches(run: str = "*", skip: bool = False) -> list[Launch]:
    """The attempts of RUN, or of all runs, in order. One that cannot be read raises Unreadable,
    or with SKIP is left out."""
    found = []
    for path in (state_dir() / "runs").glob(f"{run}/*.json"):
        try:
            found.append(Launch.model_validate_json(path.read_bytes()))
        except (OSError, ValueError) as error:
            if not skip:
                raise Unreadable(path) from error
            log.warning("skipping %s: it cannot be read", path)
    return sorted(found, key=lambda launch: (launch.run, launch.attempt))


def launches_of(run_dir: Path) -> list[Launch]:
    """The attempts of the run in RUN_DIR, in order; none if it was imported."""
    return [launch for launch in launches(run_dir.name) if launch.run_dir == run_dir]


def find(attempt_dir: Path) -> Launch | None:
    found = launches_of(attempt_dir.parents[1])
    return next((launch for launch in found if launch.attempt_dir == attempt_dir), None)


def training_files(dataset: Path, experiment: str) -> list[str]:
    """What loading EXPERIMENT may read that can run code: its configuration, and whatever lies
    among its checkpoints, also those run.sh may put back from <run>.previous, <run>.next and
    previous_training. Relative to DATASET."""
    found = []
    for name in (experiment, f"{experiment}.previous", f"{experiment}.next"):
        folder = dataset / name
        while folder.is_dir():
            for pattern in ("config.yml", "*_models/*"):
                found += folder.glob(pattern)
            folder /= "previous_training"
    return sorted(str(path.relative_to(dataset)) for path in found)


def identity(path: Path) -> list[int]:
    """What changes when PATH is replaced or written: unlike the times a copy carries along, the
    last one cannot be set."""
    stat = path.lstat()
    return [stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]


def try_lock(path: Path) -> int | None:
    """A descriptor that holds the lock PATH, or None while another process does."""
    path.parent.mkdir(exist_ok=True, parents=True)
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        return None
    return fd
