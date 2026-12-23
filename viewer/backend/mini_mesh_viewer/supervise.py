"""The supervisor of one attempt: `python -m mini_mesh_viewer.supervise RUN ATTEMPT LOCK_FD`.

runs.py starts it detached, so the pipeline and its journal do not depend on the web service. It
starts the pipeline, commits what the producers write to the journal, stops the pipeline when a
stop is requested, and records the outcome last.

What it runs, signals and removes comes from the attempt's private record alone (registry.py). It
knows the pipeline's processes by the record's random token in their environment and by their
session, and the container by the same token in its label. The journal and the producers' files lie
in the dataset: they tell what to show, and trouble with them does not keep a stop from working.

When a supervisor dies, the pipeline goes on, since its output goes straight to log.txt. The
supervisor that runs.py starts next adopts the attempt and learns the outcome from the record
run.sh writes at its end.
"""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path

from . import registry
from .journal import Sequencer, now, open_plain, snapshot
from .protocol import AttemptData, ErrorData, ErrorEvent
from .registry import Launch
from .runs import live_dir, live_parent, sound

POLL = 0.2  # seconds
GRACE = 5.0  # seconds processes get to end by themselves
DOCKER_GRACE = 10  # seconds a container gets
SETTLE = 2.0  # seconds without a container before it counts as gone
PATIENCE = 5.0  # seconds before a clean-up that does not get on is reported
DOCKER_FAILED = 125  # exit status of a Docker client that started nothing


class DockerError(RuntimeError):
    """The Docker daemon did not answer."""


def _stat(pid: int) -> tuple[str, int, int] | None:
    """State, session and start time of process PID, or None when there is none."""
    try:
        text = Path(f"/proc/{pid}/stat").read_text()
    except (FileNotFoundError, ProcessLookupError):
        return None
    fields = text[text.rindex(")") + 2 :].split()  # the name before may hold spaces
    return fields[0], int(fields[3]), int(fields[19])


class Supervisor:
    def __init__(self, launch: Launch) -> None:
        self.launch = launch
        self.dir = launch.attempt_dir
        self.child: subprocess.Popen[bytes] | None = None
        self.ended_since: float | None = None
        self.trouble = ""
        self.saved = True  # the private record is as `launch` has it
        self.sequencer: Sequencer | None = None  # None: the journal cannot be written
        try:
            if not sound(launch.run_dir) or not self.dir.is_dir():
                raise ValueError(f"{self.dir} is gone or was replaced")
            dataset, roots = Path(launch.dataset), [Path(root) for root in launch.roots]
            self.sequencer = Sequencer(self.dir, launch.run, dataset, roots)
        except Exception:
            traceback.print_exc()

    def save(self, **update: object) -> bool:
        """Change the private record. While it cannot be written, supervising goes on with what it
        should say, and the loops below try again."""
        self.launch = self.launch.model_copy(update=update)
        return self.write()

    def write(self) -> bool:
        try:
            registry.save(self.launch)
        except OSError:
            if self.saved:
                traceback.print_exc()
            self.saved = False
        else:
            self.saved = True
        return self.saved

    # ---- the journal ----

    def poll(self, final: bool = False) -> None:
        """Commit what the producers wrote. Whatever they wrote, supervising goes on."""
        if self.sequencer is None:
            return
        try:
            self.sequencer.poll(final)
        except Exception as error:
            if repr(error) != self.trouble:
                self.trouble = repr(error)
                traceback.print_exc()
                problem = ErrorData(producer="supervisor", message=repr(error)[:500])
                try:
                    self.sequencer.commit(ErrorEvent, "supervisor", problem, now())
                except OSError:  # a full disk, most likely
                    traceback.print_exc()

    def tell(self, data: AttemptData) -> bool:
        """Commit the state of the attempt, which the private record has already. False if that
        may work later."""
        try:
            if self.sequencer is not None and not self.sequencer.ended:
                self.sequencer.commit_attempt(data)
        except OSError:
            traceback.print_exc()
            return False
        return True

    # ---- the pipeline's processes and container ----

    def leader(self) -> int | None:
        """The pipeline's session, while the process that opened it lives."""
        pid = self.launch.pid
        stat = None if pid is None else _stat(pid)
        return pid if stat is not None and stat[2] == self.launch.pid_start else None

    def owns(self, pid: int, leader: int | None) -> bool:
        """Whether PID is a live process of the pipeline."""
        stat = _stat(pid)
        if stat is None or stat[0] == "Z":
            return False
        if leader is not None and stat[1] == leader:
            return True
        try:
            environment = Path(f"/proc/{pid}/environ").read_bytes()
        except OSError:  # another user's process, or gone
            return False
        return f"MINI_MESH_RUN_TOKEN={self.launch.token}".encode() in environment.split(b"\0")

    def processes(self) -> list[int]:
        """The live processes of the pipeline on the host."""
        leader = self.leader()
        pids = [int(entry.name) for entry in os.scandir("/proc") if entry.name.isdigit()]
        return [pid for pid in pids if self.owns(pid, leader)]

    def signal(self, pid: int, number: int) -> None:
        """Signal PID if it is still the pipeline's: the descriptor pins the process that is
        checked, so a reused ID cannot get between."""
        try:
            fd = os.pidfd_open(pid)
        except ProcessLookupError:
            return
        try:
            if self.owns(pid, self.leader()):
                signal.pidfd_send_signal(fd, number)
        except ProcessLookupError:
            pass
        finally:
            os.close(fd)

    def _docker(self, *args: str) -> str:
        try:
            done = subprocess.run(
                ["docker", *args], capture_output=True, text=True, timeout=30, check=False
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            raise DockerError(str(error)) from error
        if done.returncode:
            raise DockerError(done.stderr.strip())
        return done.stdout

    def containers(self) -> list[str]:
        """The attempt's container, running or not yet removed."""
        if self.launch.mode != "docker" or not self.launch.spawned:
            return []
        label = f"label={self.launch.label}"
        return self._docker("ps", "--all", "--quiet", "--no-trunc", "--filter", label).split()

    # ---- start, watch, stop ----

    def spawn(self) -> None:
        launch = self.launch
        command = list(launch.argv)
        if launch.score_scene is not None:
            score = str(Path(launch.repo) / "scripts" / "score_run.sh")
            experiment = str(Path(launch.dataset) / launch.experiment)
            command = [score, launch.score_scene, experiment, "--", *command]
        if stdbuf := shutil.which("stdbuf"):  # log lines as they come, not in blocks
            command = [stdbuf, "-oL", "-eL", *command]
        live = live_dir(launch.run, launch.attempt, create=True)
        environment = os.environ | {
            "MINI_MESH_ATTEMPT_DIR": str(self.dir),
            "MINI_MESH_RUN_TOKEN": launch.token,
            "MINI_MESH_LIVE_DIR": str(live or ""),
            "PYTHONUNBUFFERED": "1",
        }
        if launch.mode == "docker":
            environment |= {
                "MINI_MESH_DOCKER_CIDFILE": str(launch.control("cid")),
                "MINI_MESH_DOCKER_LABEL": launch.label,
                "MINI_MESH_DOCKER_TTY": "off",
                # Nothing here opens the training viewer, and a taken port would fail the run.
                "MINI_MESH_DOCKER_PORT": os.environ.get("MINI_MESH_DOCKER_PORT", "none"),
            }
        with (self.dir / "log.txt").open("xb") as log:
            if not self.save(spawned=True):  # so that no other supervisor starts it again
                raise OSError("the run's private record cannot be written")
            if live is None:
                reason = f"{live_parent()} is not a directory that only you can access"
                log.write(f"[WARN] No live preview: {reason}\n".encode())
                log.flush()
            self.child = subprocess.Popen(
                command,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                cwd=launch.repo,
                env=environment,
                start_new_session=True,
            )
        stat = _stat(self.child.pid)
        self.save(pid=self.child.pid, pid_start=stat[2] if stat else None)

    def exit_code(self) -> int | None:
        """What the pipeline reported as its last act."""
        script = "run.sh" if self.launch.score_scene is None else "score_run.sh"
        return self.sequencer.exit_codes.get(script) if self.sequencer else None

    def finished(self) -> bool:
        if self.child is not None:
            return self.child.poll() is not None
        if self.processes():
            # The outcome is known: whoever is left gets a moment, as in the case above.
            if self.exit_code() is None:
                return False
            self.ended_since = self.ended_since or time.monotonic()
            return time.monotonic() - self.ended_since > GRACE
        if self.exit_code() is not None:
            return True
        try:
            return not self.containers()
        except DockerError:  # the container may well go on, so the run does until Docker answers
            return False

    def remove_containers(self) -> None:
        for id in self.containers():
            try:
                self._docker("stop", "--time", str(DOCKER_GRACE), id)
                self._docker("rm", "--force", id)
            except DockerError as error:
                # `docker run --rm` may have removed it in between; containers() tells.
                print(f"container {id}: {error}", file=sys.stderr)

    def kill_processes(self) -> None:
        """End every process of the pipeline; returns once none is left."""
        deadline = time.monotonic() + GRACE
        asked: set[int] = set()
        while pids := self.processes():
            late = time.monotonic() > deadline
            for pid in pids:
                if late or pid not in asked:
                    asked.add(pid)
                    self.signal(pid, signal.SIGKILL if late else signal.SIGTERM)
            if self.child is not None:
                self.child.poll()
            time.sleep(0.05)

    def never_created(self) -> bool:
        """Whether the Docker client ended by itself without having created a container."""
        cid = self.launch.control("cid")
        return (
            self.child is not None
            and self.child.returncode == DOCKER_FAILED
            and not (cid.exists() and cid.stat().st_size)
        )

    def clean_up(self) -> None:
        """Leave no process and no container behind. Returns only once that is confirmed: until
        then the attempt has no outcome, so it keeps the GPU, and its state says what is wrong."""
        began = time.monotonic()
        quiet_since = None
        while True:
            problem = None
            try:
                # The container first: it does not end with the client that started it.
                self.remove_containers()
                self.kill_processes()
                if self.containers():
                    quiet_since, problem = None, "the container does not end"
                else:
                    # The client creates a container and starts it in two requests. With the client
                    # dead, nothing starts what a late creation leaves; the wait is to remove it.
                    quiet_since = quiet_since or time.monotonic()
                    waited = time.monotonic() - quiet_since
                    if self.launch.mode != "docker" or not self.launch.spawned or waited > SETTLE:
                        return
            except DockerError as error:
                self.kill_processes()
                if self.never_created():
                    return
                quiet_since = None
                problem = f"Docker does not confirm that the container is gone: {error}"[:500]
            if problem and problem != self.launch.problem and time.monotonic() - began > PATIENCE:
                self.save(problem=problem)
                self.tell(AttemptData(state="cleaning", reason=problem))
            elif not self.saved:
                self.write()
            time.sleep(POLL if self.launch.problem is None else 1)

    # ---- the whole attempt ----

    def stopping(self) -> bool:
        return self.launch.control("stop").exists()

    def run(self) -> None:
        if self.launch.outcome is not None:  # the last supervisor died before it could tell
            if self.tell(self.launch.outcome):
                self.save(told=True)
            return
        if self.sequencer is not None and not self.sequencer.started:
            self.tell(AttemptData(state="started"))
        if not self.launch.spawned and not self.stopping():
            if self.sequencer is None:
                reason = "the run's directory is gone or damaged"
                self.finish(AttemptData(state="failed", reason=reason))
                return
            try:
                self.spawn()
            except OSError as error:
                self.finish(AttemptData(state="failed", reason=str(error)))
                return
        # An adopted attempt with a problem was being cleaned up already.
        while not self.stopping() and self.launch.problem is None:
            if not self.saved:
                self.write()
            self.poll()
            if self.finished():
                break
            time.sleep(POLL)
        stopped = self.stopping()
        if stopped and self.sequencer is not None:
            try:
                (self.dir / "stop").touch()  # tells the scripts that they did not fail
            except OSError:
                traceback.print_exc()
        # `docker run` waits for its container and removes it, so after a good end there is
        # nothing to look for but strays.
        if self.child is not None and self.child.returncode == 0:
            self.kill_processes()
        else:
            self.clean_up()
        self.poll(final=True)
        self.finish(self.outcome(stopped))

    def outcome(self, stopped: bool) -> AttemptData:
        code = self.exit_code()
        if code == 0:
            return AttemptData(state="succeeded", exit_code=0)
        if stopped:
            return AttemptData(state="cancelled", exit_code=code)
        if code is not None:
            return AttemptData(state="failed", exit_code=code)
        if self.child is not None and (status := self.child.returncode):
            if status < 0:
                reason = f"Ended by {signal.Signals(-status).name}. The log shows more."
                return AttemptData(state="failed", exit_code=128 - status, reason=reason)
            return AttemptData(state="failed", exit_code=status)
        return AttemptData(state="failed", reason="The run ended without a result.")

    def end_log(self) -> None:
        """End log.txt with a whole line, which is what readers take."""
        path = self.dir / "log.txt"
        if path.exists():
            with open_plain(path, append=True) as log:
                if log.seek(0, os.SEEK_END):
                    log.seek(-1, os.SEEK_END)
                    if log.read(1) != b"\n":
                        log.write(b"\n")

    def training(self) -> tuple[str | None, dict[str, list[int]]]:
        """The state of the training stage, and the files that training wrote: those changed since
        it began, for a resume to know them by."""
        state = snapshot(self.launch.run, self.dir)
        train = next(s for s in state.stages if s.stage == "train")
        if train.started is None:
            return None, {}
        dataset = Path(self.launch.dataset)
        found = {}
        for name in registry.training_files(dataset, self.launch.experiment):
            path = dataset / name
            seen = registry.identity(path)
            if path.is_file() and not path.is_symlink() and seen[-1] >= train.started * 10**6:
                found[name] = seen
        return train.state, found

    def finish(self, data: AttemptData) -> None:
        train, trained = None, {}
        if self.sequencer is not None:
            try:
                self.end_log()
                train, trained = self.training()
            except (OSError, ValueError):
                traceback.print_exc()
        if live := live_dir(self.launch.run, self.launch.attempt):
            shutil.rmtree(live, ignore_errors=True)
        # This frees the GPU: whoever sees the outcome in the journal may start the next run.
        self.save(outcome=data, problem=None, train=train, trained=trained)
        while not self.saved:
            time.sleep(1)
            self.write()
        if self.tell(data):
            self.save(told=True)


def main(argv: list[str]) -> None:
    # The descriptor argv[2] holds the attempt's lock until this process exits.
    Supervisor(registry.load(argv[0], int(argv[1]))).run()


if __name__ == "__main__":
    main(sys.argv[1:])
