"""The supervisor of one attempt: `python -m mini_mesh_viewer.supervise ATTEMPT LOCK_FD [GPU_FD]`.

runs.py starts it detached, so the pipeline and its journal do not depend on the web service. It
starts the pipeline, commits what the producers write to the journal, stops the pipeline when the
file `stop` appears in the attempt, and commits the outcome last.

When a supervisor dies, the pipeline goes on: its output goes straight to log.txt, and its
processes inherited the GPU lock. The supervisor that runs.py starts next adopts the attempt. It
knows the pipeline's processes by MINI_MESH_ATTEMPT_DIR in their environment and by their session,
the container by its ID file and label, and the outcome by the record run.sh writes at its end.
"""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

from .journal import Sequencer, write_atomic
from .protocol import AttemptData, dump
from .runs import gpu_lock_path, read_attempt, try_lock

POLL = 0.2  # seconds
GRACE = 5.0  # seconds processes get to end by themselves
DOCKER_GRACE = 10  # seconds a container gets
GIVE_UP = 60.0  # seconds without an answer from the Docker daemon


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
    def __init__(self, attempt_dir: Path, gpu: int | None) -> None:
        self.dir = attempt_dir
        self.gpu = gpu
        self.record = read_attempt(attempt_dir)
        self.sequencer = Sequencer(attempt_dir, self.record.run, Path(self.record.dataset))
        self.child: subprocess.Popen[bytes] | None = None
        self.label = f"mini-mesh.run={self.record.run}.{self.record.attempt}"
        self.ended_since: float | None = None
        self.docker_failed_since: float | None = None

    # ---- the pipeline's processes and container ----

    def processes(self) -> list[int]:
        """The live processes of the pipeline on the host."""
        marker = f"MINI_MESH_ATTEMPT_DIR={self.dir}".encode()
        leader = self.record.pid
        if leader is not None:
            stat = _stat(leader)
            if stat is not None and stat[2] != self.record.pid_start:
                leader = None  # the ID was given to another process, so the session is gone
        found = []
        for entry in os.scandir("/proc"):
            if not entry.name.isdigit():
                continue
            pid = int(entry.name)
            stat = _stat(pid)
            if stat is None or stat[0] == "Z":
                continue
            if stat[1] == leader:
                found.append(pid)
                continue
            try:
                environment = Path(f"/proc/{pid}/environ").read_bytes()
            except OSError:  # another user's process, or gone
                continue
            if marker in environment.split(b"\0"):
                found.append(pid)
        return found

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
        if self.record.mode != "docker":
            return []
        found = set(
            self._docker(
                "ps", "--all", "--quiet", "--no-trunc", "--filter", f"label={self.label}"
            ).split()
        )
        return sorted(found)

    # ---- start, watch, stop ----

    def spawn(self) -> None:
        record = self.record
        command = list(record.argv)
        if record.score_scene is not None:
            name = record.argv[record.argv.index("--name") + 1]
            score = str(Path(record.repo) / "scripts" / "score_run.sh")
            experiments = str(Path(record.dataset) / "train" / name)
            command = [score, record.score_scene, experiments, "--", *command]
        if stdbuf := shutil.which("stdbuf"):  # log lines as they come, not in blocks
            command = [stdbuf, "-oL", "-eL", *command]
        environment = os.environ | {
            "MINI_MESH_ATTEMPT_DIR": str(self.dir),
            "PYTHONUNBUFFERED": "1",
        }
        if record.mode == "docker":
            environment |= {
                "MINI_MESH_DOCKER_CIDFILE": str(self.dir / "cidfile"),
                "MINI_MESH_DOCKER_LABEL": self.label,
                "MINI_MESH_DOCKER_TTY": "off",
                # Nothing here opens the training viewer, and a taken port would fail the run.
                "MINI_MESH_DOCKER_PORT": os.environ.get("MINI_MESH_DOCKER_PORT", "none"),
            }
        # From here on the log exists, which tells an adopting supervisor not to start again.
        with (self.dir / "log.txt").open("xb") as log:
            self.child = subprocess.Popen(
                command,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                cwd=record.repo,
                env=environment,
                start_new_session=True,
                pass_fds=() if self.gpu is None else (self.gpu,),
            )
        stat = _stat(self.child.pid)
        self.record = record.model_copy(
            update={"pid": self.child.pid, "pid_start": stat[2] if stat else None}
        )
        write_atomic(self.dir / "attempt.json", dump(self.record))

    def exit_code(self) -> int | None:
        """What the pipeline reported as its last act."""
        script = "run.sh" if self.record.score_scene is None else "score_run.sh"
        return self.sequencer.exit_codes.get(script)

    def finished(self) -> bool:
        if self.child is not None:
            return self.child.poll() is not None
        if self.processes():
            # The outcome is known: whoever is left gets a moment, as in the case above.
            if self.exit_code() is None:
                return False
            self.ended_since = self.ended_since or time.monotonic()
            return time.monotonic() - self.ended_since > GRACE
        try:
            running = bool(self.containers())
            self.docker_failed_since = None
            return not running
        except DockerError:
            self.docker_failed_since = self.docker_failed_since or time.monotonic()
            return time.monotonic() - self.docker_failed_since > GIVE_UP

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
                    try:
                        os.kill(pid, signal.SIGKILL if late else signal.SIGTERM)
                    except ProcessLookupError:
                        pass
            if self.child is not None:
                self.child.poll()
            time.sleep(0.05)

    def clean_up(self) -> str | None:
        """Leave no process and no container behind; what is wrong if that cannot be verified."""
        deadline = time.monotonic() + GIVE_UP
        quiet_since = None
        while True:
            try:
                # The container first: it does not end with the client that started it.
                self.remove_containers()
                self.kill_processes()
                if self.containers():
                    quiet_since = None
                elif self.record.mode != "docker":
                    return None
                else:
                    # The client may have asked for the container just before it was killed.
                    quiet_since = quiet_since or time.monotonic()
                    if time.monotonic() - quiet_since > 2:
                        return None
            except DockerError as error:
                self.kill_processes()
                if not (self.dir / "cidfile").exists():
                    return None  # no container was ever created
                if time.monotonic() > deadline:
                    return f"the container may still run: {error}"
            if time.monotonic() > deadline and quiet_since is None:
                return "the container cannot be removed"
            time.sleep(POLL)

    # ---- the whole attempt ----

    def run(self) -> None:
        if self.sequencer.ended:
            return
        stop = self.dir / "stop"
        if not self.sequencer.started:
            self.sequencer.commit_attempt(AttemptData(state="started"))
        if not (self.dir / "log.txt").exists() and not stop.exists():
            if self.gpu is None:  # the supervisor that held the lock died before it got here
                self.gpu = try_lock(gpu_lock_path())
            if self.gpu is None:
                self.finish(AttemptData(state="failed", reason="another run is using the GPU"))
                return
            try:
                self.spawn()
            except OSError as error:
                self.finish(AttemptData(state="failed", reason=str(error)))
                return
        while True:
            self.sequencer.poll()
            if stop.exists() or self.finished():
                break
            time.sleep(POLL)
        # `docker run` waits for its container and removes it, so after a good end there is
        # nothing to look for but strays.
        problem = None
        if self.child is not None and self.child.returncode == 0:
            self.kill_processes()
        else:
            problem = self.clean_up()
        self.sequencer.poll(final=True)
        self.finish(self.outcome(stop.exists(), problem))

    def outcome(self, stopped: bool, problem: str | None) -> AttemptData:
        code = self.exit_code()
        if problem is not None:
            return AttemptData(state="failed", exit_code=code, reason=problem)
        if code == 0:
            return AttemptData(state="succeeded", exit_code=0)
        if stopped:
            return AttemptData(state="cancelled", exit_code=code)
        if code is not None:
            return AttemptData(state="failed", exit_code=code)
        if self.child is not None and (status := self.child.returncode):
            if status < 0:
                reason = f"killed by {signal.Signals(-status).name}"
                return AttemptData(state="failed", exit_code=128 - status, reason=reason)
            return AttemptData(state="failed", exit_code=status)
        return AttemptData(state="failed", reason="the pipeline ended without a result")

    def finish(self, data: AttemptData) -> None:
        log = self.dir / "log.txt"
        if log.exists() and (text := log.read_bytes()[-1:]) and text != b"\n":
            with log.open("ab") as file:  # readers take whole lines
                file.write(b"\n")
        if self.gpu is not None:  # whoever sees the outcome may start the next run
            os.close(self.gpu)
        self.sequencer.commit_attempt(data)
        self.sequencer.close()


def main(argv: list[str]) -> None:
    # The descriptors after the directory hold the attempt's and the GPU's lock until this exits.
    gpu = int(argv[2]) if len(argv) > 2 else None
    Supervisor(Path(argv[0]), gpu).run()


if __name__ == "__main__":
    main(sys.argv[1:])
