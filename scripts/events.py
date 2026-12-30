#!/usr/bin/env python3
"""Tell the viewer what the pipeline does: progress records for one attempt of a run.

The viewer's supervisor sets MINI_MESH_ATTEMPT_DIR and collects the records
(docs/viewer_design.md, section 1.3). Without that variable nothing is written. Each producer
process appends whole JSON lines to a file of its own, `producers/<name>.<pid>.jsonl`; the record
types are in viewer/protocol/producer.schema.json. A record that cannot be written costs a warning,
never the pipeline.

Python stages import `emit`, `progress` and `offer`. Shell stages go through scripts/events.sh,
which calls this file:

    events.py emit NAME PID TYPE [key=text | key:=json]...
    events.py offer NAME PID ROLE [--key K] [--meta JSON] FILE...
    events.py offer-model NAME PID DIR [--total N]
    events.py versions NAME PID
    events.py watch-files STAGE ROLE DIR [--total N] [--progress-only] -- COMMAND...
    events.py watch-colmap TASK [--total N] [--snapshots DIR] -- COMMAND...

The watch commands run COMMAND, report on it while it runs and exit with its status. Only the
standard library is used: this runs in every environment the pipeline has.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import struct
import subprocess
import sys
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

PROGRESS_INTERVAL = 0.25  # seconds between two progress records of one task
FILES_INTERVAL = 1.0  # seconds between two batches of finished files
MODEL_FILES = ("cameras.bin", "images.bin", "points3D.bin")
# What COLMAP logs per unit of work. The mapper's line precedes the registration it announces.
FEATURES = re.compile(rb"Processed file \[(\d+)/(\d+)\]")
MATCHES = re.compile(rb"Processing (?:block|image) \[(\d+)/(\d+)(?:, (\d+)/(\d+))?\]")
REGISTERED = re.compile(rb"\(num_reg_frames=(\d+)\)")

_last_progress: dict[tuple[str, str], float] = {}


def attempt_dir() -> Path | None:
    value = os.environ.get("MINI_MESH_ATTEMPT_DIR")
    return Path(value) if value else None


def dataset_path(path: str | Path) -> str:
    """PATH relative to the dataset that holds the attempt, `<dataset>/.mini-mesh/runs/<run>/
    attempts/<n>`: the container mounts the dataset elsewhere than the host."""
    attempt = attempt_dir()
    assert attempt is not None
    return os.path.relpath(os.path.abspath(path), os.path.abspath(attempt.parents[4]))


def write_record(name: str, pid: int, kind: str, data: dict[str, Any]) -> None:
    """Append one record to the producer file of process PID called NAME."""
    attempt = attempt_dir()
    if attempt is None:
        return
    try:
        path = attempt / "producers" / f"{name}.{pid}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a+b", buffering=0) as file:
            # A shell and its background jobs share one file; the lock keeps pseq in step.
            fcntl.flock(file, fcntl.LOCK_EX)
            file.seek(0)
            written = file.read()
            record = {
                "pv": 1,
                "producer": name,
                "pseq": written.count(b"\n") + 1,
                "t": time.time_ns() // 1_000_000,
                "type": kind,
                "data": data,
            }
            line = json.dumps(record, separators=(",", ":")).encode() + b"\n"
            # End a line that a full disk cut short, so that it spoils no other record.
            file.write(line if written.endswith(b"\n") or not written else b"\n" + line)
    except OSError as error:
        print(f"[WARN]: event {kind} for the app not written: {error}", file=sys.stderr)


def emit(kind: str, **data: Any) -> None:
    """Write one record of type KIND for the running Python script."""
    write_record(Path(sys.argv[0]).stem, os.getpid(), kind, data)


def progress(
    stage: str, task: str, done: float, total: float | None = None, unit: str = ""
) -> None:
    """Report DONE of TOTAL units of TASK, at most every PROGRESS_INTERVAL except for the last."""
    now = time.monotonic()
    if done != total and now - _last_progress.get((stage, task), -1.0) < PROGRESS_INTERVAL:
        return
    _last_progress[stage, task] = now
    emit("progress", stage=stage, task=task, done=done, total=total, unit=unit)


def offer(
    role: str,
    files: Iterable[str | Path],
    key: str | None = None,
    meta: dict[str, Any] | None = None,
    producer: tuple[str, int] | None = None,
) -> None:
    """Offer the existing FILES, the primary one first, as one artifact. The viewer replaces the
    artifact offered under the same KEY before (default: the role and the primary file)."""
    if attempt_dir() is None:
        return
    present = list(dict.fromkeys(dataset_path(f) for f in files if os.path.isfile(f)))
    if not present:
        return
    data: dict[str, Any] = {"role": role, "files": present}
    if key is not None:
        data["key"] = key
    if meta:
        data["meta"] = meta
    name, pid = producer or (Path(sys.argv[0]).stem, os.getpid())
    write_record(name, pid, "artifact", data)


def registered_images(model: Path) -> int | None:
    """How many images the COLMAP model in directory MODEL holds, or None while it is incomplete.

    COLMAP writes the files in place, so each one is walked to its last byte. The formats are
    those of COLMAP's scripts/python/read_write_model.py.
    """
    try:
        cameras, images, points = ((model / name).read_bytes() for name in MODEL_FILES)
        parameters = {0: 3, 1: 4, 2: 4, 3: 5, 4: 8, 5: 8, 6: 12, 7: 5, 8: 4, 9: 5, 10: 12}
        (count,), at = struct.unpack_from("<Q", cameras), 8
        for _ in range(count):
            at += 24 + 8 * parameters[struct.unpack_from("<i", cameras, at + 4)[0]]
        if at != len(cameras):
            return None
        (registered,), at = struct.unpack_from("<Q", images), 8
        for _ in range(registered):
            at = images.index(b"\0", at + 64) + 1
            at += 8 + 24 * struct.unpack_from("<Q", images, at)[0]
        if at != len(images):
            return None
        (count,), at = struct.unpack_from("<Q", points), 8
        for _ in range(count):
            at += 51 + 8 * struct.unpack_from("<Q", points, at + 43)[0]
        return registered if at == len(points) else None
    except (OSError, struct.error, ValueError, KeyError):
        return None


def offer_model(
    model: Path, total: int | None, final: bool, producer: tuple[str, int] | None = None
) -> bool:
    """Offer the COLMAP model in directory MODEL as the next revision of the run's SfM model, if
    it is complete. TOTAL is how many images SfM was given."""
    registered = registered_images(model)
    if registered is None:
        return False
    meta = {"final": final, "registered": registered, "total": total}
    offer("sfm_model", [model / name for name in MODEL_FILES], "sfm", meta, producer)
    return True


def versions() -> dict[str, str | None]:
    """The versions of the programs the stages run, in this environment."""
    import importlib.metadata  # here: it doubles the time every other record takes to start

    found: dict[str, str | None] = {}
    for package in ("sdfstudio", "nerfstudio"):
        try:
            found[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            found[package] = None
    try:
        text = subprocess.run(["colmap", "help"], capture_output=True, text=True, check=False)
        match = re.search(r"COLMAP (\S+).*?(?:Commit (\w+)|$)", text.stdout + text.stderr, re.S)
        found["colmap"] = " ".join(filter(None, match.groups())) if match else None
    except OSError:
        found["colmap"] = None
    return found


def watch_files(
    command: list[str], stage: str, role: str, folder: Path, total: int | None, offers: bool
) -> int:
    """Run COMMAND, which fills FOLDER in name order; report its finished files and, with OFFERS,
    offer them in batches."""
    seen: set[str] = set()
    batches = 0

    def report(finished: bool) -> None:
        nonlocal batches
        names = (
            sorted(e.name for e in os.scandir(folder) if e.is_file() and not e.name.startswith("."))
            if folder.is_dir()
            else []
        )
        # The last file may still be open for writing.
        new = [n for n in (names if finished else names[:-1]) if n not in seen]
        if not new:
            return
        seen.update(new)
        batches += 1
        if offers:
            offer(role, [folder / n for n in new], key=f"{role}/{batches}")
        progress(stage, role, len(seen), total, "frames")

    child = subprocess.Popen(command)
    while True:
        try:
            status = child.wait(FILES_INTERVAL)
            break
        except subprocess.TimeoutExpired:
            report(finished=False)
    report(finished=status == 0)
    return status


def watch_colmap(command: list[str], task: str, total: int | None, snapshots: Path | None) -> int:
    """Run a COLMAP COMMAND, pass its log on and report the progress the log shows. The mapper's
    models in SNAPSHOTS are offered as revisions of the SfM model, each once it is complete."""
    offered: set[Path] = set()

    def offer_snapshots() -> None:
        if snapshots is None or not snapshots.is_dir():
            return
        for model in sorted(snapshots.iterdir()):  # named by time
            if model not in offered and offer_model(model, total, final=False):
                offered.add(model)

    blocks = 0
    child = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    assert child.stdout is not None
    for line in child.stdout:
        sys.stdout.buffer.write(line)
        sys.stdout.buffer.flush()
        if match := FEATURES.search(line):
            progress("sfm", task, int(match[1]), int(match[2]), "images")
        elif match := MATCHES.search(line):
            i, n, j, m = (int(g) if g else 1 for g in match.groups())
            blocks = n * m
            progress("sfm", task, (i - 1) * m + j - 1, blocks, "blocks")  # the line opens a block
        elif match := REGISTERED.search(line):
            progress("sfm", task, int(match[1]), total, "images")
            offer_snapshots()
    status = child.wait()
    if blocks and status == 0:
        progress("sfm", task, blocks, blocks, "blocks")
    offer_snapshots()
    return status


def _pair(text: str) -> tuple[str, Any]:
    key, _, value = text.partition("=")
    return (key[:-1], json.loads(value)) if key.endswith(":") else (key, value)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("emit", "offer", "offer-model", "versions"):
        sub = commands.add_parser(name)
        sub.add_argument("name")
        sub.add_argument("pid", type=int)
        if name == "emit":
            sub.add_argument("type")
            sub.add_argument("data", nargs="*", type=_pair)
        elif name == "offer":
            sub.add_argument("role")
            sub.add_argument("--key")
            sub.add_argument("--meta", type=json.loads)
            sub.add_argument("files", nargs="+")
        elif name == "offer-model":
            sub.add_argument("model", type=Path)
            sub.add_argument("--total", type=int)
    sub = commands.add_parser("watch-files")
    sub.add_argument("stage")
    sub.add_argument("role")
    sub.add_argument("folder", type=Path)
    sub.add_argument("--total", type=int)
    sub.add_argument("--progress-only", action="store_true")
    sub = commands.add_parser("watch-colmap")
    sub.add_argument("task")
    sub.add_argument("--total", type=int)
    sub.add_argument("--snapshots", type=Path)
    child: list[str] = []
    if argv and argv[0].startswith("watch-"):
        split = argv.index("--")
        argv, child = argv[:split], argv[split + 1 :]
    args = parser.parse_args(argv)
    if args.command == "emit":
        write_record(args.name, args.pid, args.type, dict(args.data))
    elif args.command == "versions":
        write_record(args.name, args.pid, "versions", versions())
    elif args.command == "offer":
        offer(args.role, args.files, args.key, args.meta, (args.name, args.pid))
    elif args.command == "offer-model":
        offer_model(args.model, args.total, final=True, producer=(args.name, args.pid))
    else:
        if args.command == "watch-files":
            offers = not args.progress_only
            status = watch_files(child, args.stage, args.role, args.folder, args.total, offers)
        else:
            status = watch_colmap(child, args.task, args.total, args.snapshots)
        return status if status >= 0 else 128 - status
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
