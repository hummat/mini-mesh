#!/usr/bin/env python3
"""The viewer with a pipeline that only pretends, to work on the live views without a GPU.

    uv run python viewer/fixture/live.py [--port 8008] [--seconds 120] [--no-hook] [--gallery]
        [--running]

It serves a copy of the fixture dataset, prints the address to open, and every run started there
trains for SECONDS: it reports metrics, evaluation images, checkpoints and mesh snapshots, and
answers the live preview with pictures of the made-up object, whose tower grows. With --no-hook it
only prints its steps, as a trainer without the live hook does. SIGHUP restarts the web service at
the same port while the training goes on. --gallery serves the root of make_gallery.py instead,
and with --running a run is already in progress.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shlex
import shutil
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import zlib
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
from make import (
    BLOCK,
    HERE,
    REPO,
    TO_TRAIN,
    TOWER,
    move_pose,
    render_view,
    scalars_at,
    train_offer,
    write_eval,
    write_snapshot,
)
from make_gallery import SCORED, own, write_gallery
from mini_mesh_viewer import registry, runs
from mini_mesh_viewer.protocol import RunSpec
from PIL import Image

STEPS = 10_000
TICK = 0.05  # seconds
MAX_HEIGHT = 1080
SCALE = float(np.cbrt(np.linalg.det(TO_TRAIN[:3, :3])))
RUN = """#!/usr/bin/env bash
# Lists the real presets; anything else trains for show.
case " $* " in
  *" --list-presets "*) exec {real} "$@" ;;
  *) exec {python} {live} --train {root} --seconds {seconds} {options} ;;
esac
"""


class Preview:
    """The trainer's end of the live preview: one browser at a time, a new one replaces the last."""

    def __init__(self, path: Path, black_from: float) -> None:
        self.black_from = black_from
        self.browser: socket.socket | None = None
        self.camera: dict[str, Any] | None = None
        self.settings: dict[str, Any] = {}
        self.credits, self.hold_until, self.snapshot = 0, 0.0, False
        self.shown: tuple[Any, ...] = ()
        self.state = ""
        self.lock = threading.RLock()
        self.server = socket.socket(socket.AF_UNIX)
        self.server.bind(str(path))
        self.server.listen()
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self) -> None:
        while True:
            browser, _ = self.server.accept()
            with self.lock:
                self.leave("replaced")
                self.browser, self.camera = browser, None
                self.settings = {"rev": 0, "channel": "rgb", "depth": False}
                self.credits, self.hold_until, self.state = 0, 0.0, ""
            threading.Thread(target=self._listen, args=(browser,), daemon=True).start()

    def _listen(self, browser: socket.socket) -> None:
        with browser.makefile("rb") as commands:
            for line in commands:
                command = json.loads(line)
                with self.lock:
                    if self.browser is not browser:
                        return
                    self._obey(command)
        with self.lock:
            if self.browser is browser:
                self.browser, self.hold_until = None, 0.0

    def _obey(self, command: dict[str, Any]) -> None:
        kind = command["type"]
        if kind == "field.camera":
            self.camera = command
        elif kind == "field.settings":
            self.settings = command
        elif kind == "field.pause":
            self.hold_until = time.monotonic() + command["ttl_s"]
        elif kind == "field.snapshot":
            self.snapshot = True
        elif kind == "credit":
            self.credits = min(2, self.credits + 1)

    def _send(self, header: dict[str, Any], payload: bytes = b"") -> None:
        text = json.dumps({"v": 1, **header}).encode()
        size = struct.pack("<II", 4 + len(text) + len(payload), len(text))
        try:
            if self.browser:
                self.browser.sendall(size + text + payload)
        except OSError:  # it left; _listen notices
            pass

    def leave(self, reason: str) -> None:
        with self.lock:
            if self.browser:
                self._send({"type": "field.bye", "reason": reason})
                self.browser.close()
                self.browser = None

    def tick(self, step: int) -> bool:
        """Show the field at STEP; whether the browser holds training."""
        with self.lock:
            held = time.monotonic() < self.hold_until
            state = "paused" if held else "training"
            if self.browser and state != self.state:
                self.state = state
                status = {"type": "field.status", "step": step, "state": state}
                self._send({**status, "max_height": MAX_HEIGHT, "problem": None})
            view = self.camera and (self.camera["rev"], self.settings["rev"], step, held)
            if self.browser and self.camera and self.credits and view != self.shown:
                self.credits -= 1
                self.shown = view
                self._frame(self.camera, step, still=held)
            return held

    def _frame(self, camera: dict[str, Any], step: int, still: bool) -> None:
        """A small picture while training goes on, one at full size while it is held."""
        start = time.monotonic()
        height = min(camera["height"], MAX_HEIGHT if still else 180)
        zoom = height / camera["height"]
        width = max(1, round(camera["width"] * zoom))
        pose = move_pose(np.linalg.inv(TO_TRAIN), np.array(camera["c2w"]).reshape(4, 4))
        low, high = TOWER
        top = low[2] + (high[2] - low[2]) * max(step, 1) / STEPS
        intrinsics = tuple(camera[name] * zoom for name in ("fx", "fy", "cx", "cy"))
        boxes = (BLOCK, (low, (*high[:2], top)))
        rgb, shown, depth = render_view(pose, boxes, width, height, intrinsics)
        if step >= self.black_from:
            rgb[:] = 0
        seen, depth = shown >= 0, depth * SCALE
        near, far = (float(depth[seen].min()), float(depth[seen].max())) if seen.any() else (0, 1)
        part = np.where(seen, (np.where(seen, depth, 0) - near) / max(far - near, 1e-9), 0)
        channel = self.settings["channel"]
        if channel == "depth":
            rgb = np.where(seen, 255 - 200 * part, 0).astype(np.uint8)
        elif channel != "rgb":
            rgb = np.where(seen, 255, 0).astype(np.uint8)
        picture = BytesIO()
        kind = "PNG" if still else "JPEG"
        Image.fromarray(rgb).save(picture, kind)
        payload = picture.getvalue()
        header = {
            "type": "field.frame",
            "step": step,
            "cam_rev": camera["rev"],
            "settings_rev": self.settings["rev"],
            "w": width,
            "h": height,
            "passes": 16 if still else 1,
            "color": {"format": kind.lower(), "offset": 0, "length": len(payload)},
            "depth": None,
        }
        if self.settings["depth"]:
            packer = zlib.compressobj(level=1, wbits=-15)
            values = np.where(seen, (part * 65534).round(), 65535).astype("<u2")
            packed = packer.compress(values.tobytes()) + packer.flush()
            place = {"offset": len(payload), "length": len(packed)}
            header["depth"] = {"near": near, "far": far, **place}
            payload += packed
        header["render_ms"] = 1000 * (time.monotonic() - start)
        self._send(header, payload)


def train(root: Path, seconds: float, hook: bool, black_from: float) -> None:
    """Pretend to train on the dataset ROOT, and report it as the real pipeline does."""
    attempt = Path(os.environ["MINI_MESH_ATTEMPT_DIR"])
    (attempt / "producers").mkdir(exist_ok=True)
    count = 0

    def say(kind: str, **data: Any) -> None:
        nonlocal count
        count += 1
        record = {"pv": 1, "producer": "run.sh", "pseq": count, "t": time.time_ns() // 10**6}
        with (attempt / "producers" / f"run.sh.{os.getpid()}.jsonl").open("a") as f:
            f.write(json.dumps(record | {"type": kind, "data": data}) + "\n")

    def offer(role: str, files: list[Path], key: str, step: int) -> None:
        names = [str(path.relative_to(root)) for path in files]
        meta = {"stage": "train", "step": step}
        say("artifact", role=role, files=names, key=key, meta=meta)

    def snapshot(step: int) -> None:
        path = attempt / "artifacts" / "snapshots" / f"{step:06d}.ply"
        write_snapshot(path, step)
        offer("mesh_snapshot", [path], f"snapshot/{step}", step)

    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    for stage in ("sfm", "process"):
        say("stage", stage=stage, state="skipped", reason="the fixture has it")
    say("stage", stage="train", state="running")
    if not hook:
        for step in range(0, STEPS, 100):
            print(f"step {step} of {STEPS}", flush=True)
            time.sleep(100 * seconds / STEPS)
        say("stage", stage="train", state="done")
        say("exit", code=0)
        return
    folder = next((root / "train").glob("*/neus-facto/*/mesh_frame.json")).parent
    say("train.config", **train_offer(root, str(folder.relative_to(root))) | {"steps": STEPS})
    preview = Preview(Path(os.environ["MINI_MESH_LIVE_DIR"]) / "live.sock", black_from)
    step, reported = 0, 0
    rate = STEPS / seconds
    while step < STEPS:
        time.sleep(TICK)
        held = preview.tick(step)
        if preview.snapshot:
            preview.snapshot = False
            snapshot(max(step, 1))
        if held:
            continue
        last, step = step, min(STEPS, step + max(1, round(TICK * rate)))
        if step - reported >= rate / 2 or step == STEPS:  # twice a second
            say("scalars", step=step, values=scalars_at(step))
            say("progress", stage="train", task="Training", done=step, total=STEPS, unit="steps")
            print(f"step {step} of {STEPS}", flush=True)
            reported = step
        if last // 2500 != step // 2500:
            mark = step // 2500 * 2500
            say("checkpoint", step=mark, present=True)
            pictures = write_eval(attempt / "artifacts" / "eval" / f"{mark:06d}", mark)
            offer("eval_image", pictures, f"eval/{mark}", mark)
            snapshot(mark)
    preview.leave("ended")
    say("stage", stage="train", state="done")
    say("exit", code=0)


def start_run(data: Path, repo: Path) -> None:
    spec = RunSpec(
        root="data", input="statue/images", mode="local", preset="unmasked", name="statue-live"
    )
    runs.create_run(spec, {"data": data}, repo, runs.load_catalogue(repo))


def serve(
    port: int, seconds: float, hook: bool, black_from: float, gallery: bool, running: bool
) -> None:
    with tempfile.TemporaryDirectory(prefix="mini-mesh-live-") as folder:
        work = Path(folder)
        root = work / "data" / "statue"
        if gallery:
            write_gallery(work / "data")
        else:
            shutil.copytree(HERE / "data" / "statue", root)
        script = work / "repo" / "scripts" / "run.sh"
        script.parent.mkdir(parents=True)
        names = {"python": sys.executable, "live": __file__, "root": root}
        names["real"] = REPO / "scripts" / "run.sh"
        quoted = {name: shlex.quote(str(value)) for name, value in names.items()}
        options = f"--black-from {black_from}" + ("" if hook else " --no-hook")
        script.write_text(RUN.format(**quoted, seconds=seconds, options=options))
        script.chmod(0o755)
        command = [sys.executable, "-m", "mini_mesh_viewer", "--root", str(work / "data")]
        command += ["--repo", str(work / "repo"), "--port", str(port)]
        # Runs of this service are recorded here, not among the user's, and use a GPU of their own.
        private = {"XDG_STATE_HOME": str(work / "state"), "XDG_RUNTIME_DIR": str(work / "runtime")}
        private["PYTHONPATH"] = str(REPO / "viewer" / "backend")
        os.environ.update(private)
        (work / "runtime").mkdir()
        if gallery:
            own(work / "data", SCORED)
        if running:
            start_run(work / "data", work / "repo")
        restart = True

        def stop(number: int, _: object) -> None:
            nonlocal restart
            restart = number == signal.SIGHUP
            service.terminate()

        while restart:
            restart = False
            service = subprocess.Popen(command)
            for number in (signal.SIGHUP, signal.SIGINT, signal.SIGTERM):
                signal.signal(number, stop)
            service.wait()
        for launch in registry.launches():  # a training goes on without the service
            if launch.outcome is None:
                runs.stop_run(launch.run, launch.attempt)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.partition("\n")[0])
    parser.add_argument("--port", type=int, default=8008)
    parser.add_argument("--seconds", type=float, default=120, help="length of a training")
    parser.add_argument("--no-hook", dest="hook", action="store_false")
    parser.add_argument(
        "--black-from", type=float, default=math.inf, help="step from which the pictures are black"
    )
    parser.add_argument("--gallery", action="store_true", help="serve make_gallery.py's root")
    parser.add_argument("--running", action="store_true", help="start a training at once")
    parser.add_argument("--train", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.train:
        train(args.train, args.seconds, args.hook, args.black_from)
    else:
        serve(args.port, args.seconds, args.hook, args.black_from, args.gallery, args.running)


if __name__ == "__main__":
    main()
