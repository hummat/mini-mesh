"""One photo of a miniature to a model, from the page: every step is `scripts/create.py`, run as a
job beside the server. This module starts those jobs and reads what they leave; it decides nothing
about pictures, prices or orders.

A paid step runs only with the amount the page showed, as `--max-usd`: create.py orders nothing that
costs more, and nothing without it.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from .protocol import (
    PhotoIndex,
    PhotoJob,
    PhotoModel,
    PhotoPrices,
    PhotoProject,
    PhotoRef,
    PhotoView,
)
from .service import Problem

PICTURES = (".png", ".jpg", ".jpeg", ".webp")
SERVED = (*PICTURES, ".glb")
# What the photo shows, as the side create.py calls it, and whether it is a rider and mount.
SHOWS = {"front": ("front", False), "mount-left": ("left", True), "mount-right": ("right", True)}
SIDES = ("front", "left", "back", "right")
LOG = "app.log"
TAIL = 4000  # characters of a job's log shown on the page


def _dated(folder: Path, path: str | None) -> str | None:
    """The address of the picture at PATH below FOLDER. Another drawing takes the same file name,
    and a browser keeps showing what it has of an address."""
    if path is None or not (folder / path).is_file():
        return path
    return f"{path}?v={(folder / path).stat().st_mtime_ns}"


@dataclass
class Job:
    step: str
    process: subprocess.Popen
    log: Path

    def state(self) -> PhotoJob:
        code = self.process.poll()
        text = self.log.read_text(encoding="utf-8", errors="replace") if self.log.is_file() else ""
        error = None
        if code:
            said = [line for line in text.splitlines() if line.startswith("[ERROR]: ")]
            error = said[-1].removeprefix("[ERROR]: ") if said else f"It stopped (exit {code})."
        return PhotoJob(step=self.step, running=code is None, error=error, log=text[-TAIL:])


class Studio:
    """The photo projects in the roots and the jobs running for them."""

    def __init__(self, roots: Mapping[str, Path], repo: Path, command: list[str] | None = None):
        self.roots = {label: path.resolve() for label, path in roots.items()}
        self.command = command or [sys.executable, str(repo / "scripts" / "create.py")]
        self.jobs: dict[Path, Job] = {}
        self.starting = threading.Lock()

    def ask(self, *args: str) -> str:
        """What `create.py <args> --json` prints."""
        done = subprocess.run(
            [*self.command, *args, "--json"],
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL,
        )
        if done.returncode:
            raise Problem(409, "create", done.stderr.strip().splitlines()[-1].removeprefix(
                "[ERROR]: "
            ))  # fmt: skip
        return done.stdout.strip().splitlines()[-1]

    def folder(self, root: str, name: str) -> Path:
        base = self.roots.get(root)
        if base is None or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", name):
            raise Problem(404, "not_found", "This photo project does not exist.")
        folder = base / name
        if folder.resolve() != folder or not (folder / "create.json").is_file():
            if folder not in self.jobs:
                raise Problem(404, "not_found", "This photo project does not exist.")
        return folder

    def index(self) -> PhotoIndex:
        found = []
        for label, root in self.roots.items():
            for folder in sorted(root.iterdir()) if root.is_dir() else []:
                if (folder / "create.json").is_file() or folder in self.jobs:
                    found.append(PhotoRef(root=label, name=folder.name))
        return PhotoIndex(
            prices=PhotoPrices.model_validate_json(self.ask("prices")), projects=found
        )

    def project(self, root: str, name: str) -> PhotoProject:
        folder = self.folder(root, name)
        job = self.jobs.get(folder)
        state = {"views": [], "models": []}
        if (folder / "create.json").is_file():
            state = json.loads(self.ask("status", str(folder)))
        views, redraw, can_redraw = [], None, False
        for v in state["views"]:
            photo = v.get("photo", v)  # section 1 shows the photo, also once it is redrawn
            views.append(
                PhotoView(
                    side=v["side"],
                    state=v["state"],
                    looks_like_front=v.get("looks_like_front", False),
                    origin=v["origin"],
                    picture=_dated(folder, v.get("proposal") or photo.get("picture")),
                    masked=_dated(folder, photo.get("masked")),
                )
            )
            if asked := v.get("redraw"):
                taken = v["picture"] if "photo" in v else None
                redraw = PhotoView(
                    side=v["side"],
                    state=asked["state"],
                    origin="redrawn",
                    picture=_dated(folder, asked.get("proposal") or taken),
                )
            elif v["side"] == "front" and v["origin"] == "given":
                can_redraw = True
        have = {v.side for v in views}
        to_draw = sum(s not in have for s in SIDES) if have else 0
        to_draw += sum(v.state == "requested" for v in (*views, redraw) if v)
        models = []
        for result in state["models"]:
            glb = folder / result["file"]
            sheet, web = glb.with_suffix(".sheet.jpg"), glb.with_suffix(".web.glb")
            shown = web if web.is_file() else glb
            if not shown.is_file():
                continue
            models.append(
                PhotoModel(
                    file=result["file"],
                    sheet=str(sheet.relative_to(folder)) if sheet.is_file() else None,
                    web=str(web.relative_to(folder)) if web.is_file() else None,
                    view=str(shown.relative_to(folder)),
                    size=shown.stat().st_size,
                )
            )
        return PhotoProject(
            root=root,
            name=name,
            views=views,
            to_draw=to_draw,
            can_redraw=can_redraw,
            redraw=redraw,
            job=job.state() if job else None,
            models=models,
        )

    def start(self, folder: Path, step: str, *args: str) -> None:
        """Run `create.py <args>` for FOLDER in the background, its output in FOLDER/app.log."""
        with self.starting:
            job = self.jobs.get(folder)
            if job and job.process.poll() is None:
                raise Problem(409, "busy", f"Wait until the running step ({job.step}) is done.")
            log = folder / LOG
            with log.open("w", encoding="utf-8") as out:
                process = subprocess.Popen(
                    [*self.command, *args],
                    stdin=subprocess.DEVNULL,  # nothing can be confirmed by typing
                    stdout=out,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,  # an order goes on when the server stops
                )
            self.jobs[folder] = Job(step, process, log)

    def create(self, root: str, name: str, suffix: str, shows: str, about: str, data: bytes) -> str:
        """A new project folder with the photo in it, masked by `create.py new`."""
        base = self.roots.get(root)
        if base is None:
            raise Problem(404, "not_found", "This root does not exist.", "root")
        if suffix not in PICTURES:
            raise Problem(400, "invalid", f"A photo is one of {', '.join(PICTURES)}.", "name")
        if shows not in SHOWS:
            raise Problem(400, "invalid", f"shows is one of {', '.join(SHOWS)}.", "shows")
        stem = re.sub(r"[^A-Za-z0-9._-]+", "-", name).lstrip("._-")[:60] or "figure"
        for i in range(1, 1000):
            folder = base / (stem if i == 1 else f"{stem}-{i}")
            try:
                folder.mkdir()
                break
            except FileExistsError:
                continue
        else:
            raise Problem(409, "exists", f"There are too many folders called {stem}.")
        photo = folder / f"upload{suffix}"
        photo.write_bytes(data)
        side, mounted = SHOWS[shows]
        extra = ["--mounted"] if mounted else []
        self.start(
            folder, "mask", "new", str(folder), f"{side}={photo}", f"--about={about}", *extra
        )
        return folder.name

    def draw(self, root: str, name: str, max_usd: float, redraw_front: bool) -> None:
        folder = self.folder(root, name)
        extra = ["--redraw-front"] if redraw_front else []
        args = ["views", str(folder), "--draw", *extra, "--max-usd", f"{max_usd:.2f}"]
        self.start(folder, "draw", *args)

    def review(self, root: str, name: str, side: str, decision: str, note: str | None) -> None:
        folder = self.folder(root, name)
        if side not in SIDES:
            raise Problem(400, "invalid", f"A side is one of {', '.join(SIDES)}.", "side")
        extra = [f"--note={note}"] if note else []
        self.start(folder, decision, "review", str(folder), side, decision, *extra)

    def order(self, root: str, name: str, max_usd: float, base_diameter: float | None) -> None:
        folder = self.folder(root, name)
        extra = ["--base-diameter", f"{base_diameter:g}"] if base_diameter else []
        args = ["model", str(folder), "--backend", "tripo", "--max-usd", f"{max_usd:.2f}", *extra]
        self.start(folder, "order", *args)

    def file(self, root: str, name: str, path: str) -> Path:
        folder = self.folder(root, name)
        found = (folder / path).resolve()
        if not found.is_relative_to(folder) or found.suffix.lower() not in SERVED:
            raise Problem(404, "not_found", "There is no such file.")
        if not found.is_file():
            raise Problem(404, "not_found", "There is no such file.")
        return found
