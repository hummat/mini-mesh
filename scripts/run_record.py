#!/usr/bin/env python3
"""What mini-mesh made, and from what: run.sh and export.sh replace, reuse and show nothing else.

Three rules hold wherever a run is stopped:

1. Only files a record names are deleted or moved; what a file is called decides nothing.
   mini_mesh_made.txt, in the dataset and in each run folder, lists them with size and time, so one
   that the user added or changed stands out. A run that would replace such a file stops before it
   starts.
2. What still works stays until its replacement is complete. A training waits in <run>.previous, an
   export in the run folder's .mini-mesh-aside, and goes back if the new one does not get there.
   A resume that saves no checkpoint leaves the configuration as it was.
3. A result counts only with a record of what it was made from, written once it is complete:
   mini_mesh_process.json for the data, mini_mesh_run.json for a training (its data and options),
   mini_mesh_exports.json for each export (its checkpoint and options).

Files of releases before these records, and those a killed run was writing, are known by name only.
They are used as they are, and move to mini_mesh_kept/ instead of being deleted.

    of a dataset DIR (RECORD is its mini_mesh_process.json):
      read RECORD                       what is recorded, as shell assignments
      check DIR STAGE... [--scales N]   stop if a stage would replace a file of the user
      begin RECORD STAGE [--stale] ...  STAGE is about to be made again; see `begin` for its options
      clear DIR STAGE [--fresh] [--restore] [--scales N]   make room for its outputs
      end RECORD STAGE                  it is complete
      amend DIR NAME...                 it is about to be changed, or made if it is not there
      release DIR NAME                  it is the user's from now on
      discard | mine DIR NAME           take it away; whether mini-mesh made it
      fresh DIR NAME                    make room for the scratch folder NAME
      undistorted DIR WORK              put undistort.sh's results in place
      settle DIR                        the run ends: note the files it made
      killed DIR                        the run starts: see Made.killed
    of a training RUN:
      settle-training RUN [--late]      bring an earlier training back, or drop it
      training RUN                      its state, as shell assignments
      training-check RUN                stop if a file of the user is in the way of a new training
      resume-args RUN -- [TRAIN_ARG...]   the options it has besides these, as shell assignments
      aside RUN                         make room for a new training
      ended RUN                         the trainer got to its end
      start RUN --data RECORD --preset P --model M --steps N [--resume] -- [TRAIN_ARG...]
      compare RUN --preset P --model M --steps N -- [TRAIN_ARG...]   3 if it was made otherwise
      same-data RUN DIR                 stop if DIR no longer holds what RUN was trained on
    of the exports in RUN:
      export-check RUN                  stop if the user changed one
      export-open RUN [--late]          finish or undo what a stopped export left
      exported RUN OUTPUT -- [OPTION...]   0 if OUTPUT is there and current; prints other options
      export-begin RUN OUTPUT, export-end RUN OUTPUT -- [OPTION...]   3 if nothing was made
      export-discard RUN OUTPUT         retire it
      export-stale RUN                  retire meshes made from one that is gone or newer
      export-paint RUN                  the meshes whose paint may change
      export-result RUN [OUTPUT]        note, or print, what the last export made
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import sys
import time

# shlex, shutil, uuid and zipfile are imported where they are used: run.sh calls this some twenty
# times a run, and most calls need none of them.
from contextlib import suppress
from fnmatch import fnmatch
from pathlib import Path

MADE_FILE = "mini_mesh_made.txt"
PROCESS_FILE = "mini_mesh_process.json"
RUN_FILE = "mini_mesh_run.json"
EXPORT_FILE = "mini_mesh_exports.json"
KEPT = "mini_mesh_kept"
ASIDE = ".mini-mesh-aside"
BACKUP = "previous_export"
NESTED = "previous_training"

SFM = ["sparse", "database.db", "database.db-shm", "database.db-wal", "colmap", "hloc"]
UNDISTORTED = ["images_distorted", "sparse_distorted", "masks_distorted", ".undistort"]
PRIORS = ["normals-moge3", "normals-metric3d", "normals-marigold", "dense-points-roma"]
PROCESSED = [
    *("images_unrepaired", "transforms.json", "transforms.all.json", "sparse_pc.ply"),
    *("camera_check.json", "camera_check.jpg", "prep.jpg", "prep.html", *PRIORS),
]

CONFIGS = ["config.yml", "dataparser_transforms.json"]
MODELS = ["sdfstudio_models", "nerfstudio_models"]
# What the trainers write or delete: with a new checkpoint sdfstudio empties the folder of the old.
TRAINED = [
    *(*CONFIGS, "viewer_log_filename.txt", "events.out.tfevents.*", "step-[0-9]*.ckpt.part"),
    *(f"{folder}/*" for folder in MODELS),
    *("wandb/run-*", "wandb/offline-run-*", "wandb/latest-run", "wandb/debug*.log"),
]
# The records of a run folder. The one that says where the training belongs moves and goes last.
RECORDS = [EXPORT_FILE, "export_options.txt", MADE_FILE, RUN_FILE]
TEXTURED = [
    *("mesh.obj", "mesh.mtl", "mesh.glb", "material_0.mtl", "material_0.png", "texture.png"),
    *("basecolor.png", "basecolor_linear.npy", "rgb.png", "roughness.png", "metallic.png"),
    *("specular.png", "normal.png", "normal_object.png", "orm.png"),
]
# Each export with the files that its command writes beside it.
EXPORTS = {
    "mesh.ply": [],
    "mesh_retopo.ply": [],
    "mesh.obj": TEXTURED,
    "mesh_frame.json": [],
    "idarb": [],
    "splat.ply": ["splat.clean.ply", "splat.sog"],
    "poisson_mesh.ply": ["point_cloud.ply", *TEXTURED],
    "tsdf_mesh.ply": TEXTURED,
    "point_cloud.ply": [],
    "camera_path.mp4": ["camera_path.json"],
    "orbit_frames": [],
}
FINAL = "final_mesh.txt"
# mesh.clean.round.web.glb is made from mesh.clean.round.glb, that from mesh.clean.glb, and so on.
DERIVED = re.compile(
    r"mesh(\.clean)?(\.idarb)?(\.photo)?(\.round)?(\.lod\d+|\.web)?(\.glb|\.sheet\.jpg)"
)


# ---- files ----


def load(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def write(path: Path, record: dict) -> None:
    part = path.with_name(path.name + ".part")
    part.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    part.replace(path)


def stop(message: str) -> None:
    sys.exit(f"[ERROR]: {message}")


def there(path: Path) -> bool:
    return os.path.lexists(path)


def remove(path: Path) -> None:
    if path.is_dir() and not path.is_symlink():
        import shutil

        shutil.rmtree(path)
    else:
        path.unlink(missing_ok=True)


def move(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    source.rename(target)


def free(path: Path) -> Path:
    """PATH, or the first of PATH.2, PATH.3, ... that is not taken."""
    found, number = path, 1
    while there(found):
        number += 1
        found = path.with_name(f"{path.name}.{number}")
    return found


def files_in(folder: Path, name: str = ".") -> list[str]:
    """The files at or below FOLDER/NAME, relative to FOLDER. A link counts as a file."""
    path = folder / name
    if path.is_symlink() or path.is_file():
        return [name]
    found = (Path(root) / n for root, _, names in os.walk(path) for n in names)
    links = (Path(root) / n for root, names, _ in os.walk(path) for n in names)
    every = [*found, *(p for p in links if p.is_symlink())]
    return sorted(str(p.relative_to(folder)) for p in every)


def present(folder: Path, names: list[str]) -> list[str]:
    """What is there of NAMES, which may be patterns."""
    paths = (p for n in names for p in (sorted(folder.glob(n)) if "*" in n else [folder / n]))
    return [str(p.relative_to(folder)) for p in paths if there(p)]


class Made:
    """The files in FOLDER that mini-mesh made, from its mini_mesh_made.txt: one name per line, and

    - nothing after it: known by name only, from an earlier release, a run that was killed or the
      user, who may add names;
    - "open": being written by a run that has not ended;
    - "made": exactly the files listed below it with their size and time;
    - "input": the user's own photos or masks, which mini-mesh only renamed.
    """

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.kept = folder / KEPT
        self.path = folder / MADE_FILE
        self.names: dict[str, str] = {}
        self.files: dict[str, tuple[int, int]] = {}
        self.copied = False
        try:
            lines = self.path.read_text(encoding="utf-8", errors="surrogateescape").split("\n")
        except FileNotFoundError:
            self.names = dict.fromkeys(earlier(folder), "")
        else:
            self._parse([line.split("\t") for line in lines if line])
        # The records before this one left these two out.
        if self.names.get("images_orig") == "" and (folder / "images_orig").exists():
            self.names.setdefault("images", "")
        if marked_masks(folder):
            self.names.setdefault("masks", "")
        # Nor did they name what the trainer wrote.
        config = self.state("config.yml") is None and (folder / "config.yml").exists()
        if config and (folder / RUN_FILE).exists():
            self.names |= dict.fromkeys(trained_files(folder), "")

    def _parse(self, lines: list[list[str]]) -> None:
        written = 0
        for line in lines:
            if len(line) == 3 and line[0] == ".":
                written = int(line[2])
            elif len(line) == 3:
                self.files[json.loads(line[0])] = (int(line[1]), int(line[2]))
            else:
                self.names[line[0]] = line[1] if len(line) > 1 else ""
        # In a copy that did not keep the times only the sizes can tell.
        self.copied = self.path.stat().st_mtime_ns != written
        if self.copied:
            for file, (size, _) in self.files.items():
                now = self.stamp(file)
                if now and now[0] == size:
                    self.files[file] = now

    def save(self) -> None:
        now = time.time_ns()
        lines = [f".\t0\t{now}"]
        lines += [f"{name}\t{state}" if state else name for name, state in self.names.items()]
        for file, (size, changed) in self.files.items():
            lines.append(f"{json.dumps(file, ensure_ascii=False)}\t{size}\t{changed}")
        part = self.path.with_name(f"{MADE_FILE}.part")
        part.write_text("\n".join(lines) + "\n", encoding="utf-8", errors="surrogateescape")
        os.utime(part, ns=(now, now))
        part.replace(self.path)

    def stamp(self, file: str) -> tuple[int, int] | None:
        try:
            found = (self.folder / file).lstat()
        except OSError:
            return None
        return found.st_size, found.st_mtime_ns

    def state(self, name: str) -> str | None:
        if name in self.names:
            return self.names[name]
        return next((s for n, s in self.names.items() if "*" in n and fnmatch(name, n)), None)

    def _linked(self, file: str) -> bool:
        """Whether FILE is a link to the photo of that name in the project folder itself."""
        path, photo = self.folder / file, self.folder / Path(file).name
        return path != photo and photo.is_file() and path.is_file() and photo.samefile(path)

    def theirs(self, name: str) -> list[str]:
        """What of NAME is the user's."""
        state = self.state(name)
        files = files_in(self.folder, name)
        if not files or state in ("", "open"):
            return []
        if state != "made":
            return [name]
        return [f for f in files if self.stamp(f) != self.files.get(f) and not self._linked(f)]

    def require(self, names: list[str]) -> None:
        """Stop if one of NAMES holds something of the user."""
        found = list(dict.fromkeys(file for name in names for file in self.theirs(name)))
        if found:
            more = f" and {len(found) - 5} more" if len(found) > 5 else ""
            stop(
                f"{self.folder} holds {', '.join(found[:5])}{more}, which this run would replace "
                "or remove. mini-mesh did not make it, or it was changed since. Move or rename "
                f"it; or add its name to {self.path}, then it goes to {KEPT}/."
            )

    def forget(self, name: str) -> None:
        self.names.pop(name, None)
        for file in [f for f in self.files if f == name or f.startswith(f"{name}/")]:
            del self.files[file]

    def claim(self, names: list[str]) -> None:
        """NAMES are about to be written."""
        self.require(names)
        for name in names:
            self.forget(name)
            self.names[name] = "open"
        self.save()

    def amend(self, name: str) -> None:
        """NAME is about to be made or changed in place; what is the user's stays so."""
        if self.state(name) == "made" and not self.theirs(name) or not there(self.folder / name):
            self.names[name] = "open"
            self.save()

    def discard(self, name: str) -> None:
        """Take NAME away: delete it if a record says mini-mesh made it, else move it to KEPT."""
        if there(self.folder / name):
            if files_in(self.folder, name) and (
                self.state(name) not in ("made", "open") or self.theirs(name)
            ):
                return self.keep(name)
            remove(self.folder / name)
        elif name not in self.names:
            return
        self.forget(name)
        self.save()

    def keep(self, name: str, kept_as: str = "") -> None:
        """Move NAME out of the way, to KEPT."""
        kept = free(self.kept / (kept_as or name))
        move(self.folder / name, kept)
        print(f"[INFO]: {name} is now {kept}")
        self.forget(name)
        self.save()

    def keep_copy(self, name: str) -> None:
        kept = free(self.kept / name)
        kept.parent.mkdir(parents=True, exist_ok=True)
        import shutil

        shutil.copy2(self.folder / name, kept, follow_symlinks=False)
        # export.sh reads the names that `export-paint` prints.
        print(f"[INFO]: {kept} is a copy of {name}, which this run may replace", file=sys.stderr)

    def move(self, source: str, target: str) -> None:
        """Rename SOURCE, which stays whose it is. The record knows both names in between."""
        if there(self.folder / target):
            return self.keep(source, target)
        state = self.state(source)
        self.forget(target)
        self.names[target] = "input" if state is None else state
        for file in [f for f in self.files if f == source or f.startswith(f"{source}/")]:
            self.files[target + file.removeprefix(source)] = self.files[file]
        self.save()
        move(self.folder / source, self.folder / target)
        self.forget(source)
        self.save()

    def killed(self) -> None:
        """The run that left names open cannot say anymore which files it wrote: the user may have
        added or changed some since."""
        for name in [n for n, state in self.names.items() if state == "open"]:
            self.forget(name)
            for file in present(self.folder, [name]):
                self.names.setdefault(file, "")
        self.save()

    def settle(self) -> None:
        """Note the files under the open names, and forget what is not there."""
        for name, state in list(self.names.items()):
            found = present(self.folder, [name])
            if state == "open" or not found:
                self.forget(name)
            if state == "open":
                for made in (n for n in found if n not in self.names):
                    self.names[made] = "made"
                    for file in files_in(self.folder, made):
                        self.files[file] = self.stamp(file) or (0, 0)
        self.save()


# ---- the dataset ----


def marked_masks(folder: Path) -> bool:
    """masks/.mini-mesh marks masks the pipeline made: the method, then "done" once all exist."""
    marker = folder / "masks" / ".mini-mesh"
    try:
        done = "done" in marker.read_text(encoding="utf-8").splitlines()
    except OSError:
        return False
    made = marker.stat().st_mtime_ns
    return not done or all(p.lstat().st_mtime_ns <= made for p in marker.parent.rglob("*"))


def earlier(folder: Path) -> list[str]:
    """What an earlier release made in FOLDER, which has no record: the names it used, told apart
    from the user's by the layout it left."""
    if (folder / "config.yml").exists() and not (folder / "transforms.json").exists():
        return training_files(folder)
    sfm = ["sparse", "database.db", "colmap", "hloc"]
    images = folder / "images"
    originals = (folder / "images_orig").exists() and (folder / "sparse").exists()
    if (folder / "transforms.json").exists():
        if not originals and not (folder / PROCESS_FILE).exists():
            return []  # the user brought it
        names = ["images", "images_orig", *scaled(3), *sfm, *PROCESSED]
        if all((folder / n).is_dir() for n in ("images_distorted", "sparse_distorted")):
            names += UNDISTORTED
        return names
    if originals and all(Path(f).name.startswith("frame_") for f in files_in(images)):
        return ["images", "images_orig", *scaled(3), *sfm, "sparse_pc.ply"]  # stopped processing
    if (folder / "sparse").is_dir() and (
        (folder / "database.db").exists() or not files_in(folder, "sparse")
    ):
        return ["images_exif", *sfm]  # stopped in SfM or after it
    return []


def scaled(downscales: int) -> list[str]:
    """The folders processing removes and fills, images_1 for its work included."""
    return [f"images_{2**i}" for i in range(downscales + 1)]


def replaced(folder: Path, stages: list[str], downscales: int) -> list[str]:
    """What STAGES replace or remove in FOLDER."""
    names = []
    originals, distorted = (there(folder / n) for n in ("images_orig", "images_distorted"))
    if "video" in stages:
        names += ["images", "images_orig", "images_distorted", "sparse_distorted"]
    if "restore" in stages:
        names += ["images"] if originals or distorted else []
        names += ["images_orig"] if distorted else []
        names += ["sparse_distorted"]
    if "sfm" in stages:
        names += [*SFM, "images_exif"]
    if "undistort" in stages and "restore" not in stages:
        names += UNDISTORTED
    if "process" in stages:
        names += [*scaled(downscales), *PROCESSED, "images_exif"]
        names += ["images"] if originals else []
    if "priors" in stages:
        names += ["dense-points-roma"]
    return list(dict.fromkeys(names))


def mine(folder: Path, name: str) -> bool:
    """Whether mini-mesh made FOLDER/NAME, and nobody changed it since."""
    made = Made(folder)
    # Masks that undistort.sh redrew from the user's are still the user's.
    redrawn = made.state(f"{name}_distorted") == "input"
    return not (redrawn or made.state(name) is None or made.theirs(name))


def check(folder: Path, stages: list[str], downscales: int) -> None:
    made = Made(folder)
    # Originals under these names are moved back, whoever took them: but not a folder of the user.
    if {"video", "restore", "process"} & set(stages):
        made.require([n for n in ("images_orig", *UNDISTORTED) if made.state(n) is None])
    made.require(replaced(folder, stages, downscales))


def restore(made: Made) -> None:
    """The photos and masks as they were before undistortion and processing."""
    folder = made.folder
    if there(folder / "images_distorted"):
        made.discard("images")
        made.discard("images_orig")
        made.move("images_distorted", "images")
    elif there(folder / "images_orig"):
        made.discard("images")
        made.move("images_orig", "images")
    if made.state("images") == "input":
        made.forget("images")
    if there(folder / "masks_distorted"):
        made.discard("masks")
        made.move("masks_distorted", "masks")
        made.forget("masks")
    made.discard("sparse_distorted")


def clear(folder: Path, stage: str, fresh: bool, back: bool, downscales: int) -> None:
    """Make room for the outputs of STAGE and claim them. FRESH drops SfM's matches too, BACK
    brings the original photos back."""
    made = Made(folder)
    if stage == "video":
        made.require(replaced(folder, ["video"], 0))
        restore(made)
        made.discard("images")
        made.claim(["images"])
    elif stage == "sfm":
        made.require(replaced(folder, ["sfm", "restore"] if back else ["sfm"], 0))
        for name in SFM if fresh else SFM[:1]:
            made.discard(name)
        if back:
            restore(made)
        made.amend("images")  # upright.py turns photos
        made.claim([*SFM, "images_exif"])
    else:
        made.require(replaced(folder, ["process"], downscales))
        names = [*scaled(downscales), *PROCESSED]
        for name in names:
            made.discard(name)
        if there(folder / "images_orig"):
            made.discard("images")
        elif there(folder / "images"):
            made.move("images", "images_orig")
        made.amend("images_orig")
        made.claim(["images", "images_exif", *names])
        # Until processing writes its own, the photos stay reachable as images/: after a stop the
        # same command has to find its input.
        (folder / "images").mkdir()
        for photo in (folder / "images_orig").glob("*"):
            with suppress(OSError):
                os.link(photo, folder / "images" / photo.name)


def undistorted(folder: Path, work: Path) -> None:
    """Put the pinhole frames, masks and model in WORK in place and keep the originals. sparse/ goes
    first and comes last: without it SfM counts as unfinished, and `restore` undoes the rest."""
    made = Made(folder)
    made.require(UNDISTORTED)
    masks = (work / "masks").is_dir()
    names = ["sparse", "images", *(["masks"] if masks else [])]
    for name in names:
        made.move(name, f"{name}_distorted")
    for name in reversed(names):
        made.claim([name])
        move(work / name, folder / name)
    made.settle()


def begin(path: Path, stage: str, stale: bool, fields: dict) -> None:
    """Note that STAGE has begun. STALE: the processed data no longer fits, whatever follows."""
    old = load(path)
    if stale or stage == "process":
        # A training without a record of its data was made from what is there now.
        for run in path.parent.glob("train/*/*/run"):
            for folder in [run, *(s for s in slots(run) if waits(s, run))]:
                record = load(folder / RUN_FILE)
                if (folder / "config.yml").exists() and not record.get("data"):
                    write(folder / RUN_FILE, record | {"data": old.get("id") or "earlier"})
        old["done"] = False
    if stage != "process":
        old[f"{stage}_done"] = False
    write(path, old | fields)


def same_data(run: Path, folder: Path) -> None:
    """Stop if FOLDER does not hold the data that RUN was trained on, processed to the end."""
    data, trained = load(folder / PROCESS_FILE), load(run / RUN_FILE).get("data")
    if data.get("done") is False:
        stop(f"The data in {folder} is not processed to the end; run it without process --skip")
    if trained and data and trained != data.get("id"):
        stop(
            f"The data in {folder} was processed again since {run} was trained. Add train "
            "--overwrite to train it anew, or train --name <new name> to train next to it."
        )


# ---- trainings ----


def trained_files(run: Path) -> list[str]:
    return present(run, TRAINED)


def training_files(run: Path) -> list[str]:
    """The files in RUN that have the name of something a training or its export writes."""
    exports = [p.name for p in run.iterdir() if known_export(p.name)] if run.is_dir() else []
    return trained_files(run) + exports


def steps(run: Path) -> list[int]:
    """The steps whose checkpoint is complete: it is a zip archive, whose directory comes last."""
    import zipfile

    found = ((re.fullmatch(r"step-(\d+)\.ckpt", p.name), p) for p in run.glob("*_models/*"))
    return sorted(int(match[1]) for match, path in found if match and zipfile.is_zipfile(path))


def made_from(run: Path) -> str:
    """What tells the latest complete checkpoint of RUN from any other: its step and time."""
    found = steps(run)
    if not found:
        return ""
    path = next(run.glob(f"*_models/step-{found[-1]:09d}.ckpt"))
    return f"{found[-1]} {path.stat().st_mtime_ns}"


def record_of(run: Path) -> dict:
    """The record of the training in RUN, with the step count of its config.yml if it has none. What
    a resume was asked for counts once it has saved a checkpoint."""
    record = load(run / RUN_FILE)
    resumed = record.pop("resumed", None)
    if resumed and resumed.pop("from") == made_from(run):
        return record
    if resumed:
        resumed.pop("files", None)
    try:
        config = (run / "config.yml").read_text(encoding="utf-8")
    except OSError:
        config = ""
    found = re.search(r"^ *max_num_iterations: (\d+)", config, re.MULTILINE)
    length = int(found[1]) if found else None
    # `length` is what the trainer was given, `steps` what the command asked for.
    return {"steps": length} | record | (resumed or {}) | {"length": length}


def finished(run: Path) -> bool:
    """Training ran to its end: the trainer said so, or saved the checkpoint of the last step, which
    comes last. Without any checkpoint (deleted after the export), an exported mesh or splat counts
    instead."""
    if not (run / "config.yml").exists():
        return False
    if load(run / RUN_FILE).get("ended") == made_from(run):
        return True
    found, length = steps(run), record_of(run)["length"]
    if found:
        return not length or found[-1] >= length - 1
    return exported_any(run)


def exported_any(run: Path) -> bool:
    names = present(run, list(Made(run).names))
    return any(known_export(n) and n.endswith((".glb", ".ply", ".obj")) for n in names)


def usable(run: Path) -> bool:
    return bool(steps(run)) or finished(run) or exported_any(run)


# Set-aside trainings wait in <run>.previous, <run>.previous/previous_training and so on, the latest
# one innermost. The record of each says where it belongs, so a folder that only has the name is the
# user's. A training moves file by file, and only the files its record names: one that says it
# belongs elsewhere is still on its way there, and settle_training moves the rest.


def slot(run: Path) -> Path:
    return run.with_name(f"{run.name}.previous")


def place(folder: Path, run: Path) -> str:
    return str(folder.relative_to(run.parent))


def slots(run: Path) -> list[Path]:
    """The folders where trainings of RUN may wait, the latest one last."""
    found, folder = [], slot(run)
    while folder.is_dir():
        found.append(folder)
        folder /= NESTED
    return found


def waits(folder: Path, run: Path) -> bool:
    return load(folder / RUN_FILE).get("place") == place(folder, run)


def free_slot(run: Path) -> Path:
    folder = slot(run)
    while waits(folder, run):
        folder /= NESTED
    return folder


def tidy(folder: Path) -> None:
    """Remove the folders that a training or an export left empty, FOLDER included."""
    for name in RECORDS:
        (folder / f"{name}.part").unlink(missing_ok=True)
    for name in (*MODELS, "wandb", BACKUP, ASIDE, "."):
        with suppress(OSError):
            os.rmdir(folder / name)


def carry(source: Path, target: Path, run: Path) -> None:
    """Move the training in SOURCE to TARGET, and nothing else that is in SOURCE."""
    made = Made(source)
    made.kept = run / KEPT
    if made.names:
        made.save()
    write(source / RUN_FILE, load(source / RUN_FILE) | {"place": place(target, run)})
    for name in present(source, list(made.names)):
        if there(target / name):
            made.keep(name)
        else:
            move(source / name, target / name)
    target.mkdir(parents=True, exist_ok=True)
    for name in present(source, RECORDS):
        (source / name).replace(target / name)
    if target == run:
        record = load(run / RUN_FILE)
        del record["place"]
        write(run / RUN_FILE, record)
    tidy(source)


def drop(folder: Path, run: Path) -> None:
    """Delete the training in FOLDER, and nothing else that is there. What only its name tells, or
    was changed since, goes to RUN's mini_mesh_kept/."""
    if not folder.is_dir():
        return
    made = Made(folder)
    made.kept = run / KEPT
    if made.names:
        made.save()
    write(folder / RUN_FILE, load(folder / RUN_FILE) | {"dropping": True})
    for name in present(folder, list(made.names)):
        made.discard(name)
    for name in RECORDS:
        (folder / name).unlink(missing_ok=True)
    tidy(folder)


def settle_training(run: Path, late: bool) -> None:
    """Bring back the training that was set aside if the new one has saved no checkpoint; delete it
    once the new one makes up for it: at its end, or, if the waiting one was cut off and has no
    export, at its first checkpoint."""
    for folder in [run, *slots(run)]:
        record = load(folder / RUN_FILE)
        if record.get("dropping"):
            drop(folder, run)
        elif folder == run and record.get("place", run.name) != run.name:
            carry(run, run.parent / record["place"], run)
        elif folder != run and record.get("place") == run.name:
            carry(folder, run, run)
    settle_resume(run, late)
    settle_exports(run, late)
    for folder in reversed(slots(run)):
        if not waits(folder, run):
            tidy(folder)  # killed right after its training had moved
        elif not usable(run):
            drop(run, run)
            carry(folder, run, run)
            print(f"[INFO]: No new checkpoint was saved; the earlier training stays in {run}")
        elif finished(run) or (steps(run) and not finished(folder) and not exported_any(folder)):
            drop(folder, run)
    if (run / RUN_FILE).exists() and not (run / "config.yml").exists() and not usable(run):
        drop(run, run)


def settle_resume(run: Path, late: bool) -> None:
    """A resume counts from its first checkpoint on. Without one, the configuration that the trainer
    wrote before it loaded the old one goes."""
    record = load(run / RUN_FILE)
    if not (resumed := record.pop("resumed", None)):
        return
    if resumed["from"] != made_from(run):
        record = record_of(run)
        del record["length"]
    else:
        for name, text in resumed.get("files", {}).items():
            # After a kill it may as well be the user's.
            if late and there(run / name) and (run / name).read_text(encoding="utf-8") != text:
                Made(run).keep_copy(name)
            (run / name).write_text(text, encoding="utf-8")
    write(run / RUN_FILE, record)


def start(run: Path, resume: bool, fields: dict, args: list[str]) -> None:
    """Note what the training that starts now is made from. Its trainer replaces what a training
    before it wrote in RUN; of the files that the user changed, a copy stays."""
    run.mkdir(parents=True, exist_ok=True)
    adopt_exports(run)
    record = fields | {"train_args": args}
    if resume:
        files = {n: (run / n).read_text(encoding="utf-8") for n in present(run, CONFIGS)}
        record = record_of(run) | {"resumed": {"from": made_from(run), "files": files, **record}}
    made = Made(run)
    for name in trained_files(run):
        if made.state(name) != "":
            for file in made.theirs(name):
                made.keep_copy(file)
            made.forget(name)
    for name in TRAINED:
        made.names.setdefault(name, "open")
    made.save()
    write(run / RUN_FILE, record)


# How long a resume trains, from where, and what it reports is for its own command to say.
NOT_RESUMED = re.compile(r"--(live-.*|(trainer\.)?(max-num-iterations|load-.*))")


def resume_args(run: Path, args: list[str]) -> dict[str, list[str]]:
    """The options that the training in RUN was given and ARGS does not name."""
    given, asked = options(record_of(run).get("train_args", [])), options(args)
    return {n: v for n, v in given.items() if n not in asked and not NOT_RESUMED.fullmatch(n)}


def options(args: list[str]) -> dict[str, list[str]]:
    """`--a 1 2 --b=3 --c` as {"--a": ["1", "2"], "--b": ["3"], "--c": []}."""
    parsed: dict[str, list[str]] = {}
    name = ""
    for arg in args:
        if arg.startswith("--"):
            name, separator, value = arg.partition("=")
            name = name.replace("_", "-")
            parsed[name] = [value] if separator else []
        else:
            parsed.setdefault(name, []).append(arg)
    return parsed


def flatten(parsed: dict[str, list[str]]) -> list[str]:
    return [word for name, values in parsed.items() for word in ([name] if name else []) + values]


def preset_name(preset: str) -> str:
    return Path(preset).stem if preset else ""


def compare(run: Path, preset: str, model: str, steps: str, args: list[str]) -> list[str]:
    """How what the command asks for differs from the training in RUN. What it does not name is
    not compared."""
    record = record_of(run)
    known = "train_args" in record
    differences = []
    for label, asked, made in (
        ("preset", preset_name(preset), record.get("preset")),
        ("model", model, record.get("model")),
        ("steps", steps, record.get("steps")),
    ):
        if asked and (known or made) and str(made or "none") != asked:
            differences.append(f"{label} {made or 'none'}, not {asked}")
    if known:
        made_args = {"--normal-prior": ["none"]} | options(record["train_args"])
        for name, values in options(args).items():
            # --live-* only say what the app reports while the training runs.
            if not name.startswith("--live-") and made_args.get(name) != values:
                differences.append(f"not trained with {' '.join([name, *values])}")
    return differences


# ---- exports ----


def known_export(name: str) -> bool:
    sides = (name in side for side in EXPORTS.values())
    return name in EXPORTS or name == FINAL or bool(DERIVED.fullmatch(name)) or any(sides)


def group(run: Path, output: str) -> list[str]:
    """OUTPUT with what its command writes beside it and what is made from it."""
    names = [output, *EXPORTS.get(output, [])]
    present = sorted(p.name for p in run.iterdir() if DERIVED.fullmatch(p.name))
    if output in ("mesh.ply", "mesh_retopo.ply", "mesh.obj"):
        names += ["mesh_retopo.ply"] if output == "mesh.ply" else []
        names += [*TEXTURED, *present, FINAL]
    elif output.endswith(".glb"):
        names += [n for n in present if n.startswith(output.removesuffix("glb"))]
    return list(dict.fromkeys(names))


def source_of(name: str) -> str:
    """The mesh that the DERIVED mesh or picture NAME is made from."""
    stem = name.removesuffix(".sheet.jpg")
    return f"{stem if stem != name else name.removesuffix('.glb').rpartition('.')[0]}.glb"


def adopt_exports(run: Path) -> dict:
    """The record of the exports in RUN. Those made before there was one are of the checkpoint that
    is there; export_options.txt has their options."""
    exports = load(run / EXPORT_FILE)
    made = Made(run)
    now = made_from(run)
    if not exports:
        noted: dict[str, list[str]] = {}
        try:
            lines = (run / "export_options.txt").read_text(encoding="utf-8").splitlines()
        except OSError:
            lines = []
        for line in lines:
            name, _, option = line.partition(" ")
            noted.setdefault(name, []).extend(option.split())
        names = [n for n in made.names if known_export(n)]
        found = {n: {"from": now, "options": noted.get(n)} for n in names}
        exports = {"outputs": found}
        write(run / EXPORT_FILE, exports)
        made.save()
    elif made.copied:
        for entry in exports["outputs"].values():
            if entry["from"].split(" ")[0] == now.split(" ")[0]:
                entry["from"] = now
        write(run / EXPORT_FILE, exports)
        made.save()
    return exports


def waiting_exports(made: Made) -> list[str]:
    """The exports that wait until the one that replaces them is complete."""
    names = [n.removeprefix(f"{ASIDE}/") for n in made.names if n.startswith(f"{ASIDE}/")]
    return [n for n in names if there(made.folder / ASIDE / n)]


def settle_exports(run: Path, late: bool = False) -> None:
    """Undo an export that did not get to its end, else retire what the last one replaced. LATE: its
    run was killed, and this is the next one."""
    if not (run / MADE_FILE).exists():
        return
    exports, made = load(run / EXPORT_FILE), Made(run)
    if late:
        made.killed()
    if exports.get("making"):
        # Until all that it replaces waits, the names it writes still hold the earlier export; and
        # one that is there as "made" came back before this was cut off.
        for name in exports["writes"]:
            if made.names.get(name) in ("open", ""):
                made.discard(name)
        for name in waiting_exports(made):
            made.move(f"{ASIDE}/{name}", name)
        exports["making"] = None
        write(run / EXPORT_FILE, exports)
    else:
        for name in waiting_exports(made):
            retire(made, f"{ASIDE}/{name}", name)
    with suppress(OSError):
        (run / ASIDE).rmdir()
    made.settle()


def retire(made: Made, name: str, final: str) -> None:
    """Move NAME to previous_export/ in place of the one from before."""
    backup = f"{BACKUP}/{final}"
    if made.state(name) == "":
        return made.keep(name, final)
    if not made.theirs(backup):
        made.discard(backup)
    made.move(name, backup)


def begin_export(run: Path, output: str) -> None:
    exports, made, names = load(run / EXPORT_FILE), Made(run), group(run, output)
    made.require(names)
    write(run / EXPORT_FILE, exports | {"making": output, "writes": []})
    for name in present(run, names):
        made.move(name, f"{ASIDE}/{name}")
    made.claim(names)
    write(run / EXPORT_FILE, exports | {"making": output, "writes": names})


def end_export(run: Path, output: str, args: list[str]) -> bool:
    if not files_in(run, output):
        settle_exports(run)
        return False
    exports = load(run / EXPORT_FILE)
    for name in group(run, output) + waiting_exports(Made(run)):
        exports["outputs"].pop(name, None)
    now = made_from(run)
    exports["outputs"][output] = {"from": now, "options": args}
    if output == "poisson_mesh.ply" and (run / "point_cloud.ply").exists():
        exports["outputs"]["point_cloud.ply"] = {"from": now, "options": None}
    exports["making"] = None
    write(run / EXPORT_FILE, exports)
    settle_exports(run)
    return True


def current(run: Path, entry: dict | None) -> bool:
    """Whether the export of ENTRY was made from the checkpoint that is there now. The user's own
    file has no entry, and without a checkpoint nothing newer can be made."""
    now = made_from(run)
    return not entry or not now or entry["from"] == now


def exported(run: Path, output: str, args: list[str]) -> list[str] | None:
    """None if OUTPUT has to be made, else the options in ARGS it was made without."""
    entry = load(run / EXPORT_FILE)["outputs"].get(output)
    if not files_in(run, output):
        return None
    if not current(run, entry):
        print(f"[INFO]: The training went on since {output} was exported", file=sys.stderr)
        return None
    if not entry or entry["options"] is None:
        return ["unrecorded"]
    old, new = options(entry["options"]), options(args)
    old.pop("--data", None)
    new.pop("--data", None)

    def value(parsed: dict[str, list[str]], name: str) -> str:
        return " ".join(parsed[name]) or "set" if name in parsed else "default"

    every = sorted({*old, *new})
    return [
        f"{name} {value(old, name)} -> {value(new, name)}"
        for name in every
        if value(old, name) != value(new, name)
    ]


def retire_stale(run: Path) -> None:
    """Retire what was made from a mesh that has been replaced or removed since."""
    made = Made(run)
    if not (run / "mesh.glb").is_file():
        return
    names = [p.name for p in run.iterdir() if DERIVED.fullmatch(p.name) and p.name != "mesh.glb"]
    for name in sorted(names, key=len):
        source = run / source_of(name)
        newer = source.is_file() and source.stat().st_mtime_ns > (run / name).stat().st_mtime_ns
        if (newer or not source.is_file()) and not made.theirs(name):
            retire(made, name, name)


def paintable(run: Path) -> list[str]:
    """The meshes of mini-mesh, which matte.py may change together with their pictures."""
    made = Made(run)
    names = [
        p.name
        for p in sorted(run.glob("mesh*.glb"))
        if DERIVED.fullmatch(p.name)
        and not made.theirs(p.name)
        and not made.theirs(p.name.removesuffix(".glb") + ".sheet.jpg")
    ]
    for name in names:
        if made.state(name) == "":
            made.keep_copy(name)
        made.names[name] = "open"
    made.save()
    return names


def note_result(run: Path, output: str) -> None:
    """The model that the last export made. final_mesh.txt names a mesh for score_run.sh."""
    if output.endswith(".glb") and (run / output).is_file():
        Made(run).claim([FINAL])
        (run / FINAL).write_text(f"{output}\n", encoding="utf-8")
    write(run / EXPORT_FILE, load(run / EXPORT_FILE) | {"result": output})
    Made(run).settle()


def result(run: Path) -> str:
    """The path of the last export's model, if it is of the training as it is now."""
    exports = load(run / EXPORT_FILE)
    name = exports.get("result") or ""
    root = "mesh.obj" if DERIVED.fullmatch(name) else name.replace(".clean.ply", ".ply")
    there_now = name and (run / name).is_file()
    return str(run / name) if there_now and current(run, exports["outputs"].get(root)) else ""


# ---- the command line ----


def shell(**values: object) -> None:
    """Print VALUES as shell assignments."""
    import shlex

    for name, value in values.items():
        if isinstance(value, list):
            print(f"{name}=({shlex.join(map(str, value))})")
        else:
            text = str(value).lower() if isinstance(value, bool) else str(value or "")
            print(f"{name}={shlex.quote(text)}")


def read(path: Path) -> None:
    record = load(path)
    lists = ("mask_prompts", "user_process_args", "process_args", "sfm")
    texts = ("done", "sfm_done", "video_done", "mask", "camera_repair", "mask_repair", "enlarge")
    texts += ("preset",)
    shell(
        **{f"recorded_{name}": record.get(name) or [] for name in lists},
        **{f"recorded_{name}": record.get(name, "") for name in texts},
    )


def main(argv: list[str]) -> int:
    end = argv.index("--") if "--" in argv else len(argv)
    words, args = argv[:end], argv[end + 1 :]
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("command")
    parser.add_argument("path", type=Path)
    parser.add_argument("values", nargs="*")
    parser.add_argument("--data", type=Path)
    flags = ("--preset", "--model", "--steps", "--mask", "--camera-repair", "--mask-repair")
    for name in (*flags, "--enlarge"):
        parser.add_argument(name, default="")
    for name in ("--user", "--prompt"):
        parser.add_argument(name, action="append", default=[])
    for name in ("--stale", "--fresh", "--restore", "--resume", "--late"):
        parser.add_argument(name, action="store_true")
    parser.add_argument("--scales", type=int, default=3)
    given = parser.parse_args(words)
    path: Path = given.path
    # A stopped run.sh and its export.sh tidy up at the same time. The lock ends with the process.
    with suppress(OSError):
        fcntl.flock(os.open(path.absolute().parent, os.O_RDONLY), fcntl.LOCK_EX)
    first = given.values[0] if given.values else ""

    match given.command:
        case "read":
            read(path)
        case "check":
            check(path, given.values, given.scales)
        case "begin":
            fields: dict = {"sfm": args} if first == "sfm" else {}
            if first == "process":
                fields = {
                    "mask": given.mask,
                    "mask_prompts": given.prompt,
                    "camera_repair": given.camera_repair,
                    "mask_repair": given.mask_repair,
                    "enlarge": given.enlarge,
                    "preset": preset_name(given.preset),
                    "user_process_args": given.user,
                    "process_args": args,
                }
            begin(path, first, given.stale, fields)
        case "clear":
            clear(path, first, given.fresh, given.restore, given.scales)
        case "end":
            import uuid

            ended = {"done": True, "id": uuid.uuid4().hex}
            Made(path.parent).settle()
            write(path, load(path) | (ended if first == "process" else {f"{first}_done": True}))
        case "amend":
            for name in given.values:
                Made(path).amend(name)
        case "discard":
            Made(path).discard(first)
        case "fresh":
            made = Made(path)
            made.require([first])
            made.discard(first)
            made.claim([first])
        case "release":
            made = Made(path)
            made.forget(first)
            made.save()
        case "mine":
            return int(not mine(path, first))
        case "undistorted":
            undistorted(path, Path(first))
        case "settle":
            if (path / MADE_FILE).exists():
                Made(path).settle()
        case "killed":
            if (path / MADE_FILE).exists():
                Made(path).killed()
        case "settle-training":
            settle_training(path, given.late)
        case "training":
            shell(
                run_exists=(path / "config.yml").exists(),
                run_finished=finished(path),
                slot_taken=free_slot(path).is_file() or bool(training_files(free_slot(path))),
                last_step=str(steps(path)[-1]) if steps(path) else "",
            )
        case "training-check":
            made = Made(path)
            made.require([n for n in training_files(path) if made.state(n) is None])
        case "resume-args":
            extra = resume_args(path, args)
            shell(
                resumed_normal_prior=extra.pop("--normal-prior", [""])[0],
                resumed_dense_points=extra.pop("--dense-points", [""])[0],
                resumed_args=flatten(extra),
            )
        case "aside":
            if Made(path).names:
                carry(path, free_slot(path), path)
        case "ended":
            if (path / RUN_FILE).exists():
                write(path / RUN_FILE, load(path / RUN_FILE) | {"ended": made_from(path)})
        case "start":
            fields = {
                "preset": preset_name(given.preset) or None,
                "model": given.model,
                "steps": int(given.steps) if given.steps else None,
                "data": load(given.data).get("id"),
            }
            start(path, given.resume, fields, args)
        case "compare":
            differences = compare(path, given.preset, given.model, given.steps, args)
            print("; ".join(differences))
            return 3 if differences else 0
        case "same-data":
            same_data(path, Path(first))
        case "export-check":
            if path.is_dir():
                Made(path).require([p.name for p in path.iterdir() if known_export(p.name)])
        case "export-open":
            if path.is_dir():
                settle_exports(path, given.late)
                adopt_exports(path)
        case "exported":
            changes = exported(path, first, args)
            if changes is None:
                return 1
            print(*changes, sep="\n", end="\n" if changes else "")
        case "export-begin":
            begin_export(path, first)
        case "export-end":
            return 0 if end_export(path, first, args) else 3
        case "export-discard":
            made = Made(path)
            names = [name for name in group(path, first) if there(path / name)]
            made.require(names)
            for name in names:
                retire(made, name, name)
        case "export-stale":
            retire_stale(path)
        case "export-paint":
            print(*paintable(path), sep="\n")
        case "export-result":
            if first:
                note_result(path, first)
            else:
                print(result(path))
        case _:
            parser.error(f"no command {given.command}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
