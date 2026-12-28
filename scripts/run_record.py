#!/usr/bin/env python3
"""What run.sh made each stage from, so a later command does not take an old result for a new one.

<dataset>/mini_mesh_process.json: how the data was processed, whether that finished, and an id.
<run folder>/mini_mesh_run.json: the preset, model, steps and train arguments of a training, and
the id of the data it was trained on.

    run_record.py guard DIR --touch=NAME... --make=NAME...   before anything is deleted or made
    run_record.py prune DIR                          forget what is no longer there
    run_record.py steps CHECKPOINT_DIR               the steps of its complete checkpoints
    run_record.py made-from RUN_DIR                  the checkpoint an export is made from
    run_record.py start RUN_DIR --data FILE          a training starts on the data of FILE
    run_record.py stale FILE                         the data is about to be remade
    run_record.py process FILE MASK [PROMPT...] [--camera-repair=A] [--mask-repair=A] [--preset=P]
                  [--user=ARG...] [--sfm-ran [--sfm=ARG...]] -- [PROCESS_ARG...]
    run_record.py done FILE                          data processing finished
    run_record.py show FILE KEY
    run_record.py compare RUN_DIR --preset P --model M --steps N -- [TRAIN_ARG...]
    run_record.py save RUN_DIR --preset P --model M --steps N --data FILE [--resume] -- [ARG...]

Empty option values are ignored by compare: only what the command asks for is compared.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import uuid
import zipfile
from fnmatch import fnmatch
from pathlib import Path

RUN_FILE = "mini_mesh_run.json"
# The names in a dataset folder that mini-mesh made, one per line, globs for the numbered ones.
MADE_FILE = "mini_mesh_made.txt"
# What earlier releases, which kept no record, made next to their transforms.json.
UNRECORDED = [
    *("images", "images_orig", "images_unrepaired", "images_2", "images_4", "images_8"),
    *("sparse", "database.db", "colmap", "hloc", "sparse_pc.ply", "prep.html"),
    *("transforms.json", "transforms.all.json", "camera_check.json", "camera_check.jpg"),
    *("normals-*", "dense-points-*"),
]


def made(folder: Path) -> list[str]:
    try:
        return (folder / MADE_FILE).read_text(encoding="utf-8").splitlines()
    except OSError:
        # The process record, or the layout processing leaves, tells its transforms.json apart
        # from one the user brought.
        processed = (folder / "mini_mesh_process.json").exists() or all(
            (folder / n).exists() for n in ("images_orig", "sparse")
        )
        if not processed or not (folder / "transforms.json").exists():
            return []
        names = [*UNRECORDED]
        if (folder / "images_distorted").is_dir() and (folder / "sparse_distorted").is_dir():
            names += ["images_distorted", "sparse_distorted", "masks_distorted"]
        return names


def owns(folder: Path, names: list[str], name: str) -> bool:
    # Processing moves the input images/ to images_orig/ and writes its own.
    if name == "images" and "images_orig" in names and (folder / "images_orig").exists():
        return True
    return any(fnmatch(name, pattern) for pattern in names)


def guard(folder: Path, touch: list[str], make: list[str]) -> list[str]:
    """What exists of TOUCH without a record that mini-mesh made it. With none of those, the record
    takes what of MAKE is not there yet, before it is made, so that a killed run leaves it known."""
    names = made(folder)
    theirs = [
        path.name
        for pattern in touch
        for path in sorted(folder.glob(pattern))
        if not owns(folder, names, path.name)
    ]
    if not theirs:
        new = [p for p in make if p not in names and not any(folder.glob(p))]
        write_names(folder, names + new)
    return list(dict.fromkeys(theirs))


def write_names(folder: Path, names: list[str]) -> None:
    part = folder / f"{MADE_FILE}.part"
    part.write_text("".join(f"{name}\n" for name in names), encoding="utf-8")
    part.replace(folder / MADE_FILE)


def steps(checkpoints: Path) -> list[int]:
    """The steps whose checkpoint is complete: it is a zip archive, whose directory comes last."""
    found = ((re.fullmatch(r"step-(\d+)\.ckpt", p.name), p) for p in checkpoints.glob("*"))
    return sorted(int(match[1]) for match, path in found if match and zipfile.is_zipfile(path))


def made_from(run_dir: Path) -> str:
    """What tells the latest complete checkpoint of RUN_DIR from any other: its step and time."""
    for folder in ("sdfstudio_models", "nerfstudio_models"):
        if found := steps(run_dir / folder):
            path = run_dir / folder / f"step-{found[-1]:09d}.ckpt"
            return f"{found[-1]} {int(path.stat().st_mtime)}"
    return ""


def load(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def write(path: Path, record: dict) -> None:
    part = path.with_name(path.name + ".part")
    part.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    part.replace(path)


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


def recorded_run(run_dir: Path) -> dict:
    """The record of the training in RUN_DIR, or what its config.yml tells for a run without one."""
    record = load(run_dir / RUN_FILE)
    if record:
        return record
    try:
        config = (run_dir / "config.yml").read_text(encoding="utf-8")
    except OSError:
        return {}
    steps = re.search(r"^ *max_num_iterations: (\d+)", config, re.MULTILINE)
    return {"steps": int(steps[1])} if steps else {}


def compare(run_dir: Path, preset: str, model: str, steps: str, args: list[str]) -> list[str]:
    """How what the command asks for differs from the training in RUN_DIR."""
    record = recorded_run(run_dir)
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
        made_args = options(record["train_args"])
        for name, values in options(args).items():
            if made_args.get(name) != values:
                differences.append(f"not trained with {' '.join([name, *values])}")
    return differences


def main(argv: list[str]) -> int:
    end = argv.index("--") if "--" in argv else len(argv)
    words, args = argv[:end], argv[end + 1 :]
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = "guard prune steps made-from start stale process done show compare save".split()
    parser.add_argument("command", choices=commands)
    parser.add_argument("path", type=Path)
    parser.add_argument("values", nargs="*")
    parser.add_argument("--preset", default="")
    parser.add_argument("--model", default="")
    parser.add_argument("--steps", default="")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--camera-repair")
    parser.add_argument("--mask-repair")
    parser.add_argument("--sfm-ran", action="store_true")
    for name in ("--user", "--sfm", "--touch", "--make"):
        parser.add_argument(name, action="append", default=[])
    given = parser.parse_args(words)
    path: Path = given.path

    if given.command == "guard":
        theirs = guard(path, given.touch, given.make)
        if theirs:
            print(
                f"[ERROR]: {path} holds {', '.join(theirs)}, which this run would replace or "
                "remove and mini-mesh has no record of making. Move it away; if an earlier "
                f"mini-mesh made it, add its name to {path / MADE_FILE}.",
                file=sys.stderr,
            )
            return 1
    elif given.command == "prune":
        if (path / MADE_FILE).is_file():
            write_names(path, [p for p in made(path) if any(path.glob(p))])
    elif given.command == "steps":
        print(*steps(path), sep="\n")
    elif given.command == "made-from":
        print(made_from(path))
    elif given.command == "start":
        path.mkdir(parents=True, exist_ok=True)
        data = load(given.data).get("id") if given.data else None
        write(path / RUN_FILE, load(path / RUN_FILE) | {"data": data})
    elif given.command == "stale":
        write(path, load(path) | {"done": False})
    elif given.command == "process":
        mask, *prompts = given.values
        old = load(path)
        write(
            path,
            {
                "done": False,
                "mask": mask,
                "mask_prompts": prompts,
                "camera_repair": given.camera_repair,
                "mask_repair": given.mask_repair,
                "preset": preset_name(given.preset),
                "user_process_args": given.user,
                "process_args": args,
                # A model that stays was made with the options recorded for it.
                "sfm": given.sfm if given.sfm_ran else old.get("sfm", []),
            },
        )
    elif given.command == "done":
        write(path, load(path) | {"done": True, "id": uuid.uuid4().hex})
    elif given.command == "show":
        value = load(path).get(given.values[0])
        if isinstance(value, bool):
            value = str(value).lower()
        for line in value if isinstance(value, list) else [] if value is None else [value]:
            print(line)
    elif given.command == "compare":
        differences = compare(path, given.preset, given.model, given.steps, args)
        print("; ".join(differences))
        return 3 if differences else 0
    else:
        old = load(path / RUN_FILE) if given.resume else {}
        train_args = options(old.get("train_args", [])) | options(args)
        record = {
            "preset": preset_name(given.preset) or None,
            "model": given.model,
            "steps": int(given.steps) if given.steps else None,
            "train_args": flatten(train_args),
            "data": load(given.data).get("id") if given.data else None,
        }
        write(path / RUN_FILE, record)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
