#!/usr/bin/env python3
"""What run.sh made each stage from, so a later command does not take an old result for a new one.

<dataset>/mini_mesh_process.json: how the data was processed, whether that finished, and an id.
<run folder>/mini_mesh_run.json: the preset, model, steps and train arguments of a training, and
the id of the data it was trained on.

    run_record.py stale FILE                         the data is about to be remade
    run_record.py process FILE MASK [PROMPT...] -- [PROCESS_ARG...]
    run_record.py done FILE                          data processing finished
    run_record.py show FILE done|mask|mask_prompts|process_args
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
from pathlib import Path

RUN_FILE = "mini_mesh_run.json"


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
    parser.add_argument("command", choices=["stale", "process", "done", "show", "compare", "save"])
    parser.add_argument("path", type=Path)
    parser.add_argument("values", nargs="*")
    parser.add_argument("--preset", default="")
    parser.add_argument("--model", default="")
    parser.add_argument("--steps", default="")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--resume", action="store_true")
    given = parser.parse_args(words)
    path: Path = given.path

    if given.command == "stale":
        write(path, load(path) | {"done": False})
    elif given.command == "process":
        mask, *prompts = given.values
        record = {"done": False, "mask": mask, "mask_prompts": prompts, "process_args": args}
        write(path, record)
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
