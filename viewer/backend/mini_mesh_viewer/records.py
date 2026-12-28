"""What the pipeline made, and from what: scripts/run_record.py of the checkout, which alone knows
its records. The app only reads them."""

from __future__ import annotations

import importlib.util
from functools import cache
from pathlib import Path
from types import ModuleType


@cache
def of(repo: Path) -> ModuleType:
    """The module scripts/run_record.py of REPO, which needs the standard library only."""
    spec = importlib.util.spec_from_file_location("run_record", repo / "scripts" / "run_record.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def outdated(repo: Path, run: Path, name: str) -> bool:
    """Whether the export NAME in the training folder RUN was made from another checkpoint than the
    one there now. A file without a record, as earlier releases left them, counts as current."""
    record = of(repo)
    outputs = record.load(run / record.EXPORT_FILE).get("outputs", {})
    if record.DERIVED.fullmatch(name):
        output = "mesh.obj"
    else:  # NAME itself, or what its command writes beside an export
        beside = (o for o, sides in record.EXPORTS.items() if name in sides and o in outputs)
        output = name if name in outputs else next(beside, name)
    return not record.current(run, outputs.get(output))


def outdated_copy(repo: Path, run: Path, name: str, copy: Path) -> bool:
    """The same for COPY, the export NAME as a run of the app kept it. Once another file has taken
    its place in RUN, only the times tell whether the training went on after it was made."""
    record, there = of(repo), run / name
    if there.is_file() and there.stat().st_size == copy.stat().st_size:
        return outdated(repo, run, name)
    trained = record.made_from(run)
    return bool(trained) and int(trained.split()[1]) > copy.stat().st_mtime_ns
