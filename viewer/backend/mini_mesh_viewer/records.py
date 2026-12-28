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
