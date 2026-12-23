"""Which files the viewer may read: the one check for every path a dataset can influence.

A dataset may come from anywhere, so a link in it, or a path in one of its files, may point
anywhere. Reading such a file, converting it or copying it would show it to the browser. The
directories that are allowed come from the command line, never from a file. Standard library only:
the scripts use it in environments of their own.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path


# The folder in a root that removed scans are moved into. Nothing in it is listed.
REMOVED = ".removed"


class Outside(ValueError):
    """A path that leads out of the directories the viewer may read."""


def inside(path: Path, roots: Iterable[Path]) -> bool:
    """Whether PATH, symlinks resolved, lies in one of the (resolved) ROOTS."""
    real = path.resolve()
    return any(real.is_relative_to(root) for root in roots)


def allowed(path: Path, roots: Iterable[Path] | None, name: str | None = None) -> Path:
    """PATH with its symlinks resolved, if it lies in one of the (resolved) ROOTS; else Outside,
    which calls it NAME. None allows every path: the user named the files."""
    if roots is not None and not inside(path, roots):
        raise Outside(
            f"{name or path.name} lies outside the configured roots; "
            f"to see it, add --root {path.resolve().parent}"
        )
    return path.resolve()
