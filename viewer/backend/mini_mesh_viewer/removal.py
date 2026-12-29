"""Takes a scan out of the gallery: its folder moves to `.removed` in its root, and can move back.

The move is one rename, so it is whole or not at all. Nothing is copied, deleted or written over."""

from __future__ import annotations

import fcntl
import logging
import os
import secrets
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from itertools import count
from pathlib import Path

from . import runs
from .datasets import SKIPPED, Dataset, kind_of
from .paths import REMOVED
from .protocol import Removal
from .service import Problem, Service

log = logging.getLogger("mini_mesh_viewer")


def _refused(message: str) -> Problem:
    return Problem(409, "refused", message)


@dataclass(frozen=True)
class _Moved:
    dataset: Dataset
    target: Path  # where it lies now
    identity: tuple[int, int]  # device and inode, to know the folder again
    answer: Removal


def _identity(path: Path) -> tuple[int, int]:
    status = path.lstat()
    return status.st_dev, status.st_ino


def _rename(source: Path, target: Path) -> None:
    """Rename SOURCE to TARGET, where nothing may be: FileExistsError otherwise. A rename alone
    would replace an empty folder, so TARGET is taken first and only that is replaced."""
    folder = source.is_dir() and not source.is_symlink()
    if folder:
        target.mkdir()
    else:
        target.touch(exist_ok=False)
    try:
        os.rename(source, target)
    except OSError:
        with suppress(OSError):  # the reason of the failed rename counts
            if folder:
                target.rmdir()
            else:
                target.unlink()
        raise


def _move(source: Path, removed: Path) -> Path:
    """Move SOURCE into the folder REMOVED under its name, with a number if that is taken."""
    if source.is_symlink():
        # The link moves, not what it points at, so a relative one must still point there.
        after = removed / os.readlink(source)
        if not source.exists() or not after.exists() or not after.samefile(source):
            raise _refused("This scan is a link that would point nowhere after the move.")
    for number in count(1):
        target = removed / (source.name if number == 1 else f"{source.name}-{number}")
        try:
            _rename(source, target)
        except FileExistsError:
            continue
        return target
    raise AssertionError("unreachable")


@contextmanager
def _no_order(source: Path) -> Iterator[None]:
    """Hold off the paid steps of scripts/create.py in the project SOURCE, which take this lock."""
    if not (source / "create.json").is_file():
        yield
        return
    with (source / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise _refused(
                "A model or drawing is being ordered here. Try again when it is done."
            ) from None
        yield


class Removals:
    """What this process took out of the gallery, and can put back. Its methods block."""

    def __init__(self, service: Service) -> None:
        self.service = service
        self.moved: dict[str, _Moved] = {}

    def remove(self, id: str) -> Removal:
        service = self.service
        with service.moving:
            dataset = service.dataset(id)
            source, root = dataset.path, service.roots[dataset.root]
            self._check_place(dataset)
            removed = root / REMOVED
            # A lock on each side: no run starts, and no preview is begun, until the scan is gone.
            with runs.at_rest(source), service.library.lock, _no_order(source):
                if service.used[id]:
                    raise _refused(
                        "An export is being made from this scan. Try again when it is done."
                    )
                if service.library.building(id):
                    raise _refused(
                        "The masks of this scan are being checked. Try again when it is done."
                    )
                try:
                    removed.mkdir(exist_ok=True)
                    if removed.is_symlink():
                        raise _refused(
                            f"{root.name}/{REMOVED} is a link, so the scan was not moved."
                        )
                    target = _move(source, removed)
                except OSError as error:
                    reason = error.strerror or str(error)
                    raise _refused(f"The scan was not moved: {reason}.") from error
            service.forget(dataset)
            answer = Removal(
                removal=secrets.token_urlsafe(12),
                folder=f"{root.name}/{REMOVED}/{target.name}",
            )
            self.moved[answer.removal] = _Moved(dataset, target, _identity(target), answer)
        log.info("removed the scan %s to %s", source, target)
        return answer

    def undo(self, removal: str) -> Removal:
        with self.service.moving:
            moved = self.moved.get(removal)
            if moved is None:
                raise Problem(
                    404,
                    "not_found",
                    f"This cannot be undone here any more. The files are in {REMOVED}.",
                )
            dataset, target, folder = moved.dataset, moved.target, moved.answer.folder
            source = dataset.path
            try:
                if _identity(target) != moved.identity:
                    raise FileNotFoundError
            except FileNotFoundError as error:
                raise _refused(
                    f"{folder} is no longer the scan that was removed. Move it back by hand."
                ) from error
            if source.parent.resolve() != source.parent or not source.parent.is_dir():
                raise _refused(f"The folder that held the scan is gone. It stays in {folder}.")
            try:
                _rename(target, source)
            except FileExistsError as error:
                raise _refused(
                    f"Something else is at {dataset.relpath} now. The scan stays in {folder}."
                ) from error
            except OSError as error:
                reason = error.strerror or str(error)
                raise _refused(f"The scan was not moved back: {reason}.") from error
            del self.moved[removal]
        log.info("moved the scan %s back to %s", target, source)
        return moved.answer

    def _check_place(self, dataset: Dataset) -> None:
        """Refuse a scan whose folder is not its own: moving it would take along, or leave behind,
        more than the one scan."""
        source, roots = dataset.path, self.service.roots.values()
        if source in roots:
            raise _refused("The app was opened on this folder, so it cannot be removed.")
        if any(root.is_relative_to(source) for root in roots):
            raise _refused(
                "The app was also opened on a folder inside this scan, so it cannot be removed."
            )
        for parent in source.parents:
            if not any(parent.is_relative_to(root) for root in roots):
                break
            if kind_of(parent):
                raise _refused(
                    f"This scan lies inside another scan, {parent.name}. Move it by hand."
                )
        for folder, folders, _ in os.walk(source):
            folders[:] = [name for name in folders if not SKIPPED.match(name)]
            if folder != str(source) and kind_of(Path(folder)):
                inner = Path(folder).relative_to(source)
                raise _refused(f"This scan holds another scan, {inner}. Move them by hand.")
