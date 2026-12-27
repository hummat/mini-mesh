#!/usr/bin/env python3
"""Fetch the non-commercial code and weights that mini-mesh does not ship, once one is chosen.

    python3 fetch_models.py NAME...

SuperPoint, SuperGlue and R2D2 go where the installed HLoc imports them from, VGGSfM into its own
folder, whose path is printed. Names that need nothing are ignored. Downloads are kept beside
torch.hub's, in $TORCH_HOME/mini-mesh (~/.cache/torch/mini-mesh), which docker/run.sh mounts from
the host.
"""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path

VGGSFM = ("https://github.com/hummat/vggsfm.git", "d597df629a312a662544006ac3bdbc2782b82834")

# HLoc's third_party folders at the commits its submodules pin, and the configs that use them.
HLOC_SOURCES = {
    "SuperGluePretrainedNetwork": (
        "https://github.com/magicleap/SuperGluePretrainedNetwork.git",
        "ddcf11f42e7e0732a0c4607648f9448ea8d73590",
    ),
    "r2d2": ("https://github.com/naver/r2d2.git", "d6777a9d6769448998e5abe11031ae05de28e49a"),
}
HLOC_NEEDS = {
    "superpoint": "SuperGluePretrainedNetwork",
    "superglue": "SuperGluePretrainedNetwork",
    "r2d2": "r2d2",
}


def models_dir() -> Path:
    cache = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    return Path(os.environ.get("TORCH_HOME") or Path(cache) / "torch") / "mini-mesh"


def fetched(name: str, url: str, commit: str, download: Callable[[Path], None]) -> Path:
    """The cache folder of NAME at COMMIT, filled by DOWNLOAD if it is not there yet."""
    target = models_dir() / f"{name}-{commit[:8]}"
    if target.is_dir():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    print(f"[INFO]: Fetching {name} from {url} into {target}", file=sys.stderr, flush=True)
    # Filled beside its place and renamed, so an interrupted download is not taken for a whole one.
    partial = Path(tempfile.mkdtemp(prefix=f"{name}.", dir=target.parent))
    try:
        download(partial)
        partial.chmod(0o755)
        partial.rename(target)
    finally:
        shutil.rmtree(partial, ignore_errors=True)
    return target


def checkout(url: str, commit: str, folder: Path) -> None:
    for command in (
        ["init", "-q"],
        ["fetch", "-q", "--depth", "1", url, commit],
        ["checkout", "-q", "FETCH_HEAD"],
    ):
        subprocess.run(["git", "-C", str(folder), *command], check=True)
    shutil.rmtree(folder / ".git")


def install(url: str, commit: str, folder: Path) -> None:
    """The package without its dependencies, which the image or the local install already has."""
    with tempfile.TemporaryDirectory() as cache:
        subprocess.run(
            ["uv", "pip", "install", "--quiet", "--python", sys.executable, "--cache-dir", cache]
            + ["--no-deps", "--target", str(folder), f"git+{url}@{commit}"],
            check=True,
            stdout=sys.stderr,
        )


def link_into_hloc(folder: str) -> None:
    spec = importlib.util.find_spec("hloc")
    if spec is None or spec.origin is None:
        return  # an hloc from elsewhere brings its own third_party
    link = Path(spec.origin).parents[1] / "third_party" / folder
    if not link.is_symlink() and link.is_dir():
        if any(link.iterdir()):
            return  # a submodule that is checked out
        link.rmdir()
    url, commit = HLOC_SOURCES[folder]
    source = fetched(folder, url, commit, lambda partial: checkout(url, commit, partial))
    link.unlink(missing_ok=True)
    link.symlink_to(source)


def main(names: list[str]) -> None:
    families = (name.split("_")[0].split("-")[0].split("+")[0] for name in names)
    for folder in dict.fromkeys(HLOC_NEEDS.get(family) for family in families):
        if folder:
            link_into_hloc(folder)
    if "vggsfm" in names:
        url, commit = VGGSFM
        print(fetched("vggsfm", url, commit, lambda partial: install(url, commit, partial)))


if __name__ == "__main__":
    main(sys.argv[1:])
