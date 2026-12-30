#!/usr/bin/env python3
"""Fetch the code and weights that mini-mesh does not ship, once one is chosen: those for
non-commercial use only, and those without a licence.

    python3 fetch_models.py NAME...

SuperPoint, SuperGlue and R2D2 go where the installed HLoc imports them from, VGGSfM and PSRT into
folders of their own, whose paths are printed. Names that need nothing are ignored. Downloads are
kept beside torch.hub's, in $TORCH_HOME/mini-mesh (~/.cache/torch/mini-mesh), which docker/run.sh
mounts from the host.
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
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


# PSRT, the video upscaler behind process --enlarge: the authors' model files at one commit and
# their weights from the folder their README links. Neither states a licence.
PSRT = (
    "https://github.com/XPixelGroup/RethinkVSRAlignment",
    "835fd3f1cd2442f053fb9ec07191233958235521",
)
PSRT_CODE = {
    "psrt_recurrent_arch.py": "930b50c9aa6e85e47de66c84494a40b8dbf7b9cb86c8174069a7393ee8a0a76e",
    "psrt_sliding_arch.py": "3629d25c1527f390acecb4dc78bbce1c271bb780d30698dff0e6826045d68f7b",
}
PSRT_WEIGHTS = (
    "https://drive.usercontent.google.com/download?id=1UpGdtDlVRBGpTfF2G7SZReNlmH0ZjuWf"
    "&export=download&confirm=t",
    "37b7889aaf79f493f95473af05be43561f3b30d740691a2d4534ba09d653658d",
)
PSRT_REBUILT = ("attn_mask", "relative_position_index")  # the model computes these itself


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


def download(url: str, target: Path, sha256: str) -> None:
    digest = hashlib.sha256()
    with urllib.request.urlopen(url) as response, target.open("wb") as out:
        while chunk := response.read(1 << 20):
            digest.update(chunk)
            out.write(chunk)
    if digest.hexdigest() != sha256:
        sys.exit(f"[ERROR]: {url} gave another file than expected (sha256 {digest.hexdigest()})")


def fetch_psrt(folder: Path) -> None:
    url, commit = PSRT
    raw = url.replace("github.com", "raw.githubusercontent.com")
    (folder / "psrt_arch").mkdir()
    for name, sha256 in PSRT_CODE.items():
        download(f"{raw}/{commit}/archs/{name}", folder / "psrt_arch" / name, sha256)
    # The authors' __init__.py imports all of BasicSR.
    (folder / "psrt_arch" / "__init__.py").touch()
    print("[INFO]: PSRT's weights are 830 MB, of which 54 MB stay", file=sys.stderr, flush=True)
    full = folder / "full.pth"
    download(PSRT_WEIGHTS[0], full, PSRT_WEIGHTS[1])
    import torch

    # The file also holds an averaged copy of the model, and tables that the model computes.
    params = torch.load(full, map_location="cpu", weights_only=True)["params"]
    slim = {k: v.clone() for k, v in params.items() if not k.endswith(PSRT_REBUILT)}
    torch.save({"params": slim}, folder / "PSRT_Vimeo.pth")
    full.unlink()


def psrt() -> Path:
    """The folder with PSRT's model files (psrt_arch/) and weights (PSRT_Vimeo.pth)."""
    return fetched("psrt", *PSRT, fetch_psrt)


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
    if "psrt" in names:
        print(psrt())


if __name__ == "__main__":
    main(sys.argv[1:])
