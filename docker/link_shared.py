"""Link distributions of the running interpreter into a venv.

Usage: python link_shared.py <pins file> <venv site-packages>

Run with the main environment's Python, after the venv has installed its own packages. The
pins file (<venv>-linked.txt from docker/requirements.sh) names the packages both locks hold
at the same version. Their files get symlinks in the venv, package and dist-info alike, so the
venv sees exactly these distributions and `uv pip check` there covers them. A directory that
only linked packages use is linked as a whole, except dist-info directories, whose files are
linked one by one. Console scripts are not linked.
"""

from __future__ import annotations

import re
import sys
import sysconfig
from importlib.metadata import distributions
from pathlib import Path


def canonical(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def main() -> None:
    pins, site = Path(sys.argv[1]), Path(sys.argv[2])
    source = Path(sysconfig.get_path("purelib"))
    wanted = {
        canonical(line.split("==", 1)[0])
        for line in pins.read_text(encoding="utf-8").splitlines()
        if line[:1].isalnum()
    }
    shared: set[Path] = set()
    # Directories that also hold files of packages the venv does not link.
    mixed: set[Path] = set()
    found = set()
    for dist in distributions(path=[str(source)]):
        name = canonical(dist.metadata["Name"])
        # Paths starting with ".." lie outside site-packages (console scripts).
        files = [Path(file) for file in dist.files or () if file.parts[0] != ".."]
        if name in wanted:
            found.add(name)
            shared.update(files)
        else:
            mixed.update(parent for file in files for parent in file.parents)
    if missing := wanted - found:
        raise SystemExit(f"not installed in {source}: {', '.join(sorted(missing))}")

    for file in sorted(shared):
        for depth in range(1, len(file.parts) + 1):
            part = Path(*file.parts[:depth])
            link = site / part
            if link.is_symlink() or (link.exists() and not link.is_dir()):
                break
            if link.is_dir():
                continue
            # uv does not see a distribution whose dist-info directory is itself a symlink.
            if depth == len(file.parts) or (part not in mixed and part.suffix != ".dist-info"):
                if (source / part).exists():
                    link.symlink_to(source / part)
                break
            link.mkdir()
    print(f"linked {len(found)} packages from {source} into {site}")


if __name__ == "__main__":
    main()
