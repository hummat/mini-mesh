"""Link base image distributions (torch stack, nvidia-* libraries) into a venv.

Usage: python link_base.py <pins file> <venv site-packages>

Run with the system Python. For every distribution named in the pins file
(torch, torchvision, triton, nvidia-* for IDArb; the nvidia-* the priors lock
pins at the base image's version for the priors venv), each top-level entry it
installed in the system site-packages, package and dist-info alike, gets a
symlink in the venv. The venv then sees exactly these system distributions and
nothing else, so pip check there covers only what the venv can import.
"""

from __future__ import annotations

import re
import sys
from importlib.metadata import distribution
from pathlib import Path


def main() -> None:
    pins, site = Path(sys.argv[1]), Path(sys.argv[2])
    for line in pins.read_text(encoding="utf-8").splitlines():
        if not line[:1].isalnum():
            continue
        name = re.split(r"[ =;\[]", line, maxsplit=1)[0]
        dist = distribution(name)
        tops = {Path(file).parts[0] for file in dist.files or () if not str(file).startswith("..")}
        for top in sorted(tops):
            link = site / top
            if not link.is_symlink():
                link.symlink_to(Path(str(dist.locate_file(top))))
        print(f"linked {name} {dist.version}: {', '.join(sorted(tops))}")


if __name__ == "__main__":
    main()
