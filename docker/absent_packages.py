"""Declare packages that an environment leaves out on purpose.

Usage: <environment's python> absent_packages.py <pins file>

A dependency asks for each package in the pins file (core-absent.txt, full-absent.txt or
priors-absent.txt from docker/requirements.sh, which says why it is left out). This writes its
metadata without any code, so that `uv pip check` passes and still reports every other gap.
Importing the package still fails.
"""

from __future__ import annotations

import sys
import sysconfig
from pathlib import Path


def main() -> None:
    site = Path(sysconfig.get_path("purelib"))
    for line in Path(sys.argv[1]).read_text(encoding="utf-8").splitlines():
        name, version = line.split("==")
        info = site / f"{name.replace('-', '_')}-{version}.dist-info"
        info.mkdir()
        files = {
            "METADATA": f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n"
            "Summary: Placeholder for a package this image leaves out\n",
            "INSTALLER": "mini-mesh\n",
            # uv pip check calls a distribution without it broken.
            "WHEEL": "Wheel-Version: 1.0\nGenerator: mini-mesh\nRoot-Is-Purelib: true\n"
            "Tag: py3-none-any\n",
        }
        for file, text in files.items():
            (info / file).write_text(text, encoding="utf-8")
        record = "".join(f"{info.name}/{file},,\n" for file in (*files, "RECORD"))
        (info / "RECORD").write_text(record, encoding="utf-8")
        print(f"declared {name} {version} as left out")


if __name__ == "__main__":
    main()
