#!/usr/bin/env python3
"""Write a small copy of a textured GLB for web pages: every triangle, Meshopt geometry, AVIF
textures. Without glTF Transform it writes nothing and says how to get it."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.append(str(REPO / "viewer" / "backend"))
from mini_mesh_viewer.web_copy import WebCopyError, find_tool, write_web_copy  # noqa: E402


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mesh", type=Path, help="Textured .glb")
    parser.add_argument("-o", "--output", type=Path, help="Output (default: <mesh>.web.glb)")
    args = parser.parse_args(argv)
    output = args.output or args.mesh.with_suffix(".web.glb")
    tool = find_tool(REPO)
    if tool is None:
        print(
            "[WARN]: no compressed web copy: it needs Node and glTF Transform "
            "(npm ci --prefix viewer/web, or npm install -g @gltf-transform/cli)"
        )
        return
    try:
        write_web_copy(tool, args.mesh, output)
    except WebCopyError as error:
        raise SystemExit(f"[ERROR]: {error}") from error
    before, after = (path.stat().st_size / 1e6 for path in (args.mesh, output))
    print(f"[INFO]: web copy with every triangle -> {output} ({after:.1f} MB, from {before:.1f})")


if __name__ == "__main__":
    main()
