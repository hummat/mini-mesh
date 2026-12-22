"""A small copy of a textured mesh for web pages, made with glTF Transform.

It keeps every triangle: `gltf-transform optimize` simplifies the mesh unless told not to, and has
no option for the precision, so this runs the single steps instead. docs/choosing_settings.md
("The web copy") has the measurements behind the settings.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

TEXTURES = ("avif", "--quality", "60")
# Bits per coordinate. 16 for the positions keep neighbouring vertices of a dense mesh apart.
GEOMETRY = ("--quantize-position", "16", "--quantize-normal", "10", "--quantize-texcoord", "14")


class WebCopyError(RuntimeError):
    """glTF Transform failed."""


def find_tool(repo: Path) -> Path | None:
    """glTF Transform as viewer/web's lockfile pins it, else the one on PATH (the Docker image's);
    None without it or without Node."""
    if not shutil.which("node"):
        return None
    pinned = repo / "viewer" / "web" / "node_modules" / ".bin" / "gltf-transform"
    found = pinned if pinned.exists() else shutil.which("gltf-transform")
    return Path(found) if found else None


def write_web_copy(tool: Path, mesh: Path, out: Path, texture_size: int | None = None) -> None:
    """Write MESH (a .glb) to OUT with Meshopt geometry and AVIF textures; textures larger than
    TEXTURE_SIZE are shrunk to it."""
    # dedup: an export stores its occlusion and roughness-metallic map, one image, twice.
    steps: list[list[str]] = [["dedup"], ["weld"]]
    if texture_size:
        steps.append(["resize", "--width", str(texture_size), "--height", str(texture_size)])
    steps += [[*TEXTURES], ["meshopt", *GEOMETRY]]
    with tempfile.TemporaryDirectory(prefix="mini-mesh-web-") as folder:
        source = mesh
        for i, (command, *options) in enumerate(steps):
            target = Path(folder) / f"{i}.glb"
            done = subprocess.run(
                [tool, command, source, target, *options], capture_output=True, text=True
            )
            if done.returncode:
                lines = (done.stderr or done.stdout).strip().splitlines()
                why = lines[-1] if lines else f"exit {done.returncode}"
                raise WebCopyError(f"gltf-transform {command} failed: {why}")
            source = target
        shutil.copyfile(source, out)
