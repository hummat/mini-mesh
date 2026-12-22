#!/usr/bin/env python3
"""List the bundled presets for `run.sh --list-presets [--json]`.

Each preset comes from its file in config/, read by sourcing it through scripts/preset.sh, so
run.sh, train.sh and this list cannot disagree. `--json` prints one array: per preset its name,
purpose and evidence lines, model, trainer, steps, whether it needs masks, whether run.sh picks it
by default, and the typed overrides it allows. An override names a run.sh context and flag; a
client builds `<context> <flag> [value]` from it and passes nothing else (docs/viewer_design.md).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

SCRIPTS = Path(__file__).resolve().parent

# Prints the two default presets, then seven fields per preset, every field NUL-terminated.
_DUMP = r"""
source "$1"
printf '%s\0' "$default_masked_preset" "$default_unmasked_preset"
for name in $(preset_names); do
  load_preset "$(preset_path "$name")" || exit 1
  printf '%s\0' "$name" "$PURPOSE" "$EVIDENCE" "$MODEL" "$MASKS" "$STEPS" "${EXPORT[*]}"
done
"""
_FIELDS = 7

# Overrides for every preset, or only for presets of the listed trainers ("sdf", "splat", "nerf"),
# or (masked) only for presets that need masks. Types:
# bool (flag alone when true), int, float, choice, string_list (the flag once per item).
# `excludes` names overrides of the same context that cannot be combined with this one, `requires`
# the values it needs others of the context to have.
OVERRIDES: list[dict[str, Any]] = [
    {
        "context": "video",
        "name": "fps",
        "flag": "--fps",
        "type": "float",
        "min": 0.1,
        "max": 60,
        "default": 2,
        "help": "Frames extracted per second of video",
    },
    {
        "context": "video",
        "name": "frames",
        "flag": "--frames",
        "type": "int",
        "min": 1,
        "max": 5000,
        "excludes": ["fps"],
        "help": "About this many frames over the video, instead of fps",
    },
    {
        "context": "video",
        "name": "sharpest",
        "flag": "--sharpest",
        "type": "bool",
        "default": False,
        "help": "Sharpest frame of each 1/fps window; recommended for handheld phone video",
    },
    {
        "context": "video",
        "name": "hdr",
        "flag": "--hdr",
        "type": "bool",
        "default": False,
        "help": "Tone-map HDR video to SDR",
    },
    {
        "context": "sfm",
        "name": "method",
        "flag": "--method",
        "type": "choice",
        "choices": ["colmap", "glomap", "hloc", "vggsfm"],
        "help": "Structure from motion; by default COLMAP up to 150 frames, GLOMAP above",
    },
    {
        "context": "sfm",
        "name": "undistort",
        "flag": "--undistort",
        "type": "bool",
        "default": False,
        "help": "Undistort frames after SfM; recommended for phone video",
    },
    {
        "context": "process",
        "name": "mask",
        "flag": "--mask",
        "type": "choice",
        "choices": ["none", "sam3", "rembg", "true"],
        "default": "none",
        "help": "Background masks: SAM 3, rembg, your own in masks/ (true), or none",
    },
    {
        "context": "process",
        "name": "mask_prompt",
        "flag": "--mask-prompt",
        "type": "string_list",
        "requires": {"mask": "sam3"},
        "help": "Objects SAM 3 keeps (mask sam3): the object first, then parts it holds",
    },
    {
        "context": "train",
        "name": "normal_prior",
        "flag": "--normal-prior",
        "type": "choice",
        "trainers": ["sdf"],
        "masked": True,
        "choices": ["moge3", "metric3d", "marigold"],
        "help": "Monocular normal prior, decayed to 0 by step 5000 (masked data)",
    },
    {
        "context": "train",
        "name": "save_every",
        "flag": "--trainer.steps-per-save",
        "type": "int",
        "trainers": ["sdf"],
        "min": 100,
        "max": 1000000,
        "default": 20000,
        "help": "Steps between checkpoints: a stopped run resumes from the last one",
    },
    {
        "context": "train",
        "name": "save_every",
        "flag": "--steps-per-save",
        "type": "int",
        "trainers": ["splat", "nerf"],
        "min": 100,
        "max": 1000000,
        "default": 2000,
        "help": "Steps between checkpoints: a stopped run resumes from the last one",
    },
    {
        "context": "train",
        "name": "dense_points",
        "flag": "--dense-points",
        "type": "choice",
        "trainers": ["sdf"],
        "masked": True,
        "choices": ["roma"],
        "help": "3D points from dense image matches as a surface loss (masked data)",
    },
    {
        "context": "train",
        "name": "live_train_share",
        "flag": "--live-train-share",
        "type": "float",
        "min": 0.5,
        "max": 0.99,
        "default": 0.9,
        "help": "Share of the GPU's time kept for training while the viewer previews the model",
    },
    {
        "context": "train",
        "name": "live_snapshots",
        "flag": "--live-snapshots",
        "type": "choice",
        "trainers": ["sdf", "splat"],
        "choices": ["off", "on-demand", "periodic"],
        "default": "off",
        "help": "Coarse meshes or the splats during training, within the time the preview may use",
    },
    {
        "context": "train",
        "name": "live_snapshot_every",
        "flag": "--live-snapshot-every",
        "type": "int",
        "trainers": ["sdf", "splat"],
        "min": 100,
        "max": 1000000,
        "default": 1000,
        "requires": {"live_snapshots": "periodic"},
        "help": "Steps between periodic snapshots",
    },
    {
        "context": "train",
        "name": "photo_colours",
        "flag": "--pipeline.model.use-bilateral-grid",
        "type": "choice",
        "trainers": ["splat"],
        "choices": ["False", "True"],
        "default": "False",
        "help": "Colour correction per photo; only for video whose brightness changes",
    },
    {
        "context": "export",
        "name": "resolution",
        "flag": "--resolution",
        "type": "choice",
        "trainers": ["sdf"],
        "choices": ["512", "1024", "1536", "2048"],  # sdf-extract-mesh wants multiples of 512
        "default": "1024",
        "help": "Marching cubes resolution",
    },
    {
        "context": "export",
        "name": "target_num_faces",
        "flag": "--target-num-faces",
        "type": "int",
        "trainers": ["sdf"],
        "min": 0,
        "max": 10000000,
        "default": 0,
        "help": "Reduce the mesh to this many triangles; 0 keeps them all",
    },
    {
        "context": "export",
        "name": "retopo",
        "flag": "--retopo",
        "type": "choice",
        "trainers": ["sdf"],
        "choices": ["off", "instant"],
        "default": "off",
        "excludes": ["target_num_faces"],
        "help": "Rebuild the mesh from quads with Instant Meshes, for editing; loses fine detail",
    },
    {
        "context": "export",
        "name": "retopo_target",
        "flag": "--retopo-target",
        "type": "int",
        "trainers": ["sdf"],
        "min": 1000,
        "max": 1000000,
        "default": 50000,
        "requires": {"retopo": "instant"},
        "help": "Quads (retopo instant), about twice as many triangles",
    },
    {
        "context": "export",
        "name": "num_pixels_per_side",
        "flag": "--num-pixels-per-side",
        "type": "int",
        "trainers": ["sdf"],
        "min": 256,
        "max": 8192,
        "default": 2048,
        "help": "Texture size",
    },
    {
        "context": "export",
        "name": "delight",
        "flag": "--delight",
        "type": "choice",
        "trainers": ["sdf"],
        "masked": True,
        "choices": ["none", "idarb"],
        "default": "none",
        "help": "IDArb base colour and material maps; for matte or plastic surfaces, not metal",
    },
    {
        "context": "export",
        "name": "sog",
        "flag": "--sog",
        "type": "bool",
        "trainers": ["splat"],
        "default": False,
        "help": "Also write a compressed SOG file",
    },
    {
        "context": "export",
        "name": "clean_opacity",
        "flag": "--clean-opacity",
        "type": "float",
        "trainers": ["splat"],
        "min": 0,
        "max": 1,
        "default": 0,
        "help": "Drop Gaussians below this opacity; 0.05 saves space but can show",
    },
    {
        "context": "export",
        "name": "no_clean",
        "flag": "--no-clean",
        "type": "bool",
        "trainers": ["sdf", "splat"],
        "default": False,
        "help": "Keep the export as trained, without mesh or splat cleanup",
    },
    {
        "context": "export",
        "name": "no_web_copy",
        "flag": "--no-web-copy",
        "type": "bool",
        "trainers": ["sdf"],
        "default": False,
        "help": "Skip the compressed copy of the mesh for web pages",
    },
    {
        "context": "export",
        "name": "method",
        "flag": "--method",
        "type": "choice",
        "trainers": ["nerf"],
        "choices": ["poisson", "tsdf", "pointcloud"],
        "default": "poisson",
        "help": "NeRF export",
    },
]


def trainer(model: str) -> str:
    """The trainer family of a method, by the names run.sh routes to ns-train."""
    if "splat" in model:
        return "splat"
    if "nerf" in model or "ngp" in model:
        return "nerf"
    return "sdf"


def overrides(kind: str, needs_masks: bool, export: list[str]) -> list[dict[str, Any]]:
    """The overrides a preset of trainer KIND allows; one that needs masks drops mask `none`, and
    a switch among the preset's EXPORT arguments is on by default."""
    allowed = []
    for override in OVERRIDES:
        if kind not in override.get("trainers", [kind]) or (
            override.get("masked") and not needs_masks
        ):
            continue
        entry = {k: v for k, v in override.items() if k not in ("trainers", "masked")}
        if needs_masks and entry["name"] == "mask":
            entry["choices"] = [c for c in entry["choices"] if c != "none"]
            entry["default"] = "sam3"
        if entry["context"] == "export" and entry["type"] == "bool" and entry["flag"] in export:
            entry["default"] = True
        allowed.append(entry)
    return allowed


def load_presets() -> list[dict[str, Any]]:
    out = subprocess.run(
        ["bash", "-c", _DUMP, "presets", str(SCRIPTS / "preset.sh")],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    fields = out.split("\0")[:-1]
    masked, unmasked, records = fields[0], fields[1], fields[2:]
    presets = []
    for i in range(0, len(records), _FIELDS):
        name, purpose, evidence, model, masks, steps, export = records[i : i + _FIELDS]
        kind = trainer(model)
        needs_masks = masks == "required"
        presets.append(
            {
                "name": name,
                "purpose": purpose,
                "evidence": evidence,
                "model": model,
                "trainer": kind,
                "steps": int(steps),
                "needs_masks": needs_masks,
                "default_for": {masked: "masked", unmasked: "unmasked"}.get(name),
                "overrides": overrides(kind, needs_masks, export.split()),
            }
        )
    return presets


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="run.sh --list-presets", description="List the bundled presets."
    )
    parser.add_argument(
        "--json", action="store_true", help="print the presets and their overrides as JSON"
    )
    args = parser.parse_args(argv)
    try:
        presets = load_presets()
    except subprocess.CalledProcessError as error:
        sys.stderr.write(error.stderr)
        return 1
    if args.json:
        json.dump(presets, sys.stdout, indent=2)
        sys.stdout.write("\n")
        return 0
    width = max(len(p["name"]) for p in presets)
    for p in presets:
        default = f" (default on {p['default_for']} data)" if p["default_for"] else ""
        print(f"{p['name']:<{width}}  {p['model']}, {p['steps']} steps: {p['purpose']}{default}")
        print(f"{'':<{width}}  Evidence: {p['evidence']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
