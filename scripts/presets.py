#!/usr/bin/env python3
"""List the bundled presets for `run.sh --list-presets [--json]`.

Each preset comes from its file in config/, read by sourcing it through scripts/preset.sh, so
run.sh, train.sh and this list cannot disagree. `--json` prints one array: per preset its name,
purpose and evidence lines, model, trainer, steps, whether it needs masks, whether run.sh picks it
by default, the typed overrides it allows, and the texts of the app's other fields. An override
names a run.sh context and flag; a client builds `<context> <flag> [value]` from it and passes
nothing else (docs/viewer_design.md).

Every `label` is the one name the app uses for a thing, every `help` its tooltip: what it does, when
to change it, and what that costs or gains. The app adds the default and the flag itself.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

SCRIPTS = Path(__file__).resolve().parent

# Prints the two default presets, then the fields of each preset, every field NUL-terminated.
_DUMP = r"""
source "$1"
printf '%s\0' "$default_masked_preset" "$default_unmasked_preset"
for name in $(preset_names); do
  load_preset "$(preset_path "$name")" || exit 1
  printf '%s\0' "$name" "$PURPOSE" "$EVIDENCE" "$MODEL" "$MASKS" "$MASK" "$STEPS" \
    "$ENLARGE" "$NORMAL_PRIOR" "${CONFIG[*]}" "${EXPORT[*]}"
done
"""
_FIELDS = 11

# What the app calls each preset, and its tooltip.
PRESETS: dict[str, dict[str, str]] = {
    "object": {
        "label": "Standard",
        "help": "Mesh and texture of one object, without its background. Choose Finest detail for "
        "the final mesh and Preview to check the photos first.",
    },
    "miniature": {
        "label": "Painted miniature",
        "help": "A painted figure on a round base: matt paint, 40,000 triangles, an exact base and "
        "masks made for you. Enter the base diameter to get the figure's real size.",
    },
    "miniature-best": {
        "label": "Painted miniature, finest detail",
        "help": "For close-ups: enlarges small photos, trains three times the steps of Painted "
        "miniature with normals from MoGe-3 and keeps 100,000 triangles with the photos' detail. "
        "48 photos took 70 to 115 min on an RTX 3090 or 4090, not counting the normals. Not for "
        "commercial use: MoGe-3's licence rules it out, and the upscaler PSRT states none. Set "
        "Enlarge small photos to off and Normal prior to marigold if that matters.",
    },
    "object-best": {
        "label": "Finest detail",
        "help": "Twice the training steps of Standard, and twice the training time. Fine detail "
        "comes out more exactly, so use it for the final mesh.",
    },
    "glossy": {
        "label": "Shiny or partly metal",
        "help": "Leaves overexposed pixels out of the training. Use it for shiny objects with "
        "blown-out highlights. On the one object tested the mesh was as good as Standard's.",
    },
    "asset-pbr": {
        "label": "With occlusion map",
        "help": "Adds a map of shaded recesses to the colour, roughness and metal maps. Use it "
        "for a model that a game or 3D program lights. A glossy object lost a little accuracy.",
    },
    "splat": {
        "label": "Splats",
        "help": "Gaussian splats show the place from new viewpoints. They have no surface, so "
        "choose a mesh for printing or editing.",
    },
    "splat-web": {
        "label": "Splats for a web page",
        "help": "At most 500,000 Gaussians, also saved as a small SOG file. They look right only "
        "in splat viewers that support antialiased splats, such as Spark.",
    },
    "nerf": {
        "label": "NeRF",
        "help": "A neural radiance field, for those who want one: the result is a video along the "
        "filmed path. For the best picture choose Splats. It trains about four times faster.",
    },
    "unmasked": {
        "label": "Mesh with background",
        "help": "A mesh of everything in the photos, trained without masks. Use it when the "
        "surroundings belong to the model. It trains twice the steps of Standard.",
    },
    "preview": {
        "label": "Preview",
        "help": "Half the training steps of Standard, and a mesh and texture at half the "
        "resolution. Use it to check photos, masks and cameras before a full run. The mesh is a "
        "little softer than Standard's.",
    },
}

# The fields of the app's form that are no overrides.
FIELDS: list[dict[str, str]] = [
    {
        "name": "preset",
        "label": "Preset",
        "help": "The settings this result started from. Each preset suits one kind of object or "
        "place.",
    },
    {
        "name": "model",
        "label": "Training method",
        "help": "What the preset trains: a surface for a mesh, Gaussians for splats or a neural "
        "radiance field.",
    },
    {
        "name": "steps",
        "label": "Training steps",
        "help": "More steps take longer and show finer detail. For objects 20,000 gave a more "
        "exact surface than 10,000 in 4 of 4 test runs. Splats gained nothing beyond 30,000.",
    },
    {
        "name": "name",
        "label": "Name",
        "help": "Tells the results of one scan apart. Use letters, digits, dots, dashes and "
        "underscores. If empty, the name of the input is used.",
    },
    {
        "name": "mode",
        "label": "Tools",
        "help": "Local tools are those installed on this computer. The Docker image brings its "
        "own, but has to be built or downloaded first.",
    },
    {
        "name": "scene",
        "label": "Benchmark scene",
        "help": "Compares the result with the exact mesh of this benchmark scene and adds scores. "
        "Leave it empty for your own scans.",
    },
    {
        "name": "stage",
        "label": "When to run",
        "help": "Whether this step runs when its result is there already. Run it again after a "
        "change to its settings. That replaces the old result.",
    },
]

# Overrides for every preset, or only for presets of the listed trainers ("sdf", "splat", "nerf"),
# or (masked) only for presets that need masks. Types:
# bool (flag alone when true), int, float, choice, string_list (the flag once per item).
# `excludes` names overrides of the same context that cannot be combined with this one, `requires`
# the values it needs others of the context to have. A label is unique within its context, save for
# one setting that the trainers call by different flags.
OVERRIDES: list[dict[str, Any]] = [
    {
        "context": "video",
        "name": "fps",
        "label": "Photos per second",
        "flag": "--fps",
        "type": "float",
        "min": 0.1,
        "max": 60,
        "default": 2,
        "help": "How many photos are taken from each second of the video. About 32 sharp photos "
        "all round an object are enough. More make every step take longer.",
    },
    {
        "context": "video",
        "name": "frames",
        "label": "Number of photos",
        "flag": "--frames",
        "type": "int",
        "min": 1,
        "max": 5000,
        "excludes": ["fps"],
        "help": "Takes about this many photos over the whole video, whatever its length. About 32 "
        "sharp photos all round an object are enough; with 16, parts went missing.",
    },
    {
        "context": "video",
        "name": "uniform",
        "label": "Fixed time steps",
        "flag": "--uniform",
        "type": "bool",
        "default": False,
        "help": "Takes the frame at each fixed time step instead of the sharpest one near it, and"
        " drops no blurred ones. Turn it on to repeat an older run's frames or where python3 with"
        " numpy is missing. It saves a pass or two through the video, but blurred frames get in.",
    },
    {
        "context": "video",
        "name": "shots",
        "label": "Edited video with cuts",
        "flag": "--shots",
        "type": "bool",
        "default": False,
        "excludes": ["uniform"],
        "help": "Finds the cuts of an edited video, takes photos from every shot and lets each shot"
        " have its own zoom. Pieces shorter than half a second are left out. Leave it off for a"
        " video filmed in one go.",
    },
    {
        "context": "video",
        "name": "hdr",
        "label": "Convert HDR video",
        "flag": "--hdr",
        "type": "bool",
        "default": False,
        "help": "Converts the colours of an HDR video to standard range (SDR). This happens by "
        "itself when the file says it is HDR; turn it on when it does not say.",
    },
    {
        "context": "video",
        "name": "no_hdr",
        "label": "Keep HDR colours",
        "flag": "--no-hdr",
        "type": "bool",
        "default": False,
        "help": "Leaves the colours of an HDR video as they are.",
    },
    {
        "context": "sfm",
        "name": "method",
        "label": "Camera method",
        "flag": "--method",
        "type": "choice",
        "choices": ["colmap", "glomap", "hloc", "vggsfm"],
        "help": "Finds where each photo was taken. If not set, COLMAP does it for up to 150 "
        "photos and GLOMAP for more. Try another one when many photos are left without a camera. "
        "vggsfm, and hloc as configured, are for non-commercial use only.",
    },
    {
        "context": "sfm",
        "name": "cameras",
        "label": "Zoom settings",
        "flag": "--cameras",
        "type": "choice",
        "choices": ["auto", "single", "per-shot"],
        "default": "auto",
        "help": "How many zoom and lens settings the photos were taken with. auto gives each shot"
        " of an edited video its own and treats all else as one; per-shot also does so for each"
        " video of a scene made from several. Works with colmap and glomap.",
    },
    {
        "context": "sfm",
        "name": "undistort",
        "label": "Undistort photos",
        "flag": "--undistort",
        "type": "bool",
        "default": False,
        "help": "Removes the lens distortion once the cameras are found. Turn it on for phone "
        "video. On the one video measured the mesh became slightly more accurate.",
    },
    {
        "context": "process",
        "name": "mask",
        "label": "Mask method",
        "flag": "--mask",
        "type": "choice",
        "choices": ["none", "sam3", "rembg", "true"],
        "default": "none",
        "help": "Separates the object from its background. sam3 finds what you name and needs a "
        "Hugging Face login, rembg finds the object by itself, and true takes your own files from "
        "masks/. rembg downloads 1 GB the first time and needs 8 GB of free GPU memory (about a "
        "minute for 100 photos). With 7 GB it takes a smaller, less accurate model (224 MB), with "
        "less an older, clearly less accurate one on the CPU (u2net, 2 GB of RAM). "
        "Look at the masks before training: one that is 14 pixels too wide or too narrow visibly "
        "thickens or thins the model.",
    },
    {
        "context": "process",
        "name": "mask_prompt",
        "label": "Objects to keep",
        "flag": "--mask-prompt",
        "type": "string_list",
        "requires": {"mask": "sam3"},
        "help": "What sam3 keeps in the mask. Name the object first, then the parts it holds. "
        "The miniature presets look for a figurine with its base and a weapon if empty; the other "
        "presets need a name here.",
    },
    {
        "context": "process",
        "name": "mask_repair",
        "label": "Give masks lost parts back",
        "flag": "--mask-repair",
        "type": "choice",
        "choices": ["auto", "off"],
        "default": "auto",
        "requires": {"mask": "rembg"},
        "help": "When the camera check fails because a few photos' rembg masks lost a long thin "
        "part, such as a blade over a printed page, auto draws it in from where the other photos "
        "show it, and keeps that only if the check then passes. images_unrepaired keeps the masks "
        "as they were. off only warns.",
    },
    {
        "context": "process",
        "name": "camera_repair",
        "label": "Leave out misfit photos",
        "flag": "--camera-repair",
        "type": "choice",
        "choices": ["auto", "off"],
        "default": "auto",
        "help": "After masking, checks each photo's outline against the others. auto leaves out "
        "photos that do not fit, a whole ring of them or single ones, at most a third, keeping 24, "
        "and only if the rest then fits. It also leaves out a group that is only a little off when "
        "the others then fit far better. off only warns.",
    },
    {
        "context": "process",
        "name": "enlarge",
        "label": "Enlarge small photos",
        "flag": "--enlarge",
        "type": "choice",
        "choices": ["off", "on", "auto"],
        "default": "off",
        "help": "Makes the photos twice as large with the video upscaler PSRT before training; "
        "auto only if the object is under 800 pixels in them. Close up, the surface and paint of "
        "a real figure came out a little crisper; train with 30000 steps when it is on, as 10000 "
        "gain nothing, and a smooth object gains nothing either. Adds minutes to half an hour (48 "
        "photos, GPU). PSRT's code and weights state no licence; the first use downloads 830 MB.",
    },
    {
        "context": "train",
        "name": "normal_prior",
        "label": "Normal prior",
        "flag": "--normal-prior",
        "type": "choice",
        "trainers": ["sdf"],
        "masked": True,
        "choices": ["moge3", "metric3d", "marigold", "none"],
        "help": "Guides the surface with slopes that a network reads from each photo. Try it on "
        "dark or shiny objects: over 5 scans the mean error fell from 1.20 to 0.67 mm. It can "
        "lose thin parts and downloads about 5 GB; moge3 is for non-commercial use only, and "
        "metric3d's weights state no licence. Left empty, a training with at most 16 "
        "photos uses marigold, and one whose surface stays soft starts again with it; none "
        "prevents both.",
    },
    {
        "context": "train",
        "name": "mask_loss",
        "label": "Mask loss",
        "flag": "--pipeline.model.fg-mask-loss-mult",
        "type": "float",
        "trainers": ["sdf"],
        "masked": True,
        "min": 0,
        "max": 1,
        "default": 0,
        "help": "Holds the surface inside the masks. 0.01 stopped white gaps and a white block "
        "under a figure photographed against white. 0.1 gouged two test objects; try it only when "
        "a black backdrop turns into walls, together with a start from the mask outlines.",
    },
    {
        "context": "train",
        "name": "hull_init",
        "label": "Start from mask outlines",
        "flag": "--pipeline.model.hull-init",
        "type": "choice",
        "trainers": ["sdf"],
        "masked": True,
        "choices": ["True", "False"],
        "help": "Starts the surface from the shape that all mask outlines allow instead of a "
        "sphere. Left empty, this happens with at most 20 photos, with a single low ring of "
        "photos, and when a training turns to fog. Try True when walls form around an object on "
        "black. A side no photo shows starts too thick, and so does a hollow.",
    },
    {
        "context": "train",
        "name": "save_every",
        "label": "Steps between checkpoints",
        "flag": "--trainer.steps-per-save",
        "type": "int",
        "trainers": ["sdf"],
        "min": 100,
        "max": 1000000,
        "default": 2000,
        "help": "A stopped run goes on from its last checkpoint. Lower it to lose fewer steps "
        "when you stop the run. Only the last checkpoint is kept.",
    },
    {
        "context": "train",
        "name": "save_every",
        "label": "Steps between checkpoints",
        "flag": "--steps-per-save",
        "type": "int",
        "trainers": ["splat", "nerf"],
        "min": 100,
        "max": 1000000,
        "default": 2000,
        "help": "A stopped run goes on from its last checkpoint. Lower it to lose fewer steps "
        "when you stop the run. Only the last checkpoint is kept.",
    },
    {
        "context": "train",
        "name": "dense_points",
        "label": "Dense points",
        "flag": "--dense-points",
        "type": "choice",
        "trainers": ["sdf"],
        "masked": True,
        "choices": ["roma"],
        "help": "Guides the surface with many points matched between photos. Try it when recesses "
        "have the wrong depth and the normal prior did not help. For 80 photos it took 4 min and "
        "7.6 GB of GPU memory, after a 1.1 GB download.",
    },
    {
        "context": "train",
        "name": "live_train_share",
        "label": "GPU share for training",
        "flag": "--live-train-share",
        "type": "float",
        "min": 0.5,
        "max": 0.99,
        "default": 0.9,
        "help": "How much of the GPU's time training keeps while the app shows previews. Raise it "
        "to train faster, lower it to get previews more often.",
    },
    {
        "context": "train",
        "name": "live_snapshots",
        "label": "Snapshots",
        "flag": "--live-snapshots",
        "type": "choice",
        "trainers": ["sdf", "splat"],
        "choices": ["off", "on-demand", "periodic"],
        "default": "off",
        "help": "Keeps coarse meshes or splats from during the training: when you ask for one, or "
        "at a fixed interval. They only use the GPU time that training leaves for previews.",
    },
    {
        "context": "train",
        "name": "live_snapshot_every",
        "label": "Steps between snapshots",
        "flag": "--live-snapshot-every",
        "type": "int",
        "trainers": ["sdf", "splat"],
        "min": 100,
        "max": 1000000,
        "default": 1000,
        "requires": {"live_snapshots": "periodic"},
        "help": "How often a periodic snapshot is made. Lower it to see more of the training, "
        "raise it to spend less GPU time.",
    },
    {
        "context": "train",
        "name": "fixed_light",
        "label": "Fixed light",
        "flag": "--fixed-light",
        "type": "bool",
        "trainers": ["sdf"],
        "default": False,
        "help": "Learns each photo's exposure and white balance, not a light per photo. Turn it on "
        "after walking round the object in room light or daylight; a turntable, flash or moving "
        "light ruins the shape. It gained 0.7 to 2.9 dB of base colour; on a vase it lost relief.",
    },
    {
        "context": "train",
        "name": "photo_colours",
        "label": "Exposure per photo",
        "flag": "--pipeline.model.use-ppisp",
        "type": "choice",
        "trainers": ["splat"],
        "choices": ["False", "True"],
        "default": "False",
        "help": "Learns the exposure and white balance of each photo. Set it to True for video "
        "from one camera whose brightness changes. In constant light it cost no quality.",
    },
    {
        "context": "train",
        "name": "photo_warp",
        "label": "Warp per photo",
        "flag": "--pipeline.model.use-calibration-warp",
        "type": "choice",
        "trainers": ["splat"],
        "choices": ["False", "True"],
        "default": "True",
        "help": "Learns a small distortion for each photo, which made phone video sharper near "
        "the filmed path. With exact cameras it costs a little quality.",
    },
    {
        "context": "export",
        "name": "resolution",
        "label": "Mesh resolution",
        "flag": "--resolution",
        "type": "choice",
        "trainers": ["sdf"],
        "choices": ["512", "1024", "1536", "2048"],  # sdf-extract-mesh wants multiples of 512
        "default": "1024",
        "help": "How finely the mesh is sampled from the trained shape. 2048 showed no more detail "
        "than 1024 and added noise. 512 with a 1024 texture took 189 s instead of 466 s.",
    },
    {
        "context": "export",
        "name": "target_num_faces",
        "label": "Triangles",
        "flag": "--target-num-faces",
        "type": "int",
        "trainers": ["sdf"],
        "min": 0,
        "max": 10000000,
        "default": 0,
        "help": "Reduces the mesh to this many triangles; 0 keeps them all. 500,000 looks the same "
        "as all and saves up to 2.5 min and file size. Below 200,000 detail is lost.",
    },
    {
        "context": "export",
        "name": "retopo",
        "label": "Rebuild from quads",
        "flag": "--retopo",
        "type": "choice",
        "trainers": ["sdf"],
        "choices": ["off", "instant"],
        "default": "off",
        "excludes": ["target_num_faces"],
        "help": "Rebuilds the mesh from quads with Instant Meshes, to sculpt, unwrap or rig it. "
        "It takes a few seconds and rounds edges by 0.2 to 0.3 mm on a 32 mm figure. Leave it off "
        "for printing and viewing.",
    },
    {
        "context": "export",
        "name": "retopo_target",
        "label": "Quads",
        "flag": "--retopo-target",
        "type": "int",
        "trainers": ["sdf"],
        "min": 1000,
        "max": 1000000,
        "default": 50000,
        "requires": {"retopo": "instant"},
        "help": "How many quads the rebuilt mesh has; as triangles they are about twice as many. "
        "200,000 stays closer to the original than 50,000.",
    },
    {
        "context": "export",
        "name": "num_pixels_per_side",
        "label": "Texture size",
        "flag": "--num-pixels-per-side",
        "type": "int",
        "trainers": ["sdf"],
        "min": 256,
        "max": 8192,
        "default": 2048,
        "help": "Width and height of the texture in pixels. Lower it for a faster export and a "
        "smaller file; the preview preset uses 1024.",
    },
    {
        "context": "export",
        "name": "delight",
        "label": "Remove lighting",
        "flag": "--delight",
        "type": "choice",
        "trainers": ["sdf"],
        "masked": True,
        "choices": ["none", "idarb"],
        "default": "none",
        "help": "Estimates colour and material without the light of the room. Use it for matte or "
        "plastic surfaces, not for dark or mirror-like metal. It needs about 11 GB of GPU memory "
        "and 6 s per photo, plus baking. The idarb weights state no licence.",
    },
    {
        "context": "export",
        "name": "also",
        "label": "Also export",
        "flag": "--method",
        "type": "choice",
        "trainers": ["nerf"],
        "choices": ["video", "poisson", "pointcloud"],
        "default": "video",
        "help": "The video is always made. poisson adds a mesh, which came out as shards on a "
        "room; pointcloud adds coloured points.",
    },
    {
        "context": "export",
        "name": "sog",
        "label": "SOG file",
        "flag": "--sog",
        "type": "bool",
        "trainers": ["splat"],
        "default": False,
        "help": "Also saves the splat in the small SOG format, for web pages. One splat took 2.6 "
        "MB instead of 55.6 MB as PLY.",
    },
    {
        "context": "export",
        "name": "clean_opacity",
        "label": "Lowest opacity",
        "flag": "--clean-opacity",
        "type": "float",
        "trainers": ["splat"],
        "min": 0,
        "max": 1,
        "default": 0,
        "help": "Removes Gaussians fainter than this, for a smaller file. 0.05 removed 5 to 62% "
        "of them, which can be visible.",
    },
    {
        "context": "export",
        "name": "no_clean",
        "label": "Skip cleaning",
        "flag": "--no-clean",
        "type": "bool",
        "trainers": ["sdf", "splat"],
        "default": False,
        "help": "Keeps the result as trained, with loose parts, what is left of the table, or a "
        "splat's floaters. Turn it on when cleaning removed something you need.",
    },
    {
        "context": "export",
        "name": "no_mask_trim",
        "label": "Skip mask trim",
        "flag": "--no-mask-trim",
        "type": "bool",
        "trainers": ["sdf"],
        "default": False,
        "help": "Keeps solid pieces that the photos' masks rule out, such as a white block under a "
        "base. Turn it on when trimming removed a part you need.",
    },
    {
        "context": "export",
        "name": "round_base",
        "label": "Round base",
        "flag": "--round-base",
        "off_flag": "--no-round-base",
        "type": "bool",
        "trainers": ["sdf"],
        "default": False,
        "help": "Gives a miniature's round base a smooth rim and underside in one colour and "
        "keeps the modelled top. A model without a round base stays as it is.",
    },
    {
        "context": "export",
        "name": "base_diameter",
        "label": "Base diameter (mm)",
        "flag": "--base-diameter",
        "type": "float",
        "trainers": ["sdf"],
        "min": 1,
        "max": 1000,
        "help": "The width of the figure's round base at the bottom, such as 25 or 40. The model "
        "gets its real size from it. Without it the shape is right and the size is not.",
    },
    {
        "context": "export",
        "name": "matte",
        "label": "Matt paint",
        "flag": "--matte",
        "off_flag": "--no-matte",
        "type": "bool",
        "trainers": ["sdf"],
        "default": False,
        "help": "Makes the whole mesh matt: metalness 0, roughness 0.72. Training takes much paint "
        "for metal, which shines under a lamp. Turn it off for real metal objects.",
    },
    {
        "context": "export",
        "name": "photo_detail",
        "label": "Detail from photos",
        "flag": "--photo-detail",
        "type": "bool",
        "trainers": ["sdf"],
        "default": False,
        "help": "Puts the photos' fine detail, such as eyes and mail, on the trained colour; it "
        "shows close up only. Needs sharp photos; a glint can stay in the paint. A few minutes.",
    },
    {
        "context": "export",
        "name": "lod",
        "label": "Coarser copies (triangles)",
        "flag": "--lod",
        "type": "string_list",
        "trainers": ["sdf"],
        "help": "For levels of detail: one more copy of the mesh for each number, such as 10000, "
        "with the same textures. The finest level is the mesh itself. Each copy takes seconds.",
    },
    {
        "context": "export",
        "name": "no_web_copy",
        "label": "Skip web copy",
        "flag": "--no-web-copy",
        "type": "bool",
        "trainers": ["sdf"],
        "default": False,
        "help": "Leaves out the compressed copy of the mesh for web pages. One copy took 9 MB "
        "where the mesh took 60 MB.",
    },
    {
        "context": "export",
        "name": "no_sheet",
        "label": "Skip picture sheet",
        "flag": "--no-sheet",
        "type": "bool",
        "trainers": ["sdf"],
        "default": False,
        "help": "Leaves out the picture of two photos beside the model, with the model from the "
        "sides and from above.",
    },
]


def trainer(model: str) -> str:
    """The trainer family of a preset's method; run.sh routes splats and NeRFs to ns-train."""
    if "splat" in model:
        return "splat"
    return "nerf" if "nerf" in model else "sdf"


def overrides(
    kind: str, needs_masks: bool, chosen: dict[str, str], config: list[str], export: list[str]
) -> list[dict[str, Any]]:
    """The overrides a preset of trainer KIND allows; one that needs masks drops mask `none`, and
    what the preset sets is the default: the value of an override in CHOSEN, and of its CONFIG and
    EXPORT arguments, where a switch is on and others take the value."""
    allowed = []
    preset_args = {"train": config, "export": export}
    for override in OVERRIDES:
        if kind not in override.get("trainers", [kind]) or (
            override.get("masked") and not needs_masks
        ):
            continue
        entry = {k: v for k, v in override.items() if k not in ("trainers", "masked")}
        if needs_masks and entry["name"] == "mask":
            entry["choices"] = [c for c in entry["choices"] if c != "none"]
            entry["default"] = "rembg"
        if chosen.get(entry["name"]):
            entry["default"] = chosen[entry["name"]]
        args = preset_args.get(entry["context"], [])
        if entry["flag"] in args:
            if entry["type"] == "bool":
                entry["default"] = True
            else:
                value = args[args.index(entry["flag"]) + 1]
                convert = {"int": int, "float": float}.get(entry["type"], str)
                entry["default"] = convert(value)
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
        record = records[i : i + _FIELDS]
        name, purpose, evidence, model, masks, mask, steps, enlarge, prior, config, export = record
        chosen = {"mask": mask, "enlarge": enlarge, "normal_prior": prior}
        kind = trainer(model)
        needs_masks = masks == "required"
        presets.append(
            {
                "name": name,
                **PRESETS.get(name, {"label": name, "help": purpose}),  # a file of the user's own
                "purpose": purpose,
                "evidence": evidence,
                "model": model,
                "trainer": kind,
                "steps": int(steps),
                "needs_masks": needs_masks,
                "default_for": {masked: "masked", unmasked: "unmasked"}.get(name),
                "overrides": overrides(kind, needs_masks, chosen, config.split(), export.split()),
                "fields": FIELDS,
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
