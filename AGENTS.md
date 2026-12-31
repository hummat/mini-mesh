# Repository Guidelines

This file is the single source of truth for agent instructions in this repo. Claude Code reads it from version 2.1.277
on; for an older one put `@AGENTS.md` into a `CLAUDE.md`, which git ignores.

## Which job is it?

- **Turn photos, a video or a picture into a 3D model:** read `docs/agent/reconstructing.md` and follow it. It covers
  every kind of input, the pictures to check at each step and the fix for each fault. The rest of this file is about
  changing the code.
- **Change mini-mesh:** go on here.

## Conventions

Read relevant `docs/agent/` files before proceeding:
- `workflow.md` — **read before creating issues, PRs, or branches** (templates, labels, naming)
- `code_conventions.md` — **read before writing code** (style, typing, minimal diffs)
- `architecture.md` — read before modifying pipeline or structure
- `dependencies.md` — read before changing dependencies, forks, or Docker builds
- `testing_patterns.md` — read before writing tests
- `releases.md` — read before releasing (conventional commits, git-cliff)
- `project_page.md` — read before changing the project page or adding a model to its gallery
- `reconstructing.md` — **read before turning photos, a video or a picture into a model for the user** (route, checks,
  where the result goes so that the app shows it)

---

## Check what is known first

Before you propose, benchmark or build a reconstruction setting, or call one untested, search the measured results:
`docs/choosing_settings.md`, `docs/recon_and_generation.md`, `docs/options.md`, `docs/benchmark.md`, and the issues,
closed ones too (`gh issue list --state all --search "..."`). Say what they show, for or against, with the numbers, and
run only what is still open.

## This repository is public

So are its issues, pull requests, releases, images and project page. Put in only what is ours to show: own objects and
places, made-up test data, or models with an open licence and their credit. No names, photos, scans or generated models
of commercial miniatures, games or films, no frames of other people's videos, and no local paths.

## Project Overview

- **Type:** Video-to-3D mesh reconstruction pipeline
- **Entry point:** `scripts/run.sh` (single source of truth for pipeline contract)
- **Goal:** Convert videos to textured 3D meshes via SfM → neural reconstruction → export

## Architecture & Key Files

Pipeline orchestrated by Bash scripts (`scripts/`). Configuration in `config/*.sh`.

- `scripts/run.sh` — canonical pipeline entry point
- `config/defaults.sh` — base defaults for all model types; the other `config/*.sh` are use-case presets, `miniature-best` and `object-best` those for the final model (`scripts/preset.sh` loads them, `scripts/presets.py` lists them); `train --preset` resolves bare names in `config/` only, a custom file needs a path with `/`
- `viewer/` — the app in the browser (`mini-mesh-viewer`): `backend/mini_mesh_viewer/runs.py` turns a preset and its overrides into a run.sh command, `supervise.py` owns the process and writes the journal, `viewer/web/` is the TypeScript client; design in `docs/viewer_design.md`
- `viewer/web/site/` — the project page and gallery on GitHub Pages: `models.json` lists what is public, `cli.ts` adds, removes, builds and uploads; it draws with the app's own `viewer/web/src/render/` (`docs/agent/project_page.md`)
- `scripts/events.{py,sh}` — records the pipeline writes for the app when `MINI_MESH_ATTEMPT_DIR` is set, nothing otherwise
- `docker/run.sh` — Docker wrapper for run.sh; `docker/common.sh` holds the shared defaults (X11 off unless `--show`, viewer port on 127.0.0.1, only the model caches mounted, tokens forwarded per feature). Keep them least-privilege
- `scripts/clean_splat.py` — post-export splat filter (floaters off the photo path; opacity and crop when asked)
- `scripts/mesh_frame.py` — writes `mesh_frame.json` (training cameras, masks, SfM transform in the SDF mesh frame)
- `scripts/clean_mesh.py` — SDF mesh cleanup: drops small parts the masks don't support, trims solid pieces they rule out, cuts at the table plane, caps the cut (`mesh.clean.glb`)
- `scripts/web_copy.py` — compressed copy of the final mesh for web pages (`*.web.glb`); keeps every triangle, so never call `gltf-transform optimize` for it. Shared with the app's preview export (`viewer/backend/mini_mesh_viewer/web_copy.py`)
- `scripts/idarb_delight.py` — `export --delight idarb`: IDArb maps per frame (`predict`, GPU, runs under `IDARB_PYTHON`) and bake onto the mesh (`bake`)
- `scripts/nerf_view.py` — answers the app's camera with pictures of a finished NeRF; started and stopped by `viewer/backend/mini_mesh_viewer/nerf.py`
- `scripts/camera_path.py`: writes a run's photo cameras as a Nerfstudio camera path in the export's frame, for Blender (`docs/blender.md`)
- `scripts/sam3_masks.py` — SAM 3 text-prompted background masks (`process --mask sam3`)
- `scripts/enlarge.py` — `process --enlarge`: the processed photos at twice their size with doubled intrinsics;
  `psrt.py` runs the upscaler, whose code and weights have no licence and are fetched by `fetch_models.py`
- `scripts/shots.py` — reads a frame's shot from its name (`video --shots`, `scene.sh`), for `sfm --cameras` and SAM 3; `scripts/sharp_frames.py` finds the cuts
- `scripts/object_bound.py` — masked `process`: carves the visual hull from the masks and writes `object_bound` into `transforms.json` (the fork scales the object by it; `train --object-radius`)
- `scripts/one_ring.py` — `train` with an object preset: all photos at one low height, all the way round (elevation, its spread and the widest azimuth gap about the object bound's centre), then the surface starts from the visual hull
- `scripts/prep_viewer.py` — end of `process`: the data behind the app's Prep view and `prep.html` (poses, SfM points, mask hull, per-frame masks against the hull, flagged frames first), and `prep.jpg`, the same check as one picture (`--picture`). `mini-mesh-viewer export --inputs-only` writes `prep.html` next to `transforms.json`; a failure only warns
- `scripts/create.py` — models from one or a few pictures (`docs/create.md`, formats in `docs/create_design.md`): project state, review of missing sides, call of the generator, clean-up, label, and the one-photo recipe (`photo`: drawn sides, then Tripo); `create_cameras.py` places the pictures; `generators/<name>/` installs and runs a generator outside mini-mesh's environment, and its weights and code are never bundled
- `scripts/benchmark_viewer.py` — lays scored benchmark runs out for the app's Compare view

Key flows:
- `video` → extract frames (ffmpeg)
- `sfm` → structure from motion (COLMAP/GLOMAP/HLoc/VGGSfM)
- `process` → prepare data for training
- `train` → neural surface reconstruction (sdfstudio)
- `export` → extract and texture mesh (`--retopo instant`: quad remesh to `mesh_retopo.ply` first, off by default; `--target-num-faces 0` = keep every triangle, the default); splat exports lose their floaters in `clean_splat.py` (plus what `--clean-*` flags ask for), SDF meshes are cleaned by `clean_mesh.py` (`--no-clean` skips both)

## Commands

```bash
# Install
make deps                    # frozen dev deps + git hooks
uv sync --frozen --group dev  # explicit uv equivalent
pip install -e ".[dev]"       # editable + dev tools

# Run pipeline
scripts/run.sh /path/to/input [video|sfm|process|train|export ...]
docker/run.sh /path/to/input [same options]

# Dev (use Makefile or directly)
make check                    # fmt-check + lint + type + test (rewrites nothing)
scripts/lint.sh               # shellcheck + ruff + pyright + pytest

# Tests
uv run pytest tests/ -k foo   # run specific test
```

## Project-Specific Style

- Python >= 3.11; lines ≤ 120 chars (see `[tool.ruff]`)
- Bash: 2-space indent, `set -e`, quote variables
- Keep `scripts/run.sh` as canonical reference; when changing flags update `docker/run.sh`, `docs/usage.md` or `docs/options.md` and, for a flag the browser should offer, the catalogue in `scripts/presets.py`

## Commit Guidelines

Use [Conventional Commits](https://www.conventionalcommits.org/):

```
type(scope): description
```

Types: `feat`, `fix`, `docs`, `refactor`, `perf`, `test`, `chore`, `ci`

Examples:
```
feat(export): Add glTF compression option
fix(viewer): Handle missing video file gracefully
docs: Update installation instructions
```

See `docs/agent/releases.md` for full details.

## Code Workflow

1. **Before editing**: read files first; understand existing code
2. **After code changes**: `make check` (or `scripts/lint.sh`)
3. **Doc check**: explicitly verify if docs need updating
4. **Pipeline changes**: update `docs/usage.md` or `docs/options.md`, `scripts/presets.py` (what the app offers, with `label` and `help` for its tooltip), Docker wrappers
5. **Reconstruction changes** (defaults, configs, sampling, losses, masks): tests show that the code
   runs, not that it reconstructs better. Benchmark the change on the scenes `docs/benchmark.md`
   ("Choosing scenes") picks for it, fixed before the runs, and on every scene before it becomes a
   default
6. **Finished options ship opt-in**: a reconstruction option with a stated motivation (a paper, or a
   measured failure it targets), unit tests and a benchmark screen merges even when the screen showed
   no gain. It defaults off, and the docs next to the flag give the motivation and the measured result
   (scenes, steps, change). Defaults change only through item 5; half-built or unmotivated code does
   not merge.
7. A finding is done only when it is a default, a preset value or an option in both the command line and the app.
