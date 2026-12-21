# Architecture

## Layout
```
.
├── AGENTS.md                 # agent instructions
├── CLAUDE.md                 # this repo's specific guidelines
├── scripts/                  # CLI entrypoints and orchestration
│   ├── run.sh                # single source of truth for pipeline
│   ├── train.sh              # config resolution and training dispatch
│   ├── export.sh             # mesh extraction and texturing
│   ├── mesh_frame.py         # SDF run's cameras, masks and SfM transform in the mesh frame (needs sdfstudio)
│   ├── clean_mesh.py         # SDF mesh cleanup: small parts, table cut + cap, table carve -> mesh.clean.glb
│   ├── idarb_delight.py      # export --delight idarb: IDArb maps per frame, bake to *.idarb.glb
│   ├── camera_path.py        # run's photo cameras as a Nerfstudio camera path (docs/blender.md)
│   ├── ffmpeg.sh             # video frame extraction
│   ├── sfm.sh                # structure-from-motion (COLMAP/GLOMAP)
│   ├── dl_sfm.sh             # advanced SfM methods (hloc/vggsfm)
│   ├── batch.sh              # sequential batch wrapper around run.sh/docker/run.sh
│   ├── scene.sh              # multi-video same-scene assembler around run.sh/docker/run.sh
│   └── lint.sh               # runs all checks (shellcheck/ruff/pyright/pytest)
├── config/                   # training presets
│   ├── defaults.sh           # base defaults for all model types
│   └── *.sh                  # one use-case preset per file (MODEL, STEPS, SCHEDULE, CONFIG, ...)
├── docker/                   # container runtime
│   ├── Dockerfile            # canonical image build
│   ├── run.sh                # docker wrapper around scripts/run.sh
│   └── Dockerfile_bak        # legacy backup (do not edit)
├── webui.py                  # Gradio UI and local run launcher (wraps scripts/run.sh)
├── web.py                    # alias to webui.py
├── pyproject.toml           # Python config (hatchling build, dev deps, tooling)
├── tests/                    # unit tests for webui.py
│   ├── conftest.py           # shared fixtures
│   └── test_webui.py         # command construction/validation tests
└── README.md                 # project documentation
```

## Package Manager
```bash
uv sync --group dev           # install deps from lock
uv run <cmd>                # run command in venv
```

## Pipeline Stages
The `run.sh` script orchestrates a 5-stage pipeline:
1. **video**: Extract frames from video (via `ffmpeg.sh`)
2. **sfm**: Structure-from-motion reconstruction (via `sfm.sh` or `dl_sfm.sh`)
3. **process**: Data preprocessing (masking, transforms.json generation)
4. **train**: Train 3D model (via `train.sh` dispatching to sdf-train or ns-train)
5. **export**: Extract and texture mesh (via `export.sh`; `--retopo instant` remeshes to quads with
   Instant Meshes in between, `mesh_retopo.ply`); SDF exports then run `mesh_frame.py` and
   `clean_mesh.py` (unless `--no-clean`) and, with `--delight idarb`, `idarb_delight.py`

## Single Source of Truth
- `scripts/run.sh` defines the complete pipeline contract: contexts, flags, skip/overwrite semantics
- All other entrypoints (`docker/run.sh`, `webui.py`, `scripts/batch.sh`, `scripts/scene.sh`) are thin wrappers around it
- Do not duplicate pipeline logic; extend `run.sh` patterns instead

## Web UI

`webui.py` is a local single-user Gradio workbench around `scripts/run.sh` and
`docker/run.sh`. It builds argv without `shell=True`, starts at most one active
pipeline run, streams stdout/stderr into the page, exposes a stop action, tracks
the five `run.sh` stage banners, and previews discovered mesh artifacts through
Gradio's native 3D model component. Keep pipeline semantics in `scripts/run.sh`;
the UI should only translate form state into the existing command contract.

## Presets
- Each `config/<name>.sh` other than `defaults.sh` is a use-case preset; the header of `config/object.sh`
  documents its variables (PURPOSE, EVIDENCE, MODEL, MASKS, STEPS, SCHEDULE, PROCESS, CONFIG, EXPORT)
- `scripts/preset.sh` resolves and loads presets and scales SCHEDULE ends with `--steps`;
  `scripts/presets.py` prints them (`run.sh --list-presets [--json]`, read by the planned viewer)
- `scripts/run.sh` picks the preset (`object` on masked data, `unmasked` otherwise) and adds its PROCESS and
  EXPORT args; `scripts/train.sh` loads it again and dispatches:
  - SDF models → `sdf-train` (SDFStudio)
  - NeRF/splat models → `ns-train` (Nerfstudio)
- `config/defaults.sh` provides base defaults for all model types

## Dependencies

See [`dependencies.md`](dependencies.md) for the full dependency map, including
which projects are forked, what the forks change, and pinned versions.

## Data Flow
```
video/images → ffmpeg.sh → images/ → sfm.sh → sparse/ → process → transforms.json
multi-video → scene.sh ───────┘                                → images_masked/
                                                               → train/ → export → mesh.ply + textures
```
