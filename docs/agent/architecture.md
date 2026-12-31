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
│   ├── clean_mesh.py         # SDF mesh cleanup: small parts, mask trim, table cut + cap, table carve -> mesh.clean.glb
│   ├── idarb_delight.py      # export --delight idarb: IDArb maps per frame, bake to *.idarb.glb
│   ├── web_copy.py           # compressed copy of the final mesh, every triangle kept -> *.web.glb
│   ├── camera_path.py        # run's photo cameras as a Nerfstudio camera path (docs/blender.md)
│   ├── ffmpeg.sh             # video frame extraction
│   ├── sfm.sh                # structure-from-motion (COLMAP/GLOMAP)
│   ├── dl_sfm.sh             # advanced SfM methods (hloc/vggsfm)
│   ├── events.py, events.sh  # what the pipeline reports to the app
│   ├── score_run.sh          # run bound to a benchmark scene: pipeline, then benchmark.py score
│   ├── batch.sh              # sequential batch wrapper around run.sh/docker/run.sh
│   ├── scene.sh              # multi-video same-scene assembler around run.sh/docker/run.sh
│   ├── shots.py              # which shot a frame belongs to, by name: cameras per shot, SAM 3 per shot
│   └── lint.sh               # runs all checks (shellcheck/ruff/pyright/pytest)
├── config/                   # training presets
│   ├── defaults.sh           # base defaults for all model types
│   └── *.sh                  # one use-case preset per file (MODEL, STEPS, SCHEDULE, CONFIG, ...)
├── docker/                   # container runtime
│   ├── Dockerfile            # canonical image build
│   ├── run.sh                # docker wrapper around scripts/run.sh
│   └── Dockerfile_bak        # legacy backup (do not edit)
├── viewer/                   # the app in the browser
│   ├── backend/mini_mesh_viewer/  # web service, run supervisor, artifact and frame readers
│   ├── protocol/             # JSON Schema generated from protocol.py
│   └── web/                  # TypeScript client
├── pyproject.toml           # Python config (hatchling build, dev deps, tooling)
├── tests/                    # pytest suite: scripts, Docker wrappers, app backend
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
- All other entrypoints (`docker/run.sh`, `viewer/`, `scripts/batch.sh`, `scripts/scene.sh`) are thin wrappers around it
- Do not duplicate pipeline logic; extend `run.sh` patterns instead

## The app

`mini-mesh-viewer` (`viewer/backend/mini_mesh_viewer`) serves the TypeScript app in `viewer/web`.
`runs.py` builds the `run.sh` argv from a preset and the overrides `run.sh --list-presets --json`
allows, and rejects everything else. A detached supervisor per attempt (`supervise.py`) starts the
pipeline, turns the producers' records (`scripts/events.py`) into one numbered
journal, and stops the processes and the container. What it acts on comes from private records in
`$XDG_STATE_HOME/mini-mesh` (`registry.py`); run directories in datasets are untrusted and only shown. The web service only reads these files, so it
can be restarted at any time. Keep pipeline semantics in `scripts/run.sh`. The design and its
reasons are in [`viewer_design.md`](../viewer_design.md).

## Presets
- Each `config/<name>.sh` other than `defaults.sh` is a use-case preset; the header of `config/object.sh`
  documents its variables (PURPOSE, EVIDENCE, MODEL, MASKS, STEPS, SCHEDULE, HULL_PHOTOS, ENLARGE, NORMAL_PRIOR,
  PROCESS, CONFIG, EXPORT)
- `scripts/preset.sh` resolves and loads presets and scales SCHEDULE ends with `--steps`;
  `scripts/presets.py` prints them (`run.sh --list-presets [--json]`, read by the app)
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
