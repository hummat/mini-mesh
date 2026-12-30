# Testing Patterns

## Toolchain
- **Runner**: pytest
- **Coverage**: pytest-cov (target: ≥80%)
- **Types**: pyright (must pass, 0 errors)
- **Lint**: ruff
- **Shell**: shellcheck
- **Package manager**: uv
- **All-in-one**: `make check` (format, lint, type checking and the quick tests; CI uses `scripts/lint.sh`)

## Commands
```bash
# Makefile targets (preferred)
make check       # fmt + lint + type + test (all-in-one)
make fmt         # format code (ruff)
make lint        # lint (shellcheck + ruff)
make type        # type check (pyright)
make test        # quick tests (pytest, without those marked slow)
make test-all    # all tests, with the coverage gate

# Direct uv commands (when you need specific options)
uv run pytest tests/ -v               # verbose output
uv run pytest tests/ -k test_name     # run specific tests
uv run pytest tests/ --cov-report=term-missing
npm test --prefix viewer/web           # the app's web client
```

## Quick and Slow Tests
`make test` and `make check` run the quick set, every test without the `slow` marker, in parallel and without
coverage. All tests run with the 80% coverage gate in `make test-all`, in `scripts/lint.sh` (what CI runs) and in
`make release`. A plain `uv run pytest` runs what you select, without coverage.

Mark a test `slow` when it starts the whole pipeline script (`scripts/run.sh`), even against stub tools, or takes
more than about 1 s on an idle machine. Use `pytestmark = pytest.mark.slow` when that holds for a whole file.
After changing what a slow test covers, run it by name or run `make test-all`.

## Package Management
```bash
make deps                    # install frozen dev deps and git hooks (preferred)
uv sync --frozen --group dev # dependency sync only, without hook setup
uv add <package>             # add dependency
uv run <command>             # run in uv environment
```

## Test Organization
- One file per script or app module: `tests/test_<name>.py`; the web client's tests are under `viewer/web/`
- Core CI installs only the default/dev dependency set. Tests that need optional
  ML packages such as Torch must import them lazily with `pytest.importorskip`
  inside the specific test or fixture, never at module import time.

## App Test Data
- `viewer/fixture/data/` is a small rendered dataset with a recorded run and a comparison; `viewer/fixture/make.py`
  writes it, so change the script and regenerate rather than editing the files
- `viewer/fixture/make_gallery.py OUT` adds further runs and captures to a copy of it, for the gallery;
  `live.py --gallery --running` serves that with a run in progress
- `make web-check` tests the web client; `npm run e2e --prefix viewer/web` opens exports of the test data in Chromium
  and Firefox with the network off, and follows a pretended training (`viewer/fixture/live.py`) in the running app
- `npm run quality --prefix viewer/web` compares path-traced pictures with long references; it needs a graphics card
  with WebGPU and takes about two minutes, so run it by hand after changing `render/still.ts` or its libraries
- `scripts/check_wheel.sh` installs the wheel into an empty environment, serves the test data and exports it

## What Gets Tested
- The commands that `run.sh`, the Docker wrappers and the app build, up to the start of the real tools
- The run lifecycle (`tests/test_supervise.py`): a stand-in pipeline whose web service, supervisor or container
  dies or is stopped, with no event lost or doubled and no process left
- NOT the underlying 3D reconstruction pipeline (that's integration territory)

## Integration Validation
To validate the end-to-end pipeline:
1. Run a small example: `scripts/run.sh scene.mp4 video --fps 2 sfm --method glomap process --mask sam3 train --preset preview export --resolution 512`
2. Verify outputs:
   - `images/`, `sparse/`, `transforms.json`, `train/<exp>/<model>/run/config.yml` created
   - `mesh.ply` and textures written in experiment directory

## When You Touch What the Pipeline Reports
- Records from `scripts/events.py` must validate against `viewer/backend/mini_mesh_viewer/protocol.py`
  (`tests/test_events.py`); after a protocol change run `make protocol`
- Without `MINI_MESH_ATTEMPT_DIR` the scripts must behave as before

## When You Touch Bash/Docker
- Test both `scripts/run.sh` and `docker/run.sh` where relevant
- Run `shellcheck` on modified shell scripts
