# Code Conventions

## Bash (scripts/)
- Shebang: `#!/usr/bin/env bash`
- Always include `set -e`
- Indentation: 2 spaces
- Naming: lowercase with underscores (`video_input_dir`, `run_sfm_step`)
- Extend existing case/flag patterns in `scripts/run.sh`; don't invent new ones
- Load presets through `scripts/preset.sh` (`load_preset`), not with a bare `source`

## Python (scripts/, viewer/backend/, tests/)
- Indentation: 4 spaces
- Type hints from `typing` module where useful
- Snake_case names
- Follow Zen of Python

## Presets (config/*.sh)
- One file per use case, with the variables `config/object.sh` documents; PURPOSE and EVIDENCE are one line each
- A new preset needs a measurement behind it, a row in the README preset table and in `docs/choosing_settings.md`,
  and an argv that `sdf-train`/`ns-train` accepts

## Python Config (pyproject.toml)
- Build backend: hatchling
- Dev deps in `[dependency-groups]` for uv sync
- Tool config: pytest, coverage, ruff, pyright

## Making Changes
- Minimal diffs; don't reformat unrelated code
- Match existing patterns in the file you're editing
- For multi-file edits: label filenames clearly, keep changes localized
- When adding/modifying flags: update `docs/usage.md` or `docs/options.md`, `AGENTS.md`, `scripts/presets.py` (what the app offers, with `label` and `help` for its tooltip), and Docker wrappers
- Keep old spellings/semantics working; add new flags instead of repurposing

## Principles
- KISS principle: simplest solution that works
- No new heavy dependencies when Bash/Docker/SDFStudio CLI are sufficient
- Backward compatible unless explicitly requested
- Treat `docker/Dockerfile` as canonical; avoid `Dockerfile_bak`
