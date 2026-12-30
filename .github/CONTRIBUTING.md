# Contributing to mini-mesh

Thanks for your interest in contributing! This document covers development setup and guidelines.

## Development Setup

### Prerequisites

- Python 3.11 or 3.12
- [uv](https://github.com/astral-sh/uv) (recommended) or pip
- [shellcheck](https://www.shellcheck.net/) for shell script linting

### Quick Start

```bash
# Clone the repository
git clone https://github.com/hummat/mini-mesh.git
cd mini-mesh

# Install development dependencies
make deps        # or: uv sync --group dev

# Run all checks (format, lint, type check, tests)
make check       # or: scripts/lint.sh
```

### Running Tests

```bash
# Run the quick tests
make test

# Run all tests, as CI does
make test-all

# Run specific test
uv run pytest tests/ -k test_name -v

# Individual checks
make fmt         # format code (ruff)
make lint        # lint (shellcheck + ruff)
make type        # type check (pyright)
```

## Code Style

### Bash Scripts

- 2-space indentation
- `set -e` at the top of scripts
- `snake_case` for variables and functions
- Quote variables: `"$var"` not `$var`
- Use `[[ ]]` for conditionals

### Python

- 4-space indentation
- Type hints for function signatures
- Follow the patterns of the file you edit
- Run `ruff check` and `pyright` before committing

### Configuration Files

- Presets are shell files in `config/`, one per use case, named after the use case
- A new preset needs a measurement behind it; see `docs/agent/code_conventions.md`

## Architecture

Before making changes, read the architecture docs:

- `docs/agent/architecture.md` - Pipeline structure and single source of truth
- `docs/agent/code_conventions.md` - Detailed style guide
- `docs/agent/testing_patterns.md` - Testing approach

### Key Principle: Single Source of Truth

`scripts/run.sh` is the canonical reference for the pipeline. When adding flags:

1. Add to `scripts/run.sh` first
2. Add it to the catalogue in `scripts/presets.py` if the app should offer it, with a `label` and a `help` text for its tooltip
3. Update `docker/run.sh` if needed
4. Document it in `docs/usage.md` or `docs/options.md`

## Issues & Project Board

- **Issue templates**: Use the [bug report](https://github.com/hummat/mini-mesh/issues/new?template=bug_report.yml) or [feature request](https://github.com/hummat/mini-mesh/issues/new?template=feature_request.yml) form
- **Labels**: Area and priority labels are defined in `.github/labels.yml`; area labels are auto-applied from issue form dropdowns
- **Project board**: [3D Reconstruction Pipeline](https://github.com/users/hummat/projects/4) — cross-repo board covering mini-mesh, sdfstudio, and dependencies

## Pull Request Process

1. **Create an issue first** for non-trivial changes
2. **Fork and branch** from `main`
3. **Make your changes** following the style guide
4. **Run `make check`** - all checks must pass
5. **Update documentation** if adding/changing features
6. **Submit PR** using the template

### Commit Messages

Use [Conventional Commits](https://www.conventionalcommits.org/) format:

```
type(scope): description
```

**Types:** `feat`, `fix`, `docs`, `refactor`, `perf`, `test`, `chore`, `ci`

**Examples:**
```
feat(export): Add glTF compression option
fix(viewer): Handle missing video file gracefully
docs: Update installation instructions
chore: Bump sdfstudio to v0.8.0
```

See [docs/agent/releases.md](../docs/agent/releases.md#conventional-commits) for full details.

## What to Contribute

### Good First Issues

- Documentation improvements
- Adding test coverage
- Bug fixes with clear reproduction steps

### Feature Ideas

- New model configurations
- Export format options
- UI improvements

### Before Starting Large Features

Please open an issue first to discuss the approach. This helps avoid duplicate work and ensures the feature aligns with project goals.

## Docker

Build takes 1-2 hours (compiles COLMAP, GLOMAP, tiny-cuda-nn with CUDA support).

```bash
docker/build.sh local   # Recommended: auto-detects your GPU
docker/build.sh full    # Multi-GPU support (~18GB)
docker/build.sh slim    # Core only, no optional deps (~14.5GB)
```

Run `docker/build.sh --help` for all options. Each build ends by running `docker/test.sh`
on the new image; a failed check fails the build.

## Questions?

- Open a [Discussion](https://github.com/hummat/mini-mesh/discussions) for questions
- Check existing [Issues](https://github.com/hummat/mini-mesh/issues) for known problems
