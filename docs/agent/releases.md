# Releases

## Prerequisites

```bash
# Check if git-cliff is installed
git-cliff --version || cargo install git-cliff  # or: brew install git-cliff
```

## Creating a Release

```bash
# 1. Bump version in pyproject.toml
# 2. Generate changelog
git cliff --tag v0.X.Y -o CHANGELOG.md

# 3. Commit version bump and changelog
git add pyproject.toml CHANGELOG.md
git commit -m "chore(release): prepare v0.X.Y"

# 4. Run checks and push the release tag
make release VERSION=0.X.Y
```

The `make release` target runs `scripts/release.sh`, which verifies a clean tree,
checks that `VERSION` matches `pyproject.toml` and that an existing `v0.X.Y` tag
points at HEAD, runs `make check` (which checks formatting without rewriting
files), verifies the tree is still clean, creates the tag if needed, and pushes
the commit and tag. The tag push triggers `.github/workflows/release.yml`, which
creates the GitHub release from `git-cliff`.

## Changelog Generation

```bash
# Generate full changelog
git cliff -o CHANGELOG.md

# Preview unreleased changes
git cliff --unreleased

# Generate notes for specific release
git cliff --latest --strip header
```

## Version Bumping

Manual bump in `pyproject.toml`:

- Pre-1.0: minor = breaking, patch = non-breaking
- Post-1.0: semver (major.minor.patch)

## Conventional Commits

**Required format:** `type(scope): description`

| Type | Purpose | Version Impact |
|------|---------|----------------|
| `feat:` | New feature | Minor bump |
| `fix:` | Bug fix | Patch bump |
| `docs:` | Documentation only | Patch bump |
| `refactor:` | Code restructure, no behavior change | Patch bump |
| `perf:` | Performance improvement | Patch bump |
| `test:` | Adding/updating tests | Patch bump |
| `chore:` | Build, CI, tooling | Patch bump |
| `ci:` | CI configuration | Patch bump |
| `revert:` | Revert previous commit | Depends |

**Scope** (optional): Component affected, e.g., `fix(export):`, `feat(viewer):`

**Breaking changes:** Add `!` after type or include `BREAKING CHANGE:` in body:
```
feat!: Remove deprecated config option
feat(export)!: Change default resolution
```

## Examples

```
feat: Add new texturing options to export script
fix(export): Handle missing argument values gracefully
docs: Update installation instructions
chore: Bump sdfstudio to v0.9.0
refactor(viewer): Simplify config loading
ci: Fix shellcheck to follow sourced files
```

## Commit Validation

Conventional commit format is enforced at two levels:

- **Local hook** (`scripts/hooks/commit-msg`) — rejects non-conforming messages instantly. Auto-installed by `make deps` (via `scripts/deps.sh`).
- **CI check** (`commit-lint` job in `.github/workflows/ci.yml`) — validates all PR commits. Safety net for contributors who bypass the local hook.

## Key Files

- `cliff.toml` — git-cliff changelog config
- `pyproject.toml` — version source of truth
- `scripts/hooks/commit-msg` — local commit validation

## Docker Image Publishing

Docker images are built and pushed locally (CUDA compilation is slow and requires GPU).

### When to Rebuild

**Not every code release needs a new image.** The image provides the environment
(CUDA, COLMAP, sdfstudio). The wrappers mount the checkout by default, while the
image also carries a baked copy of `scripts/` and `config/`, which the GPU test
stage runs.

Rebuild when:
- Dockerfile changes
- Base dependencies change (COLMAP, GLOMAP, sdfstudio versions)

### Build Variants

```bash
docker/build.sh full    # Multi-GPU, all deps (~18GB)
docker/build.sh slim    # Multi-GPU, core only (~14.5GB)
docker/build.sh local   # Single GPU, native optimizations (don't publish!)
```

| Variant | Tag | Size | GPU Support | Optional Deps |
|---------|-----|------|-------------|---------------|
| `full` | `hummat/mini-mesh:latest` | ~18GB | GTX 16xx / RTX 20xx – RTX 40xx, H100/H200 | Yes |
| `slim` | `hummat/mini-mesh:slim` | ~14.5GB | GTX 16xx / RTX 20xx – RTX 40xx, H100/H200 | No |
| `local` | `hummat/mini-mesh:local` | ~8GB | Your GPU only | Yes |

**Options:**
```bash
docker/build.sh local --cuda-arch 89   # Explicit compute capability
docker/build.sh local --cuda-arch 8.9+PTX  # Local build with PyTorch-extension PTX fallback
docker/build.sh full --max-jobs 4      # Limit parallel jobs
docker/build.sh slim --no-gui          # Headless COLMAP
```

### Publish Workflow

Only images that passed both test stages are published, and they are published by
image ID, so a tag cannot point at something other than what was tested.

```bash
# 1. Build; each build runs the CPU test stage on the new image and fails with it
docker/build.sh full
docker/build.sh slim

# 2. Qualify both images on a GPU
docker/test.sh --gpu "$(cat .docker-build/full.iid)"
docker/test.sh --gpu "$(cat .docker-build/slim.iid)"

# 3. Login to registries (one-time setup)
docker login                      # Docker Hub
docker login ghcr.io -u USERNAME  # GHCR (use GitHub PAT with packages:write)

# 4. Tag and push to both registries
docker/publish.sh <version>
```

`docker/build.sh` writes the ID of the image it built to `.docker-build/<variant>.iid`.
`docker/test.sh [--gpu] <image>` runs:

- **CPU stage** (every image, no GPU): `pip check` in the system environment and the
  IDArb venv; the lock files in `/opt/mini-mesh/lock` installed exactly, with nothing
  installed that no lock file lists; the torch and CUDA versions; the sdfstudio fork's
  fast tests at the installed commit against the installed package; on the full image,
  the imports of SAM 3, the Nerfstudio methods, hloc, VGGSfM, rembg and IDArb; and no
  unresolved shared libraries in the native extensions.
- **GPU stage** (`--gpu`): tiny-cuda-nn, nvdiffrast and (full) gsplat and rembg on CUDA,
  then a 200-step `train --preset asset-pbr --steps 200` and export through
  `docker/run.sh` on a synthetic scene, checking the logged metrics, the eval images, the
  final checkpoint and the textured GLB.

Each passing stage writes `.docker-build/qualified/<image id>.cpu` or `.gpu`.
`docker/publish.sh VERSION` requires a clean worktree, `VERSION` equal to
`pyproject.toml`, both records for both built images and their revision label equal to
HEAD. It pushes `VERSION` and `VERSION-slim` to Docker Hub and GHCR, checks the registries
serve those images, and then moves `latest` and `slim`.

## Troubleshooting

- "Working tree is dirty" → commit or stash first
- "Tag exists" → `git tag -d vX.Y.Z` then `git push --delete origin vX.Y.Z`
- "Tag signing hangs" → fix local GPG/pinentry, or create the tag with `git -c tag.gpgSign=false tag vX.Y.Z`
- Docker push fails → run `docker login` first
- publish.sh reports a missing qualification record → run `docker/test.sh --gpu <id>` on that image
