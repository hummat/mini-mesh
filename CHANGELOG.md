# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.7.0](https://github.com/hummat/mini-mesh/compare/v0.6.0..v0.7.0) - 2026-12-18

### Bug Fixes

- *(benchmark)* Keep torch below 2.16 for the LPIPS weights
- *(benchmark)* Resolve BrickLink-named parts in LDraw models
- *(benchmark)* Survive a registration start that collapses to one point
- *(benchmark)* Black out the background in real scenes' training cutouts
- *(benchmark)* Keep registration from shrinking toward missing parts
- *(config)* End each schedule with its run
- *(docker)* Narrow what the wrappers expose to containers
- *(docker)* Pass PYTORCH_CUDA_ALLOC_CONF into the container
- *(export)* Name the scene behind the finite-difference normal numbers
- *(export)* Match webui validation to export.sh and stop writing bad PLY headers
- *(export)* Crop only when a box is asked for
- *(lint)* Rewrite && || chain as if statement to satisfy shellcheck SC2015
- *(masks)* Keep miniature bases and fill frames before SAM 3's first detection
- *(run)* Keep user masks on overwrite and resolve configs by name
- *(run)* Train again when the last run was cut off
- *(validate)* Score the cleaned mesh the export hands the user
- *(validate)* Report only the scores validate.sh writes
- *(viewer)* Show meshes without materials or normals as clay


### Docs

- Cleanup consumes uncropped/splat.ply, not the OBB-clipped export


### Documentation

- *(brdf)* Add PBR mode results and merge the reading lists
- *(export)* State the cleanup range and the format lever
- *(export)* Replace the cleanup size claim with measured numbers
- *(methods)* Describe masked runs, PBR mode and export defaults
- *(readme)* Point dark metal to PBR mode and the benchmark to its scene download
- *(recon)* Report the December 2026 research round
- *(release)* Document make release flow
- *(roadmap)* Mark the shipped PBR work and list open directions
- *(troubleshooting)* Add mask, pose and material advice from the lit scenes
- Describe masked SDF runs and the IDArb bake as shipped
- Describe mesh cleanup, FD normals, IDArb materials and train --pbr
- Record the generative baselines and the next experiments
- Correct the BRDF flag and masking guidance
- Correct the -min config iteration counts
- Compare generative 3D models with NeuS reconstruction
- Point evaluation.md at the SfM evaluation plan ([#40](https://github.com/hummat/mini-mesh/issues/40))
- Record what the splat tuning experiments measured ([#38](https://github.com/hummat/mini-mesh/issues/38))
- Add perceptual evaluation methodology for splats ([#35](https://github.com/hummat/mini-mesh/issues/35))
- Align Makefile command docs


### Features

- *(benchmark)* Add material, relit and pose checks and scene download
- *(benchmark)* Ground truth from LDraw models of LEGO sets
- *(benchmark)* Side-by-side 3D viewer of scored runs
- *(benchmark)* Add lit scenes from Poly Haven
- *(benchmark)* Score real captures against ground-truth meshes
- *(benchmark)* Add F-scores over the surface the cameras see
- *(benchmark)* Let validate.sh train on the scene's given cameras
- *(benchmark)* Add normal consistency to the geometry metrics
- *(benchmark)* Score reconstructions against ground truth
- *(docker)* Test images and publish only qualified ones
- *(docker)* Mount an sdfstudio checkout over the image's copy
- *(export)* Clean SDF meshes, bake FD normals and add --delight idarb
- *(export)* [**breaking**] Bake texture colour from the training cameras
- *(export)* Filter exported splats before they ship
- *(masking)* [**breaking**] Replace SAM 2 with text-prompted SAM 3 masks
- *(run)* Mark masked data for the foreground-mask loss
- *(train)* Default to PBR on 10k steps for masked neus-facto runs
- *(train)* Add --pbr and keep the background model for masked SDF runs
- *(webui)* Expose --pbr, --delight and --no-clean


### Miscellaneous

- *(deps)* Normalize uv.lock markers to uv 0.12.7 format
- *(deps)* Bump actions/checkout from 6 to 7 in the all-actions group
- *(splat)* Wrap lines over the length limit in clean_splat.py


### Build

- *(deps)* Pin sdfstudio v0.11.0 and add IDArb to the image
- *(docker)* Install the image from the uv locks
- *(docker)* Pin sdfstudio v0.11.2
- *(docker)* Pin sdfstudio v0.11.1 and build for sm_90

## [0.6.0](https://github.com/hummat/mini-mesh/compare/v0.5.0..v0.6.0) - 2026-05-21

### Bug Fixes

- *(defaults)* Align mini-mesh mesh defaults
- *(splat)* Densify splatfacto-w-light preset
- *(webui)* Separate specular tint from diffuse split


### Documentation

- *(papers)* Update papi coverage analysis


### Features

- *(export)* Add orbit frame export
- *(sfm)* Auto-select defaults by image count
- *(train)* Enable auto SDF bounds


### Miscellaneous

- *(deps)* Refresh sdfstudio v0.9.0 lock


### Testing

- *(docker)* Update sdfstudio pin assertions

## [0.5.0](https://github.com/hummat/mini-mesh/compare/v0.4.2..v0.5.0) - 2026-05-19

### Bug Fixes

- *(docker)* Stabilize torch compile cache
- *(run)* Print invoked command
- *(run)* Clarify stage decisions
- *(sfm)* Canonicalize sparse model outputs
- *(tests)* Guard torch-only exporter coverage


### Features

- *(batch)* Add video batch runner
- *(pipeline)* Add multi-video scene assembly
- *(splat)* Add splatfacto-w-light support
- *(splats)* Add web embedding preset
- *(train)* Resume interrupted runs
- *(video)* Add frame-count sampling
- *(webui)* Launch pipeline runs from UI

## [0.4.2](https://github.com/hummat/mini-mesh/compare/v0.4.1..v0.4.2) - 2026-05-18

### Bug Fixes

- *(runtime)* Stabilize docker and viewer runs

## [0.4.1](https://github.com/hummat/mini-mesh/compare/v0.4.0..v0.4.1) - 2026-05-18

### Bug Fixes

- *(export)* Avoid torch import during test collection
- Prepare v0.4.1 release

## [0.4.0](https://github.com/hummat/mini-mesh/compare/v0.3.1..v0.4.0) - 2026-05-18

### Bug Fixes

- *(ci)* Quote hex color values in labels.yml
- *(export)* Route NeRF bounding boxes only to TSDF


### Documentation

- *(roadmap)* Expand and restructure mini-mesh PBR milestones
- Add implementation roadmap with phased milestones
- Add dependency map with fork rationale and version pins
- Clarify workflow.md trigger for issue/PR/branch creation
- Simplify Docker workflow to local-only


### Features

- *(docker)* Add CUDA extension wheel builds
- *(docker)* Add publish.sh script for Docker Hub + GHCR
- Add local build helper and splatfacto-w-light support


### Miscellaneous

- *(ci)* Use env vars for PR SHAs in commit-lint step
- *(deps)* Bump the all-actions group with 2 updates
- *(deps)* Use conventional commit prefix for dependabot PRs
- *(scripts)* Require uv instead of python in release script
- Gitignore .claude/settings.local.json
- Add HANDOFF.md to gitignore
- Add blocked label for dependency tracking
- Use SPDX license expression in pyproject.toml
- Add commit-msg hook, CI commit-lint, and scripts/deps.sh
- Add issue labels, auto-labeler, priority system, and project board
- Add GitHub release workflow with git-cliff

## [0.3.1](https://github.com/hummat/mini-mesh/compare/v0.3.0..v0.3.1) - 2026-01-24

### Bug Fixes

- *(ci)* Add contents:read permission to sync-labels workflow
- *(release)* Fix changelog formatting and add Docker feature


### Documentation

- *(agent)* Add Labels section to workflow.md
- Update dev workflow to use Makefile targets
- Add Docker link in Quick Start section
- Update VRAM requirements to 12GB target, 6GB minimum
- Move GitHub Pages content to gh-pages branch
- Simplify manual install, add web optimization tips, bump to v0.3.0
- Add git-cliff config and release workflow documentation


### Miscellaneous

- Add Makefile and release script
- Add GitHub labels and sync workflow
- Add markdownlint config to suppress HTML warnings

## [0.3.0] - 2026-01-21

### Documentation

- Require reading workflow.md before any changes
- Add workflow.md and update AGENTS.md


### Refactor

- Rename '-dev' configs to '-short'

<!-- generated by git-cliff -->
