# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.9.0](https://github.com/hummat/mini-mesh/compare/v0.8.0..v0.9.0) - 2026-12-23

### Bug Fixes

- *(deps)* Read photos in nerfstudio on Pillow 13
- *(viewer)* Call the last step extraction instead of saving


### Documentation

- Give the download and disk size of the Docker images
- Correct the size of the Docker images


### Features

- *(docker)* One PyTorch for the whole image, a third less to download and store
- *(viewer)* Remove a scan from the gallery


### Miscellaneous

- Keep the screenshots of failed page tests


### Refactor

- Say masked instead of cutout


### Testing

- *(docker)* Train and export a splat on the GPU
- *(viewer)* Keep the second window off the live preview

## [0.8.0](https://github.com/hummat/mini-mesh/compare/v0.7.0..v0.8.0) - 2026-12-23

### Bug Fixes

- *(benchmark)* Copy a scene's linked inputs into the run directory
- *(clean)* Take a table plane only when its points surround the object
- *(clean_mesh)* Carve off the table the cut leaves around the object
- *(clean_mesh)* Refit the table plane with a thin SVD
- *(config)* Train splats without the bilateral grid by default
- *(create)* Build NATTEN with as many jobs as the memory holds
- *(create)* Keep the decoders' own precision
- *(create)* Install all CUDA headers torch includes and keep NATTEN's build folder
- *(create)* Install the cuRAND headers NATTEN needs
- *(create)* Map the weights and predict cameras from the whole photos
- *(docker)* Write SOG files in the image
- *(export)* Bake the normal map with a four times finer step
- *(export)* Write SOG version 2, which the viewer can read
- *(export)* Drop the vertices the mesh cleanup leaves unused
- *(export)* Cut only at a table that the cameras look down on
- *(export)* Pass --px-per-uv-triangle to NeRF exports only
- *(export)* Skip the table cap when only parts below the table go
- *(ffmpeg)* Nest the picked-frame select as a balanced sum
- *(lint)* Drop unexported thread variables from sfm.sh
- *(presets)* Keep the measured 5000-step anneal and prior decay ends
- *(run)* Refuse a masked preset on a dataset made without masks
- *(run)* Keep an explicit pbr-occlusion train flag under --pbr
- *(run)* Show the job status in the closing banner
- *(sam3)* Keep only the pieces of a held part that touch the object
- *(scripts)* Report the last block of matching as done
- *(sfm)* Keep COLMAP's turntable poses when nothing better is found
- *(sfm)* Check studio turntable sets that registered enough photos
- *(sfm)* Keep the largest model of --method hloc
- *(viewer)* Make the photo strip one stop of the Tab key
- *(viewer)* Show the shape a finished training ended with
- *(viewer)* List each kind of texture once
- *(viewer)* Leave the camera where it is while the next step is in view
- *(viewer)* Say nothing of a missing trainer once its last step is done
- *(viewer)* Keep the object in view until the user moves the camera
- *(viewer)* Give the table of scores the room it needs
- *(viewer)* Name icon buttons on small screens and order the headings
- *(viewer)* Follow the run again whenever its running step is open
- *(viewer)* Let the page play the video that was just uploaded
- *(viewer)* Keep menus, tables and the ground of a large model in order
- *(viewer)* Look at the object in training, not at the middle of the room's points
- *(viewer)* Keep the live picture on show while the view rests
- *(viewer)* Show results upright and from the side of the first photo
- *(viewer)* Accept connections before printing the address
- *(viewer)* Preview only through a folder no other user can reach
- *(viewer)* Say why a preview takes its time, and let a held one finish
- *(viewer)* Open the view named in an edited address
- *(viewer)* Offer only mesh resolutions that the export takes
- *(viewer)* Load no foreign training and lose no run
- *(viewer)* Act only on runs that were started here
- *(viewer)* Ask again when Chrome drops the first request for WebGPU
- *(viewer)* Read nothing a dataset names outside the roots
- *(viewer)* Refuse outside files, stop only the attempt shown, and mark runs started elsewhere
- *(viewer)* Recover from a lost graphics device and use the fast one
- *(viewer)* Open the best result as it arrives, unless one was chosen
- *(viewer)* Say so when a browser has no WebGPU or WebGL 2
- *(viewer)* Show point cloud colours and place cameras only where they belong
- *(viewer)* Draw points and WebGL views, and fit scores and thumbnails
- *(viewer)* Name the missing root, and compress comparisons in preview exports
- *(viewer)* Export without the installed package, and refuse empty pages
- Bump sdfstudio for the colours of finely meshed scans
- Let the viewer tests pass on a machine without Blender or a display


### Documentation

- *(agent)* Describe presets instead of configs
- *(agents)* Ship finished options opt-in
- *(benchmark)* Choose scenes per question, with a control
- *(create)* Drawn sides make a model tidier, not truer
- *(create)* Range of the measured times
- *(create)* Measured times, memory and what went wrong in the trial
- *(create)* Guide, limits and licences of models from pictures
- *(export)* Widen the web copy's load time to what two runs measured
- *(process)* Describe the per-frame auto crop
- *(roadmap)* List the open issues only
- *(tests)* Name what the suite covers
- *(viewer)* Describe and measure the live surface
- *(viewer)* Describe the window, the gallery and the comparison of two results
- *(viewer)* Record what the live hook costs a splat training
- *(viewer)* Record why there is no upscaler and how pictures are checked
- Record the blind comparison on turntable figures and name the image tools
- Recommend both photo corrections for phone video splats
- Name Marigold normals as the commercial alternative
- The MoGe-3 prior saves dark and shiny objects
- Send captures of a few photos to the create route
- What photos from one side only can give
- Photo size matters from 10k steps on, enlarging photos does not help
- Say when to keep blurred frames
- Rate settings by the relief they keep
- Close the Gaussian surface route
- Keep the full photo resolution
- Limit the half-size result to 10k steps
- Correct what half-size photos cost
- Say how long the wall checks ran
- Explain why objects end up behind walls
- Withdraw the cut-out advice for plain backdrops
- Say what the blind comparison decides
- Correct why plain backdrops turn into walls
- Record the blind comparison of NeuS and generated miniatures
- Train turntable captures on cut-outs
- Say how many photos a figure needs
- Describe the viewer's exports, comparisons and test data
- Describe the browser viewer in place of the Gradio UI
- Recommend the bilateral grid against haze off the filmed path
- Point the pose check at repeating patterns instead of gloss
- Describe folded SfM on repeating objects and compare SfM backends
- Point the research reports to choosing_settings.md
- Cut troubleshooting to symptoms and examples to presets
- Recommend presets by use case with the measurements behind them
- Add the design for a browser viewer of the whole pipeline
- Add the measured results for --sharpest and --undistort
- Describe bias and beta-init as the field uses them


### Features

- *(benchmark)* Score given-pose runs in their known frame
- *(benchmark)* Sculpted and NeRF-synthetic scenes with exact geometry
- *(benchmark)* Score base colour after a light scale and by bands
- *(benchmark)* Add six lit scenes for the object eval set
- *(create)* Order models from Tripo H3.5 online
- *(create)* Create a model from pictures with an optional generator
- *(export)* Keep every triangle and add a compressed web copy
- *(export)* Keep every triangle and add a compressed web copy
- *(export)* Say what is being computed
- *(export)* Keep every Gaussian unless asked to prune
- *(export)* Add optional quad remeshing with Instant Meshes
- *(export)* Open exports and photo cameras in Blender
- *(presets)* Offer two corrections for phone video in splats
- *(process)* Write a data preview before training
- *(process)* Bound masked objects by their mask hull
- *(run)* Dense match points for SDF models (train --dense-points roma)
- *(sam3)* Keep the parts a masked object holds
- *(scripts)* Distance of each scored vertex to the ground truth
- *(scripts)* Write prep.html with the viewer's export
- *(scripts)* Report stages, progress and outputs to the viewer
- *(sfm)* Pose long-lens turntable sets when COLMAP cannot
- *(sfm)* Add --pair-prior to repair folded orbits
- *(splat)* Train the splat presets with the bilateral grid
- *(train)* Start from the visual hull at few photos
- *(train)* Keep the fork's PBR colour head in every object preset
- *(train)* [**breaking**] Replace configs with use-case presets
- *(train)* Add --normal-prior for SDF models on masked data
- *(viewer)* Show the video until the first photo is taken from it
- *(viewer)* [**breaking**] Drop the nerf preset
- *(viewer)* One window with a view in the middle that follows the whole run
- *(viewer)* Turn the surface in training locally and sharpen it at rest
- *(viewer)* Light models like in a studio, with a soft shadow
- *(viewer)* Let the live picture fill the window like every other scene
- *(viewer)* Open on a gallery of everything made, with details and a comparison of two
- *(viewer)* Start a scan from what it is for, with every setting in one searchable drawer
- *(viewer)* Show one step at a time beside a full-window scene
- *(viewer)* Serve a gallery of everything produced so far
- *(viewer)* Add the gallery API's protocol types
- *(viewer)* Take a dataset folder as input and default to Docker without local tools
- *(viewer)* Show the splats from during a training
- *(viewer)* Watch nerfstudio trainings live
- *(viewer)* Follow a training with curves, live previews and meshes
- *(viewer)* Show how far a mesh is from the ground truth
- *(viewer)* Path-traced pictures of a mesh
- *(viewer)* Export trainings and pretend to train for the live views
- *(viewer)* Carry live training metrics, previews and snapshots
- *(viewer)* Tell a run that is cleaning up or imported from others
- *(viewer)* [**breaking**] Remove the Gradio web UI
- *(viewer)* Run the pipeline under detached supervisors
- *(viewer)* Serve runs, datasets and artifacts, and export them as one file
- *(viewer)* Add the web client
- *(viewer)* Read datasets, frames and artifacts, with a fixture
- *(viewer)* Add the wire protocol with generated schemas and types
- [**breaking**] Drop the nerf preset
- Ship sharp frames and undistortion opt-in
- Keep the sharpest video frames and undistort after SfM


### Miscellaneous

- *(config)* Drop the unused proposal-warmup flag
- *(deps)* Pin sdfstudio v0.13.0
- *(deps)* Pin the current sdfstudio and nerfstudio forks
- Merge feat/viewer-p3 into feat/viewer-p2
- Merge main into feat/viewer
- Build and test the viewer's web app and wheel


### Performance

- *(presets)* Save the preview with a smaller mesh and texture
- *(scripts)* Keep torch out of the viewer's records


### Refactor

- *(export)* [**breaking**] Offer only the cpu and gpu texture methods
- *(viewer)* Say mask instead of cut-out
- *(viewer)* Drop the prep and benchmark pages the viewer replaces
- *(webui)* Pick a preset and steps instead of a config


### Styling

- *(viewer)* Wrap a long line
- Fix formatting of the table test and the capture advice


### Testing

- *(create)* Photos get the cameras that explain their outlines
- *(viewer)* Keep the pretended training on time, and look for its object where it stands
- *(viewer)* Search for the new words of the triangle setting
- *(viewer)* Follow the new window in the browser tests
- *(viewer)* Add a fixture root for the gallery and a run in progress
- *(viewer)* Do not race a short training on a slow machine
- *(viewer)* Restart the fake service and train without the live hook
- *(viewer)* Leave separate processes out of coverage
- *(viewer)* Open exported pages offline in Chromium and Firefox
- *(viewer)* Cover runs scored against a benchmark scene


### Build

- *(deps)* Bump pillow to 13.0.0
- *(deps)* Pin sdfstudio v0.12.0
- *(docker)* Add the viewer's readers and page to the image
- *(docker)* Give the monocular normal priors their own venv
- *(viewer)* Check the web app in make check
- Drop gradio with the web UI that needed it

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
