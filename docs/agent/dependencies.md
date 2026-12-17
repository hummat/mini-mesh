# Dependencies

mini-mesh orchestrates several external projects. Most are maintained as
independent forks because upstream is stale or changes are needed faster than
upstream can absorb.

## Dependency Map

```
mini-mesh (scripts/*.sh, webui.py)
├── hummat/sdfstudio ........... neural surface reconstruction (sdf-train, sdf-extract-mesh, sdf-texture-mesh)
│   └── tiny-cuda-nn .......... multi-resolution hash encoding (built from source)
├── hummat/nerfstudio .......... NeRF/splat methods (ns-train, ns-export)
│   └── gsplat ................. CUDA Gaussian splatting kernels (built locally/Docker wheel)
├── KevinXu02/splatfacto-w ..... Splatfacto-W plugin for splatfacto-w-light
├── COLMAP ..................... classical SfM (feature extraction, matching, mapping)
├── GLOMAP ..................... global SfM mapper (alternative to COLMAP's incremental mapper)
├── PoseLib .................... C++ pose estimation library (used by COLMAP/GLOMAP)
├── hummat/hloc-cli ............ CLI for HLoc deep-learning SfM
│   └── cvg/Hierarchical-Localization  (requires manual recursive clone)
├── hummat/vggsfm .............. visual-geometry-grounded SfM
├── transformers (SAM 3) ....... text-prompted segmentation for background masking
├── Lizb6626/IDArb ............. multi-view albedo/roughness/metallic (export --delight idarb)
│   └── own venv /opt/idarb: diffusers 0.31 + transformers 4.46 (clashes with SAM 3's 5.x)
├── rembg ...................... automatic background removal
├── nvdiffrast ................. NVIDIA differentiable rasterizer (GPU texture baking)
└── ffmpeg ..................... video frame extraction
```

## Forked Repositories

### hummat/sdfstudio

| | |
|---|---|
| **Upstream** | [autonomousvision/sdfstudio](https://github.com/autonomousvision/sdfstudio) (last commit 2023, effectively abandoned) |
| **Fork** | [hummat/sdfstudio](https://github.com/hummat/sdfstudio) `@v0.11.2` |
| **Role** | NeuS/VolSDF/BakedSDF surface reconstruction, mesh extraction, texture baking |
| **Divergence** | ~40 commits, 320 files changed |

Key fork changes:
- Modernized PyTorch (GradScaler, autocast imports for current PyTorch)
- RTX 40XX support via configurable CUDA arch lists
- Expects local/Docker builds to prebuild tiny-cuda-nn and nvdiffrast before install
- Portable config paths and `--data` override for cross-environment usage
- PBR/GLB export fixes (dielectric defaults, metallic channel)
- Texture bake from the training cameras that face each texel (`--num-cameras`), not along the normal
- v0.11.0: mask loss on the object's opacity only, bf16 NeRF background (mixed precision with or without a
  background model), PBR colour model with ray-traced occlusion (`train --pbr`), finite-difference normal bake
  (`--normal-fd-step`, mini-mesh default 0.004), alpha-channel masks (`fg_mask_from_alpha`), monocular normal priors
- v0.11.1: BakedSDF and BakedAngelo apply the mask loss and the monocular priors
- v0.11.2: trains with matplotlib 3.11, which removed `cm.get_cmap`
- CPU/CUDA variant selection via pip extras
- CI, docs, and release infrastructure

### hummat/nerfstudio

| | |
|---|---|
| **Upstream** | [nerfstudio-project/nerfstudio](https://github.com/nerfstudio-project/nerfstudio) |
| **Fork** | [hummat/nerfstudio](https://github.com/hummat/nerfstudio) `@55a1f83` |
| **Role** | NeRF (nerfacto) and Gaussian splatting (splatfacto) training + export |
| **Divergence** | 6 commits, 14 files changed |

Key fork changes:
- Fixed deprecated PyTorch imports (GradScaler, amp decorators)
- Added method documentation
- Minor exporter fixes

### KevinXu02/splatfacto-w

| | |
|---|---|
| **Upstream** | [KevinXu02/splatfacto-w](https://github.com/KevinXu02/splatfacto-w) |
| **Pinned ref** | `119a3bfb3aa03669278e174ff11c4dfdcbcf97d7` |
| **Role** | Splatfacto-W plugin used by the mini-mesh-compatible `splatfacto-w-light` method |

mini-mesh intentionally does not expose full `splatfacto-w` because that path
expects the plugin's Phototourism/Nerf-W dataparser and dataset layout. The
supported path is `splatfacto-w-light`, which uses Nerfstudio data and the
local exporter in `scripts/export_splatfactow.py`.

### hummat/vggsfm

| | |
|---|---|
| **Upstream** | [facebookresearch/vggsfm](https://github.com/facebookresearch/vggsfm) |
| **Fork** | [hummat/vggsfm](https://github.com/hummat/vggsfm) `@d597df6` |
| **Role** | Deep learning SfM alternative (`--method vggsfm`) |
| **Divergence** | 20 commits, 15 files changed |

Key fork changes:
- Reorganized configs into package (pip-installable)
- Fixed Hydra config paths for package-relative resolution
- Configurable `max_points_num` and `max_tri_points_num`
- Fixed autocast for CUDA compatibility
- Added missing dependencies (scipy, LightGlue)

### hummat/hloc-cli (original)

| | |
|---|---|
| **Upstream** | — (original project, not a fork) |
| **Repo** | [hummat/hloc-cli](https://github.com/hummat/hloc-cli) `@1b714e1` |
| **Role** | CLI wrapper for HLoc deep-learning SfM (`--method hloc`) |
| **Depends on** | [cvg/Hierarchical-Localization](https://github.com/cvg/Hierarchical-Localization) `@3bdf494` (requires manual recursive clone) |

Provides an `hloc` CLI command for running SuperGlue/SuperPoint-based feature
extraction and matching through a COLMAP-like SfM pipeline.

## Python Packages

### transformers (SAM 3)

| | |
|---|---|
| **Package** | [transformers](https://github.com/huggingface/transformers) `==5.17.0` |
| **Model** | [`facebook/sam3`](https://huggingface.co/facebook/sam3) (gated, Meta SAM License) |
| **Role** | Text-prompted background masking (`--mask sam3`, `scripts/sam3_masks.py`) |

5.17.0 is the newest release whose requirements the Docker base image already
meets: 5.18 raises the huggingface-hub floor to 1.31 (the image ships 1.16) and
5.20 requires torch 2.6 (the image ships 2.5.1). `facebook/sam3.1` ships only a
native checkpoint, so `Sam3VideoModel.from_pretrained` cannot load it.

The weights are gated. `docker/run.sh` and `docker/start.sh` forward `HF_TOKEN`
and set `HF_HOME` inside the mounted host `~/.cache`, so a host `hf auth login`
works in the container too.

## C/C++ Dependencies (built from source)

These are compiled in the Docker builder stage and copied to the runtime image.
For Web UI `local` mode, `scripts/build.sh` builds the same pinned refs into
`.local/mini-mesh` and the repo `.venv`.
Docker release builds target CUDA architectures `75;80;86;89;90` for CMake
projects and `7.5;8.0;8.6;8.9;9.0+PTX` for PyTorch extension wheels. This gives
native cubins through Ada/RTX 40xx and Hopper (H100, H200). tiny-cuda-nn has no
PTX fallback, so a GPU newer than Hopper needs its architecture added and a rebuild;
gsplat and nvdiffrast fall back to PTX JIT.

| Dependency | Pinned commit | Version | Purpose |
|---|---|---|---|
| [COLMAP](https://github.com/colmap/colmap) | `c5f9cefc` | ~3.12.6 | Feature extraction, matching, incremental mapping |
| [GLOMAP](https://github.com/colmap/glomap) | `0edb1b84` | ~1.2.0 | Global SfM mapper (faster, more robust than COLMAP mapper) |
| [PoseLib](https://github.com/PoseLib/PoseLib) | `7e9f5f53` | 2.0.2 | Minimal pose solvers (used by COLMAP/GLOMAP) |
| [tiny-cuda-nn](https://github.com/NVlabs/tiny-cuda-nn) | `32507f0` | ~1.7 | Multi-resolution hash encoding (used by sdfstudio) |
| [nvdiffrast](https://github.com/NVlabs/nvdiffrast) | `253ac4f` | — | GPU-accelerated rasterization for texture baking |
| [gsplat](https://github.com/nerfstudio-project/gsplat) | `v1.4.0` | 1.4.0 | CUDA Gaussian splatting kernels (used by nerfstudio) |

## Stale Branches

### `neus2-integration` (abandoned, Dec 2025)

Single commit (`c6fc7c2`, 2025-12-10) adding NeuS2 as an external tool. Not
merged, not actively pursued. Preserved on remote for reference.

- Adds `config/neus2.sh`, two Python format converters
  (`convert_colmap_to_ngp.py`, `convert_studio_to_ngp.py`)
- Modifies `scripts/train.sh` and `scripts/export.sh` with NeuS2 dispatch
- Treats NeuS2 as an external binary (`NEUS2_ROOT` env var), not an sdfstudio
  model
- Includes Dockerfile additions, tests, and webui changes
- 688 lines across 9 files

If reviving NeuS2 support, this branch is the starting point — but it would
need rebasing onto current `main` and re-evaluation of the integration approach.

## Version Pins

All Python source dependencies are pinned to specific commits in
`pyproject.toml`. C/C++ and CUDA extension dependencies are pinned in
`docker/Dockerfile` and `scripts/build.sh`.

When updating a pin, check:
1. The fork's commit history for breaking changes
2. `docker/Dockerfile` build commands
3. `scripts/build.sh` local build refs
4. `README.md` manual install instructions
5. `pyproject.toml` optional dependency URLs

## Docker Wrapper Contract

`docker/run.sh` and `docker/start.sh` are the public Docker entry points. By
default they mount the current checkout at `/app` and run the host checkout's
scripts, matching the README workflow where users clone the repository first.

The runtime image also contains a baked copy of `scripts/` and `config/` under
`/opt/mini-mesh`. Set `MINI_MESH_DOCKER_APP=image` to test those baked scripts
without mounting the checkout. Keep this path working when changing Docker
runtime dependencies or wrapper behavior.

To try a change to the sdfstudio fork before a release and image rebuild, set
`MINI_MESH_SDFSTUDIO_SRC` to the fork checkout: the wrappers mount its
`sdfstudio/` and `scripts/` read-only over the image's installed copies. This
only works while the checkout needs no dependency the image lacks.
