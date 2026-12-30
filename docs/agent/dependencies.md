# Dependencies

mini-mesh orchestrates several external projects. Most are maintained as
independent forks because upstream is stale or changes are needed faster than
upstream can absorb.

## Dependency Map

```
mini-mesh (scripts/, viewer/)
├── hummat/sdfstudio ........... neural surface reconstruction (sdf-train, sdf-extract-mesh, sdf-texture-mesh)
│   └── tiny-cuda-nn .......... multi-resolution hash encoding (built from source)
├── hummat/nerfstudio .......... NeRF/splat methods (ns-train, ns-export)
│   └── gsplat ................. CUDA Gaussian splatting kernels (built locally/Docker wheel)
├── KevinXu02/splatfacto-w ..... Splatfacto-W plugin for splatfacto-w-light
├── COLMAP ..................... classical SfM (feature extraction, matching, mapping)
├── GLOMAP ..................... global SfM mapper (alternative to COLMAP's incremental mapper)
├── PoseLib .................... C++ pose estimation library (used by COLMAP/GLOMAP)
├── hummat/hloc-cli ............ CLI for HLoc deep-learning SfM
│   └── cvg/Hierarchical-Localization  (editable install; SuperPoint, SuperGlue and R2D2 are fetched when chosen)
├── hummat/vggsfm .............. visual-geometry-grounded SfM
├── transformers (SAM 3) ....... text-prompted segmentation for background masking
├── Lizb6626/IDArb ............. multi-view albedo/roughness/metallic (export --delight idarb)
│   └── own venv /opt/idarb, own lock docker/idarb/uv.lock: diffusers 0.31 + transformers 4.46 (clashes with SAM 3's 5.x)
├── microsoft/MoGe, Metric3D v2, Marigold ... monocular normal priors (train --normal-prior, via the fork's mono_priors.py)
│   └── own venv /opt/priors, own lock docker/priors/uv.lock: numpy 2 (MoGe-3), shared packages linked in
├── facebookresearch/map-anything ... camera poses that rule out false image pairs (sfm --pair-prior, scripts/pair_prior.py)
│   └── shares /opt/priors; the commit is also pinned in scripts/pair_prior.py for local uv runs
├── Parskatt/RoMaV2 ............ dense matches between frames (train --dense-points, via the fork's dense_points.py)
│   └── source at ROMAV2_REF in /opt/git/RoMaV2, full image only, run by the main environment's Python; weights and DINOv3 code from torch.hub
├── rembg ...................... automatic background removal (process --mask rembg, BiRefNet general)
├── XPixelGroup/RethinkVSRAlignment  PSRT video upscaler (process --enlarge, scripts/enlarge.py, psrt.py), no licence:
│   └── model files and weights fetched on first use (scripts/fetch_models.py, pinned and checksummed), never bundled
├── Instant Meshes ............. quad-dominant remeshing (export --retopo instant), prebuilt binary
├── glTF Transform ............. compressed web copy of a mesh (export), with Node from NODE_IMAGE
├── splat-transform ............ SOG file of a splat (export --sog), on the GPU through Vulkan
│   └── both locked in docker/gltf-transform/package-lock.json, the same versions as in viewer/web
├── ffmpeg ..................... video frame extraction
├── TencentARC/Pixal3D ......... optional generator (scripts/create.py), never bundled or in the Docker image
│   └── own environment in .local/create/pixal3d, built by scripts/generators/pixal3d/install.sh with pinned commits
│       and its own lock: torch 2.6, TRELLIS.2's o-voxel, CuMesh, FlexGEMM, nvdiffrast, NATTEN, NAF
├── Nano Banana 3 on fal.ai .... optional paid drawings of missing sides (scripts/generators/nano-banana/generate.py)
└── Tripo H3.5 on fal.ai ....... optional paid generator (scripts/create.py), called with fal-client
    └── uv script scripts/generators/tripo/generate.py; the masks for both generators: scripts/generators/mask.py
```

## Forked Repositories

### hummat/sdfstudio

| | |
|---|---|
| **Upstream** | [autonomousvision/sdfstudio](https://github.com/autonomousvision/sdfstudio) (last commit 2023, effectively abandoned) |
| **Fork** | [hummat/sdfstudio](https://github.com/hummat/sdfstudio) `v0.13.0` |
| **Role** | NeuS/VolSDF/BakedSDF surface reconstruction, mesh extraction, texture baking |
| **Divergence** | ~40 commits, 320 files changed |

Key fork changes:
- Modernized PyTorch (GradScaler, autocast imports for current PyTorch)
- RTX 40XX support via configurable CUDA arch lists
- Expects local/Docker builds to prebuild tiny-cuda-nn before install
- Portable config paths and `--data` override for cross-environment usage
- PBR/GLB export fixes (dielectric defaults, metallic channel)
- Texture bake from the training cameras that face each texel (`--num-cameras`), not along the normal
- v0.11.0: mask loss on the object's opacity only, bf16 NeRF background (mixed precision with or without a
  background model), PBR colour model with ray-traced occlusion, finite-difference normal bake
  (`--normal-fd-step`, mini-mesh default 0.001), alpha-channel masks (`fg_mask_from_alpha`), monocular normal priors
- v0.11.1: BakedSDF and BakedAngelo apply the mask loss and the monocular priors
- v0.11.2: trains with matplotlib 3.11, which removed `cm.get_cmap`
- v0.11.3: fixes resuming a run and declares its matplotlib dependency
- v0.12.0: the normal prior's weight decays linearly over a step range
  (`--pipeline.model.mono-normal-decay-end`), and `scripts/datasets/mono_priors.py` predicts MoGe-3, Metric3D v2
  and Marigold normal priors, which `train --normal-prior` needs. One choice per concern replaces the per-idea
  training flags (`appearance`, `background`, `iid-priors`), the `neus-grid` method is added, and configs saved by
  0.11 load through a migration
- v0.13.0: `scripts/datasets/dense_points.py` and points in nerfstudio-format data
  (`--pipeline.model.sparse-points-sdf-loss-mult`), which `train --dense-points` needs
- v0.13.0: `--pipeline.model.hull-init`, an opaque background model, a warning when the surface is still fog at step
  2000, and a live preview that sends the surface as a mesh
- v0.13.0: textures meshes of any size (UV layout carried over from a 50,000-face copy), writes shared vertices,
  leaves out a normal map when two of its steps are longer than a triangle's edge, and points the map's green channel
  up as glTF asks
- CPU/CUDA variant selection via pip extras
- Allows PyTorch 2.6 and uses the CPU build of Open3D on x86-64 Linux (after `v0.13.0`)
- `--pipeline.model.use-ppisp` (learned exposure, white balance and response curve per photo), which
  `train --fixed-light` needs (after `v0.13.0`)
- CI, docs, and release infrastructure

### hummat/nerfstudio

| | |
|---|---|
| **Upstream** | [nerfstudio-project/nerfstudio](https://github.com/nerfstudio-project/nerfstudio) |
| **Fork** | [hummat/nerfstudio](https://github.com/hummat/nerfstudio) `@a7e405b` |
| **Role** | NeRF (nerfacto) and Gaussian splatting (splatfacto) training + export |
| **Divergence** | 9 commits |

Key fork changes:
- Fixed deprecated PyTorch imports (GradScaler, amp decorators)
- Keeps optimizing the Gaussians after a splatfacto run is resumed
- Added method documentation
- Minor exporter fixes
- Resumes its checkpoints on PyTorch 2.6 (`weights_only=False`)
- Depends on `open3d-cpu` and no longer on JupyterLab
- splatfacto options for phone photos: `use-ppisp` (learned exposure, white balance, vignetting and response curve) and
  `use-calibration-warp` (a small smooth distortion per photo)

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
| **Depends on** | [cvg/Hierarchical-Localization](https://github.com/cvg/Hierarchical-Localization) `@3bdf494` (installed editable; `scripts/fetch_models.py` fetches SuperPoint, SuperGlue and R2D2 when chosen) |

Provides an `hloc` CLI command for running SuperGlue/SuperPoint-based feature
extraction and matching through a COLMAP-like SfM pipeline.

## Python Packages

### transformers (SAM 3)

| | |
|---|---|
| **Package** | [transformers](https://github.com/huggingface/transformers) `==5.17.0` |
| **Model** | [`facebook/sam3`](https://huggingface.co/facebook/sam3) (gated, Meta SAM License) |
| **Role** | Text-prompted background masking (`--mask sam3`, `scripts/sam3_masks.py`) |

`facebook/sam3.1` ships only a native checkpoint, so
`Sam3VideoModel.from_pretrained` cannot load it.

The weights are gated. `docker/run.sh` and `docker/start.sh` forward `HF_TOKEN`
only to commands that use SAM 3 (an argument containing `sam3`, such as
`--mask sam3` or `scripts/sam3_masks.py`), and mount the host's
`~/.cache/huggingface` as `HF_HOME`, so a host `hf auth login` works in the
container too. Of the host cache they mount only `huggingface`, `torch` and
`u2net` (rembg models, `U2NET_HOME`); `WANDB_API_KEY` reaches only commands that
log to Weights & Biases.

### onnxruntime-gpu (rembg)

Pinned to 1.20.2 in the `rembg` extra. 1.21 and later are built with CUDA 12.8
and need it at run time; torch 2.6.0 brings CUDA 12.4 and cuDNN 9.1, which 1.20
supports ([requirements](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html#requirements)).
With a newer build rembg silently falls back to the CPU.

`process --mask rembg` runs `rembg p -m birefnet-general` (MIT; 973 MB into `U2NET_HOME` on first use). With
1.20.2 it takes 7.6 GB of GPU memory at its peak; `arena_extend_strategy=kSameAsRequested` takes more, and
under a smaller `gpu_mem_limit` inference fails. `rembg p` prints such a failure and exits 0, so `run.sh`
checks the free memory: from 8000 MiB `birefnet-general`, from 7000 `birefnet-general-lite` (224 MB, 6.6 GB at
its peak; mean mask IoU 0.950 against 0.965 on eleven scenes), below that `u2net` on the CPU (IoU 0.892; 1.5 GB
of RAM, so it wants 2000 MiB free). On the CPU `birefnet-general` takes 13 GB of RAM and the lite model 11 GB
(killed under a 10 GB limit), too much for a 16 GB machine. It also checks that every photo got a mask.

### OpenCV

Nerfstudio pins `opencv-python-headless==4.10.0.84`. HLoc, VGGSfM, LightGlue
and viser ask for `opencv-python`, which installs the same `cv2` module and
overwrites it. `override-dependencies` in `pyproject.toml` removes
`opencv-python` with a never-true marker, so the headless build is the only
`cv2`. The override changes only the resolution, not the installed packages'
metadata, so `uv pip check` would still report `opencv-python` missing. The image
therefore declares it with `docker/absent_packages.py`: metadata only, same
version, no files. Every install step is `--no-deps` from the lock files, so
nothing replaces it with the real wheel.

## C/C++ Dependencies (built from source)

These are compiled in the Docker builder stage and copied to the runtime image.
For Web UI `local` mode, `scripts/build.sh` builds the same pinned refs into
`.local/mini-mesh` and the repo `.venv`.
Docker release builds target CUDA architectures `75;80;86;89;90` for CMake
projects and `7.5;8.0;8.6;8.9;9.0+PTX` for PyTorch extension wheels. This gives
native cubins through Ada/RTX 40xx and Hopper (H100, H200). tiny-cuda-nn has no
PTX fallback, so a GPU newer than Hopper needs its architecture added and a rebuild;
gsplat falls back to PTX JIT.

| Dependency | Pinned commit | Version | Purpose |
|---|---|---|---|
| [COLMAP](https://github.com/colmap/colmap) | `c5f9cefc` | ~3.12.6 | Feature extraction, matching, incremental mapping |
| [GLOMAP](https://github.com/colmap/glomap) | `0edb1b84` | ~1.2.0 | Global SfM mapper (faster, more robust than COLMAP mapper) |
| [PoseLib](https://github.com/PoseLib/PoseLib) | `7e9f5f53` | 2.0.2 | Minimal pose solvers (used by COLMAP/GLOMAP) |
| [tiny-cuda-nn](https://github.com/NVlabs/tiny-cuda-nn) | `32507f0` | ~1.7 | Multi-resolution hash encoding (used by sdfstudio) |
| [gsplat](https://github.com/nerfstudio-project/gsplat) | `v1.4.0` | 1.4.0 | CUDA Gaussian splatting kernels (used by nerfstudio) |
| [Instant Meshes](https://github.com/wjakob/instant-meshes) | authors' Linux binary, SHA-256 `0ca8b712…` of the zip | no releases, last commit 2019 | Quad-dominant remeshing for `export --retopo instant` |

## Stale Branches

### `neus2-integration` (abandoned, Dec 2025)

Single commit (`c6fc7c2`, 2025-12-10) adding NeuS2 as an external tool. Not
merged, not actively pursued. Preserved on remote for reference.

- Adds `config/neus2.sh`, two Python format converters
  (`convert_colmap_to_ngp.py`, `convert_studio_to_ngp.py`)
- Modifies `scripts/train.sh` and `scripts/export.sh` with NeuS2 dispatch
- Treats NeuS2 as an external binary (`NEUS2_ROOT` env var), not an sdfstudio
  model
- Includes Dockerfile additions, tests, and app changes
- 688 lines across 9 files

If reviving NeuS2 support, this branch is the starting point — but it would
need rebasing onto current `main` and re-evaluation of the integration approach.

## Version Pins

Python dependencies are declared in `pyproject.toml` and resolved once, for
CPython 3.11 and 3.12 on Linux x86_64, into `uv.lock`. The local install
(`scripts/build.sh`) and the Docker image both install from that lock, so they
get the same versions. IDArb has its own project and lock in `docker/idarb/`.
C/C++ and CUDA extension sources are pinned in `docker/Dockerfile` and
`scripts/build.sh`; gsplat's version and HLoc's commit also sit in the lock, and
the image build checks the two agree.

### How the image installs the lock

The runtime image is Ubuntu 22.04 with Python from uv. It has no conda. PyTorch
and the CUDA libraries come from the lock like every other package. The builder
stage uses the `pytorch/pytorch` image of the same torch and CUDA versions to
compile the extension wheels.

`docker/requirements.sh` exports the locks into the files the image installs
(the Docker build runs it in its `requirements` stage). Each group has a
`pylock.<group>.toml`, installed with `uv pip install --no-deps` (hashes
checked), and a `<group>.txt` listing the same pins:

| Group | Contents |
|---|---|
| `torch` | torch, torchvision, nvidia-* |
| `core` | the rest of the `core` extra |
| `full` | what the full image adds |
| `idarb`, `priors` | what that venv needs and the main environment does not hold |

| File | Contents |
|---|---|
| `core-vcs.txt`, `full-vcs.txt`, `priors-vcs.txt` | git packages pinned to commits (sdfstudio, Nerfstudio, ...) |
| `sources.txt`, `fpsample-hashed.txt` | gsplat, fpsample and HLoc, built in the builder stage or from a clone |
| `idarb-linked.txt`, `priors-linked.txt` | packages a venv takes from the main environment |
| `*-absent.txt` | requirements declared as installed without any code |

Nothing resolves during the build. The slim image installs `torch` and `core`,
the full image `full` on top, at the same versions.

`/opt/idarb` and `/opt/priors` are venvs of the image's Python. A package whose
locked version is the same as in the main environment is not installed again:
`docker/link_shared.py` links its files from the main environment, for both
venvs alike. This keeps one PyTorch in the image. Entry point scripts of linked
packages are not created. `uv pip check --python <venv>` still checks each
environment on its own.

Some requirements have no use in an image, such as `opencv-python` (see above),
triton in the slim image, or Gradio and Rerun in the priors venv.
`docker/absent_packages.py` declares them, so `uv pip check` passes and still
reports every other gap.

The image records what each environment holds in `/opt/mini-mesh/lock/`:
`main.txt`, and `idarb.txt` and `priors.txt` in the full image.
`docker/test.sh` checks the environments against them; `docker/build.sh` runs it
after every build.

### Upgrading a dependency

1. Change the requirement in `pyproject.toml` (or `docker/idarb/pyproject.toml`,
   `docker/priors/pyproject.toml`).
2. Relock just that package: `uv lock --upgrade-package <name>` (for the venvs
   add `--project docker/idarb` or `--project docker/priors`). Review the lock
   diff; it shows every version that moved with it.
3. A venv shares a package only at the same version. Where it can use the main
   environment's version, move it there with
   `uv lock -P <name>==<version> --project docker/<venv>`.
4. Move torch and torchvision in all three projects and the builder image
   (`BUILDER_IMAGE` in `docker/Dockerfile`) together.
5. CI fails while `uv.lock` is stale (`uv lock --check`).
6. Rebuild with `docker/build.sh full` and `docker/build.sh slim`; the build
   tests the image.

For a fork or a source build also check the fork's history for breaking
changes, the refs in `docker/Dockerfile` and `scripts/build.sh`, and
`README.md`'s manual install instructions.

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
