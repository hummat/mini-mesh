# Installation

## Docker (recommended)

### Setup

1. Install [Docker](https://docs.docker.com/get-docker)
2. Start and enable the Docker service:

    ```bash
    sudo systemctl start docker
    sudo systemctl enable docker
    ```

3. Install the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
4. Configure the Docker runtime and restart:

    ```bash
    sudo nvidia-ctk runtime configure --runtime=docker
    sudo systemctl restart docker
    ```

### Image variants

| Image | Download | On disk | Use when |
|-------|----------|---------|----------|
| `hummat/mini-mesh:latest` | 5.1GB | 16GB | Default — includes all features |
| `hummat/mini-mesh:slim` | 4.0GB | 12GB | Limited VRAM or disk space (no rembg, nerfstudio, SAM 3, hloc, vggsfm) |

The full image prebuilds the CUDA wheel for `gsplat`, so nerfstudio Gaussian splatting methods do
not compile CUDA extensions at runtime.

Also available on GitHub Container Registry: `ghcr.io/hummat/mini-mesh`

To use slim:
```bash
docker pull hummat/mini-mesh:slim
MINI_MESH_IMAGE=hummat/mini-mesh:slim docker/run.sh /path/to/input
```

The wrappers use `hummat/mini-mesh:latest` unless `MINI_MESH_IMAGE` is set. To
run a locally built image, use `MINI_MESH_USE_LOCAL_IMAGE=1`.

### Building custom images

The pre-built image includes native CUDA code for compute capabilities 7.5, 8.0,
8.6, and 8.9, plus PyTorch-extension PTX for 8.9.

```bash
docker/build.sh local  # Build optimized for your GPU
```

See [CONTRIBUTING.md](../.github/CONTRIBUTING.md#docker) for build variants and options.

**RTX 50XX (Blackwell):** not a native target in the published image. The PTX
fallback may work with a new enough driver, but the reliable path is a custom
CUDA/PyTorch stack with native Blackwell support.

## Manual installation

This repository includes a local setup helper for runs without Docker. It uses
the active CUDA build environment, builds pinned PoseLib/COLMAP/GLOMAP into
`.local/mini-mesh`, and installs the Python/CUDA stack into `.venv`.

```bash
cp .envrc.example .envrc
# edit .envrc for your CUDA/GCC paths and GPU architecture
direnv allow
make build
scripts/run.sh /path/to/your/video/or/images
```

Manual setup requires:

- Python 3.11 or 3.12, installed by uv
- CUDA Toolkit 12.4.x in `CUDA_HOME`
- GCC/G++ 12 for CUDA extension builds
- System C++ headers/libraries for COLMAP/GLOMAP
- `CUDA_HOME`, `CC`, `CXX`, `CUDAHOSTCXX`, `TORCH_CUDA_ARCH_LIST`, and `MAX_JOBS`
  exported in `.envrc` or in the shell running `make build`
- Optional PyTorch-extension PTX fallback via `TORCH_CUDA_ARCH_LIST=8.9+PTX`

### Optional dependencies

`make build` installs the local optional stack for runs without Docker:
nerfstudio, Splatfacto-W, rembg, SAM 3 (via transformers), HLoc, tiny-cuda-nn, gsplat and
what VGGSfM needs.
The CUDA extension sources are pinned to the same refs as the Docker image.

For custom environments, install the extras you need from `uv.lock` so every package
gets the version the Docker image and `make build` use. The extras are `core`, `nerf`
(nerfstudio), `splat` (Splatfacto-W), `rembg`, `sam3`, `vggsfm` and `hloc`:

```bash
uv sync --frozen --extra core --extra splat --extra rembg --extra sam3 --extra vggsfm --extra hloc \
  --no-install-package vggsfm --no-install-package nuscenes-devkit

# HLoc reads its third_party sources at run time, so replace the locked package with an
# editable clone at the same commit. SuperPoint, SuperGlue and R2D2 (non-commercial) stay
# out; `sfm` fetches the one you choose.
git clone https://github.com/cvg/Hierarchical-Localization.git
git -C Hierarchical-Localization checkout 3bdf494c852f157db57a1cf2039a6c826d52e702
git -C Hierarchical-Localization submodule update --init --recursive third_party/d2net third_party/deep-image-retrieval
uv pip install --no-deps --no-build-isolation -e Hierarchical-Localization

# IDArb materials (export --delight idarb). Its diffusers needs transformers 4, which clashes
# with SAM 3's, so it has its own project and lock in docker/idarb.
git clone https://github.com/Lizb6626/IDArb.git && git -C IDArb checkout df26b90e6ea47b803e1281fd9eed63cf00bb11a4
uv sync --frozen --project docker/idarb
export IDARB_PYTHON=$PWD/docker/idarb/.venv/bin/python IDARB_ROOT=$PWD/IDArb

# Instant Meshes (export --retopo instant): the authors' prebuilt binary, on PATH
curl -LO https://instant-meshes.s3.eu-central-1.amazonaws.com/instant-meshes-linux.zip
echo "0ca8b7126f0e4cef89b02bf2febb9ca3f9a27c893445696bfc660868eccb7c0c  instant-meshes-linux.zip" | sha256sum -c
unzip instant-meshes-linux.zip && install -Dm755 "Instant Meshes" .local/mini-mesh/bin/instant-meshes

# glTF Transform (the export's compressed web copy), needs Node; without it the export skips the copy
npm ci --prefix viewer/web
```

## Docker wrapper options

`docker/run.sh` and `docker/start.sh` mount your input directory at `/data` and,
by default, mount the current checkout at `/app` so the container runs the same
scripts you have locally.

Environment variables:

| Variable | Default | Purpose |
|----------|---------|---------|
| `MINI_MESH_IMAGE` | `hummat/mini-mesh:latest` | Docker image to run |
| `MINI_MESH_USE_LOCAL_IMAGE` | `off` | Use `hummat/mini-mesh:local`; fails if the image is missing |
| `MINI_MESH_DOCKER_APP` | `repo` | `repo` runs `/app/scripts/run.sh`; `image` runs the baked `/opt/mini-mesh/scripts/run.sh` |
| `MINI_MESH_DOCKER_TTY` | `auto` for `run.sh`; `on` for `start.sh` without a command; otherwise `auto` | `auto`, `on`, or `off` |
| `MINI_MESH_DOCKER_X11` | `off`; `on` with `--show` | `auto`, `on`, or `off` for COLMAP GUI/X11 forwarding; when on, `xhost` authorizes only your user, and the wrapper revokes it on exit |
| `MINI_MESH_DOCKER_PORT` | `7007` | Viewer port: a host port bound on `127.0.0.1`, `ADDRESS:PORT` to bind another interface (`0.0.0.0:7007` for all), or `none` |
| `MINI_MESH_SDFSTUDIO_SRC` | unset | An sdfstudio checkout whose `sdfstudio/` and `scripts/` replace the image's installed copies (read-only), to try fork changes without rebuilding the image |

The wrappers mount only the model caches the pipeline uses from the host's `~/.cache`: `huggingface`
(SAM 3, IDArb, a stored `hf auth login`), `torch` (torch.hub weights) and `u2net` (rembg models: 1 GB for
`--mask rembg`, on first use; 224 MB more for the smaller model of a card with 7 to 8 GB free, 176 MB for
u2net, which masks on the CPU below that).
The wrappers forward a token only to a command that needs it: `HF_TOKEN` with `--mask sam3` or `scripts/sam3_masks.py`,
`WANDB_API_KEY` with `--vis wandb` or `--vis viewer+wandb`. The interactive shell of
`docker/start.sh` gets neither.

Use the baked scripts in the image for release smoke tests:

```bash
MINI_MESH_DOCKER_APP=image docker/run.sh /path/to/input video --fps 1
```
