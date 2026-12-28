# mini-mesh

Create detailed, textured 3D meshes of anything from a short smartphone video.

![banner](assets/banner.png)

|                                   |                               |                                       |
|:---------------------------------:|:-----------------------------:|:-------------------------------------:|
| ![mokka](assets/mokka_render.png) | ![dog](assets/dog_render.png) | ![mustard](assets/mustard_render.png) |
| ![mokka](assets/mokka_normal.png) | ![dog](assets/dog_normal.png) | ![mustard](assets/mustard_normal.png) |

_Head over to the repository's [**GitHub** Pages site](https://hummat.github.io/mini-mesh) for a prettier and more
interactive version of this README!_

## Quick Start

Requires [Docker](https://docs.docker.com/get-docker), an NVIDIA GPU with 12GB+ VRAM (6GB minimum), and the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).

```bash
docker/run.sh /path/to/your/video/or/images
```

This uses a Docker image and runs the full pipeline through the checked-out
repository wrapper. Add `--help` for options.

For an object you filmed all round with a phone, mask it and let the `object` preset train:

```bash
docker/run.sh /path/to/video.mp4 sfm --undistort process --mask rembg
```

[Choosing settings](docs/choosing_settings.md) explains which preset and options to pick and why.

## Installation

### Docker (recommended)

<details markdown="1">
<summary><strong>Setup instructions</strong></summary>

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

</details>

<details markdown="1">
<summary><strong>Image variants</strong></summary>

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

</details>

<details markdown="1">
<summary><strong>Building custom images</strong></summary>

The pre-built image includes native CUDA code for compute capabilities 7.5, 8.0,
8.6, and 8.9, plus PyTorch-extension PTX for 8.9.

```bash
docker/build.sh local  # Build optimized for your GPU
```

See [CONTRIBUTING.md](/.github/CONTRIBUTING.md#docker) for build variants and options.

**RTX 50XX (Blackwell):** not a native target in the published image. The PTX
fallback may work with a new enough driver, but the reliable path is a custom
CUDA/PyTorch stack with native Blackwell support.

</details>

### Manual Installation

<details markdown="1">
<summary><strong>Full manual setup</strong></summary>

Requirements: Python 3.11, CUDA 12.4.1, COLMAP, GLOMAP, uv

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

- Python 3.11 or 3.12 via uv
- CUDA Toolkit 12.4.x in `CUDA_HOME`
- GCC/G++ 12 for CUDA extension builds
- System C++ headers/libraries for COLMAP/GLOMAP
- `CUDA_HOME`, `CC`, `CXX`, `CUDAHOSTCXX`, `TORCH_CUDA_ARCH_LIST`, and `MAX_JOBS`
  exported in `.envrc` or in the shell running `make build`
- Optional PyTorch-extension PTX fallback via `TORCH_CUDA_ARCH_LIST=8.9+PTX`

</details>

<details markdown="1">
<summary><strong>Optional dependencies</strong></summary>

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

</details>

## Usage

```bash
# Docker
docker/run.sh /path/to/your/video/or/images

# Manual/local
scripts/run.sh /path/to/your/video/or/images

# The app, in the browser (`make web` needs Node 22 or newer, once per checkout)
make deps web
uv run mini-mesh-viewer --root /path/to/your/data
```

The pipeline runs 5 steps: **video** → **sfm** → **process** → **train** → **export**

By default, the runner chooses SfM from the number of images it will process:
up to 150 images use COLMAP exhaustive matching, 151-500 images use GLOMAP
exhaustive matching, and video inputs with more than 500 extracted frames use
GLOMAP sequential matching. Large image-directory inputs stay on GLOMAP
exhaustive matching unless you pass `sfm --matcher sequential`. Training uses a
preset (see [Presets](#presets)): `object` on masked data (`process --mask` other
than `none`), `unmasked` without masks.

Studio turntable sets taken with a very long lens (a field of view of a few
degrees) defeat COLMAP, which starts far from the true focal length and places
only a handful of the photos, or (on a single level ring) all of them in the
wrong places. When a COLMAP or GLOMAP run places under half of them, or gets a
studio set's turntable wrong, `sfm` maps the matches again with long focal
lengths, and if no result passes its checks, it fits a turntable model (a still
camera per ring while the object turns in equal steps). You set nothing and need
no masks, but the set has to look like this:

- photos named `HH-AA` (ring and step, e.g. `02-07.jpg`), or a single ring
  numbered in shooting order (`01.jpg`, `02.jpg`, ...);
- every ring a full turn in equal steps of at least 8 photos, all at one zoom;
- the camera level with the object or above it, in front of a plain backdrop.

If no poses pass, the stage stops and lists what it tried. A run that places half
of the photos or more is left as it is, unless the photos have such names and the
same plain border, and its cameras do not move as on a turntable; even then its
poses stay, with a warning, if nothing better is found. `sfm --fallback always`
replaces COLMAP's model whatever it looks like, and `sfm --fallback none` keeps
it.

The app opens on the scan that is running or was made last, and lists
all others beside it; it shows the settings of each and compares any two. On the
page of all scans you can remove one: its folder moves to `.removed` in its root,
nothing is deleted, and you can undo it. It
also starts the same pipeline: you pick a preset, change any setting, and see the
command it runs. Every setting has a tooltip with its effect, its cost and its default. The view in the middle follows the run from the
photos to the finished model and always shows the newest state. You can go back
to an earlier step at any time while the run goes on. One run at a time uses the GPU. A run goes on when you close
the browser or restart the app; you can stop it, and resume it from its last
training checkpoint. While a model trains, you see its curves and evaluation
images, and can look at it from any side; training keeps 90 % of the time
(`train --live-train-share`) unless you hold it for a full-size picture.
`--live-snapshots periodic` also saves a coarse mesh, or the splats, every 1000
steps. The app prints the address to open and reaches nothing
outside the `--root` directories. For access from another machine, put a reverse
proxy with TLS in front and pass its address with `--origin`, or forward the port
over SSH.

Runs use the same environment as the command line, so `MINI_MESH_IMAGE` and
`MINI_MESH_SDFSTUDIO_SRC` pick the Docker image and the fork checkout. A run that you
stop before training may leave part of the frames or of the SfM model behind; set
that stage to run again when you start the next one. A run on a benchmark scene is
scored at the end, which needs Blender; scenes are found at `ROOT/scenes/NAME` and
`ROOT/NAME`.

Checkpoints are written every 2000 steps, and only the last one is kept. Lower
**save_every** to lose fewer steps when you stop a run.

Pass arguments to specific steps using sub-commands:

```bash
docker/run.sh /path/to/input video --fps 1 sfm --method glomap process --mask rembg train --preset object-best
```

Use `video --frames <N>` instead of `--fps` when you want a fixed frame budget
sampled across the whole video or `--time_slice`. Use `video --max-frames <N>`
to keep the requested FPS unless it would exceed that frame budget.

The frame budget sets how many frames you get, not which ones. `video` cuts the
video into as many equal windows as frames, and `scripts/sharp_frames.py` keeps
the sharpest frame of each: the mean of the strongest 10% of gradients in the
central 60% of the frame, which follows the object's edges rather than a
defocused background. Within one window all frames show nearly the same view,
so coverage stays as it was. A frame that is still clearly blurred compared with
its neighbours is dropped while at least 32 remain, so you can get a few frames
fewer than you asked for. Scoring decodes the video once more at up to 1600 px
(twice if a frame looks blurred) and needs python3 with numpy and ffprobe.
`video --uniform` switches all of this off and takes the frame at each fixed
time step; [Choosing settings](docs/choosing_settings.md#capture) has the
numbers.

`sfm --undistort` turns the frames into pinhole frames after SfM
(`scripts/undistort.sh`), so masks, the object bound, crops, `transforms.json`,
training and the texture bake all see one camera model. Without it, the
distortion coefficients go to `transforms.json` and the training rays carry
them, while the frames stay distorted. COLMAP's `image_undistorter` picks each
pinhole camera (the largest view without blank borders, one size for all frames
of a camera) and writes the PINHOLE model; fisheye models become PINHOLE too,
which crops the periphery and leaves every later step one camera model to
handle. COLMAP's own resampling is a bilinear lookup followed by a rescale to the
new size, which kept 40 to 57% of the edge measure above on 4K frames and 71% on
1080p frames, so `scripts/undistort.py` redraws the frames bicubically from the
originals instead (89 to 98%). Masked images in `masks/` (for
`process --mask true`) are undistorted with them. The originals stay in
`images_distorted/`, `sparse_distorted/` and `masks_distorted/`. Datasets whose
cameras are pinhole already are left as they are. We recommend it for phone
video: on one capture with mild distortion it gained F@0.1 mm 0.005 and F@0.05 mm
0.007, a small win on a single scene, so it stays opt-in.

The final mesh appears next to your input. Steps already completed are skipped
(use `--overwrite` to re-run). An export is kept like any other step: asked for with other options, such as another
`--target-num-faces`, it warns which differ and leaves the files as they are.

A finished training is kept too. A command that asks for another preset, model, `--steps` or train argument than it
was made with stops and says so: `train --name` trains next to it, `train --overwrite` replaces it. Options the
command leaves out are not compared. `sfm --overwrite` and `video --overwrite` start again from the original photos
and frames and process the data again, with the mask method and process options used before; so does processing that
was cut off. Over a finished training they stop the same way until you add `train --overwrite` or `train --name`.

Photos with an EXIF orientation are turned upright before SfM; the files as they were go to `images_exif/`.

Pass a video or a folder of photos. A video's results go next to it. A folder of photos of any name is a project of
its own: its photos are linked into `images/` inside it (copied where a link is not possible), the files themselves
stay as they are, and all results go into the folder. A folder named `images` counts as the images of the folder
around it, which gets the results.

Before you train, open `prep.html` in the input directory, which `process` writes.
It shows the camera poses and SfM points and, on masked data, the hull the masks
carve, with every frame's mask against the hull's outline and the frames that
disagree first. If the masks drop a thin staff in most frames, you see it there
instead of in the finished mesh. To write it for an existing dataset, run
`uv run mini-mesh-viewer export DATA -o DATA/prep.html --inputs-only`; the page comes
from the web app, so build that first with `make web`.

The same command without `--inputs-only` adds the best mesh, splat and point cloud,
and the result is one HTML file that opens offline in Chromium and Firefox:

```bash
uv run mini-mesh-viewer export DATA -o result.html                  # the original files
uv run mini-mesh-viewer export DATA -o small.html --mode preview    # recompressed, with some loss
```

It also takes a run directory (`DATA/.mini-mesh/runs/RUN`) and then shows the training
curves with the last evaluation images; `--with-snapshots` adds the earlier ones and the
mesh snapshots. It prints what takes the
space, and `--max-mb` makes it fail instead of writing a larger file. Paths, commands
and logs stay out of the page; scores and ground truth go in only with `--with-gt`.

`train --overwrite` removes the old run only once the trainer has accepted the new options. Until then it waits
next to it as `run.previous`, and returns if the trainer refuses them or the run is interrupted (after a kill, on
the next run).

Training counts as completed once it saved the checkpoint of its last step, so a
rerun after an interruption trains again from scratch. The cut-off training's
checkpoints wait in `previous_training` in its folder until the new one has saved
one, and return if it never does. To resume instead, keeping the checkpoints:

```bash
docker/run.sh /path/to/input train --name my-run --resume
```

Use `--resume-step <step>` to load a specific checkpoint. Resume uses
`sdfstudio_models/` for SDF models and `nerfstudio_models/` for NeRF/splat
models; it fails if no checkpoint is present instead of silently starting over.

### Creating a model from pictures

With only one or a few pictures of an object there is nothing to reconstruct from. `scripts/create.py` generates a
model instead, with an AI model you install separately or a paid one online. The sides no picture shows are invented, so
scan whenever you have the object.

From one photo of a painted miniature, with your own fal.ai key in `FAL_KEY`, this draws the missing sides and orders
the model, for about $0.92:

```bash
uv run scripts/create.py photo minis/rider rider.jpg    # minis/rider/models/001/rider.generated.glb
```

On your own computer:

```bash
uv run scripts/create.py install                        # once: shows the licences and asks
uv run scripts/create.py new minis/rider rider.jpg      # or front=1.jpg left=2.jpg back=3.jpg right=4.jpg
uv run scripts/create.py model minis/rider
```

The local generator is [Pixal3D](https://github.com/TencentARC/Pixal3D). It is not part of mini-mesh, needs 12 GB of
GPU memory, and its authors marked the weights as not meant for users in the EU. The installed set is for
non-commercial use because of nvdiffrast. `model --backend tripo` orders from Tripo H3.5 online instead. That costs about
$0.65 a model, needs your own fal.ai key and no installation, and asks before it spends anything. [Creating a model from
pictures](docs/create.md) has the recipe, what it was tested on and the limits.

### Batch processing

Use `scripts/batch.sh` to run the same pipeline over every video and every folder of photos in a directory, or over an
explicit list of them. A photo folder holds the photos directly or in its `images/` folder. Each video and folder gets
its own work directory, named after it, so outputs do not collide; a video is linked there, and photos are linked or
copied to `images/` unless the folder has them there already.

```bash
scripts/batch.sh /path/to/figures -- train --preset miniature export --base-diameter 25
scripts/batch.sh /path/to/videos -- \
  video --fps 4 \
  train --preset splat --name splat --vis viewer \
  export --obb-scale 1.5 1.5 1.0
```

The default runner is Docker. Use `--runner local` for a local install, or
`--copy` when hardlinks are not possible across filesystems. For explicit lists from different parent directories, pass
`--work-root`. Batch runs are sequential; a failed one does not stop the others, and the script reports the failures
at the end and exits with status 1.

### Multiple videos of one scene

Use `scripts/scene.sh` when several videos show the same scene and should feed
one reconstruction. It extracts all videos into one shared `images/` directory
with collision-proof frame names, writes `.mini-mesh/frame_sources.tsv`, then
runs the normal pipeline once on that image scene.

```bash
scripts/scene.sh --runner docker --work-dir /path/to/scene \
  /path/to/video1.mp4 /path/to/video2.mp4 -- \
  video --fps 4 \
  sfm --method glomap process --mask rembg \
  train --preset splat --name splat \
  export --obb-scale 1.5 1.5 1.0
```

The optional `video ...` context is used only for frame extraction and is not
forwarded to `run.sh`. Use `--overwrite` before `--` to rebuild the assembled
frames and rerun the downstream pipeline with overwrite enabled. If the videos
come from different cameras or zoom settings, pass `sfm --camera_model ...`
carefully; the default SfM path assumes one shared camera.

### Docker wrapper options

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

### Presets

A preset picks the model and its settings for one use case. `train --preset NAME` selects one; without it the
run trains `object` on masked data and `unmasked` otherwise. `train --steps N` changes the length, and the
learning-rate schedule ends with it; the object presets' annealing ends halfway, but never later than step
5000, where every measured run ended it. `scripts/run.sh --list-presets` prints each
preset with the measurement behind it, and `--list-presets --json` adds the options each preset takes.

| Preset | Model, steps | Use it for |
|--------|--------------|------------|
| `object` | `neus-grid`, 10k | Mesh and colour of a masked object filmed all round (default on masked data) |
| `miniature` | `neus-grid`, 10k | A painted figure on a round base: masks made for you, matt paint, 40,000 triangles, exact base |
| `object-best` | `neus-grid`, 20k | The final mesh of an object, at twice the training time |
| `preview` | `neus-grid`, 5k, smaller mesh and texture | Checking masks, poses and framing before a full run |
| `asset-pbr` | `neus-grid`, 10k | A textured asset: base colour, roughness, metallic and ambient occlusion maps |
| `glossy` | `neus-grid`, 10k | Glossy or partly metallic objects with blown highlights |
| `unmasked` | `neus-facto`, 20k | A capture without masks, background and all (default without masks) |
| `splat` | `splatfacto-mcmc`, 30k | Gaussian splats as a PLY any splat viewer renders |
| `splat-web` | `splatfacto-mcmc`, 30k | Splats for a web page, capped at 250k Gaussians and also written as SOG |
| `nerf` | `nerfacto`, 30k | A NeRF with a video along the camera path; `splat` gives the better picture |

**Painted miniatures.** One command goes from photos or a video to the finished figure:

```bash
docker/run.sh /path/to/photos train --preset miniature export --base-diameter 25
```

`miniature` is `object` plus: masks with rembg (`process --mask sam3` or `true` still choose others; masks it made
are made again with the data, while files you put or changed in `masks/` are never replaced unasked), a mask loss of
0.01 (without it a white backdrop can fill gaps and form a block
under the base), 40,000 triangles (`export --target-num-faces`), matt paint (`export --no-matte` keeps the trained
metalness) and an exact round base (`export --no-round-base`). `--base-diameter` is the width of the base in
millimetres and gives the model its real size; without it the shape is right and the size is not. A figure without a
round base keeps its own, with a warning. `train --steps 20000` trains a finer one.

The `object` family needs masks (`process --mask sam3`, `rembg` or `true`). It trains on the photo crops, with
the background rendered past the object's box, and shades with base colour, roughness and metallic; the export
writes a base colour texture and an ORM texture (occlusion, roughness, metallic). [Choosing
settings](docs/choosing_settings.md) gives the numbers behind each preset.

With at most 20 photos, the `object` family starts the surface from the visual hull of the masks instead of a sphere,
since from a sphere it often never finds the whole object. The log says so, and `train --pipeline.model.hull-init False`
turns it off (`True` turns it on for more photos). With an sdfstudio fork of
`v0.12.0` or older the run warns and starts from the sphere.

The same happens, with any number of photos, when they are all one low ring: taken from one height (elevation about
the object spread by at most 0.7 degrees, at most 10 degrees above or below it) with no gap over 90 degrees, as from a
tripod and a turntable. From such a ring a sphere start often loses the base. A hull start fills what no outline shows,
such as a well's shaft, and training has to open it again; for a hollow object photographed like this pass
`train --pipeline.model.hull-init False`.

A `neus-grid` run on masked data that started from a sphere and is still a soft fog at step 2000 (sdfstudio's
warning) is stopped there and trained once more from the visual hull. The log says so, and the run directory, the
export and the exit code are those of the second training; it can come out as fog too, and then there is no third.
Setting `train --pipeline.model.hull-init` yourself (`True` or `False`) or resuming a run rules the restart out.
The restart needs an sdfstudio fork with `--pipeline.model.stop-on-fog`; an older one only warns.

When the surface of a `neus-grid` run on masked data without a normal prior is still soft at step 2000, the last
line of the run says so and names `train --normal-prior marigold --overwrite`, which trains again with normals read
from the photos (`moge3` is the non-commercial alternative). On DTU scan 110 that took the error from 2.98 to 0.94 mm.
The app lists this, and the warnings about cameras and masks, beside the finished result.

A preset is a shell file in `config/`. A custom one needs a path with a `/`, such as `./my-preset.sh`, since a
bare name never loads a file from the working directory; copy a bundled preset to start. `train --model NAME`
instead trains that method with its own settings and no preset, e.g. `neus`, `neuralangelo` or
`splatfacto-w-light`. Full `splatfacto-w` is not exposed: it expects the plugin's Phototourism/Nerf-W dataparser
and dataset layout, not mini-mesh's processed `transforms.json` data.

**Normal prior (`train --normal-prior moge3|metric3d|marigold`, SDF models on masked data):** before training,
predicts a normal map and a confidence for every processed frame with the sdfstudio fork's
`scripts/datasets/mono_priors.py`, then trains with the normal loss at the weight measured for that model (0.064
for `moge3` and `metric3d`, 0.05 for `marigold`), lowered linearly to 0 by step 5000 (halfway through shorter
runs). Frames that have a prior keep it, and `process --overwrite` deletes them. `--pipeline.model.mono-normal-loss-mult` and
`--pipeline.model.mono-normal-decay-end` in the train args override the weight and the decay. `moge3` takes
MoGe-3's normals and Metric3D v2's confidence; we recommend it. On two sculpts with reference geometry it raised
F@0.1 mm by 0.011 and 0.015 and F@0.05 mm by 0.014 and 0.026 (10 000 steps), and on a glossy real capture by
0.003, where runs differ by 0.002 to 0.004 between seeds. `metric3d` and `marigold` gained on one of the sculpts
only, and Marigold at a constant weight cost up to 0.09 at 0.1 mm
([recon_and_generation.md](docs/recon_and_generation.md#miniatures), item 5). Fine relief and shiny surfaces gain more
than these scores show, and on dark or shiny objects `marigold` helps as much as `moge3`
([choosing_settings.md](docs/choosing_settings.md#objects)). MoGe-3's weights are for
non-commercial use only and each model downloads about 5 GB on first use, so the prior stays off by default.

The weights come with their own licences ([Dependencies](#dependencies)); use `marigold` for commercial work.

The option needs the sdfstudio fork at `v0.12.0` or later. In Docker the full image runs
the script in its own environment (`/opt/priors`, locked by `docker/priors/uv.lock`), since MoGe-3 needs
numpy 2; the slim image does not have it. `sfm --pair-prior` shares it.
A local install runs the script with `uv run --script`, which builds that environment from the script's inline
metadata.

**Dense match points (`train --dense-points roma`, SDF models on masked data):** before training, matches every
training frame with its neighbours using [RoMa v2](https://github.com/Parskatt/RoMaV2) and turns the pixels on
whose depth three views agree into 3D points (the sdfstudio fork's `scripts/datasets/dense_points.py`). Training
pulls the surface to them at a constant weight of 0.1, which `--pipeline.model.sparse-points-sdf-loss-mult` in the
train args overrides. The points are kept until the frames, poses or split change, and `process --overwrite`
deletes them. On warrior-horseback, a rendered sculpt with reference geometry, F@0.1 mm rose by 0.013 and 0.011
(two seeds, 10 000 steps), mostly because recesses that the photos alone left up to a millimetre off moved to the
right depth. On tarian it rose by 0.004, about the noise between runs. At 0.05 mm we could not show a gain (+0.007
and -0.011 on warrior-horseback). `--normal-prior moge3` gained as much on warrior-horseback and more on tarian. We
have not trained with both. Matching 84 frames takes about 4 minutes and 7.6 GB on an RTX 4070, after a 1.1 GB
download on first use.

The option needs the sdfstudio fork at `v0.13.0` or later and stops before the first stage if the installed one is older.
In Docker, the full image has RoMa's source, the slim image does not. A local install runs the script with `uv run --script`.

RoMa's code is [MIT](https://github.com/Parskatt/RoMaV2/blob/main/LICENSE). Its weights contain Meta's DINOv3
backbone and it runs DINOv3's code, both under the
[DINOv3 License](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md). Commercial use is allowed. The
licence forbids military, nuclear and espionage uses, work on guns or illegal weapons, anything subject to ITAR, and
reverse engineering, and it excludes users who are targets of trade sanctions. Publications of research that used it
must acknowledge DINOv3, and whoever passes on the model or a derivative must do so under the same licence and
include a copy. mini-mesh ships neither the weights nor the DINOv3 code; both download at run time.

<details markdown="1">
<summary><strong>Export methods</strong></summary>

**SDF models** (automatic): Extracts mesh → creates texture coordinates → bakes colors onto texture → cleans the mesh
(`mesh.clean.glb`) → compresses a copy for web pages (`mesh.clean.web.glb`). The export keeps every triangle, usually 1.5
to 3 million, because reducing them to 50,000 (the default up to version 0.7) removed visible relief such as chain links
and facial features. `--target-num-faces 200000` reduces the mesh for programs that cannot take that many;
[Choosing settings](docs/choosing_settings.md#export) shows what each count loses.

The export also writes a picture sheet (`mesh.clean.sheet.jpg`, `export --no-sheet` leaves it out): two photos beside
the model seen from the same cameras, the model turned by 90, 180 and 270 degrees, and a view from 60 degrees above.
It tells at a glance whether the mesh is right, and the viewer app shows it with the exported files. A CPU draws it in a
few seconds.

The normal map uses finite differences of the SDF with a step of 0.1% of the object's diagonal. Only a reduced mesh, up
to about 400,000 triangles, gets this map, and it brings back much of the relief the reduction removed. The full mesh
carries that relief itself, so by default the export leaves the map out. `export --normal-fd-step None` bakes the
autodiff normals for any mesh, and any other value sets the step.

**Export method selector** (`export --method <name>`):
- `poisson` — Reconstructs smooth surface from rendered point cloud (default)
- `tsdf` — Fuses depth maps into a volume, then extracts mesh
- `pointcloud` — Export as point cloud (no mesh)
- `orbit-frames` — Render a spiral RGB image sequence to `orbit_frames/` for frame-snapping web/blog viewers
- Gaussian splats are automatic for splatfacto models; `splatfacto-w-light` bakes its mean appearance embedding by
  default and uses classic rasterization plus denser splatfacto-style culling/splitting thresholds for portable PLY
  output. Use `export --appearance-mode index --appearance-idx <N>` to bake a specific training image appearance.

For NeRF/ngp models, request several exporters by repeating `--method` or using
a comma-separated value, for example `export --method poisson,orbit-frames`. For SDF and splat models,
`orbit-frames` is additive to the normal export.

Orbit frames are written as JPEG, which is what a web viewer wants. Frames that will be scored against other
renders need `export --method orbit-frames --orbit-image-format png`: JPEG error largely cancels between two
near-identical images and decorrelates as they separate, so it grows with the effect being measured rather than
sitting under it as a constant floor. `docs/evaluation.md` has the measurements. The flag reaches NeRF and splat
orbits; `sdf-render` has no image format option and its frames stay JPEG. A frame directory written in one
format is not reused for the other: the export skips it and says so, and `--overwrite` clears the old frames
before rendering rather than leaving a sequence that is part JPEG and part PNG.

**Cropping:** nothing is cropped unless you ask. Passing any of `--obb-center`, `--obb-rotation`, or
`--obb-scale` turns on an oriented box and the other two fall back to `0 0 0`, `0 0 0`, and `1 1 1`; nerfstudio
ignores a partial triplet, so one flag has to supply all three. The box spans ±scale/2 about its centre, in the
frame the dataparser produced by auto-scaling the cameras, which is not a frame you can guess: pick the numbers by
looking at the result rather than by reasoning about the capture.

**Splat cleanup:** an exported splat keeps all its Gaussians unless you ask for a filter. `--clean-opacity 0.05`
drops the nearly transparent ones and writes `splat.clean.ply` next to the untouched `splat.ply`; a SOG file is then
made from the filtered splat. Across 15 splatfacto-mcmc exports 0.05 removed between 4.9% and 62% of the Gaussians,
median 28%. It was the default until a blind comparison on three scenes. On the scene that lost 62% the unpruned
splat looked better in the video and both stills. On the two that lost 5% and 28% the videos looked the same. At 0.1
the loss showed on two of the three. So use it when file size matters, and look at the result. The numbers are in
`docs/evaluation.md`.

`--clean-max-scale-quantile <q>`, `--clean-max-anisotropy <ratio>` and `--clean-sor` switch on the size, needle, and
outlier filters. Nobody has measured those three, and the needle filter in particular is not the
free win it looks like: an axis ratio of 20 would take 46% of the Gaussians out of one export, and a thin
Gaussian is how a splat represents thin structure. The script also works on an existing PLY, so you can try settings
without re-exporting:

```bash
scripts/clean_splat.py splat.ply --dry-run --sor          # report what each stage would remove
scripts/clean_splat.py splat.ply -o splat_clean.ply --opacity 0.1
```

**SDF mesh cleanup:** after the texture bake, `scripts/clean_mesh.py` writes `mesh.clean.glb` next to the untouched
`mesh.glb`. It keeps the largest part of the mesh plus any small part the training masks cover in enough views, unless it is a
crumb of under 0.2% of the surface. With
masks it then removes solid pieces the masks and photos rule out, such as a white block that colour alone left under
a base on a white backdrop. A view speaks against a point that lies outside its mask where the photo shows the plain
backdrop, by its distance from whatever else the photo shows, so a part that a mask dropped stays, and in front of a
cluttered background little is removed. A piece goes
when at least a fifth of the views that have it in their image see it more than 0.5% of the object's bounding-box
diagonal out that way, somewhere by more than 2.5%. A part that is only somewhat too thick stays, and
nothing is trimmed if that would take more than half of the surface (`export --no-mask-trim` turns the step off).
It then
fits the table plane to the SfM points around the object (with masks, a plane under which the photos show the object
is refused), cuts the mesh there, and closes the opening with a cap
textured from the nearest surface. On a thermos scan the cut takes the chamfer distance to the ground truth from
0.096 to 0.054 mm (F-score at 0.25 mm from 0.917 to 0.952). With masks it then carves off what the cut left of the
table: faces within 3% of the object's bounding-box diagonal above the plane that lie outside the mask in at least
half the views seeing them. A run without a mask loss also forms the table around the object; on a capture of a painted figure
trained that way the carve takes the held-out silhouette IoU from 0.84 to 0.93, and on the same capture trained on
masks it removes 4 faces. Without masks only the size rule runs (parts above 5% of the area) and nothing is
carved, and without SfM points or a plane around the object the cut is skipped; the log says which. The script
needs `mesh_frame.json`, which `scripts/mesh_frame.py` writes from the run's config: the training cameras, masks
and SfM transform in the mesh's frame. `export --no-clean` skips all cleanup.

**Materials from IDArb (`export --delight idarb`, SDF only, off by default):** runs
[IDArb](https://github.com/Lizb6626/IDArb) on the masked training frames (`$exp/idarb/`, one `.npz` per frame) and
bakes its albedo, roughness and metallic onto the cleaned mesh as `mesh.clean.idarb.glb` (`mesh.idarb.glb` with
`--no-clean`). It needs masked data and about 11 GB of GPU memory, and on an RTX 4070 it takes about 6 s per frame
plus a few minutes of baking. On matte and plastic objects the base colour matches or beats the PBR alternatives we
tried (23.3 dB on a vase, 22.7 dB on a thermos). Skip it for dark or mirror-like metal (binoculars, a chrome lighter,
brass), where its base colour scored below the alternatives; the trained PBR colour did best on brass. The weights
(`lizb6626/IDArb`) come from the Hugging Face hub on first use.

**Matt paint (`export --matte`, SDF only, off by default):** training takes much of a painted surface for metal
(median metalness 0.29 to 0.74 on eight figures), which shines like copper under a lamp. `--matte` sets metalness 0
and roughness 0.72 on the final mesh. The maps stay in the file and `export --no-matte` brings the trained values
back, without texturing again.

**Round base (`export --round-base`, SDF only, off by default):** for miniatures on a round plastic base. A plain
rim gives photos nothing to hold on to, so it often comes out with holes, spikes or the wrong size.
`scripts/round_base.py` measures the base on the mesh and writes a copy (`*.round.glb`) in which the rim and the
underside are a smooth truncated cone in the median colour of the old rim. The modelled top and what hangs over the
rim stay as they were, with their textures; where the top has gaps, you look into a dish in the new base. With masked photos, their outlines correct the size where the mesh is
off, for example when a white backdrop was reconstructed as part of the rim. A model without a round base is left as
it is. `export --base-diameter 25` also scales the model so that its base is 25 mm wide, and another size on the next
export takes seconds. The script also works on any textured GLB, with `--diameter 25` and `--color "#8a7458"` to
choose the rim colour:

```bash
uv run scripts/round_base.py figure.glb --diameter 25   # writes figure.round.glb
```

**Quads for editing (`export --retopo instant`, SDF only, off by default):** rebuilds the mesh from quads with
[Instant Meshes](https://github.com/wjakob/instant-meshes) as `mesh_retopo.ply` and textures that instead of the
extracted `mesh.ply`. Quads are easier to sculpt, UV-unwrap and rig than the triangles marching cubes leaves. The
price is fine detail: at the default `--retopo-target 50000` quads (about 98,000 triangles) the largest deviation from
`mesh.ply` is 0.19 to 0.30 mm on an object 32 mm long, against 0.04 to 0.05 mm for `--target-num-faces 50000`. Keep
the default for printing and viewing. [Choosing settings](docs/choosing_settings.md#export) has the measurements. The
Docker image contains the binary from the next build on; for a local install see the optional dependencies above.
An existing `mesh_retopo.ply` is kept, so pass `--overwrite` after changing the target.

**Shipping to the web:** the container format is a larger lever than anything in this filter. One 250k-Gaussian
export measures 43 MB as a PLY, 4.2 MB as `.spz`, and 2.0 MB as `.sog`; running the opacity filter first takes the
SPZ to 1.6 MB. `npx @playcanvas/splat-transform in.ply out.spz` converts between all three. Clean first, convert
second: the compressed formats quantize what they are given, so a Gaussian removed beforehand costs nothing at all. For
`.sog`, add `--sog-version 2`: since version 3.11 the tool writes SOG version 3, which Spark 2.4 and older viewers show
wrongly.

</details>

<details markdown="1">
<summary><strong>Process options</strong></summary>

- `--mask <method>` — Background masking: `rembg`, `sam3`, `true` (use your own masked images in
  `masks/`, which `--overwrite` keeps), `none`
- `--mask-prompt <text>` — Object `--mask sam3` keeps. Required with every preset but `miniature`: name the
  object you captured, e.g. `"coffee pot"` or `"toy car"`. `miniature` takes `figurine with base` without it
  (plain `figurine` leaves a miniature's base out). SAM 3 finds every instance of the prompt and tracks it through
  the frames, back to
  the first ones too; if no frame gets a mask, try another prompt. Repeat the option to add parts
  the object holds, which its own mask often leaves out; a part counts only in frames where it
  touches the object. Without the option, `miniature` keeps `figurine with base` plus `weapon`, which
  catches a miniature's staff or sword.
- `--camera-repair <auto|off>` — With masks, `process` checks every photo's outline against the others: the shape
  all masks allow, seen from that camera, must reach the outline; where the object runs out of a photo, that photo
  says nothing about what lies beyond. With `auto` (default), photos that do not fit are
  left out, a whole ring taken from one height or single ones, when they are at most a third, at least 24 remain, no
  gap of more than 90 degrees around the object opens, and the rest then fits. On a turntable set (`HH-AA` file
  names), `sfm` also places the photos COLMAP left out, from their matches. A photo that would be left out first
  gets a new camera, from its matches with the others or its ring's place on the turntable, and stays when its
  matches agree with that camera and its outline then fits. A set can also pass with a group of photos a little off,
  for example a second round after the figure was nudged; `auto` leaves that group out too when the others then fit
  far better, within the same limits. `transforms.all.json` keeps every photo and camera as it was. When too much is
  wrong, or with `off`, it warns: the mesh will be wrong there. Retake those photos or run `sfm` again. The same
  warning appears when masks lose a thin part, such as a grey blade over a printed page, in many photos: it then also
  names the photos whose masks cut away what others show, and `camera_check.jpg` has the lost part in red.
- `--mask-repair <auto|off>` — With `--mask rembg`: when that check fails because a few photos' masks lost a long thin
  part, `auto` (the default) draws the part into those masks from where the other photos show it, and keeps the change
  only if the check then passes. The log names the photos and `images_unrepaired/` keeps them as they were.
- `--min-match-ratio <float>` — Fail if fewer than this fraction of images get poses (default: 0.5)
- `--crop-factor <top bot left right>` — Crop images before processing, or `auto` with masks: cut each
  frame to a window around its mask, all the size of the largest mask box plus 10% a side. Every frame
  keeps its own principal point, and SfM still runs on the full frames.

`--mask sam3` uses the [`facebook/sam3`](https://huggingface.co/facebook/sam3) weights, which are
gated: accept the license on the model page, then run `hf auth login` or export `HF_TOKEN`; a run without access
stops before its first stage. `--mask rembg` needs no login.
With `--mask sam3`, `docker/run.sh` forwards `HF_TOKEN`; it always mounts the Hugging Face cache
(including a stored login) from the host's `~/.cache/huggingface`.

</details>

<details markdown="1">
<summary><strong>Visualization</strong></summary>

**TensorBoard (default):**
```bash
docker/run.sh video.mp4 train --vis tensorboard
tensorboard --logdir /path/to/your/data  # on host
```

**Weights & Biases:**
```bash
export WANDB_API_KEY=your_api_key  # add to ~/.bashrc
docker/run.sh video.mp4 train --vis wandb
```

**Web Viewer:** Automatically configured for nerfstudio's real-time 3D viewer.

</details>

<details markdown="1">
<summary><strong>Artist-in-the-loop workflow</strong></summary>

1. Run pipeline up to mesh extraction only:

   ```bash
   docker/run.sh /path/to/input video --fps 2 sfm --method glomap process --mask rembg train --preset object-best export --mesh-only
   ```

2. Edit `train/<name>/<model>/run/mesh.ply` in Blender (don't change global transform)

3. Run texturing only:

   ```bash
   docker/run.sh /path/to/input export --texture-only
   # Or with edited mesh:
   docker/run.sh /path/to/input export --texture-only --input-mesh-filename mesh_edited.ply
   ```

   To edit quads instead of triangles, extract with `export --mesh-only --retopo instant`, edit `mesh_retopo.ply`, and
   texture it with `export --texture-only --input-mesh-filename mesh_retopo.ply`.

4. **(Optional) Compress an edited mesh for a web page:**

   The export already writes `mesh.clean.web.glb`, which holds every triangle in about 10 MB instead of 60 MB. After
   editing `mesh.clean.glb` in another program, make a new copy with the same settings
   ([glTF Transform](https://gltf-transform.dev/); Meshopt geometry, AVIF textures):

   ```bash
   npm ci --prefix viewer/web               # once; the Docker image has it installed
   python scripts/web_copy.py edited.glb    # writes edited.web.glb
   ```

   `<model-viewer>` needs its
   [Meshopt decoder](https://modelviewer.dev/docs/) (`meshoptDecoderLocation`) for such a file, and three.js needs
   `GLTFLoader.setMeshoptDecoder`. Avoid `gltf-transform optimize` without `--simplify false`: it also removes triangles,
   from 1.73 to 0.56 million on one figure. Blender does not read the compressed copy, so open `mesh.clean.glb` there.

<details markdown="1">
<summary>Without Docker</summary>

```bash
# Step 1: Extract mesh only
scripts/run.sh /path/to/input \
  video --fps 2 sfm --method glomap process --mask rembg train --preset object-best export --mesh-only

# Step 3: Texture only (after editing mesh)
scripts/export.sh /path/to/data/train/<name>/<model>/run --texture-only
# Or with edited mesh:
scripts/export.sh /path/to/data/train/<name>/<model>/run --texture-only --input-mesh-filename mesh_edited.ply
```

</details>

</details>

## Troubleshooting

Common issues and solutions:

| Problem | Quick fix |
|---------|-----------|
| Bad results | Improve input: 30-120s video, good lighting, cover all angles; then see [FAQ](docs/faq.md) |
| CUDA OOM | Reduce `--pipeline.datamanager.train-num-rays-per-batch`; `--downscale-factor 2` fits too but costs accuracy |
| Few SfM poses | Try `--matcher exhaustive`, `--method glomap`, or `--method hloc` ([non-commercial](#dependencies) as configured) |
| `No usable camera poses` | Under half of the photos got a pose, and the turntable fallback found none it trusts; see [troubleshooting](docs/troubleshooting.md#sfm-registers-few-or-no-images) |
| Training diverges | Check dataparser near/far logs; SDF defaults auto-derive bounds, but explicit `near-plane`/`far-plane` still override |
| Wrong mesh scale | Adjust `--scale-factor` (default 2.5); masked runs scale the object from its mask hull to radius 0.8 of the SDF sphere, `--object-radius 0` restores the camera-based scale |

More symptoms and fixes are in **[docs/troubleshooting.md](docs/troubleshooting.md)**.

## Documentation

- **[Choosing settings](docs/choosing_settings.md)** — Which preset and options to use, with the measurements behind them
- **[FAQ](docs/faq.md)** — Short answers to common questions
- **[Creating a model from pictures](docs/create.md)**: One or a few pictures instead of a scan, with a generator you install separately
- **[Troubleshooting](docs/troubleshooting.md)** — Symptoms and fixes
- **[Examples](docs/examples.md)** — Commands for common captures
- **[Blender](docs/blender.md)**: Opening splats, textured meshes and the photo cameras in Blender
- **[Methods & Models](docs/methods_and_models.md)** — Background: how NeuS, NeRF, and other methods work
- **[BRDF & Shading](docs/brdf_and_shading_effects.md)** — Background on reflective and glossy surfaces (research report)
- **[Evaluating splat quality](docs/evaluation.md)** — Why PSNR/SSIM/LPIPS undersell splat quality differences
- **[Benchmark](docs/benchmark.md)** — Scoring meshes and materials against ground truth on synthetic and real scenes; `scripts/benchmark.py fetch scripts/benchmark-scenes.tsv ROOT` downloads the scenes
- **[Reconstruction and generation](docs/recon_and_generation.md)** — Generative 3D models against NeuS on the benchmark, and how to combine them

## Demos

Visit the [GitHub Pages site](https://hummat.github.io/mini-mesh) for:

- **Interactive 3D meshes** — rotate, zoom, and inspect reconstructed models in your browser
- **2D/3D gallery toggle** — compare rendered colors with normal maps
- **Video overlay** — see the input capture process

## References

1. [NeuS: Learning Neural Implicit Surfaces by Volume Rendering](https://arxiv.org/abs/2106.10689)
2. [Ref-NeRF: Structured View-Dependent Appearance](https://arxiv.org/abs/2112.03907)
3. [Instant NGP: Multiresolution Hash Encoding](https://arxiv.org/abs/2201.05989)
4. [Neuralangelo: High-Fidelity Neural Surface Reconstruction](https://arxiv.org/abs/2306.03092)
5. [Mip-NeRF 360: Unbounded Anti-Aliased NeRF](https://arxiv.org/abs/2111.12077)

## Dependencies

mini-mesh builds on several open-source projects. We maintain active forks of
libraries where upstream is stale or we need faster iteration.

| Component | Upstream | Fork | Role | Licence |
|-----------|----------|------|------|---------|
| **SDFStudio** | [autonomousvision/sdfstudio](https://github.com/autonomousvision/sdfstudio) | [hummat/sdfstudio](https://github.com/hummat/sdfstudio) | NeuS/VolSDF surface reconstruction, mesh extraction, texture baking. Fork modernizes PyTorch and adds RTX 40XX support, a foreground mask loss on the object's opacity, a bfloat16 NeRF background so mixed precision trains with or without a background model, a PBR colour model with ray-traced occlusion and PBR texture export (base colour + ORM), finite-difference normal baking (`sdf-texture-mesh --normal-fd-step`), masks from the image alpha channel (`"fg_mask_from_alpha": true` in `transforms.json`) and optional monocular normal priors. | Apache-2.0 |
| **IDArb** | [Lizb6626/IDArb](https://github.com/Lizb6626/IDArb) | — | Multi-view albedo, roughness and metallic prediction for `export --delight idarb`. | Code MIT. **The weights state no licence** |
| **nerfstudio** | [nerfstudio-project/nerfstudio](https://github.com/nerfstudio-project/nerfstudio) | [hummat/nerfstudio](https://github.com/hummat/nerfstudio) | NeRF and Gaussian splatting training + export. Fork fixes deprecated PyTorch imports. | Apache-2.0 |
| **BiRefNet** | [ZhengPeng7/BiRefNet](https://github.com/ZhengPeng7/BiRefNet) | — | Background masking (`--mask rembg`), run by [rembg](https://github.com/danielgatis/rembg), which falls back to U²-Net (Apache-2.0) on the CPU. | MIT, code and weights; rembg MIT |
| **SAM 3** | [facebookresearch/sam3](https://github.com/facebookresearch/sam3) | — | Text-prompted segmentation for background masking (`--mask sam3`), run through Hugging Face transformers. The `facebook/sam3` weights are gated. | SAM License (commercial use allowed, with use restrictions) |
| **VGGSfM** | [facebookresearch/vggsfm](https://github.com/facebookresearch/vggsfm) | [hummat/vggsfm](https://github.com/hummat/vggsfm) | Deep-learning SfM. Fork makes it pip-installable and fixes CUDA compatibility. | **CC BY-NC 4.0, non-commercial**, code and weights |
| **HLoc CLI** | — | [hummat/hloc-cli](https://github.com/hummat/hloc-cli) | CLI wrapper for [Hierarchical-Localization](https://github.com/cvg/Hierarchical-Localization) deep-learning SfM. | Apache-2.0, as is HLoc. **Its default SuperPoint and SuperGlue are non-commercial** |
| **COLMAP** | [colmap/colmap](https://github.com/colmap/colmap) | — | Classical SfM (feature extraction, matching, mapping) | BSD-3-Clause. Its bundled GPU SIFT, **SiftGPU, is licensed for educational, research and non-profit use only**; `sfm --extra` runs COLMAP on the CPU without it (much slower) |
| **GLOMAP** | [colmap/glomap](https://github.com/colmap/glomap) | — | Global SfM mapper (faster alternative to COLMAP's incremental mapper) | BSD-3-Clause |
| **Instant Meshes** | [wjakob/instant-meshes](https://github.com/wjakob/instant-meshes) | none | Quad-dominant remeshing for `export --retopo instant` | BSD-3-Clause |
| **glTF Transform** | [donmccurdy/glTF-Transform](https://github.com/donmccurdy/glTF-Transform) | none | Compresses the export's web copy | MIT |
| **MoGe-3** | [microsoft/MoGe](https://github.com/microsoft/MoGe) | — | `train --normal-prior moge3` ([weights](https://huggingface.co/microsoft/moge-3-vitg)); its confidence comes from Metric3D | Code MIT. **Weights CC BY-NC-SA 4.0, non-commercial** |
| **Metric3D v2** | [YvanYin/Metric3D](https://github.com/YvanYin/Metric3D) | — | `train --normal-prior metric3d` (`JUGGHM/Metric3D` weights) | Code BSD-2-Clause. **The weights state no licence**; the authors [ask for commercial inquiries](https://github.com/YvanYin/Metric3D#license-and-contact) |
| **Marigold** | [prs-eth/Marigold](https://github.com/prs-eth/Marigold) | — | `train --normal-prior marigold` ([weights](https://huggingface.co/prs-eth/marigold-normals-v1-1)) | CreativeML Open RAIL++-M (commercial use allowed, with use restrictions) |
| **RoMa v2** | [Parskatt/RoMaV2](https://github.com/Parskatt/RoMaV2) | — | `train --dense-points roma` | Code MIT; DINOv3 License for its backbone (commercial use allowed, with use restrictions) |
| **MapAnything** | [facebookresearch/map-anything](https://github.com/facebookresearch/map-anything) | — | `sfm --pair-prior mapanything` (`facebook/map-anything-apache` weights) | Apache-2.0, code and these weights |
| **SuperPoint, SuperGlue** | [magicleap/SuperGluePretrainedNetwork](https://github.com/magicleap/SuperGluePretrainedNetwork) | — | HLoc's default feature and matcher (`sfm --method hloc`) | **Non-commercial research only** |
| **R2D2** | [naver/r2d2](https://github.com/naver/r2d2) | — | `sfm --method hloc --hloc_feature r2d2` | **CC BY-NC-SA 3.0, non-commercial** |
| **Pixal3D** | [TencentARC/Pixal3D](https://github.com/TencentARC/Pixal3D) | — | `create.py model`, installed separately ([docs](docs/create.md)) | MIT, code and weights. **Non-commercial as installed**, because of nvdiffrast |

Licences as read on 2026-12-27; no legal advice. Choosing a model for non-commercial use, or one whose weights state no
licence, logs a warning. Neither the image nor the local build installs SuperPoint, SuperGlue, R2D2 or VGGSfM:
choosing one fetches it, which needs the network once, into `~/.cache/torch/mini-mesh`.
