# mini-mesh

Create detailed, textured 3D meshes of anything from a short smartphone video.

![banner](assets/banner.png)

|                                   |                               |                                       |
|:---------------------------------:|:-----------------------------:|:-------------------------------------:|
| ![mokka](assets/mokka_render.png) | ![dog](assets/dog_render.png) | ![mustard](assets/mustard_render.png) |
| ![mokka](assets/mokka_normal.png) | ![dog](assets/dog_normal.png) | ![mustard](assets/mustard_normal.png) |

## Quick start

You need [Docker](https://docs.docker.com/get-docker), an NVIDIA GPU with 12 GB of memory or more (6 GB at the least) and
the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
([setup](docs/installation.md)). Film your object all round, 30 to 120 seconds in good light, then:

```bash
git clone https://github.com/hummat/mini-mesh.git
cd mini-mesh
docker/run.sh /path/to/scan/capture.mp4 sfm --undistort process --mask rembg
```

The first run downloads the image (5.1 GB). The finished, textured model is
`/path/to/scan/train/data/neus-grid/run/mesh.clean.glb`.

Training and export took 27 minutes from 84 photos with masks on an RTX 4070, and 28 to 42 minutes for three objects on
a rented RTX 3090. Cutting the video into frames, finding the cameras and masking come on top and are not in these times.

You can pass a video or a folder of photos. A video's results go next to it. A folder of photos of any name is a project
of its own: its photos are linked into `images/` inside it (copied where a link is not possible), the files themselves
stay as they are, and all results go into the folder (the model into `myphotos/train/myphotos/neus-grid/run/`). A folder
named `images` counts as the images of the folder around it, which gets the results.

A coding agent can do all this for you: start it in this folder and tell it where your photos are and what the model is
for. It follows [this guide](docs/agent/reconstructing.md).

## The app

The browser app runs the same pipeline and shows each step while it goes. It needs [uv](https://docs.astral.sh/uv/) and
Node 22 or newer:

```bash
make deps web
uv run mini-mesh-viewer --root /path/to/your/data
```

![The app with a finished model](assets/app.webp)

[Running mini-mesh](docs/usage.md#the-app) describes what it does.

## Presets

A preset sets the model for one use case (`train --preset NAME`). The app's steps Photos, Cameras, Mask, Shape and Model
are `video`, `sfm`, `process`, `train` and `export` on the command line.

| In the app | `--preset` | Model, steps | Use it for |
|------------|------------|--------------|------------|
| Object: Standard | `object` | `neus-grid`, 10k | A masked object filmed all round (default on masked data) |
| Figure: Painted miniature | `miniature` | `neus-grid`, 10k | A painted figure on a round base: masks made for you, matt paint, 40,000 triangles, exact base |
| Figure: Painted miniature, finest detail | `miniature-best` | `neus-grid`, 30k | The final model of a miniature, for close-ups: small photos enlarged, MoGe-3 normals, 100,000 triangles. Not for commercial use |
| Object: Finest detail | `object-best` | `neus-grid`, 20k | The final mesh of an object, at twice the training time |
| Preview | `preview` | `neus-grid`, 5k, smaller mesh and texture | Checking masks, poses and framing before a full run |
| Object: With occlusion map | `asset-pbr` | `neus-grid`, 10k | A textured asset: base colour, roughness, metallic and ambient occlusion maps |
| Object: Shiny or partly metal | `glossy` | `neus-grid`, 10k | Glossy or partly metallic objects with blown highlights |
| Place: Mesh with background | `unmasked` | `neus-facto`, 20k | A capture without masks, background and all (default without masks) |
| Place: Splats | `splat` | `splatfacto-mcmc`, 30k | Gaussian splats as a PLY any splat viewer renders |
| Place: Splats for a web page | `splat-web` | `splatfacto-mcmc`, 30k | Splats for a web page, capped at 500k Gaussians and also written as SOG |
| Place: NeRF | `nerf` | `nerfacto`, 30k | A NeRF with a video along the camera path; `splat` gives the better picture |

[Choosing settings](docs/choosing_settings.md) explains which preset and options to pick, with the measurements, and
[Presets and options](docs/options.md) what each does.

## Troubleshooting

See [docs/troubleshooting.md](docs/troubleshooting.md) for symptoms and fixes and the [FAQ](docs/faq.md) for short
answers.

## Documentation

- [Installation](docs/installation.md): Docker setup, image variants, a local install, wrapper variables
- [Running mini-mesh](docs/usage.md): stages, the app, reruns, batch processing, models from pictures
- [Presets and options](docs/options.md): presets, priors, export and masking options
- [Choosing settings](docs/choosing_settings.md): which preset and options to use, with the measurements
- [Examples](docs/examples.md): commands for common captures
- [Troubleshooting](docs/troubleshooting.md) and [FAQ](docs/faq.md)
- [Creating a model from pictures](docs/create.md): one or a few pictures instead of a scan
- [Blender](docs/blender.md): opening splats, textured meshes and the photo cameras
- [Benchmark](docs/benchmark.md): scoring meshes and materials against ground truth
- [Methods and models](docs/methods_and_models.md), [BRDF and shading](docs/brdf_and_shading_effects.md),
  [evaluating splat quality](docs/evaluation.md), [reconstruction and generation](docs/recon_and_generation.md):
  background reports
- [Project page](https://hummat.github.io/mini-mesh): interactive 3D models

## Licences

mini-mesh is [MIT](LICENSE). The parts it runs have their own terms: COLMAP's GPU SIFT (SiftGPU), which the default run
uses, is licensed for educational, research and non-profit use only, and several optional models are non-commercial or
state no licence. Read [Dependencies and licences](docs/licences.md) before commercial use.
