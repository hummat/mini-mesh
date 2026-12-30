# mini-mesh examples

Commands for common captures, each built on a preset. `INPUT` is a video or a folder of images; `docker/run.sh`
takes the same arguments as `scripts/run.sh`. [Choosing settings](choosing_settings.md) explains the choices.

## An object from a phone video

Film the object all round, then mask it and train the `object` preset:

```bash
scripts/run.sh /path/to/object.mp4 sfm --undistort process --mask sam3
```

`process --mask sam3` keeps what `--mask-prompt` names (default "figurine with base", plus "weapon" for whatever a
miniature holds). Name your object, e.g. `--mask-prompt "coffee pot"`. The textured mesh ends up in
`train/<name>/neus-grid/run/`.

## Check first, then the final mesh

`preview` trains half as long as `object` and saves a smaller mesh and texture. Look at its mesh and at `prep.html`, then
train `object-best` into a new experiment:

```bash
scripts/run.sh /path/to/object.mp4 sfm --undistort process --mask sam3 \
  train --preset preview --name preview
scripts/run.sh /path/to/object.mp4 train --preset object-best --name final
```

The second run reuses the frames, poses and masks of the first.

## A game or render asset with material maps

```bash
scripts/run.sh /path/to/object.mp4 sfm --undistort process --mask sam3 \
  train --preset asset-pbr \
  export --target-num-faces 200000 --num-pixels-per-side 4096
```

`--target-num-faces` reduces the mesh for a game engine; leave it out to keep every triangle for a render.

The export writes a base colour texture and an ORM texture (ambient occlusion, roughness, metallic). For a matte or
plastic object, add `export --delight idarb` for a base colour free of the capture's light.

## A glossy object

```bash
scripts/run.sh /path/to/object.mp4 sfm --undistort process --mask sam3 train --preset glossy
```

## Your own masks

Put RGBA frames in `masks/` beside the photo folder `images/` (`/path/to/masks` below), with the photo in RGB and the
object in alpha, then:

```bash
scripts/run.sh /path/to/images process --mask true
```

## A scene without masks

```bash
scripts/run.sh /path/to/room.mp4 video --fps 2
```

Without `process --mask`, the run trains `unmasked`: `neus-facto` reconstructs the object together with its
surroundings.

## Splats for a viewer or a web page

```bash
scripts/run.sh /path/to/scene.mp4 video --fps 2 train --preset splat
scripts/run.sh /path/to/scene.mp4 train --preset splat-web --name web
```

`splat` writes a PLY that any splat viewer renders. `splat-web` caps the count at 500k Gaussians, trains
antialiased and also writes a much smaller SOG file.

## A NeRF video

```bash
scripts/run.sh /path/to/scene.mp4 video --fps 2 train --preset nerf
```

The export is `camera_path.mp4` in the run folder, a flight along the filmed path. `splat` gives the better picture
([choosing_settings.md](choosing_settings.md#splats-and-nerf)).

## One scene from several videos

When several clips show the same object or room, `scripts/scene.sh` puts their frames into one image folder and runs
the pipeline once:

```bash
scripts/scene.sh --work-dir /path/to/work/scene \
  /path/to/clip_a.mp4 /path/to/clip_b.mp4 -- \
  video --fps 4 \
  process --mask sam3 \
  train --preset object
```

Frames are written as `0001_clip_a_0001.jpg`, `0002_clip_b_0001.jpg` and so on, and
`.mini-mesh/frame_sources.tsv` records which video each came from. The `video` context controls extraction only.

## Another length or another method

```bash
scripts/run.sh INPUT train --preset object --steps 15000
scripts/run.sh INPUT train --model neuralangelo
```

`--steps` moves the preset's schedules with the length. `--model` trains a method with its own settings and no
preset.
