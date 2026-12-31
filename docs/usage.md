# Running mini-mesh

## Stages

`docker/run.sh` runs in the image, `scripts/run.sh` in a local install; both take the same arguments.

The pipeline runs 5 steps: **video** → **sfm** → **process** → **train** → **export**

By default, the runner chooses SfM from the number of images it will process:
up to 150 images use COLMAP exhaustive matching, 151-500 images use GLOMAP
exhaustive matching, and video inputs with more than 500 extracted frames use
GLOMAP sequential matching. Large image-directory inputs stay on GLOMAP
exhaustive matching unless you pass `sfm --matcher sequential`. Training uses a
preset (see [Presets](options.md#presets)): `object` on masked data (`process --mask` other
than `none`), `unmasked` without masks.

When COLMAP places under half of the photos, `sfm` first tries once more with
the lens distortion held at zero, which rescues small objects on a blank
backdrop (see [troubleshooting](troubleshooting.md#sfm-registers-few-or-no-images)).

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

## The app

The app opens on the scan that is running or was made last, and lists
all others beside it; it shows the settings of each and compares any two. If you made
a scan into a mesh and splats, or trained it several times, the page of all scans
shows its best result and a button for the others, and you switch between mesh,
splats and NeRF above the open one. On that page you can also remove a scan: its folder moves to `.removed` in its root,
nothing is deleted, and you can undo it. It
also starts the same pipeline: you pick a preset, change any setting, and see the
command it runs. Every setting has a tooltip with its effect, its cost and its default. The view in the middle follows
the run from the photos to the finished model and always shows the newest state. You can go back
to an earlier step at any time while the run goes on. The view opens GLB and glTF files (plain, Meshopt or Draco
compressed, without KTX2 textures), OBJ, PLY and splat files. A web page you share cannot hold a Draco file as it is;
choose "Smaller file" (`--mode preview`) for it. One run at a time uses the GPU. A run goes on when you close
the browser or restart the app; you can stop it, and resume it from its last
training checkpoint. While a model trains, you see its curves and evaluation
images, and can look at it from any side; training keeps 90 % of the time
(`train --live-train-share`) unless you hold it for a full-size picture.
`--live-snapshots periodic` also saves a coarse mesh, or the splats, every 1000
steps. A finished NeRF opens as its film; **Turn it** loads the NeRF itself onto the
GPU and shows it from any side, until you close it or a run starts. This works for
NeRFs that this app trained. The app prints the address to open and reaches nothing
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

## Stage options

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
time step; [Choosing settings](choosing_settings.md#capture) has the
numbers.

Use `video --shots` for an edited video, such as the closing shots of a painting video. It finds the
cuts, shares the frames out among the shots by length and names them by shot (`s01_0001.jpg`). `sfm`
then gives each shot its own camera, since the zoom often changes at a cut, and `process --mask sam3`
looks for the object afresh in every shot. Pieces under half a second are left out: they belong to
transitions. Pick the part that shows the finished object with `--time_slice`:

```bash
docker/run.sh video.mp4 video --shots --time_slice 1225,1246.8 --fps 5 \
  process --mask sam3 --mask-prompt "figurine" --mask-prompt "base" --mask-prompt "tree" train --skip export --skip
```

Look at the masks in `prep.html` before you train. SAM 3 may count the base as part of the figurine in one shot and
not in the next, so name every part you want to keep.

On the six closing shots of a miniature video (108 frames, two zoom settings), one camera per shot brought the
reprojection error from 0.66 to 0.53 px. A single camera also placed all frames, at a focal length between the two
real ones. We have not measured what this does to the mesh.

A crossfade has no single frame at which the picture changes, so `--shots` does not find it. One
camera per shot rules out the turntable fallback, which needs all photos from one camera.
`sfm --cameras single` goes back to one camera. `hloc` and `vggsfm` ignore the shots.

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

## Results and reruns

The final mesh appears next to your input. Steps already completed are skipped
(use `--overwrite` to re-run). An export is kept like any other step: asked for with other options, such as another
`--target-num-faces`, it warns which differ and leaves the files as they are.

A finished training is kept too. A command that asks for another preset, model, `--steps` or train argument than it
was made with stops and says so: `train --name` trains next to it, `train --overwrite` replaces it. Options the
command leaves out are not compared. `sfm --overwrite` and `video --overwrite` start again from the original photos
and frames and process the data again, with the mask method and process options used before; so does processing that
was cut off. Over a finished training they stop the same way until you add `train --overwrite` or `train --name`.

Photos with an EXIF orientation are turned upright before SfM; the files as they were go to `images_exif/`.

mini-mesh deletes only what it made. It lists these files with their size and time in `mini_mesh_made.txt`, in the
input directory and in each run folder, so it also notices when you change one. Files of yours, say a
`mesh_edited.glb` next to the exports, stay where they are. If a run would replace a file that you made or changed,
it stops before it starts and names the file: move or rename it, then run the command again. The name of a file makes
no difference, only the list does. Projects from v0.9.0 and earlier have no such list. You can go on with them as usual,
and what a new run replaces there, checkpoints included, moves to `mini_mesh_kept/` instead of being deleted.

The trainers keep their checkpoint folder, `sdfstudio_models/` or `nerfstudio_models/`, to themselves and empty it when
they save. Before a resume, mini-mesh copies files of yours in there to `mini_mesh_kept/`; do not add any while a
training runs.

You can edit `mesh.ply` in place, for example in Blender: `export --texture-only` textures it again. An export that
extracts the mesh anew stops while your version is there.

A training belongs to the data it was trained on: after the data is processed again, `train --resume` and `export`
stop and ask for `train --overwrite` or `train --name`. Each export belongs to the checkpoint it was made from and is
made again after more training, once you ask for it. The export before it moves to `previous_export/` in the run
folder. If an export fails or you stop it, the earlier one comes back. A resume with no step left trains nothing and
changes nothing.

After a kill that gives mini-mesh no time to clean up (`kill -9`, a power cut), the next command puts things in order.
It cannot tell the files the killed step was writing from yours, so these also move to `mini_mesh_kept/`. You can delete
that folder once you need nothing from it.

In a batch with `--work-root`, a work folder belongs to the photos or video it was made from; another source with the
same name fails.

## Checking before training, sharing after

Before you train, look at `prep.jpg` in the input directory, which `process` writes: the cameras from above and from
the side, and up to 48 photos with their masks, those with a problem first. `train --skip export --skip` stops the run
there.

`prep.html` beside it is the same check to turn and click through in the browser. It
shows the camera poses and SfM points and, on masked data, the hull the masks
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

## Overwriting and resuming

`train --overwrite` removes a finished training only once the new one has finished too. Until then it waits next to
it as `run.previous`, also while you stop and resume the new one. It returns if the new training ends before its first
checkpoint, because the trainer refuses the options or you stop it (after a kill, on the next run).

Training counts as completed once it saved the checkpoint of its last step, so a rerun after an interruption trains
again from scratch. The cut-off training waits as `run.previous` until the new one has saved a checkpoint, and returns
if it never does. To resume instead, keeping the checkpoints:

```bash
docker/run.sh /path/to/input train --name my-run --resume
```

A resumed training keeps the train options it was started with, `--normal-prior` and `--dense-points` included; those
in the resuming command win. Only the length is not kept: repeat `--steps` or `--max-num-iterations`. If the trainer
refuses to resume, say because an option does not fit the checkpoint, the training stays as it was.

Use `--resume-step <step>` to load a specific checkpoint. Resume uses
`sdfstudio_models/` for SDF models and `nerfstudio_models/` for NeRF/splat
models; it fails if no checkpoint is present instead of silently starting over.

## Creating a model from pictures

With only one or a few pictures of an object there is nothing to reconstruct from. `scripts/create.py` generates a
model instead, with an AI model you install separately or a paid one online. The sides no picture shows are invented, so
scan whenever you have the object.

From one photo of a painted miniature, with your own fal.ai key in `FAL_KEY`, this draws the missing sides and orders
the model, for about $0.95:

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
pictures](create.md) has the recipe, what it was tested on and the limits.

## Batch processing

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

## Multiple videos of one scene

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
frames and rerun the downstream pipeline with overwrite enabled. By default all
videos share one camera. If they come from different cameras or zoom settings,
pass `sfm --cameras per-shot`, which gives each video its own.

## Visualization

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

## Artist-in-the-loop workflow

1. Run pipeline up to mesh extraction only:

   ```bash
   docker/run.sh /path/to/input video --fps 2 sfm --method glomap process --mask rembg \
     train --preset object-best export --mesh-only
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

   Let your web server compress the file as well (gzip): Meshopt is made for it. On a finished mesh with 1.17 million
   triangles the geometry went from 6.5 MB to 4.7 MB.

### Without Docker

```bash
# Step 1: Extract mesh only
scripts/run.sh /path/to/input \
  video --fps 2 sfm --method glomap process --mask rembg train --preset object-best export --mesh-only

# Step 3: Texture only (after editing mesh)
scripts/export.sh /path/to/data/train/<name>/<model>/run --texture-only
# Or with edited mesh:
scripts/export.sh /path/to/data/train/<name>/<model>/run --texture-only --input-mesh-filename mesh_edited.ply
```
