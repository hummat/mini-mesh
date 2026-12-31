# Reconstructing something for a user

For an agent asked to turn photos, a video or a picture into a 3D model. You need no other file in `docs/agent/`, and
you change no code. Work in this order: choose the route, check the input, check masks and cameras, train, check the
result. `SUCCESS` at the end of a run means that every stage finished. Whether the model is any good, only the pictures
below tell you, so open them with your image reader.

## 1. Choose the route

| The user has | Run |
|---|---|
| Photos or a video all round an object | `docker/run.sh INPUT sfm --undistort process --mask rembg` |
| The same of a painted miniature on a round base | `docker/run.sh INPUT sfm --undistort train --preset miniature export --base-diameter 25` (base width in mm) to check it, then [the final model](#the-final-model-of-a-miniature) |
| A miniature on a shop's or studio's turntable | Name the photos first, see [Turntable photos](#turntable-photos). Then as above, without `sfm --undistort` |
| An edited video with cuts or changes of zoom, such as the end of a painting video | `docker/run.sh INPUT video --shots --time_slice START,END process --mask sam3 --mask-prompt "figurine" --mask-prompt "base"`, times in seconds. Follow [An edited or downloaded video](#an-edited-or-downloaded-video) |
| Many objects, one folder or video each | `scripts/batch.sh PARENT -- ` and the arguments from above ([batches](../usage.md#batch-processing)) |
| A room or a place to look at | `docker/run.sh INPUT sfm --undistort train --preset splat export --method video`; `splat-web` for a small file on a web page |
| A scene as a mesh, nothing to mask | `docker/run.sh INPUT` |
| One photo of a painted miniature | `uv run scripts/create.py photo DIR/NAME PHOTO --about "who holds what in which hand"`: it draws the back and both sides, waits for your check, and orders the model from Tripo, about $0.92 in all ([recipe](../create.md#one-photo-of-a-miniature)) |
| Only a few pictures, and no way to take more | [Scan or generate?](#only-a-few-photos) |

`INPUT` is a video or a folder of JPEG, PNG, TIFF, BMP or WebP photos. Convert HEIC photos first:
`mkdir jpg && magick mogrify -path jpg -format jpg -auto-orient -quality 95 *.HEIC`. `docker/run.sh` needs Docker and
an NVIDIA card with 12 GB (6 GB at the least, with [fewer rays](../troubleshooting.md#cuda-out-of-memory)); a local
install takes the same arguments with `scripts/run.sh`.

**Put the data where the user's app looks.** The app has no default folder: it shows what lies under the `--root` it was
started with. If one is running, `pgrep -af mini_mesh_viewer` prints that folder. Make a folder for the new object in it
and work there, for `create.py` projects too; the gallery then lists the result by itself. If none is running, ask which
folder the user keeps scans in before you start another app on a new one. Don't use the folder with your experiments as
a root, since every trial in it becomes a scan in the gallery.

Three things change the route, so settle them before you start:

- **Commercial use.** The default camera step uses SiftGPU, which is for research and non-profit use only. Add `--extra`
  to every `sfm` below, reruns too: it finds the cameras on the CPU and takes much longer. Stay with `--mask rembg` or
  `sam3`, and with `--normal-prior marigold`. Leave out `moge3`, `metric3d`, `--delight idarb`, `--method hloc` or
  `vggsfm`, and Pixal3D. [Licences](../licences.md) has the terms.
- **Money.** Only `create.py photo`, `views --draw` and `--backend tripo` cost anything. Name the price and get a yes.
  With the yes you can order yourself: `--max-usd PRICE` confirms the amount without a terminal, and the key goes in as
  `FAL_KEY`. If that is empty, the user may keep it under another name; ask before you say it can't be done.
- **SAM 3.** `process --mask sam3 --mask-prompt "coffee pot"` keeps what you name, but the user has to accept its licence
  at Hugging Face and set `HF_TOKEN`. `rembg` needs no login and is the place to start.

### Only a few photos

| Photos | Do |
|---|---|
| 1 | Miniature: the recipe above. Anything else: [Creating a model from pictures](../create.md) |
| 2 to 7 | Pick the front, left, back and right, as far as you have them, and order from [Tripo](../create.md#online-with-tripo) ($0.65) |
| 8 to 16, all round | Scan. mini-mesh starts from the mask outlines and adds normals by itself. With 8 photos one of two test figures came out usable and the other poor, so look closely and fall back on Tripo |
| 17 to 31, all round | Scan, and look for missing parts. We measured 16 and 32 photos, nothing in between; from 32 on, more photos gained nothing |
| 8 or more, from one side only | Scan if only that side counts, else Tripo |

A scan shows what is there, a generator invents what no picture shows. For looks alone Tripo is a real choice even with
many photos: from four turntable photos each, one judge preferred it to scans of 36 photos on all three figures, while the
scans stayed closer to photos neither had seen. [Pixal3D](../create.md#install-a-generator) is free, but lost to the scan
on the same three figures and is not meant for the EU or commercial use. Tell the user what is invented.

### Turntable photos

The camera stands still and the object turns, in one or more rings at different heights. mini-mesh finds the cameras of
such sets by itself if the file names give the order:

- `HH-AA.jpg` is ring and step, so `02-07.jpg` is step 7 of ring 2. A single ring can also be
  `01.jpg`, `02.jpg` and so on. Rename a set that numbers several rings straight through.
- Each ring is one full turn in equal steps, with at least 8 photos. Take out close-ups and photos of anything else.
- Leave out `sfm --undistort`; such sets are taken with a long lens that hardly distorts.

Then look at `prep.jpg` as in step 3: every ring should be a full circle at its own height. If all photos come from one low
height, mini-mesh starts from the mask outlines, since the base often went missing otherwise. Look for a photo stand that
some masks have kept under the base, too.

## 2. Check the input

Make a contact sheet of the photos, or of 24 frames of the video (`ffmpeg`), and look at it. You want at least 32 sharp
photos, spread evenly all round at two or three heights, with the whole object in each. With fewer, or with one side
missing, go on if the user can't take more, and say what will suffer. Glass, clear plastic and mirrors won't work.
Polished metal can, in soft light and with the normals from step 4, but expect dents and reflections in the colour.
Washable matte spray helps with all of them, at the price of the real look.

### An edited or downloaded video

A painting video usually shows the finished figure in its last minute. That can be enough for a model, if the shots
together go all the way round.

1. **Download only that part**, in the best quality. Times are in seconds, and in the new file they start at 0 again:

   ```bash
   uvx yt-dlp@latest -f "bv*" --download-sections "*1200-1275" --force-keyframes-at-cuts -o "NAME/video.%(ext)s" URL
   ```

   Check the size with `ffprobe`. If it is smaller than the site offers, yt-dlp's warnings name what it is missing.
2. **Split it into shots** and stop there:
   `docker/run.sh NAME/video.mp4 video --shots --fps 5 sfm --skip process --skip train --skip export --skip`. The log
   lists the shots with their times, and `NAME/images/` holds the frames, named by shot (`s03_0007.jpg`).
3. **Delete the frames that don't help:** other objects, unpainted stages, titles, crossfades, hands over the figure,
   and close-ups that show only a part of it. Use a contact sheet of each shot. The next run keeps what is left, as long
   as you don't pass `--overwrite` to `video`.
4. **Decide the route.** With 32 or more sharp frames from all sides, go on with step 3 below. If a side is missing or
   there are only a few still shots, take one frame each of the front, left, back and right and make the model
   [with Tripo](../create.md#online-with-tripo), for $0.65 after a yes. The frames should show the whole figure.
5. **Mask with SAM 3** and name every part. The base may be there in one shot and gone in the next, and thin twigs go
   first. Check cameras and masks as in step 3 below:

   ```bash
   docker/run.sh NAME/video.mp4 video --shots --fps 5 process --mask sam3 --mask-prompt "figurine" \
     --mask-prompt "base" --mask-prompt "tree" train --skip export --skip
   ```

6. **On a black backdrop, train with the mask outlines from the start.** The defaults built a black box around the
   figure. Run the command of point 5 again, with this in place of its `train --skip export --skip`:

   ```bash
   train --preset object-best --name final --normal-prior moge3 \
     --pipeline.model.hull-init True --pipeline.model.fg-mask-loss-mult 0.1 export --matte
   ```

   For commercial use take `marigold` in place of `moge3`. The high mask loss cuts away whatever the masks miss.

These settings gave a clean model of an orc from 97 frames of one video. They haven't been tried on a second one, so
compare the result sheet with the frames as in step 5.

## 3. Masks and cameras, before any training

Most bad models come from bad masks or cameras, and this check costs minutes where a training costs half an hour. Stop
the pipeline before training:

```bash
docker/run.sh INPUT sfm --undistort process --mask rembg train --skip export --skip > prep.log 2>&1
```

Keep the `--preset` of step 1 if it has one (`train --preset miniature --skip`), since a preset also decides how photos
are masked and cropped; for a place leave out `process --mask rembg`.

Then open `prep.jpg`. It lies in the data folder, which is the folder of photos itself, or the folder that holds the
video or `images/`. It shows the cameras from above and from the side, and up to 48 photos with their masks, those with
a problem first. Read the lines with `[WARN]` in the log too. If there is a `camera_check.jpg`, it shows in red what
some masks cut away.

| You see | Do |
|---|---|
| Every mask keeps the whole object, base and thin parts too, and the cameras run round it in order | Go on |
| A part is missing from masks, or the table is in them | `process --overwrite --mask sam3 --mask-prompt "the object" --mask-prompt "the part"`, or correct the RGBA files in `masks/` and use `--mask true` |
| Under 90% of the photos have a camera, or a side has none | `sfm --overwrite --undistort --method glomap`, or `--method colmap` for more than 150 photos, whose default is GLOMAP; then `--extra` ([more](../troubleshooting.md#sfm-registers-few-or-no-images)) |
| Cameras bunch up on one side, or the line jumps to and fro, though the user walked round once | The object repeats around its axis: `sfm --overwrite --undistort --pair-prior mapanything`, with at most 60 photos on a 12 GB card ([why](../troubleshooting.md#all-frames-register-but-the-cameras-stack-up-on-one-side)) |
| Turntable photos with wrong cameras or some without one | Check the [names](#turntable-photos), then `sfm --overwrite --fallback always` |

Look through all masks once, not only the flagged ones: a handle that nearly every mask drops raises no flag. After two
failed tries, ask the user for better photos.

## 4. Train

Run the command from step 1 again without the `--skip`s. It keeps the finished stages. If step 3 changed an option, take
the changed one. `object` and `miniature` are made for a first good model in about half an hour. **For the finished one,
use `object-best` or `miniature-best`.** Change other settings only for a reason below or in
[Choosing settings](../choosing_settings.md).

| Case | Add |
|---|---|
| Polished metal, dark or glossy | `train --normal-prior marigold`, or `moge3` if the model is not for commercial use |
| The final model of an object, twice the time | `train --preset object-best --name final` |
| The final model of a miniature | [Below](#the-final-model-of-a-miniature) |
| The same miniature for printing as well | Copy the finished files out of the run folder, since the next export replaces them. Then the same command with `export --overwrite --base-diameter 25 --target-num-faces 0`, which keeps every triangle |
| A game asset | `train --preset asset-pbr export --target-num-faces 200000` |
| A walk round the object in steady room or daylight, and the colour matters | `train --fixed-light`; not for metal, a turntable, a flash or a light that moved |

You don't need to handle small photo sets or a surface that stays soft: mini-mesh adds normals or starts again by itself
and says so in the log. Training and export took 27 minutes for 84 photos on an RTX 4070. Run it in the background with
its output in a file, one training at a time on a card, and check `nvidia-smi` first.

### The final model of a miniature

`miniature-best` holds everything that made our miniatures better: photos enlarged 2x if the figure is under 800 pixels in
them, MoGe-3's normals, 30,000 steps, 100,000 triangles, a 4096 texture and the photos' fine detail. The start from the
mask outlines comes by itself where it helps (at most 20 photos, or one low ring). Once the masks and cameras are right:

```bash
docker/run.sh INPUT process --overwrite train --preset miniature-best --name final export --base-diameter 25
```

- If you changed the masks in step 3, repeat your `--mask` and `--mask-prompt` after `process`; otherwise rembg makes
  them again.
- It is not for commercial use, and the log says so. For a model that will be sold, put `--enlarge off` after `process`
  and `--normal-prior marigold` after `train`.
- 48 photos took 70 to 115 minutes on an RTX 3090 or 4090, before MoGe-3 was part of it. Don't shorten the training: at
  10,000 steps the enlarged photos gained nothing.

## 5. Check the result

The run folder is `train/<name>/<model>/run/`. `<name>` is `--name`, or the data folder's name; in Docker it is `data`
for a video or an `images/` folder. The last lines of the log name the finished model and its picture sheet.

- **Mesh:** open `mesh.clean*.sheet.jpg`. It shows two photos beside the model from the same cameras, three more sides
  and a view from above. Compare the outline, thin parts, holes and the base. For fine detail, crop the sheet or render
  the model larger.
- **Splats, NeRF:** `export --method video` also writes `camera_path.mp4`, a flight along the photos. Take a few frames
  out with `ffmpeg` and hold them against photos from the same places. For a splat from any other spot:
  `npx -y @playcanvas/splat-transform splat.ply -r -90,0,0 view.webp --camera-pos 0,0.4,-1.2 --camera-target 0,0,0`.

| You see | Do |
|---|---|
| The last line warns that the surface came apart, or the model is a torn or shapeless block | Check step 3 again. If it is fine: `train --overwrite --normal-prior marigold`, or more photos |
| A part is missing | It was missing from the masks. Fix those, then train again |
| A part is in `mesh.glb` but not in `mesh.clean.glb` | `export --overwrite --no-mask-trim`, or `--no-clean` |
| Dents where highlights burn out | `train --preset glossy --name glossy` |
| A block or a wall in front of a white backdrop | `train --pipeline.model.fg-mask-loss-mult 0.01 --name trimmed` (`miniature` has it) |
| Black walls or a black box in front of a black backdrop | `train --pipeline.model.hull-init True --pipeline.model.fg-mask-loss-mult 0.1 --name hull`, after a look at the masks ([why](../troubleshooting.md#the-object-sits-inside-a-box-or-behind-walls)) |
| An open or hollow object came out closed, and nobody needs material maps | `train --pipeline.model.sdf-field.appearance radiance --name radiance` |
| Right, but soft | `object-best`, or `miniature-best` for a miniature |

Change one thing at a time, under a new `--name`, and compare the sheets. The same command twice does no work twice, and
an earlier result stays until the new one is complete. [Results and reruns](../usage.md#results-and-reruns) has the
rules. Don't delete `sparse/`, `masks/`, `transforms.json` or the `mini_mesh_*` files: the next run needs them.

## 6. Hand over

- `mesh.clean.glb` is the full model, `mesh.clean.web.glb` the small copy for web pages (Meshopt, so not for Blender).
  Further steps add to the name: `.photo` for `--photo-detail`, `.round` for the exact base, `.lod40000` for `--lod`.
  Take the one the log names last.
- **A splat on a web page:** `npx -y @playcanvas/splat-transform splat.ply -r -90,0,0 room.html` makes one page with a
  viewer in it; the rotation sets the scene upright. Have the user open it, as a browser without a screen may show
  nothing.
- **Up is +z.** glTF viewers expect +y, so the model lies on its side until you turn it by -90° about x
  (three.js: `model.rotation.x = -Math.PI / 2`; [Blender](../blender.md#textured-meshes)).
- **Size** is arbitrary unless `--base-diameter` set it; then the file is in metres.
- **Printing** needs an STL in millimetres, which mini-mesh doesn't write. Convert the finished GLB:

  ```bash
  uv run --no-project --with trimesh --with scipy --with networkx --with pillow python -c '
  import sys, trimesh
  mesh = trimesh.load(sys.argv[1]).to_geometry()
  mesh.apply_scale(1000)
  mesh.merge_vertices(merge_tex=True, merge_norm=True)
  mesh.export(sys.argv[2])
  print(mesh.extents, "mm, watertight:", mesh.is_watertight)' MODEL.glb MODEL.stl
  ```

  It is usually not watertight, so have the slicer repair it.

Tell the user where the files are, what you ran, what the pictures show, weak spots included, and what is invented or
not allowed commercially. If a result isn't good enough, say what would help most; more or better photos usually do.
