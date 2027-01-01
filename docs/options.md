# Presets and options

## Presets

A preset picks the model and its settings for one use case. `train --preset NAME` selects one; without it the
run trains `object` on masked data and `unmasked` otherwise. `train --steps N` changes the length, and the
learning-rate schedule ends with it; the object presets' annealing ends halfway, but never later than step
5000, where every measured run ended it. `scripts/run.sh --list-presets` prints each
preset with the measurement behind it, and `--list-presets --json` adds the options each preset takes. The
[README](../README.md#presets) lists the presets.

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
round base keeps its own, with a warning.

`miniature-best` is for the final model and for close-ups. On top of `miniature` it enlarges small photos
(`process --enlarge auto`), takes MoGe-3's normals (`train --normal-prior moge3`), trains 30,000 steps and exports
100,000 triangles with a 4096 texture and the photos' fine detail (`export --photo-detail`):

```bash
docker/run.sh /path/to/photos train --preset miniature-best export --base-diameter 25
```

48 photos took 70 to 115 minutes on a rented RTX 3090 or 4090, at that time without MoGe-3. We scanned 73 miniatures
again from shop photos with these settings (the last 41 with MoGe-3) and compared each close up with its older scan: 70
looked better, though many of the old ones also had fewer triangles or lacked photos. What each step brings on its own is
measured under [Enlarging small photos](#enlarging-small-photos).

**It is not for commercial use**, as MoGe-3's licence rules that out and the upscaler PSRT states no licence. The run
says so at the start. For a model you will sell, add `process --enlarge off train --normal-prior marigold`. Data that
another preset has processed was not enlarged, so the run stops and asks for `process --overwrite`; repeat the `--mask`
you had, and `--name final` keeps the earlier training.

The `object` family needs masks (`process --mask sam3`, `rembg` or `true`). It trains on the photo crops, with
the background rendered past the object's box, and shades with base colour, roughness and metallic; the export
writes a base colour texture and an ORM texture (occlusion, roughness, metallic). [Choosing
settings](choosing_settings.md) gives the numbers behind each preset.

With at most 20 photos, the `object` family starts the surface from the visual hull of the masks instead of a sphere,
since from a sphere it often never finds the whole object. The log says so, and `train --pipeline.model.hull-init False`
turns it off (`True` turns it on for more photos; in the app it is **Start from mask outlines**). With an sdfstudio fork of
`v0.12.0` or older the run warns and starts from the sphere.

The same happens, with any number of photos, when they are all one low ring: taken from one height (elevation about
the object spread by at most 0.7 degrees, at most 10 degrees above or below it) with no gap over 90 degrees, as from a
tripod and a turntable. From such a ring a sphere start often loses the base. A hull start fills what no outline shows,
such as a well's shaft, and training has to open it again; for a hollow object photographed like this pass
`train --pipeline.model.hull-init False`.

`True` can also bring back a thin part that is far from the object's middle. A coffee machine from a phone video (128
photos, `object-best`, 20,000 steps, SAM 3 masks with the rail as a prompt of its own) lost part of its chrome rail from
the sphere and kept all of it from the hull (one run each, compared by eye). Look at the base colour afterwards: in the
hull run the red paint came out paler than in the photos, and in the sphere run it did not.

With at most 16 photos, a `neus-grid` run on masked data also uses `marigold`'s normals from the start, as if you had
asked for them. From 8 photos of two figures this raised F@0.05 mm from 0.00 to 0.61 and from 0.02 to 0.21, from 16
photos from 0.44 to 0.76 and from 0.80 to 0.81. If the normals cannot be computed (no network, the slim image, too
little memory), the run warns and trains without them. `train --normal-prior none` turns this off; another normal prior
or a normal loss of your own is used instead. A resumed run goes on with what it had, and a `transforms.json` that
mini-mesh did not write gets no normals, since they would change it.

A `neus-grid` run on masked data that started from a sphere and is still a soft fog at step 2000 (sdfstudio's
warning) is stopped there and trained once more from the visual hull. The log says so, and the run directory, the
export and the exit code are those of the second training.
Setting `train --pipeline.model.hull-init` yourself (`True` or `False`) or resuming a run rules the restart out.
The restart needs an sdfstudio fork with `--pipeline.model.stop-on-fog`; an older one only warns.

When the surface of such a run is still soft at step 2000 and the training has no normal prior, it is stopped there
too, `marigold` reads normals from the photos, and the training starts again with them. This also follows a start from
the visual hull that comes out soft or as fog, so a run trains three times at most. On DTU scan 110 the normals took
the error from 2.98 to 0.94 mm. The run's record names the prior, as if you had asked for it. If the normals cannot be
computed (no network for the 5 GB of weights, too little memory), the training goes on from step 2000 without them, and
the last line of the run says how to add them later. `train --normal-prior none` turns this restart off; so do a normal
prior, a `--pipeline.model.stop-on-fog` or `--pipeline.model.stop-on-soft` of your own, a resume, and a
`transforms.json` that mini-mesh did not write. It needs an sdfstudio fork with `--pipeline.model.stop-on-soft`; with an
older one the run only ends with the warning. It is also left out when the normals for few photos have already failed
in this run. A surface that comes apart later, seen with 8 photos, starts nothing again: the run ends with a warning
that the model is probably unusable, with a normal prior too. The app lists the normals for few photos, the restarts
and the warnings about cameras and masks beside the finished result.

A preset is a shell file in `config/`. A custom one needs a path with a `/`, such as `./my-preset.sh`, since a
bare name never loads a file from the working directory; copy a bundled preset to start. `train --model NAME`
instead trains that method with its own settings and no preset, e.g. `neus`, `neuralangelo` or
`splatfacto-w-light`. Full `splatfacto-w` is not exposed: it expects the plugin's Phototourism/Nerf-W dataparser
and dataset layout, not mini-mesh's processed `transforms.json` data.

## Normal prior

`train --normal-prior moge3|metric3d|marigold` (SDF models on masked data): before training,
predicts a normal map and a confidence for every processed frame with the sdfstudio fork's
`scripts/datasets/mono_priors.py`, then trains with the normal loss at the weight measured for that model (0.064
for `moge3` and `metric3d`, 0.05 for `marigold`), lowered linearly to 0 by step 5000 (halfway through shorter
runs). Frames that have a prior keep it, and `process --overwrite` deletes them.
`--pipeline.model.mono-normal-loss-mult` and
`--pipeline.model.mono-normal-decay-end` in the train args override the weight and the decay. `moge3` takes
MoGe-3's normals and Metric3D v2's confidence; we recommend it. On two sculpts with reference geometry it raised
F@0.1 mm by 0.011 and 0.015 and F@0.05 mm by 0.014 and 0.026 (10 000 steps), and on a glossy real capture by
0.003, where runs differ by 0.002 to 0.004 between seeds. `metric3d` and `marigold` gained on one of the sculpts
only, and Marigold at a constant weight cost up to 0.09 at 0.1 mm
([recon_and_generation.md](recon_and_generation.md#miniatures), item 5). Fine relief and shiny surfaces gain more
than these scores show, and on dark or shiny objects `marigold` helps as much as `moge3`
([choosing_settings.md](choosing_settings.md#objects)). MoGe-3's weights are for
non-commercial use only and each model downloads about 5 GB on first use, so the prior stays off by default. Only a
`neus-grid` training with at most 16 photos or a surface that stays soft adds `marigold` by itself
([above](#presets)), unless you set `none`.

The weights come with their own licences ([licences.md](licences.md)); use `marigold` for commercial work.

The option needs the sdfstudio fork at `v0.12.0` or later. In Docker the full image runs
the script in its own environment (`/opt/priors`, locked by `docker/priors/uv.lock`), since MoGe-3 needs
numpy 2; the slim image does not have it. `sfm --pair-prior` shares it.
A local install runs the script with `uv run --script`, which builds that environment from the script's inline
metadata.

## Dense match points

`train --dense-points roma` (SDF models on masked data): before training, matches every
training frame with its neighbours using [RoMa v2](https://github.com/Parskatt/RoMaV2) and turns the pixels on
whose depth three views agree into 3D points (the sdfstudio fork's `scripts/datasets/dense_points.py`). Training
pulls the surface to them at a constant weight of 0.1, which `--pipeline.model.sparse-points-sdf-loss-mult` in the
train args overrides. The points are kept until the frames, poses or split change, and `process --overwrite`
deletes them. On warrior-horseback, a rendered sculpt with reference geometry, F@0.1 mm rose by 0.013 and 0.011
(two seeds, 10 000 steps), mostly because recesses that the photos alone left up to a millimetre off moved to the
right depth. On tarian it rose by 0.004, about the noise between runs. At 0.05 mm we could not show a gain (+0.007
and -0.011 on warrior-horseback). `--normal-prior moge3` gained as much on warrior-horseback and more on tarian. We
have not trained with both. Matching 80 frames takes about 4 minutes and 7.6 GB on an RTX 4070, after a 1.1 GB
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

## Export

**SDF models** (automatic): Extracts mesh → creates texture coordinates → bakes colors onto texture → cleans the mesh
(`mesh.clean.glb`) → compresses a copy for web pages (`mesh.clean.web.glb`). The export keeps every triangle, usually 1.5
to 3 million, because reducing them to 50,000 (the default up to version 0.7) removed visible relief such as chain links
and facial features. `--target-num-faces 200000` reduces the mesh for programs that cannot take that many;
[Choosing settings](choosing_settings.md#export) shows what each count loses.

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
sitting under it as a constant floor. [evaluation.md](evaluation.md) has the measurements. The flag reaches NeRF and splat
orbits; `sdf-render` has no image format option and its frames stay JPEG. A frame directory written in one
format is not reused for the other: the export skips it and says so, and `--overwrite` clears the old frames
before rendering rather than leaving a sequence that is part JPEG and part PNG.

**Cropping:** nothing is cropped unless you ask. Passing any of `--obb-center`, `--obb-rotation`, or
`--obb-scale` turns on an oriented box and the other two fall back to `0 0 0`, `0 0 0`, and `1 1 1`; nerfstudio
ignores a partial triplet, so one flag has to supply all three. The box spans ±scale/2 about its centre, in the
frame the dataparser produced by auto-scaling the cameras, which is not a frame you can guess: pick the numbers by
looking at the result rather than by reasoning about the capture.

**Splat cleanup:** a splat export removes floaters and writes `splat.clean.ply` next to the untouched `splat.ply`; a
SOG file is then made from the cleaned splat. A floater is a Gaussian that never paints more than 0.01% of any
training photo's view but paints over 0.3% of a view from beside, above or behind the photo cameras. The export
renders the splat to find them, so it needs the data directory with `transforms.json`; without it, and for fisheye
captures, the floaters stay. The rule is deliberately mild: on the measured scenes it removed at most 0.2% of the
Gaussians. It does not remove haze or large streaks that some photo shows, such as sun glare a splat has learned
([evaluation.md](evaluation.md)). `--no-clean` exports the splat as trained.

`--clean-opacity 0.05` also drops the nearly transparent ones. It is off by default:
across 15 splatfacto-mcmc exports 0.05 removed between 4.9% and 62% of the Gaussians,
median 28%. It was the default until a blind comparison on three scenes. On the scene that lost 62% the unpruned
splat looked better in the video and both stills. On the two that lost 5% and 28% the videos looked the same. At 0.1
the loss showed on two of the three. So use it when file size matters, and look at the result. The numbers are in
[evaluation.md](evaluation.md).

The script also works on an existing PLY, so you can try settings without re-exporting. `--floaters` takes the data
directory; the run directory, with `dataparser_transforms.json` and `config.yml`, is the PLY's own unless `--run-dir`
names another:

```bash
scripts/clean_splat.py run/splat.ply --floaters data/myscene --dry-run    # report what each stage would remove
scripts/clean_splat.py splat.ply -o splat_clean.ply --opacity 0.1
```

**SDF mesh cleanup:** after the texture bake, `scripts/clean_mesh.py` writes `mesh.clean.glb` next to the untouched
`mesh.glb`. It keeps the largest part of the mesh plus any small part the training masks cover in enough views, unless
it is a crumb of under 0.2% of the surface. With
masks it then removes solid pieces the masks and photos rule out, such as a white block that colour alone left under
a base on a white backdrop. A view speaks against a point that lies outside its mask where the photo shows the plain
backdrop, by its distance from whatever else the photo shows, so a part that a mask dropped stays, and in front of a
cluttered background little is removed. A piece goes
when at least a fifth of the views that have it in their image see it more than 0.5% of the object's bounding-box
diagonal out that way, somewhere by more than 2.5%. A part that is only somewhat too thick stays, and
nothing is trimmed if that would take more than half of the surface (`export --no-mask-trim` turns the step off).
It then
fits the table plane to the SfM points around the object (with masks, a plane under which the photos show the object
is refused, and on a plain table without such points the table is found in the mesh around the object, outside the
masks), cuts the mesh there, and closes the opening with a cap
textured from the nearest surface. On a thermos scan the cut takes the chamfer distance to the ground truth from
0.096 to 0.054 mm (F-score at 0.25 mm from 0.917 to 0.952). With masks it then carves off what the cut left of the
table: faces within 3% of the object's bounding-box diagonal above the plane that lie outside the mask in at least
half the views seeing them. Parts that the cut and the carve set loose go by the same size and mask rule as at the
start. A run without a mask loss also forms the table around the object; on a capture of a painted
figure trained that way the carve takes the held-out silhouette IoU from 0.84 to 0.93, and on the same capture trained on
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
rim stay as they were, with their textures; where the top has gaps, you look into a dish in the new base. With masked
photos, their outlines correct the size where the mesh is off, for example when a white backdrop was reconstructed as
part of the rim. A model without a round base is left as it is. `export --base-diameter 25` also scales the model so
that its base is 25 mm wide, and another size on the next export takes seconds. The script also works on any textured
GLB, with `--diameter 25` and `--color "#8a7458"` to
choose the rim colour:

```bash
uv run scripts/round_base.py figure.glb --diameter 25   # writes figure.round.glb
```

**Quads for editing (`export --retopo instant`, SDF only, off by default):** rebuilds the mesh from quads with
[Instant Meshes](https://github.com/wjakob/instant-meshes) as `mesh_retopo.ply` and textures that instead of the
extracted `mesh.ply`. Quads are easier to sculpt, UV-unwrap and rig than the triangles marching cubes leaves. The
price is fine detail: at the default `--retopo-target 50000` quads (about 98,000 triangles) the largest deviation from
`mesh.ply` is 0.19 to 0.30 mm on an object 32 mm long, against 0.04 to 0.05 mm for `--target-num-faces 50000`. Keep
the default for printing and viewing. [Choosing settings](choosing_settings.md#export) has the measurements. The
Docker image contains the binary from the next build on; for a local install see the optional dependencies above.
An existing `mesh_retopo.ply` is kept, so pass `--overwrite` after changing the target.

**Shipping to the web:** the container format is a larger lever than anything in this filter. One 250k-Gaussian
export measures 43 MB as a PLY, 4.2 MB as `.spz`, and 2.0 MB as `.sog`; running the opacity filter first takes the
SPZ to 1.6 MB. `npx @playcanvas/splat-transform in.ply out.spz` converts between all three. Clean first, convert
second: the compressed formats quantize what they are given, so a Gaussian removed beforehand costs nothing at all. For
`.sog`, add `--sog-version 2`: since version 3.11 the tool writes SOG version 3, which Spark 2.4 and older viewers show
wrongly.

## Process options

- `--mask <method>` — Background masking: `rembg`, `sam3`, `true` (use your own masked images in
  `masks/` beside `images/`, which `--overwrite` keeps), `none`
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
  wrong, or with `off`, it warns: the mesh will be wrong there. Retake those photos or run `sfm` again.

  Before anything is left out, the photos that do not fit are held against a looser shape, one that three quarters of
  the masks allow. If every one of them fits it to the pixel, the cameras are right: no photo is left out or moved,
  and the warning names the photos whose masks miss a part (`camera_check.jpg` has it in red). Mask again with
  `--mask sam3` and a `--mask-prompt` naming the part, or bring your own masks. A part that more than about a quarter
  of the masks lose, such as a grey blade over a printed page, still counts against the cameras, and that warning
  names the photos too.
- `--mask-repair <auto|off>` — With `--mask rembg`: when that check fails because a few photos' masks lost a long thin
  part, `auto` (the default) draws the part into those masks from where the other photos show it, and keeps the change
  only if the check then passes. The log names the photos and `images_unrepaired/` keeps them as they were. A broad
  part, such as a rock under a figure, cannot be drawn back whole and is left as it is.
- `--enlarge <off|on|auto>` — Make the processed photos twice as large before training, with the video upscaler
  [PSRT](https://github.com/XPixelGroup/RethinkVSRAlignment). **Train with 30,000 steps when it is on**
  (`train --steps 30000`). Off by default, since it gains nothing at 10,000 steps or on a smooth object; `auto` with
  `miniature-best`. See [Enlarging small photos](#enlarging-small-photos).
- `--min-match-ratio <float>` — Fail if fewer than this fraction of images get poses (default: 0.5)
- `--crop-factor <top bot left right>` — Crop images before processing, or `auto` with masks: cut each
  frame to a window around its mask, all the size of the largest mask box plus 10% a side. Every frame
  keeps its own principal point, and SfM still runs on the full frames.

`--mask sam3` uses the [`facebook/sam3`](https://huggingface.co/facebook/sam3) weights, which are
gated: accept the license on the model page, then run `hf auth login` or export `HF_TOKEN`; a run without access
stops before its first stage. `--mask rembg` needs no login.
With `--mask sam3`, `docker/run.sh` forwards `HF_TOKEN`; it always mounts the Hugging Face cache
(including a stored login) from the host's `~/.cache/huggingface`.

### Enlarging small photos

In shop turntable photos a miniature is often only 250 to 700 pixels tall, and the surface cannot show more than the
photos do. `process --enlarge on` enlarges the processed photos 2x with PSRT, run over them ring by ring in turntable
order as [Sequence Matters](https://arxiv.org/abs/2412.11525) does, enlarges the masks to match and doubles the focal
lengths and principal points in `transforms.json`. Training and `export --photo-detail` then use the enlarged photos.
`--enlarge auto` does so only if the object is small: the median long side of the box around the masks is under 800
pixels. It needs masks. Run `process --overwrite --enlarge off` to get the photos back as they were.

What has been measured ([issue 66](https://github.com/hummat/mini-mesh/issues/66)): on two rendered figures, whose photos
were halved and then enlarged, it lowered the surface error by 0.3 to 0.6 degrees in three runs at 30,000 steps, and
gained nothing at 10,000. On a real figure in 48 photos of 309 x 788 pixels, one run each, hand, knees and belt came
out crisper at 20,000 steps and a little more so at 30,000, while 30,000 steps on the original photos only added noise.
The gain shows close up and in a mesh of 100,000 triangles or more; at 40,000 we saw none. Rings of 12 photos work too.
On a smooth object (a thermos, one run each) it changed nothing: 14.52 degrees before, 14.45 after. Single-image
upscalers gained nothing visible.

`train --normal-prior moge3` adds a little on top: with enlarged photos at 30,000 steps the surface error fell from 10.94
to 10.60 degrees on tarian and from 6.42 to 6.30 on warrior-horseback (one run each), and on a real figure it closed
holes in a chest that an arm and a pole hide from most photos.

Enlarging needs an NVIDIA GPU with 8 GB, and time: 48 photos of 309 x 788 take about 12 minutes on an RTX 4070, of
596 x 632 about 45. Peak GPU memory is 4 GB and 6 GB. `images_2/` and smaller keep the photos at their former sizes.

The model's two files and its weights are the authors' own, downloaded on first use (830 MB, of which 54 MB stay)
into `~/.cache/torch/mini-mesh`, which needs the network once. Neither the [repository](https://github.com/XPixelGroup/RethinkVSRAlignment)
nor the weights it links state a licence or any terms of use, so nothing grants commercial use.
