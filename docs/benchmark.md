# Benchmark

`scripts/benchmark.py` scores reconstructions of miniatures against ground truth, so pipeline
changes and other reconstruction methods can be compared on the same scenes (issue #5). It has two
tiers. Synthetic scenes render textured scans of painted miniatures from known cameras, which gives
exact geometry and appearance ground truth. Real scenes reuse our own captures with every eighth
frame held out. They score how well a method predicts the held-out photos, and its geometry too
when the object has a ground-truth mesh.

> Superseded on 2026-12-21 by [choosing_settings.md](choosing_settings.md) for which settings to use; the numbers
> there come from this benchmark. This page still describes how to run it.

Setup: uv, and Blender 4.2 or newer on `PATH` (or in `$BLENDER`; tested with 5.3).
`uv run scripts/benchmark.py` reads the dependencies from the script header and installs them into
an environment of their own (CPU PyTorch for LPIPS, Open3D, pycolmap), so the pipeline's CUDA
environment is not touched. Blender loads and renders every mesh, so all mesh formats a method
emits go through one loader. It renders with Cycles on the first GPU backend it finds (OptiX,
CUDA, HIP, oneAPI, Metal), else on the CPU; `CYCLES_DEVICE=CPU` (or `OPTIX`, `CUDA`, ...) picks
one, for example to leave a busy GPU alone. LPIPS downloads AlexNet weights on first use.

`make test` skips the tests in `tests/test_benchmark.py` that need Open3D, SciPy or scikit-image,
which the pipeline environment lacks. The script's environment runs them all:

```bash
uv run --no-project --with pytest --python "$(uv python find --script scripts/benchmark.py)" \
  python -m pytest tests/test_benchmark.py -o addopts=""
```

## Scenes

A scene splits into what a method may see and what only the scorer sees:

```
<scene>/input/images/<frame>.png       RGB training frames
<scene>/input/masks/<frame>.png        RGBA masked photos, alpha = object, black outside it
<scene>/input/cameras.json             training cameras
<scene>/input/views.json               view subsets for methods that take few images
<scene>/reference/scene.json           tier, units, all cameras, held-out frame names
<scene>/reference/heldout/<frame>.png  RGBA held-out frames, alpha = object
<scene>/reference/heldout_lit/<frame>.png  lit scenes: the held-out frames as lit
<scene>/reference/gt_mesh.glb          synthetic: ground truth in mm, z up, base on z = 0
<scene>/reference/gt_mesh.npz          the same as vertices and faces; real scenes with --gt-mesh
<scene>/reference/points.ply           real: object SfM points, used for alignment
```

`input/` is laid out as a mini-mesh input with `process --mask true`. Cameras are
`{name, w, h, fx, fy, cx, cy, c2w}` with OpenCV axes (x right, y down, z forward) and the COLMAP
pixel convention, where pixel (i, j) covers [i, i+1) x [j, j+1).

### Download

```bash
uv run scripts/benchmark.py fetch scripts/benchmark-scenes.tsv /data/benchmark
uv run scripts/benchmark.py fetch scripts/benchmark-scenes.tsv /data/benchmark --only c3po aragorn
```

`fetch` downloads the scenes listed in `scripts/benchmark-scenes.tsv` (33 of them, 8 GB in all,
184 to 463 MB each), checks each archive's sha256 and unpacks it to
`/data/benchmark/scenes/<scene>`. It skips scenes that are already there. The table gives each
scene's licence and source:

- Four LEGO sets (`c3po`, `r2d2`, `typewriter`, `jazz_quartett`): our captures (CC BY 4.0) with
  ground truth built from LDraw parts (CC BY 2.0) as in [LEGO models](#lego-models).
- Five miniatures (`aragorn`, `boromir`, `gandalf`, `guard`, `guard_flag`): our captures
  (CC BY 4.0), real tier without ground-truth geometry.
- Thirteen Poly Haven models (CC0) as [lit scenes](#lit-scenes) under `small_empty_room_1`, nine of
  them also as a `-turntable` variant. The four without one (concrete cat, garden gnome, gothic
  statue, horse statue) are 40 mm tall; the cat and the statue are matte (mean roughness 0.97 and
  0.91), which none of the other nine is.
- Two Khronos glTF sample models (CC0) under the same light, 40 mm tall: FlightHelmet without its
  glass lenses, and SciFiHelmet. Their ground truth includes the helmets' interior surfaces, so
  read the visible-surface F-scores for them.

The archives come from `benchmark.py pack SCENE... --out DIR`, which writes one tar per scene,
byte for byte the same on every run, and prints the sha256 and size for the table. It cuts
`source`, `gt_mesh` and `gt_reposed` in `scene.json` to file names, so no archive carries paths
of the machine that built it, and it leaves out `reference/gt_backup/`. The scorer reads none of
these fields; `ldraw_gt.py fit` and `drop` do, so run them on the scene you built, not on a
downloaded one.

### Synthetic

```bash
uv run scripts/benchmark.py assets scripts/benchmark-assets.tsv /data/benchmark
uv run scripts/benchmark.py synthetic model.glb /data/benchmark/scenes/my_mini --height-mm 32
```

`assets` downloads each asset listed in `scripts/benchmark-assets.tsv` from Objaverse, writes its
licence next to it, and renders its scene. `synthetic` does the same for one mesh: it scales the
figure to `--height-mm` (base included), puts the base on z = 0, and renders three rings of 32
frames at 15, 35 and 55 degrees elevation, 1080 x 1440 px with a 30 degree horizontal field of
view. Every eighth frame (12 of 96) is held out.

Ten of the thirteen assets are CC-BY 4.0 scans of painted miniatures: infantry, robed casters,
cavalry, monsters with thin wings, and metallic paint. The licence covers the scan; most of the
sculpts are commercial designs. The files carry no real-world scale, so the heights in the table
are estimates from the figure type, and each comes with a single 1024 x 1024 texture, which is
coarser than a close-up photo. The scans' ground truth is the scan, holes under the base and
smoothed detail included, and its mesh is often coarser than the 0.1 mm F-score threshold.

The other three are CC-BY 4.0 sculpts made for printing, so their geometry is exact: mean edges
of 0.05 mm (`tarian`), 0.06 mm (`celtic-warrior`) and 0.12 mm (`warrior-horseback`, which is
55 mm tall). The horseman carries hand-painted textures. The other two have none, and the renderer
paints any asset without an image texture or varying vertex colour, since a uniform colour leaves
multi-view matching nothing but the silhouette: cells of about 3 mm, each in one of six paint
colours, shaded by noise down to about 0.1 mm.

Training frames show the figure on a procedurally textured ground plane, which gives SfM the
background features a table would; the masks come from a second render without the plane.
Renders are unlit: each material's base colour goes straight to the image, so the scan's baked
lighting is the appearance ground truth. There is no blur, noise, or exposure change, so this tier
measures reconstruction under ideal capture.

### Lit scenes

```bash
uv run scripts/benchmark.py polyhaven brass_goblets jug_01 /data/benchmark --hdri small_empty_room_1
uv run scripts/benchmark.py polyhaven brass_goblets /data/benchmark --hdri small_empty_room_1 --turntable
```

`polyhaven` downloads CC0 models from [Poly Haven](https://polyhaven.com) with 2k textures and
renders them as `synthetic` does, 32 mm tall unless `--height-mm` says otherwise. With `--hdri`
(an `.hdr` or `.exr` file, or the name of a Poly Haven HDRI, cached in `~/.cache/mini-mesh/hdri`)
the training frames show the authored materials under that environment light: shading, shadows on
the ground, interreflections, and highlights on metal and gloss. The light is scaled to a mean
radiance of 0.5 over the sphere, which keeps the exposure comparable between HDRIs. Without
`--turntable` the light stays put while the camera circles, as when you walk around an object on a
table; with it, the light turns with the camera, as for an object spinning on a turntable under
fixed lamps. Both options also work with `synthetic` and `assets`, and they add the HDRI name and
`-turntable` to the scene name.

The held-out frames stay unlit, so the image metrics still compare a method's base colour with the
asset's, and lighting baked into a method's texture costs it scaled PSNR and low-band correlation
([Metrics](#metrics)). The masks are cut from the lit frames and carry no base colour either.
`reference/heldout_lit/` holds the lit renders of the held-out cameras for viewing, and
`scene.json` records the lighting.

### NeRF-synthetic scenes

```bash
uv run scripts/benchmark.py nerf nerf_synthetic/lego blend_files/lego.blend /data/benchmark/scenes/nerf-lego
```

`nerf` builds a scene from one scene of the NeRF synthetic dataset and the `.blend` file it was
rendered from. The frames come from the NeRF release (`nerf_synthetic.zip`, mirrored on Hugging
Face in `nerfbaselines/nerfbaselines-data`). The blend files were released next to it as
`blend_files.zip`; that Google Drive link no longer downloads, and
[bmild/nerf#198](https://github.com/bmild/nerf/issues/198) links a repacked copy with the
textures included. Each scene has its own licence (lego is CC BY-NC, ship CC BY-SA), so these
scenes are not in the download table.

The 100 frames of the train split, composited over white, are the training frames, and every
eighth test frame (25 of 200) is held out. The held-out frames are lit as rendered, since the
procedural materials have no base colour to render unlit, so here the image metrics compare a
method's texture with the lit appearance. The ground truth is what the blend's camera renders:
objects and collections excluded from rendering are dropped, modifiers are evaluated at their
render settings, subdivision levels included, and faces that no training camera has in view are
cut, which removes two light panels above the lego. All displacement in the two scenes is bump
mapping, so the mesh is the rendered surface. The lego keeps its sand base plate, and the ship
its tub and the glass surface of the water.

`--mm-per-unit` (default 10) sets the scale. At 10 a pixel covers about as much of the object as in
the miniature scenes, the lego is 23 mm long and the ship's tub 26 mm across. Divide millimetres by
10 to compare with papers that report distances in Blender units.

### Real

```bash
uv run scripts/benchmark.py real /data/reconstruction/aragorn /data/benchmark/scenes/aragorn
```

This needs a capture with a COLMAP model in `sparse/`, the frames it was solved on (`images_orig/`
or `images/`), and masks (`masks/` from `process --mask rembg`, or RGBA frames). Frames are
undistorted to pinhole and downsampled to at most 1920 px. The object points are the SfM points
that fall inside the masks in at least 90% of the views that see them. The reference cameras come
from SfM over all frames, held-out ones included; a method that uses `input/cameras.json` gets
slightly better poses than it could have estimated from the training frames alone.

With `--gt-mesh mesh.obj` the scene also gets geometry ground truth, for objects with a CAD or
scanned model whose up direction is one of its axes. ICP registers the object SfM points to the
mesh, starting only from orientations that turn the cameras' mean up onto a mesh axis: phones orbit
upright, and from free starts a partly seen object can fit tilted or upside down. Scale, rotation
and translation are then refined to maximise the mean IoU between the mesh's silhouette and the
masks, since noisy SfM points can leave the ICP fit degrees and percent off. The scene then
moves into the synthetic tier's frame: that mesh axis becomes z, the base sits on z = 0, and the
object is scaled to `--height-mm` (32 by default), so the F-score thresholds keep their meaning for
a miniature. `scene.json` records `gt_residual_mm`, the median distance of the SfM points to the
mesh, which bounds how well any method can score, and `gt_mask_iou`, the mean IoU between the
mesh's silhouette and the masks. The residual stays small even when registration
fails, because scaled ICP can shrink a few stray points onto any patch of the mesh; a low IoU
catches that, and also masks that cut out the wrong region. Masks must cover the object alone:
rembg keeps the stand or stool an object sits on, and its SfM points then pull the registration.

#### LEGO models

A LEGO set comes with an exact model when it was built from a BrickLink Studio or LDraw file, and
`scripts/ldraw_gt.py` turns that model into ground truth for its capture. It needs the LDraw parts
library, which you download yourself from [ldraw.org](https://library.ldraw.org) (`complete.zip`,
licensed CC BY 2.0) and unpack anywhere; pass its root, the directory with `parts/` and `p/`, as
`--lib`, or set `$LDRAWDIR`. Export Studio models as LDraw (`.ldr` or `.mpd`).

```bash
uv run scripts/ldraw_gt.py mesh my_set.ldr /data/gt/my_set_full.ply --lib ~/ldraw
uv run scripts/ldraw_gt.py shell /data/gt/my_set_full.ply /data/gt/my_set.ply
uv run scripts/benchmark.py real /data/reconstruction/my_set /data/benchmark/scenes/my_set \
  --gt-mesh /data/gt/my_set.ply
uv run scripts/ldraw_gt.py fit /data/benchmark/scenes/my_set --apply
uv run scripts/ldraw_gt.py overlay /data/benchmark/scenes/my_set my_set_gt.jpg
```

`mesh` flattens the model into one triangle mesh in millimetres (1 LDU = 0.4 mm). It keeps the
LDraw axes, with -y up, which `real` handles like any other mesh axis. Parts the library lacks,
such as Studio's custom parts, go in a directory passed with `--parts`; `mesh` lists every file
it could not find. Next to the mesh it writes `my_set_full.labels.npz`, which records for each
face the submodel it comes from, and it prints the submodels with their face counts. `shell` keeps
only the faces that a ray from outside can hit and carries the labels over. That drops the studs
and tubes inside the bricks, which no camera sees but which would count against completeness.
The later steps find the labels next to the mesh at the path that `scene.json` records, so pass
`--gt-mesh` a path that stays valid and keep the two files together.

A built set rarely matches its file: heads, arms and hinged panels sit at other angles, and the
global fit of `real` cannot pose them. `fit` re-poses the model's top-level submodels to the
masks, so in Studio, put each movable assembly in a submodel of its own. Submodels that touch
form a tree. Starting with the largest subtree, a submodel whose projected surface falls more
than 3% outside the masks (`--min-out`) turns about its contact with its parent and carries its
children along. The turn maximises the mean silhouette IoU on about 40 frames, and it is kept
only if the share of the subtree's surface near SfM points drops by at most 0.02, so a panel
cannot swing out into empty space to cover a stray patch of mask. Without `--apply`, `fit` only
reports each move. With it, the re-posed mesh replaces `reference/gt_mesh.npz` if the IoU on
another 40 frames improved, the global fit moves to `gt_mesh_global.npz`, and `gt_mask_iou` is
updated; a later `fit` starts again from the global fit.

That check needs SfM points on the submodel itself. Plain panels (all white, say) get few, and
`fit` can then swing them out unopposed; fit the set's real hinge instead:

```bash
uv run scripts/ldraw_gt.py hinge /data/benchmark/scenes/my_set /data/gt/my_set.ply \
  /data/gt/my_set_bent.ply --fixed "/legs" --pivot 0 -60 0 --axis 1 0 0 --angles -40 40 10
uv run scripts/ldraw_gt.py drop /data/benchmark/scenes/my_set my_set_trim --group "/stand"
```

`hinge` turns everything except the `--fixed` submodels (named as `mesh` prints them, nested ones
included) about the axis through `--pivot`, both in the mesh's millimetres. Each angle goes
through the registration of `real`, and the angle with the highest silhouette IoU is written as a
new mesh with labels. `--drop` leaves submodels out of it. Build the scene again from that mesh.

`drop` removes parts the photos do not show, such as a display stand or loose bricks lying
next to the set: whole submodels with `--group`, or any faces with `--faces`, a boolean `.npy`
with one entry per face of `reference/gt_mesh.npz`. It writes the trimmed mesh and labels next to
the old ones under the new name, trims `gt_mesh.npz` (and `gt_mesh_global.npz` after `fit
--apply`) to match, and points `scene.json` at the new mesh. The files it replaces go to
`reference/gt_backup/<old mesh stem>/`, or to `--backup DIR`; `drop` refuses to overwrite an
earlier backup or an existing mesh.

`overlay` outlines the GT silhouette in green and the masks in red on six held-out photos and
prints each photo's IoU. With `--diff` it colours the disagreement instead: red where the mask
has no GT, blue where the GT leaves the mask. A part that `fit` left out of place shows up there
as a red and a blue patch side by side.

## Choosing scenes

Training a method on every scene costs one run per scene, and most questions about a change need
only a few. Screen a change on two or three scenes that have the property it targets, plus one
control scene where it should change nothing. Pick the scenes and the metric that decides before
the runs, since scenes picked after the results drift toward those where the effect shows. The
control catches a change that helps one kind of scene and hurts another: a finer grid can roughen a
smooth surface, and a delighting method can invent highlights on a matte object. A change that is to
become a default runs on every scene first.

| Change aimed at | Scenes that show it | Control |
|---|---|---|
| Fine geometric detail (grid size and resolution, regularisation) | `tarian`, `celtic-warrior`: sculpts with exact geometry | `modified_thermos`: smooth |
| Thin parts (ray sampling, masks, the object bound) | `warrior-horseback` (reins, legs), `elven-centaur` (spear, antlers), `gandalf` (staff; real) | `modified_thermos` |
| Materials, delighting, intrinsic decomposition | under `small_empty_room_1`: `antique_ceramic_vase_01` (glazed), `brass_goblets` (metal), `modified_thermos` (steel, enamel) | `concrete_cat_statue` under the same light: matte |
| Texture detail | `warrior-horseback` (hand-painted), `flight_helmet`, the real miniatures | `c3po`: mostly one colour |
| Capture problems (masks, poses, exposure) | `gandalf`, `guard`, `aragorn` | `c3po`: real, with ground-truth geometry |

Check the baseline on each candidate first. A scene where it already scores near the ceiling (an
`F@0.1 vis` above 0.99, say) cannot show a gain.

Each run trains from one random seed. A difference between two arms smaller than the spread between
two seeds of one arm is noise, so run a second seed before reading it. Geometry varies less between
seeds than appearance: on one synthetic figure, two seeds of the same run differed by 0.001 in
`F@0.1 vis` and by 3.5 dB in scaled PSNR.

## Scoring a method

A method reads `input/` and writes one textured mesh (`.glb`, `.gltf`, `.obj` or `.ply` with
vertex colours), plus optionally a JSON file with `name`, `views`, `poses` (`given` or
`estimated`) and `time_s`:

```bash
uv run scripts/benchmark.py score <scene> mesh.glb --out <run>/score --meta method.json
uv run scripts/benchmark.py report runs/*/*/score/metrics.json > report.md
```

For mini-mesh itself, `scripts/validate.sh` copies `input/` into a run directory, runs the
pipeline there (`docker/run.sh` by default, `--runner scripts/run.sh` for a local install),
scores the exported mesh (`mesh.clean.glb`, or `mesh.glb` when `-- export --no-clean` skipped the
cleanup), and rewrites `report.md` over every `metrics.json` under `--runs`, so the
results of other methods written to the same tree land in the same table:

```bash
scripts/validate.sh --runs /data/benchmark/runs /data/benchmark/scenes/* -- train --preset object
```

Its `time_s` is the wall time of the last pipeline call, so a run that resumed after an
interruption reports only the resumed part. By default the pipeline estimates its own poses with
SfM. With `--poses given`, `validate.sh` first turns `input/cameras.json` into the run's COLMAP
model (`benchmark.py colmap`: SIFT points triangulated at the fixed poses, about 30 s on the CPU),
so the pipeline skips SfM and trains on the same cameras that methods taking poses get, and the
mesh is scored in the frame those cameras fix (`score --frame`, below).

Methods that take few images use `input/views.json`, which lists 4 and 8 training frames at equal
azimuth steps from the first frame, at the median elevation; with 4 views the order is front,
left, back, right. Every method that runs on a view subset should use the same subset, and the
report lists each method's view count, so compare at a matched budget as well as at each method's
best.

## Metrics

Every prediction without a known frame (below) is aligned the same way, whether it came back in
the reference frame or in a frame of its own: ICP fits a similarity transform (scale, rotation,
translation) from the reference points (ground-truth surface samples, or the object SfM points)
onto the predicted surface. It starts from 72 rotations and the identity, runs rigid ICP at each
start's scale, and fits the scale only at tight distances, where parts the prediction lacks find
no partners to pull it smaller. Each step keeps the pose with the lowest symmetric truncated
Chamfer distance. Because the scale is fitted, a method loses nothing for a global scale error.
The `align res` column is the median distance from the reference points to the aligned
prediction, in scene units. It can
stay small when alignment failed, because scaled ICP can lock the reference onto one patch of a
prediction that carries extra geometry. So `score` also projects the aligned prediction into the
held-out frames and stops without writing metrics when its silhouettes match the masks at a mean
IoU below 0.6 (`alignment.silhouette_iou` in `metrics.json`). Failed alignments have measured
0.07 to 0.52, the poorest correct one 0.65, so a poor but correctly aligned reconstruction can
still trip it.

ICP adds its own error: on one figure it shrank every mesh of a run by 0.5 to 0.7 % and moved
`F@0.1 vis` by up to 0.06. A mini-mesh SDF run trained on the scene's cameras needs no fit, since
its mesh is in a known frame. `score --frame <run>/mesh_frame.json` places the `.glb` by that file
(the dataparser's transform and scale, plus the glTF y-up import) for every score: geometry,
held-out images and materials. Before scoring it takes the run's training cameras back to the
scene and stops when any lands more than 0.001 mm from the scene's camera for that image, which
means the run did not train on these cameras. `metrics.json` records `alignment.placement`
(`known` or `icp`) and, for `known`, `alignment.camera_err_max`; `align res` is then the median
distance from the reference points to the placed prediction, and the 0.6 IoU stop does not apply.
`validate.sh --poses given` passes `--frame` itself. Every other prediction, from other methods
or with estimated poses, goes through ICP.

Geometry, for scenes with a ground-truth mesh, in millimetres, from 200,000 area-weighted samples
on each surface:
accuracy is the mean distance from prediction to ground truth, completeness the reverse, Chamfer
their mean, and F-scores combine both at 0.05, 0.1 and 0.25 mm. Floaters and leftover background count
against accuracy, and one missing thin part can dominate Chamfer, so read the F-scores first.
Normal consistency (`NC`) is the mean |cos| between the surface normal at each sample and at the
nearest sample on the other surface, both ways, with normals averaged over 0.25 mm so that the
faceting of single triangles, which smooth shading hides, does not count. `N>30°` is the share of
samples off by more than 30 degrees. They drop for bumps and shallow dents that stay inside the
F-score thresholds, and also for fine detail drawn differently from the ground truth (a fold or
ridge 0.1 mm off), so they cannot tell noise from invented detail on their own.

`F@… vis` repeat the F-scores over the samples a training camera sees, ray cast against the
sample's own surface and against the table under the ground-truth base. Most assets are open
underneath or hollow under a cloak, while NeuS closes every surface, so its cap under the base
can hold most of its error beyond 1 mm although no camera could check it. The visible scores
drop such caps; dents and filled concavities in view still count against them.

Relief, the surface detail a viewer sees, is scored in the held-out views (six of them). Both
meshes are shaded with smooth vertex normals, and only pixels where the two surfaces lie within
0.5 mm (or 1.25 % of the object's diagonal, if larger) of each other along the ray count, so that
missing or floating parts stay the job of the distance scores; `relief_seen` is that share of the
figure. `relief_err_deg` is the mean angle between the two normals. `relief_corr` correlates what
is left of the normals after their 4 px blur is subtracted, and `relief_amount` is the ratio of
its strength, so that lost eyelets and facets show which F@0.05 mm barely registers. The score
runs on the mesh that `score` is given, usually the cleaned export; decimation costs relief, so an
unreduced mesh scores higher.

Images, both tiers, on the held-out frames: the aligned prediction is rendered unlit from each
held-out camera. IoU compares the silhouettes, PSNR covers the pixels inside the ground-truth mask,
and SSIM and LPIPS (AlexNet, as in `ns-eval`) compare the crop around both masks, with colours
composited on black. The `*_scaled` values repeat each score after one positive scale fitted in
linear RGB over the pixels inside both masks of every held-out frame (`images.scale`). Light
intensity and base colour trade off, so a base colour that is uniformly darker is no error; one
scale for all channels still counts a colour cast.

PSNR, even scaled, is dominated by the coarse structure of the image, and a blurred texture and
one with shading baked in can score the same. Two band scores separate them, both on the
luminance inside both masks, with every blur divided by the blurred mask so that the silhouette
adds no edge. `detail_corr` correlates the detail band, a difference of Gaussians from σ 2 to
8 px, with the ground truth's, and `detail_amp` is the ratio of their standard deviations, 1 for
as much detail as the ground truth. Correlation ignores gain, so read the two together: a blurred
texture keeps its correlation and loses amplitude, and a gain error changes the amplitude too,
which `detail_amp_scaled` removes. `low_corr` correlates the band coarser than 8 px, where shading
and broad highlights baked into a texture show, along with ordinary colour errors; read a drop
as baked lighting only beside a run that has the same colours without it. A ground truth with a
flat detail band in a frame gets no detail scores there. `fine_corr` and `fine_amp` are the same
pair for the band below it, σ 0.5 to 2 px, the finest detail a render holds. A render shifted by
half a pixel already costs that band much of its correlation, so read it only between meshes placed
in the same frame. The band widths are in pixels, so compare them between runs on one scene, not
between scenes with objects of different size.

On real scenes the held-out frames are photos, which carry shading that an unlit render of a
de-lit texture lacks. Methods that output albedo (TRELLIS.2 and its derivatives) lose PSNR and
low-band correlation there for reasons unrelated to reconstruction, and a texture with the photos'
lighting baked in gains both; the detail pair is affected least. `metrics.json` keeps the
per-frame values, so the paired comparisons from [evaluation.md](evaluation.md) apply.

Materials, on lit scenes and `.glb` predictions: the held-out frames show the asset's base colour
unlit, and `score` renders the roughness and metallic of the ground truth and of the prediction at
the same cameras, each material's channels shown as colours (G roughness, B metallic, as glTF's
metallicRoughness texture holds them, times the material's factors; a material without the
texture shows its factors). The scores cover the ground-truth foreground that the prediction
covers; `coverage` in `metrics.json` is that share, so check it before comparing two runs.
`albedo_psnr` compares the base colour as rendered and `albedo_psnr_scaled` after one positive
scale fitted in linear RGB (`albedo_scale`): light intensity and albedo trade off, so a method
whose base colour is uniformly darker has made no decomposition error. A per-channel fit would
also forgive a colour cast, so there is only one scale. `roughness_mae` and `metallic_mae` are mean
absolute errors on 0 to 1, next to the prediction's means. A GLB without materials counts as
glTF's default, roughness 1 and metallic 1. Where the ground truth's map has detail,
`roughness_detail_corr` and `_amp` (and the `fine` pair, and the same for `metallic`) score the two
band pairs above on that map, so a map that came out as one average value scores 0 amplitude
although its mean error is small. The `report` table adds these columns when any of its runs has
them.

Photos of real scenes, for methods that render views (splats and NeRFs): `benchmark.py photos GT
PRED --out DIR` compares the renders in PRED with the held-out photos of the same name in GT, with
PSNR, SSIM, LPIPS with AlexNet and with VGG (`lpips`, `lpips_vgg`) and the band scores above, over
the whole frame less a 2 % border. A phone capture's poses are only good to a pixel or two, so
every score is also given as `*_aligned`, after a small smooth warp of the render onto the photo.

Relit, with `score --relit` on synthetic scenes: the ground-truth GLB and the prediction are
rendered with their own materials at the held-out cameras under environments no scene is lit by
(`--relit-hdris`, by default Poly Haven's `kloofendal_48d_partly_cloudy_puresky` and
`studio_small_09`; Cycles, 128 samples, denoised), and compared with the image scores above, as in
Stanford-ORB's relighting task. The `*_scaled` values come after one scale per run,
fitted in linear RGB over every HDRI at once (`relit.scale`): one material has to hold under each
light, and a scale per HDRI would forgive a wrong balance between them. These renders took about
two minutes per HDRI on an RTX 4070 for 12 held-out frames, and far longer on the CPU, hence the
flag. `report` shows the scaled PSNR and LPIPS averaged over the HDRIs.

## The fixed suite

One table that later changes are measured against. All methods of a test use the same photos,
masks, resolution and scorer.

| Test | Question | Scenes | Scores |
|---|---|---|---|
| A | shape of objects | `tarian`, `warrior-horseback`, steel thermos, glazed vase, `aragorn`; DTU 63, 69, 110 | the scores above; DTU by the official protocol |
| B | new views of scenes | Mip-NeRF 360 counter, garden, bicycle (every eighth photo held out); three phone captures (a contiguous quarter of the path held out) | PSNR, SSIM, LPIPS, exported size, time, memory |
| C | surfaces of whole scenes | Tanks and Temples barn, truck, meetingroom | the official F-score |

`scripts/bench_cells.tsv` lists the cells in two stages. `scripts/bench_suite.py run` trains,
exports and scores each unfinished cell of the core stage, so it can be repeated until the table is
full; cells of the extended stage (the other scenes, methods and seeds, and all of test C) run only
when `--only` names them, and `--dry-run` lists what would run. `bench_suite.py summary` prints the
table, headed by the image and options of each method, with the size of what each cell exported and
the failed cells. There is no score for the continuity of thin parts. Methods and scorers outside
mini-mesh are executables in `--hooks`; see the script's header. Published numbers go in a column of
their own, only where the source used the same protocol.

The core stage, seed 42:

| Test | Scene | Methods |
|---|---|---|
| A | `tarian`, `warrior-horseback` | `object`, `object-best` |
| A | DTU 110 | `object`, `object-prior` (Marigold normals) |
| A | glazed vase | `object`, `object-fixed-light` (`--fixed-light`) |
| A | `aragorn` | `object` |
| B | counter, garden | `splat`, `nerfacto` |
| B | one phone capture | `splat`, `splat-web`, `nerfacto` |

Test B holds photos out of training, so no method may start from anything they show. The SfM model
that comes with a scene was solved on all photos. Before a method sees it, `benchmark.py
train-points` removes the held-out observations from every track, triangulates each point again from
the training photos with the camera poses fixed, takes its colour from them, and drops points seen
by fewer than three of them. What remains of the held-out photos: the camera poses and intrinsics
were solved with all photos, as in the usual protocols, and so was the matching that decided which
features belong to one track. A method is scored only if it renders exactly the held-out photos.

## Which scores decide

Ground-truth assets damaged in known steps, scored with everything above, give the smallest step
each score notices against the spread of equal runs (two scenes each for geometry and for texture
and materials; spreads from repeated 10k runs of `tarian` and the horseback). A change is decided
by the scores that notice its kind of damage; the others are for reading along.

| Damage | Deciding score (smallest step noticed) | Informative | Not noticed |
|---|---|---|---|
| Smoothing | `relief_corr` (0.005 mm mean shift), `F@0.05 vis` (0.005 mm) | `F@0.1 vis` (0.05 mm), Chamfer (0.02 mm), `N>30°` (0.05 to 0.1 mm) | |
| Surface noise | `relief_corr` (0.002 mm) | `N>30°` (0.005 to 0.02 mm) | every F-score and Chamfer |
| Triangle reduction | `relief_corr` (500,000 faces) | `F@0.05 vis` (50,000), `N>30°` (50,000) | F@0.1 above 10,000 faces |
| Texture blur | scaled fine amplitude (0.5 px), LPIPS (1 px) | scaled PSNR (0.5 px), scaled detail amplitude (1 to 2 px) | `detail_corr` below 4 px |
| Colour cast, baked-in shading | scaled PSNR (1 %; 2 % shading) | | the band correlations, LPIPS |
| Normal-map noise, seen relit | scaled PSNR (1°), `fine_corr` (1 to 2°) | LPIPS (2°) | `detail_corr` below 5° |
| Roughness offset | `roughness_mae` (0.05) | | |
| Roughness blur | `roughness_fine_corr` (1 to 2 px) | its detail amplitude (4 px) | `roughness_mae` up to 8 px |

A render shifted by 0.25 px against its ground truth moves PSNR and `fine_corr` as much as real
damage does, so compare appearance only between meshes scored in the same frame. The equal-run
spread is small for `relief_corr` (0.011), `F@0.05 vis` (0.005) and `fine_corr` (0.01), and large
for `F@0.1 vis` (0.065) and `detail_amp` (0.08). The metallic scores were not put through the ladder.

## Checking camera poses

```bash
uv run scripts/benchmark.py poses /data/benchmark/scenes/c3po --out c3po_poses
uv run scripts/benchmark.py poses /data/benchmark/scenes/c3po --mesh <run>/mesh.glb \
  --placement <run>/score/metrics.json --out c3po_run_poses
```

`poses` ray casts a mesh's silhouette at a scene's cameras, 4 x 4 rays per pixel, and compares
it with the masks. Without `--mesh` it takes the ground truth (`gt_mesh.npz`) at every camera,
which checks the scene's cameras and its ground-truth registration; with `--mesh` it takes a
prediction at the held-out cameras. `--placement` places the prediction in the scene, either by
the alignment in a `score` metrics.json or by a JSON with the sdfstudio dataparser's `transform`
and `scale_factor` for a mesh exported in its field frame; without it the mesh must already be in
the scene frame.

Per view it reports the IoU, the silhouette distance (the mean distance transform of each
silhouette over the other's pixels, averaged both ways) and the sub-pixel image shift that best
moves the render onto the mask (FFT search over 10 px, then Lucas-Kanade on both silhouettes
blurred by 1 px). A misplaced mesh moves its centre, which shifts each view by the projection of
that move. `poses` fits the move to all shifts by least squares, three more times on the inliers,
and leaves each camera its residual. Rotation or scale errors of the mesh leave the centre in
place and show in the IoU and distance instead. Views with a residual above
max(1.5 px, median + 4 MAD) are flagged. `nbr_px` compares a view's residual with the median of
its 4 nearest cameras: a bad camera departs from its neighbours, while an error in the mesh's
shape moves neighbouring views alike. The command writes `poses.json` with every view,
`poses.md` with the medians and 90th percentiles and the ten worst views, and `poses_worst.jpg`
with the six worst views (red: rendered only, cyan: mask only).

## Viewing results

```bash
uv run scripts/benchmark_viewer.py runs/*/*/score/metrics.json --scenes /data/benchmark/scenes --out compare
uv run mini-mesh-viewer --root compare runs /data/benchmark/scenes
```

`benchmark_viewer.py` takes the same `metrics.json` files as `report`, plus the directory that
holds their scenes, and writes `manifest.json` and `files.json` into `--out`. Meshes stay where they
are, since they run to tens of MB, so the app needs a `--root` for each of the three places; if
one is missing, the comparison says which. A mesh that refers to a file outside its own directory
or to a URL is skipped. A real scene's ground truth exists only as
`gt_mesh.npz`, so the script writes it to `--out/gt/` as a GLB, double-sided with flat normals
because CAD and hand-modelled meshes often have inconsistent winding. Only `.glb` and `.gltf`
meshes show up; the script skips runs in other formats and says so.

Open the comparison from the app's start page and pick a scene. Each run gets a pane, next to
the ground truth where the scene has one, named after the method's `name` and `views` in
`metrics.json` (runs that share both get the differing part of their path appended). Every mesh
sits where the alignment of `score` put it, and all panes share one camera, so dragging in any pane
orbits all of them about the cameras' mean up, starting from the front input view. The table lists
the scores (F@0.25, F@0.25 vis, F@0.1 vis, Chamfer, `N>30°` as `off>30°`, IoU, PSNR and LPIPS), with
the best of each column in bold; its checkboxes hide panes. Keys 1 to 9 switch every pane between
the lit mesh, base colour, metalness, roughness and normal map as stored values (unlit), a grey clay
render with and without the normal map, the normals, and the distance to the ground truth.

That last channel, "GT error", colours each vertex by its distance to the nearest point of the ground-truth surface, on
one scale for all panes, to show where a mesh is off. It is a diagnostic, not a score: the scores sample the
surface by area and also measure from the ground truth to the mesh. `benchmark_viewer.py` writes the distances to
`--out/errors/`. A mesh with compressed or quantised positions has none, and the script says so.

To share a comparison, write it as one file. The scores and ground truth only go in with
`--with-gt`, because a ground-truth mesh may come with a licence that forbids passing it on:

```bash
uv run mini-mesh-viewer export compare --root runs --root /data/benchmark/scenes \
  --with-gt --mode preview -o compare.html
```

As in the app, `--root` names the places the comparison may refer to; it reads no file elsewhere.
GT error needs an export without `--mode preview`, whose compression moves the vertices that were measured.

`--mode preview` recompresses the meshes with some loss, which took one scene with three runs from
190 to 28 MB; the scores still describe the originals.
