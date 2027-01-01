# Choosing settings

mini-mesh offers one preset per use case and keeps an option only where a measurement backs it. This page says
which preset and options to pick and gives the numbers behind each choice. Status: 2026-12-28.

Most numbers are F-scores at 0.1 mm and 0.05 mm (F@0.1, F@0.05) on the part of the reference surface the training
cameras see, from the [benchmark](benchmark.md): rendered miniatures with known geometry (tarian, warrior-horseback, a
scanned knight), a private capture with a reference scan (the glossy plastic figure) and lit synthetic objects (a steel
thermos among them). Most comparisons ran once per scene and seed. Two seeds of the same run usually differ by 0.002 to
0.004 at 0.1 mm, so smaller differences count as ties; on some objects they differ more, such as 0.977 and 0.961 on the
knight.

## The short version

| You have | Run |
|----------|-----|
| A phone video of an object, filmed all round | `sfm --undistort process --mask sam3` (trains `object`) |
| The same, for the final mesh | add `train --preset object-best` |
| Photos or a video of a painted miniature on a round base | `train --preset miniature export --base-diameter 25` (the width of the base in mm) |
| The same, for close-ups of the finished model | `train --preset miniature-best export --base-diameter 25`; [not for commercial use](options.md#presets) |
| A first look before a long run | `train --preset preview` |
| An asset for a game engine or renderer, with material maps | `train --preset asset-pbr` |
| A model you will sell | add `sfm --extra`: the default camera step uses SiftGPU, which is not for commercial use ([licences](licences.md)) |
| A dark, shiny or metallic object, or a warning about a soft surface | add `train --normal-prior moge3`, or `marigold`, whose licence allows commercial use; a masked `neus-grid` training that stays soft starts again with `marigold` by itself (`none` turns that off) |
| A glossy or partly metallic object with blown highlights | `train --preset glossy` |
| A camera walked round the object under room light or daylight | add `train --fixed-light` |
| A scene or object you cannot mask | no `process --mask` (trains `unmasked`) |
| A scene to look at rather than measure | `train --preset splat`, or `splat-web` for a web page |
| You want a NeRF | `train --preset nerf` ([Splats and NeRF](#splats-and-nerf)) |

`scripts/run.sh --list-presets` prints the same presets with one line of evidence each.

## Capture

**Light.** If you walk round an object under room light or daylight, `train --fixed-light` recovers its colour better:
it learns each photo's exposure and white balance instead of a light per photo. Do not use it for a turntable, flash,
torch or a light that moved, where the shape fails. On four lit test objects under one fixed light, two of them also with
drifting exposure, the base colour gained 0.7 to 2.9 dB (PSNR after one brightness scale), but a steel thermos and brass
goblets took on a stronger colour tint. It can cost shape: on the benchmark's glazed vase it gained 1.3 dB and the
[relief](#objects) fell from 0.785 to 0.717 (one seed). A vase turning on a turntable came out ruined in both runs.

**Frames.** By default `video` keeps the sharpest frame of each 1/fps window. `video --uniform` takes the frame a
fixed time step lands on instead. Handheld video blurs often: on four of six test videos, 36 to 42% of the frames a
fixed step picks scored below 0.8 of their window's best, about what 1 to 2 px of motion blur costs. On the one
video with a reference mesh the sharpest frames tied the fixed step (F@0.1 / F@0.05 +0.002 / -0.002).

A window can also be blurred from end to end. `video` drops its frame if two things hold: the frame scores below
half of its neighbours', and blurring it once more changes little (a plain side of an object scores low too, but its
edges are still sharp). At least 32 frames stay, never two neighbouring ones go, and the log says how many went. We
set this rule on 50 phone videos. It dropped 13 of their 4800 picked frames, and it caught 84% of the same frames
with a strong shake (9 px at 1600 px width) added to them.

**Blurred frames.** Fewer sharp frames beat more blurred ones, as long as about 32 sharp ones go all round the object.
If many of your frames are blurred, lower `video --fps`: each window then holds more frames to choose from. With only
about 16 sharp frames, keep the slightly blurred ones, or better, film again. We blurred the photos
of two rendered figures like shaken phone video (one run each; relief is explained under [Objects](#objects)):

| Training photos | Relief, tarian | Relief, warrior-horseback |
|-----------------|----------------|---------------------------|
| 32 sharp | 0.598 | 0.699 |
| 32 sharp + 52 with ordinary shake (3 px of 1600) | 0.547 | not run |
| 32 sharp + 52 with strong shake (9 px) | 0.421 | 0.514 |
| 16 sharp | lost | 0.645, torn at the belt |
| 16 sharp + 68 with ordinary shake | 0.529 | 0.630, closed |

Frames with ordinary shake helped COLMAP find the cameras. Strongly shaken ones made the poses worse on the horseback
figure and left some frames without a pose on both. Deblurring them first (NAFNet) fixed most of that, but the mesh
stayed below the one from 32 sharp photos, so mini-mesh has no deblurring step.

**Number of photos.** If you shoot stills, take at least 32, spread evenly around the figure at two or three
heights. On two rendered figures with known camera poses, one run each, `object` scored:

| Photos | F@0.1, tarian | F@0.1, warrior-horseback |
|--------|---------------|--------------------------|
| 80 | 0.889 | 0.917 |
| 32 | 0.886 | 0.913 |
| 16 | 0.638 | 0.871 |
| 8 | 0.011 | 0.012 |

At 16 photos tarian loses her head and the raised arm. At 8 both meshes are a shapeless block; with so few, let a
generator [create the model](create.md) instead. Your own photos
also have to find their camera poses first, which gets harder with fewer of them and was not part of this test.

These runs started the surface from a sphere, and with 16 photos that is a gamble. After 2000 steps, tarian was lost
(F@0.1 below 0.3) in 2 of 4 seeds from the sphere and in none from the visual hull of the masks:

| 16 photos, 2000 steps | Median F@0.1, sphere | Median F@0.1, hull |
|-----------------------|----------------------|--------------------|
| tarian, 4 seeds | 0.396 | 0.790 |
| warrior-horseback, 2 seeds | 0.472 | 0.527 |

So with at most 20 photos the object presets start from the hull. A part can still go missing: one of the two
warrior-horseback runs from the hull lost the rider's upper body, and one of three earlier tarian runs her waist. The
hull does not rescue 8 photos, and at 80 it changes nothing (0.913 against 0.917). The limit of 20 is a guess between
the 16 and 80 photos we measured.

Normals read from the photos help more, so with at most 16 photos a masked `neus-grid` training uses them from the
start ([options](options.md#presets)); the tables above are from before that.

**One side only.** If you cannot walk around the figure, say because it stands in a cabinet, spread the photos as wide
as you can and use only the side they show. With 16 photos over 120 degrees and known poses, the photographed side of
the two figures reached F@0.1 0.84 to 0.87 from the hull start and the rest 0.25 to 0.37: the far side gets a rough
shape with invented detail. From a sphere, warrior-horseback was lost completely.

**Lens distortion.** `sfm --undistort` turns the frames into pinhole frames after SfM, so every later step sees
one camera model. On the same video, with mild distortion, it gained +0.005 / +0.007. One scene is too little
to promise the gain for wider lenses, so it stays opt-in as well, recommended for phone video.

**Masks.** Every object preset needs masks: `process --mask sam3` (text prompt, gated weights), `rembg`, or
`true` for your own RGBA frames in `masks/`. Mask accuracy matters more than any training option: masks 14 px
too small or too large dropped a vase's F@0.25 from 0.80 to 0.49 and 0.62. Check them in `prep.html` before
training. The object presets train on the photo behind the mask too, so your own masks should keep the photo's
colours in RGB and mark the object in alpha; SAM 3 and rembg masks are written that way.

`rembg` runs the [BiRefNet](https://github.com/ZhengPeng7/BiRefNet) general model (MIT licence). The first run
downloads 1 GB to `~/.cache/u2net` (`~/.u2net` for a local install). It needs about 8 GB of free GPU memory and
takes about a minute for 100 photos. With 7 to 8 GB free, `process` says so and takes the smaller
`birefnet-general-lite` (224 MB), whose masks are a bit worse. With less free, or without a GPU, it masks on the
CPU with the older `u2net` (176 MB, 2 GB of RAM, under a second a photo). Its masks are clearly worse and often
drop a figure's base, so check them in `prep.html`. BiRefNet never runs on the CPU here: it takes 11 to 14 GB
of RAM.

The models also drop a base or stand now and then, BiRefNet included. Where the photo's backdrop is clipped white
all round (a light box or a turntable set), `process` adds the dropped pieces back and says how many masks it
changed. On any other backdrop the masks stay as the model made them.

**Resolution.** The presets train on every pixel, and you should give them the full resolution. On a rendered figure
about 885 pixels tall in the photos, half the resolution merged small eyelets and a buckle that the full resolution
kept. How much it costs depends on the length of the run. The table shows the error of the surface direction in
degrees, lower is better; differences below 0.3 are noise:

| Steps | tarian, full / half | warrior-horseback, full / half |
|-------|---------------------|--------------------------------|
| 2.5k | 14.8 / 14.8 | 9.8 / 9.7 |
| 5k (`preview`) | 12.9 / 13.1 | 8.4 / 8.4 |
| 10k (`object`) | 11.6 / 12.2 | 7.1 / 7.5 |
| 30k | 10.4 / 11.4 | 6.1 / 6.7 |

Smaller photos save memory but no time, since the steps and rays set that. Photos of twice the resolution lowered the
error by another 1.6 at 30k steps (one figure, one run). Enlarging photos with an AI upscaler (SwinIR) made no
visible difference, and Lanczos made half-size photos worse. A video upscaler over the photos in turntable order lowered
the error of half-size photos by 0.3 to 0.6 at 30k steps (two figures, three runs) and by nothing at 10k
([`process --enlarge`](options.md#enlarging-small-photos)). `miniature-best` puts the two together. A finer hash grid
alone gained nothing at 30k steps, and extracting the mesh at 2048³ instead of 1024³ only added noise.

## Objects

**Why `object`.** The object presets train `neus-grid`, NeuS on a hash grid, on crops around the mask
(`process --crop-factor auto`) with the photo's background rendered past the object's box. Against the same
model on masked photos, crop, background and dropped mask loss together gained (one seed, known camera frame):

| Figure | F@0.1, masked photos / `object` | F@0.05, masked photos / `object` |
|---|---|---|
| tarian | 0.854 / 0.886 | 0.747 / 0.821 |
| warrior-horseback | 0.863 / 0.917 | 0.637 / 0.807 |
| scanned knight | 0.967 / 0.977 | 0.795 / 0.918 |
| glossy plastic figure | 0.460 / 0.434 | 0.255 / 0.241 |

The knight's gain at 0.1 mm is within seed noise (a second seed scored 0.961), at 0.05 mm it stays (0.904). The glossy
figure got worse: the model also rebuilds the plinth it stands on, which the reference leaves out. The NeuS sampler also
leaves no inner shell in a steel thermos, where `neus-facto` builds one (chamfer 0.03 against 0.38 mm).

**Object against a plain backdrop.** Product photos on white can train into a mesh with walls around the object. On
photos of one miniature against white this happened in four of eight runs (8 to 36 photos), in two of four on the
photos and in two of four on masked photos (`train --pipeline.model.background masked`), so neither choice prevents it.
Where both worked, at 36 photos, they were close (LPIPS 0.158 on the photos, 0.147 on masked photos). Look at the mesh
before you use it. The walls appear when the background model turns transparent during training: the surface is then
the only thing left that can show the white backdrop. Since version 0.8 the background stays
opaque, and none of 11 shorter runs (4,000 steps, walls appear before that) on the same photos built walls. Few photos
stay risky: with 12 photos and one of four seeds, part of the figure was missing, both before and after the change.

**Steps.** The 5k steps of `preview` reached F@0.1 0.869 against 0.889 for `object` (10k) on tarian and 0.887 against
0.916 on warrior-horseback (two seeds at 5k, one at 10k). `object-best`
(20k) gained +0.017 / +0.031 over 10k on average and won in 4 of 4 runs (two figures, two seeds). Spending the
time on more rays per step instead (4,096 at 10k) gained less, +0.011 / +0.020. `train --steps N` sets any
other length and ends the learning-rate schedule with it. The annealing ends halfway, but never later than
step 5000: the 10k and 20k runs above all ended it there.

**Painted miniatures.** `miniature` sets `--pipeline.model.fg-mask-loss-mult 0.01`, which `object` leaves at 0. With the
photo itself as background nothing else penalises white in front of white: on two figures photographed against white it
formed a block under the base and filled a gap between cloak and saddle, and both were gone with the loss, with nothing
else lost (one run each, by eye). A loss of 0.1 had gouged two of the DTU test objects. It is not the default for every
masked object: on DTU scan 114 the shape got worse, 0.387 to 0.535 mm (one run each). The preset keeps 40,000 triangles:
at three times the photo's size 12,000 showed angular hair and helmets, and a 4096 texture showed nothing on 800 px
photos. That is a compromise for small files, not the most detail: against the unreduced mesh the relief (explained
below) falls from about 0.59 to 0.50 on tarian and from 0.66 to 0.57 on warrior-horseback. For close-ups or printing
add `export --target-num-faces 0`, which keeps every triangle.

**Fine relief.** F-scores barely move when eyelets, buckles or faces get lost, so we also compare the surface normals
of the unreduced mesh with the true ones in views kept out of the training. The table shows how well the relief matches
(correlation of the normals less their 4-pixel blur, 1 is perfect). Equal runs differ by up to 0.008 on tarian and
0.015 on warrior-horseback.

| Run | tarian | warrior-horseback |
|-----|--------|-------------------|
| `preview`, 5k steps | 0.551 | 0.631 |
| `object`, 10k steps | 0.605 | 0.711 |
| 10k steps, `--normal-prior moge3` | 0.635 | 0.733 |
| `object-best`, 20k steps | 0.643 | 0.749 |
| 20k steps, `--normal-prior moge3` | 0.658 | 0.756 |
| 50k steps | 0.660 | 0.760 |
| 100k steps | 0.677 | not run |

For the most detail, train longer: `train --preset object-best --steps 50000`. `object-best` with the MoGe-3 prior comes
close in less than half the steps, if its licence allows your use.

**Colour.** The object presets keep the fork's PBR colour head: base colour, roughness and metallic under a learned
light. It is the default because it gives those material maps, not for the shape, where the plain radiance head is often
as good or better. F@0.1 on six lit objects (10k steps, one seed):

| Object | PBR (default) | Radiance | Reflective |
|---|---|---|---|
| lego | 0.823 | 0.800 | 0.800 |
| ship | 0.775 | 0.916 | 0.799 |
| flight helmet | 0.778 | 0.780 | 0.539 |
| brass goblets | 0.559 | 0.614 | 0.384 |
| steel thermos, room light | 0.793 | 0.814 | 0.407 |
| glazed vase | 0.772 | 0.785 | 0.762 |

Repeated with the present presets and two seeds, F@0.05 rose most with radiance on the ship (0.65 to 0.78) and the
goblets (0.36 to 0.49), whose cups PBR closes with a lid, and a little on the vase and warrior-horseback; tarian, the
helmet and the thermos stayed within the seeds. The lego digger, run once, came out as a solid block. For an open or
reflective object that needs no material maps, `--pipeline.model.sdf-field.appearance radiance` is worth a try.

Radiance tied on tarian and the glossy plastic figure and gained +0.007 / +0.012 on warrior-horseback. On an unlit render
of the thermos F@0.1 tied too (0.981 and 0.980), but radiance built reflections into the surface: normal consistency fell
from 0.974 to 0.914 and the 90th-percentile accuracy error rose from 0.03 to 2.7 mm. The reflective head (a Ref-NeRF
split without geometry features in the specular part) lost badly on three of the six objects, and on tarian (-0.011 /
-0.026); its tie with PBR on the thermos holds for the unlit render only. It is not offered.

**Material maps (`asset-pbr`).** Every object preset exports base colour plus an ORM texture; `asset-pbr` adds the
ambient occlusion traced through the SDF. The PBR base colour beat the photo texture by 2.7 to 6.0 dB on five of seven
lit objects (it lost on a glazed vase and a chrome lighter). The traced occlusion tied on the figures and cost the
glossy plastic figure -0.007 / -0.005, which is why only `asset-pbr` turns it on. For matte or plastic objects, `export
--delight idarb` gives a better base colour (23.3 dB on the vase, 26.3 on a plastic thermos); skip it for dark or
mirror-like metal, where it scored below the trained PBR colour.

**Highlights (`glossy`).** `glossy` ignores pixels clipped at 0.98, which no colour head can match. On the glossy
plastic figure, the one capture with blown highlights, it tied (-0.001 / +0.001), and with two seeds it gained nothing
certain on the thermos and lost on the ship (F@0.05 0.54 against 0.65). It is a choice for objects whose highlights you
can see burn out, not a measured improvement.

**Normal prior.** `train --normal-prior moge3` predicts a normal map per frame and pulls the surface towards it
until step 5000 (halfway through shorter runs). Of all options this one helps most. On five scans of the DTU benchmark
(49 or 64 photos from the front, 10k steps) it lowered the mean distance to the laser scan from 1.20 to 0.67 mm.
`marigold`, whose licence allows commercial use, comes close on the two hardest scans:

| Scan | without | with `moge3` | with `marigold` |
|---|---|---|---|
| gold figure in the dark (110) | 3.03 | 0.93 and 1.00 | 0.96 and 0.97 |
| glazed snowmen (69) | 0.81, after a restart | 0.61 and 0.62 | 0.65 and 0.71 |
| shiny fruit (63) | 1.05 | 0.92 | 0.86 |
| pale Buddha (114) | 0.49 | 0.35 | not run |
| plaster birds (106) | 0.62 | 0.48 | not run |

Without it the gold figure comes out torn, with either seed, and the training warns at step 2000 that the surface forms
too slowly. The snowmen are still a fog at that step, so the training starts once more from the masks' visual hull, which
gave 0.81 mm (one run; 5.99 before mini-mesh did this). These runs are from before a soft surface restarted with
Marigold's normals by itself. `--pipeline.model.sdf-field.appearance radiance` improves the gold
figure (1.89 and 1.82), at the price of the material maps. NeuS reaches 0.81 on the same five scans, 2DGS 0.86 and
Neuralangelo 0.59.

On figures photographed all round, which work without it, it gained +0.011 / +0.014 on tarian, +0.015 / +0.026 on
warrior-horseback and +0.003 on the glossy plastic figure. Relief gained more than these scores suggest: it matched the
truth better on seven of eight rendered objects (one run each, two on tarian), most on a glazed vase (0.84 against
0.68), brass goblets (0.68 against 0.47) and a steel thermos (0.37 against 0.22). A model ship with thin rigging lost
surface instead. Of these figures, `metric3d` and `marigold` gained on warrior-horseback only. Each model downloads
about 5 GB of weights, and the weights carry their own licences: MoGe-3's are CC BY-NC-SA 4.0 (non-commercial use only),
Metric3D's code is BSD 2-Clause and its weights state no licence, and Marigold's are CreativeML Open RAIL++-M. So the
prior stays opt-in. A prior at constant weight lost badly (-0.024 / -0.060 and -0.088 / -0.180 for Marigold), since
every estimator is off by 36 to 44° inside deep recesses.

`marigold` isn't on by default for the same reason as `moge3`'s loss on the ship: it helps where training fails and can
hurt where it works. With version 0.9.0 it lost 0.017 (F-score at 0.1 mm, two seeds) on tarian and 0.097 on the model
ship, which grew loose sheets around it, gained 0.013 on warrior-horseback and 0.02 mm on the DTU scans 106 and 114, and
one phone capture of a painted figure collapsed into a block (one seed).

**Dense match points.** `train --dense-points roma` matches the training frames with RoMa v2, triangulates points on
the object and pulls the surface to them throughout the run (weight 0.1). Try it when the default mesh has recesses
or folds at the wrong depth. On warrior-horseback it gained +0.013 / +0.007 and +0.011 / -0.011 (seeds 42 and 7), on
tarian +0.004 / +0.008. Runs of the same settings differ by up to 0.003 at 0.1 mm and 0.02 at 0.05 mm, so only the
gain at 0.1 mm on warrior-horseback stands out. There the share of recessed surface more than 0.25 mm off fell from
25% to 21%. Plain, evenly painted areas are no reason to turn it on: the default surface was already more accurate
there than the points. `--normal-prior moge3` gained about the same on warrior-horseback (+0.015 / +0.026) and more
on tarian (+0.011 / +0.014), so try that first unless its non-commercial licence rules it out. The two have not been
tested together. The points take about 4 minutes for 80 frames and come
from weights under the DINOv3 License, which allows commercial use but bars military, nuclear, espionage and weapons
uses (see [Presets and options](options.md#dense-match-points)).

**What is fixed.** Some settings have no option because the alternatives lost: a learning rate of 0.01, an
eikonal weight of 0.1, no camera optimisation (refining SfM poses with SO3xR3 cost -0.18 to -0.25 at 0.1 mm
when the poses were exact), all hash-grid levels from the start (coarse-to-fine lost -0.011 to -0.037) and no
patch-warp loss.

## Export

Marching cubes at 1024³ scored within 0.0011 of 2048³, so that default holds.

**Number of triangles.** The export keeps all of them. Up to version 0.7 it reduced the mesh to 50,000, and an earlier
version of this page said that was enough, because F@0.1 mm hardly moved. As it turns out, that score does not notice the
loss: pictures of the two meshes side by side differ clearly in the face, the chain and the seams. We therefore measured
surface normals in held-out views of two rendered figures, tarian (32 mm) and warrior-horseback (55 mm), after cleanup
and without a normal map. "Relief" is the correlation of the fine relief with the true one (1 is perfect); two equal
runs differ by about 0.01.

| `--target-num-faces` | Relief | Normal error | F@0.05 mm | F@0.02 mm | Web copy, geometry only |
|---|---|---|---|---|---|
| 0, keep all (default) | 0.603 / 0.707 | 14.0° / 7.7° | 0.821 / 0.815 | 0.663 / 0.516 | 7.1 / 8.8 MB |
| 1,000,000 | 0.602 / 0.707 | 13.9° / 7.6° | 0.821 / 0.815 | 0.663 / 0.516 | 4.8 / 4.1 MB |
| 500,000 | 0.602 / 0.705 | 13.9° / 7.6° | 0.821 / 0.816 | 0.663 / 0.515 | 2.7 / 2.3 MB |
| 200,000 | 0.593 / 0.690 | 14.1° / 7.8° | 0.822 / 0.815 | 0.662 / 0.510 | 1.2 / 1.1 MB |
| 50,000 (old default) | 0.523 / 0.590 | 16.5° / 9.7° | 0.821 / 0.807 | 0.647 / 0.476 | 0.4 / 0.4 MB |

Each cell gives tarian / warrior-horseback, which have 1.66 and 2.67 million triangles before cleanup. Half a million
triangles score like the full mesh, so `--target-num-faces 500000` is a good choice when a program struggles with
millions; below 200,000 the loss becomes visible. Keeping all triangles made the export up to two and a half minutes
longer and left its peak GPU memory below 10 GB. The plain files grow as well: `mesh.clean.glb` to about 60 MB and
`mesh.obj` to about 300 MB on the larger figure.

**Normal map.** It gives a reduced mesh back much of the relief it lost. We measured it like the table above, but on
other runs of the two figures and in twelve views, so compare the columns with each other and not with the table:

| `--target-num-faces` | Relief without the map | with it | Normal error without the map | with it |
|---|---|---|---|---|
| 500,000 | 0.660 / 0.767 | 0.661 / 0.770 | 11.4° / 6.4° | 11.5° / 6.5° |
| 200,000 | 0.654 / 0.758 | 0.660 / 0.769 | 11.6° / 6.5° | 11.6° / 6.5° |
| 50,000 | 0.604 / 0.688 | 0.645 / 0.762 | 13.6° / 8.0° | 12.2° / 6.7° |
| 10,000 | 0.395 / 0.477 | 0.525 / 0.655 | 21.1° / 12.7° | 16.1° / 8.5° |

The map holds differences of the surface over 0.1% of the object's diagonal in both directions. With 0.4%, the default
up to version 0.7, it was blurrier than a mesh of 50,000 triangles and lowered tarian's relief to 0.589. A mesh whose
edges are on average shorter than two steps gets no map, because the mesh shows as much by itself; on these figures
that starts at about 400,000 to 500,000 triangles. The map also brings back the faults of the full mesh: on the smooth
thermos, small dimples return that the reduction to 50,000 had removed.

**Detail from the photos.** `export --photo-detail` puts the fine detail of the photos on the trained base colour: the
broad colour stays that of training, and what a photo shows finer than a few pixels is laid over it, mostly from the
photo that looks most squarely at each spot (`mesh.clean.photo.glb`). Eyes, links of mail and painted lines get sharper
close up; at the size of the whole figure the difference hardly shows. It needs sharp photos that fit their cameras, and
a glint in one photo can stay in the paint. It takes a few minutes on the processor and is off by default.

For a figure seen close up and on a table, one export gives both: a fine mesh with a large texture and the detail, and
a coarser copy of it with the same textures.

```bash
export --photo-detail --target-num-faces 100000 --num-pixels-per-side 4096 --lod 40000
```

**Levels of detail.** `export --lod 10000` writes a copy of the finished mesh with about 10,000 triangles
(`mesh.clean.lod10000.glb`); repeat it for more levels. Each copy is simplified from the finished mesh, so it shares its
textures and lies exactly on it, and costs seconds instead of another texture bake. Give the finest level with
`--target-num-faces`. On a rider and horse baked at 100,000 triangles, the 40,000 copy could not be told apart from it
and the 10,000 copy showed only slightly coarser outlines. The flat parts of a round base are kept as they are.

**The web copy.** `mesh.clean.web.glb` is made for web pages: 9.2 MB instead of 60 MB for the full warrior-horseback,
with every triangle. It moves vertices by less than 0.001 mm and the normal error by 0.01°. On a desktop with an
RTX 4070 the first picture appears 0.3 to 0.5 s after the download, and a frame takes 3 ms or less. We compared:

| Part | Choice | Alternatives |
|---|---|---|
| Geometry | Meshopt, 12.9 MB for 2.67M triangles, decoded in 0.06 s; on another mesh with 1.17M, 6.5 MB, 4.7 MB with gzip | Draco: 7.2 MB, decoded in 0.8 s; on the 1.17M mesh, 4.0 MB, 3.9 MB with gzip |
| Textures | AVIF at quality 60: LPIPS up by 0.0002 to 0.0006 | WebP 90: 0.4 MB larger; WebP 75: LPIPS up by 0.002 and faint blocks in shading; lossless WebP: no smaller than PNG; KTX2: about four times as large, a quarter of the GPU memory |

`export --no-web-copy` skips the file. `gltf-transform optimize`, the usual one-line recipe, simplifies by default and
left 0.56 of 1.73 million triangles; mini-mesh runs the compression steps without it.

`export --retopo instant` is off by default because it trades accuracy for quads. We remeshed two extracted meshes,
an armoured figure with a polearm (1.47M triangles) and a smooth thermos (2.78M), and measured the distance from
`mesh.ply` to each result, scaled so that the object is 32 mm long:

| Mesh | Triangles | Mean (mm) | 99th percentile (mm) | Largest (mm) |
|------|-----------|-----------|----------------------|--------------|
| `--target-num-faces 50000` | 50,000 | 0.004 | 0.015 to 0.016 | 0.04 to 0.05 |
| `--retopo-target 25000` | 49,000 | 0.009 to 0.011 | 0.073 | 0.27 to 0.41 |
| `--retopo-target 50000` (default) | 98,000 | 0.005 to 0.006 | 0.036 | 0.19 to 0.30 |
| `--retopo-target 200000` | 395,000 | 0.002 | 0.010 to 0.011 | 0.07 to 0.11 |

At the default target 0.5% of the surface moves by more than 0.05 mm, almost all of it along sharp edges and
creases, which come out rounded. The simplification moves nothing that far. With 200,000 quads the 99th
percentile drops below the simplification's, but the largest deviation is still about twice as large. Use
retopology when you want to sculpt, unwrap or rig the mesh, and leave it off for a print or a viewer. On the figure
96% of the faces are quads and the rest are triangles and pentagons. The result can have a few non-manifold edges,
and on the thermos it had 18 open ones. Remeshing takes 4 to 7 s.

We also tried QuadriFlow, the usual alternative. It was no more accurate on the figure, took ten times as long, and
ran out of memory at 6 GB on the thermos, so it is not included.

## Without masks

`unmasked` trains `neus-facto` with the radiance head for 20k steps, mini-mesh's default up to version 0.7. It
reconstructs the background as well.

The hash-grid NeuS with MoGe-3 normals gives a better shape. We compared them on two phone videos, a car wreck (118
training photos) and a frieze (61), with the part to rebuild placed by hand in the same way, one run each. The
distance is the median from the camera solve's points, which no run trained on, to the surface. Its unit is 1/1000 of
the radius of that part. PSNR and LPIPS are over whole held-out photos, background included:

| Run, 20k steps | Distance, car / frieze | PSNR, car / frieze | LPIPS, car / frieze |
|---|---|---|---|
| `neus-grid`, MoGe-3 normals | 4.3 / 5.2 | 16.7 / 28.6 | 0.62 / 0.32 |
| `unmasked` | 9.0 / 11.2 | 17.0 / 29.4 | 0.54 / 0.24 |
| `unmasked`, MoGe-3 normals | 5.6 / 7.4 | 16.9 / 29.2 | 0.51 / 0.22 |

`unmasked` alone tears holes into the ground and flattens the frieze's figures, although its PSNR is the highest. The
normals (`mono-normal-loss-mult` 0.064 until step 10k) repair most of that. No preset places the part to rebuild by
itself yet, so the better path still takes manual work ([#74](https://github.com/hummat/mini-mesh/issues/74)). PBR
colour never ran without masks.

## Splats and NeRF

`splat` trains `splatfacto-mcmc` for 30k steps. MCMC densification beat the default on both scenes tried
(LPIPS 0.184 against 0.197 and 0.036 against 0.037). 30k steps instead of 10k bought 0.105 LPIPS on a cluttered
scene, and 100k nothing more. Per-image appearance embeddings (Splatfacto-W) brought no gain. `splat-web` caps
the count at 500k Gaussians, trains antialiased and writes SOG next to the PLY: one 224k-Gaussian export took
55.6 MB as PLY and 2.6 MB as SOG. Antialiased splats render right only in viewers that compensate for it
(Spark, Brush, PlayCanvas with `antiAlias`). [evaluation.md](evaluation.md) explains why image metrics
undersell splat differences.

On two outdoor phone videos the cap decides how sharp the picture is, so it went from 250k to 500k. Photos kept out of the
training, scored on the exported SOG without an alignment (30k steps, one seed, PSNR / LPIPS and file size):

| Capture | 250k | 500k | 1M |
|---|---|---|---|
| car wreck at a roadside, 6 photos | 18.2 / 0.380, 5.9 MB | 17.9 / 0.333, 9.2 MB | 17.8 / 0.298, 15.7 MB |
| seaplane and its surroundings, 16 photos | 19.7 / 0.298, 4.7 MB | 19.9 / 0.264, 8.3 MB | 19.7 / 0.234, 14.5 MB |

For a large place, raise it with `train --preset splat-web --pipeline.model.max-gs-num 1000000`.

A room or a single thing needs fewer: at the earlier cap of 250k, `splat-web` gave up little there. Photos kept out of
the training, 30k steps on an RTX 3090, PSNR / LPIPS after a small alignment, without a colour fit (the
[benchmark](benchmark.md)'s scores; the warp and NeRF tables below also fit the colour, so compare within one table
only). The files are about 240 MB against 5 to 6 MB:

| Capture | `splat` | `splat-web` |
|---|---|---|
| wall telephone, seed 42 | 27.9 / 0.118 | 29.2 / 0.117 |
| wall telephone, seed 7 | 27.0 / 0.120 | 29.5 / 0.116 |
| gramophone and sofa | 17.4 / 0.335 | 18.0 / 0.336 |
| fire engine | 19.2 / 0.274 | 19.1 / 0.321 |

These scores show the splat as training holds it. The exported files score almost the same PSNR (at most 0.06 dB less)
and a slightly worse LPIPS: `splat.ply` of `splat` 0.132, 0.338 and 0.280 on the three captures (seed 42), the small
`splat.sog` of `splat-web` 0.135, 0.343 and 0.328.

Take `splat` for the sharpest picture of a large scene, and `splat-web` when size or training time matters.

**Warp per photo.** `splat` and `splat-web` learn a small smooth distortion for each photo
(`--pipeline.model.use-calibration-warp`). It absorbs what one camera model cannot express: rolling shutter,
stabilisation, lens residue. Weave and patterns that were smeared come back. On phone photos kept out of the training
(30k steps, one seed each), LPIPS / PSNR after a small alignment and a colour fit:

| Capture | without | with |
|---|---|---|
| wall telephone | 0.123 / 28.7 | 0.115 / 28.8 |
| gramophone and sofa | 0.369 / 17.5 | 0.316 / 18.4 |
| fire engine | 0.312 / 18.8 | 0.270 / 19.6 |

On photos from an interchangeable-lens camera it changed nothing (LPIPS after a colour fit 0.222 and 0.225 against 0.223
and 0.224, two seeds), and with exact cameras (a synthetic room) it cost 0.2 dB. It does not help where nobody filmed:
fog away from the path varies from seed to seed. The PLY needs nothing extra, and evaluation images and the live view
leave the distortion out. `train --resume` keeps the setting the run was started with, so a splat trained without the warp
goes on without it.

**Video whose brightness changes.** `--pipeline.model.use-ppisp True` ([PPISP](https://arxiv.org/abs/2601.18336)) learns
each photo's exposure and white balance and the camera's vignetting and response curve; the splat shows the average.
Near the filmed path it changed little on two drifting clips (LPIPS 0.084 to 0.082 and 0.203 to 0.215, two seeds each),
and with constant light it cost nothing. Away from it, white veils became rarer: 0 and 9 of 168 views on one clip, 13
and 49 without. It stays off by default: it takes about a quarter longer to train and about 0.5 GB of GPU memory per
megapixel of photo. It assumes one camera for all photos. It does not remove glare that is in the photos: on a car
filmed against the sun the haze stayed (LPIPS 0.306 to 0.296 on 6 photos, one seed). nerfstudio's older
`use-bilateral-grid` thins veils as well but costs 0.5 to 1.7 dB, so prefer PPISP; the two cannot be combined.

Haze varies a lot from seed to seed, so compare more than one run. We measured `splat` only, not the cap of
`splat-web`. Starting from a dense PatchMatch cloud instead of the SfM points made an indoor scene worse (-1.3 dB, more
haze). 200,000 extra points from the RoMa matcher made one scene worse with both seeds and changed nothing on another.
Growing to a million splats and keeping the 250,000 that matter most helped one of three scenes and hurt the others away
from the path, so `splat-web` caps the count from the start.

**NeRF.** For the best picture take `splat`: where the two were compared, it rendered the held-out photos better than
`nerfacto` every time. `nerf` is there if you want a neural radiance field: it trains `nerfacto` for 30k steps, on the
teapot about four times faster than `splat` (683 against 2774 s on an RTX 4070, in about 2.2 GB). On a filmed
office (18 photos, 30k steps) PSNR / LPIPS were 16.7 / 0.46 for `splat` against 16.1 / 0.58. On three phone captures,
LPIPS / PSNR after a small alignment and a colour fit:

| Capture | `splat`, 30k | `nerfacto`, camera refinement off |
|---|---|---|
| gramophone and sofa | 0.316 / 18.4 | 0.498 / 16.0 (30k steps) |
| fire engine | 0.270 / 19.6 | 0.499 / 18.2 (30k steps) |
| teapot, filmed all round | 0.110 / 34.6 (46 min) | 0.167 / 27.9 (30k steps, 11 min) |

Larger NeRFs did not earn a place in the preset. On the same three captures (30k steps, one seed, a rented RTX 3090),
against `nerf`: a hash table of 2^21 with `--pipeline.model.max-res 4096` tied (LPIPS 0.52, 0.47 and 0.16) and
`nerfacto-big` scored lower PSNR on all three, with 11.7 GB of GPU memory. [Zip-NeRF](https://arxiv.org/abs/2304.06706)
was the best NeRF: LPIPS 0.49, 0.45 and 0.12, and on the teapot 32.8 dB against 27.9, with less white fog in the room.
It was clearly ahead on the teapot only, took 53 minutes and 10.5 GB without reaching its 25k steps, and
[zipnerf-pytorch](https://github.com/SuLvXiangXin/zipnerf-pytorch) needs a CUDA extension compiled for your card and
patches for our nerfstudio fork, so mini-mesh doesn't ship it. `splat` still beat it on all three.

The export of `nerf` is `camera_path.mp4`, 10 s along the photos in the order of their file names, at most 1280 pixels
on the longer side. A NeRF has no file to turn in a 3D view. `export --method poisson` adds a mesh (nerfacto's came out
as shards on a room), `--method pointcloud` coloured points.

The preset runs `nerfacto` as our fork ships it, which leaves the camera poses alone.
Nerfstudio refines them while it trains, and COLMAP's were better: on the gramophone capture (10k steps, two seeds) LPIPS,
without alignment or colour fit, was 0.53 and 0.52 without the refinement against 0.66 and 0.60 with it, with less white
fog and a smaller ghost copy of the gramophone. On the fire engine and on a teapot filmed all round (30k steps, one seed)
the two roughly tie once renders are aligned to the photos. `--pipeline.model.camera-optimizer.mode SO3xR3` turns the
refinement back on.

## Changing a preset

Train arguments after `--preset` go to the trainer and win over the preset's, for example
`train --preset object --pipeline.datamanager.train-num-rays-per-batch 1024` on a small GPU. For a lasting
change, copy a preset from `config/` and pass its path: `train --preset ./my-preset.sh`. The header of
`config/object.sh` describes the variables. `train --model NAME` trains a method with its own settings and no
preset; nothing on this page applies to such a run.
