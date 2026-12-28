# Reconstruction and generation

mini-mesh reconstructs a miniature from about 80 photos with NeuS, which takes about 37 minutes per
figure on an RTX 4070. Image-to-3D generators built on TRELLIS.2 return a complete textured mesh
from 4 to 16 photos in 2 to 4 minutes once the model is loaded, and they fill in what no photo shows
(under the base, inside a cloak, between the legs), where NeuS can only close the surface with a
smooth cap. Where the photos do show the surface, a generator invents detail instead of measuring
it. This document collects what we have measured on combining the two, what the literature offers,
and what the experiments of December 2026 showed. Status: 2026-12-17.

The two can be combined in either direction. A generator can take a partial reconstruction as
condition or constraint, so that it fills the gaps and keeps what was measured. Or the
reconstruction can use generative models as priors: monocular normals and depth as losses, or a
diffusion model that repairs renders, which then go back into the optimisation. The numbers below
suggest that each direction suits a different capture budget.

> Superseded on 2026-12-21 by [choosing_settings.md](choosing_settings.md) for which settings to use. This report
> keeps the experiments as they ran. PBR mode is now the colour head of the object presets (`train --preset
> object`, with traced occlusion in `asset-pbr`).

## What to use when

These recommendations sum up the [December 2026 experiments](#the-december-2026-experiments).
F@0.25 seen is the F-score at 0.25 mm on the part of the true surface the training cameras see.
Pixal3D and Tripo are not part of mini-mesh, but `scripts/create.py` can install and run the first and order models from
the second ([create.md](create.md)).

| capture | use | measured |
|---|---|---|
| full orbit of a matte, painted or textured object | NeuS | F@0.25 seen 0.99 to 1.00 against 0.74 for Pixal3D on the knight scan, 0.55 against 0.42 on the binoculars; glossy plastic figure ties (0.81, 0.80) |
| glossy or mirror-like surfaces | Pixal3D | chrome lighter 0.94 against 0.73, glazed vase 1.00 against 0.80, brass goblets 0.87 against 0.73 |
| one side only | NeuS for the seen side, Pixal3D for a closed object | binoculars, 16 views on a 120° arc: seen side 0.51 against 0.44, whole-object Chamfer 1.22 against 0.85 mm |
| a result within minutes | Pixal3D | 2.5 to 5 minutes plus about 2 to load the model, against 37 to 67 for NeuS |
| masks a few pixels off | neither; fix the masks | masks 14 px too small or too large drop NeuS on the vase from 0.80 to 0.49 and 0.62, Pixal3D from 1.00 to 0.83 and 0.76 |
| poses from mini-mesh's own SfM | NeuS; check the poses first if the object's pattern repeats around its axis ([folded cameras](troubleshooting.md#all-frames-register-but-the-cameras-stack-up-on-one-side)) | Chamfer on the knight scan 0.27 mm with SfM poses against 0.26 with the true ones; on the glazed vase 1.09 against 0.37 mm |
| more fine detail from NeuS on masked data | `train --normal-prior moge3` | F@0.1 mm +0.011 and +0.015 on two sculpts, +0.003 on a glossy real capture (item 5) |
| recesses at the wrong depth in a NeuS mesh | `train --dense-points roma` | F@0.1 mm +0.013 and +0.011 on warrior-horseback (two seeds), +0.004 on tarian, within noise; no gain shown at 0.05 mm |

On 2026-12-22 one person also judged three painted miniatures blind, turning both models side by side. The
`object` preset had about 110 video frames, Pixal3D had 8 or 16 of them, and Tripo H3.5 had 4. Close up, NeuS looked better
in 6 of 11 pairs and the generator in 3, and NeuS was "still this figure" in 9 of 11. At the size of a
figure in a game, most answers were "same" (15 of 22). Generators therefore do not replace the scan. With only a
handful of photos and a small figure on screen they are a reasonable choice.

A day later the same person judged 19 pairs from studio turntable photos of three other figures, each model against the
`object` preset on 36 photos (800 px):

| against the scan, close up | looks better | still this figure |
|---|---|---|
| Tripo H3.5, 4 photos | Tripo 3 of 3 | Tripo 3 of 3 |
| Rodin 2.5 | scan 2 of 3 | scan 3 of 3 |
| Pixal3D, 8 photos | scan 3 of 3 | scan 3 of 3 |
| Pixal3D, the same 8 photos, its colour tied to them | scan 3 of 3 | scan 3 of 3 |
| Pixal3D, the same, its shape also tied to the scan | scan 2 of 3 | scan 2 of 3 |
| Pixal3D from views drawn by four image models (one figure) | scan 4 of 4 | scan 4 of 4 |

On photos held back from all of them the scan was closest every time, also against Tripo (LPIPS 0.147 against 0.207, 0.185
against 0.215 and 0.173 against 0.209). The scans are darker and leave gaps where the photos see nothing, such as under a
coat; Tripo closes them and lights the figure evenly. At game size Tripo and the scan were mostly "same" (5 of 6 answers).

For materials, the numbers are base-colour PSNR on the seven lit synthetic objects, after one
brightness scale per run, since no method can know how bright the light was.

| need | use | measured |
|---|---|---|
| base colour of matte, painted or plastic surfaces | the IDArb bake (`--delight idarb`) | vase 23.3 dB on the NeuS mesh, against 17.0 for Pixal3D's texture and 10.8 for PBR mode; plastic thermos 26.3 against 19.3 for Pixal3D's texture |
| base colour of dark or mirror-like metal | PBR mode or Pixal3D's texture; skip IDArb | IDArb takes the binoculars from 25.3 to 20.3 dB, the lighter from 19.4 to 15.8 and the brass from 16.5 to 15.8; PBR mode reaches 16.8 on the brass |
| material maps without an extra model | PBR mode (the object presets) | base colour 2.7 to 6.0 dB above mini-mesh's photo texture on five of seven objects, lower on the vase and the lighter; adds roughness and metallic maps |
| metallic | no reliable source | Pixal3D calls the binoculars and the Bunsen burner metal; NeuS and IDArb under-call the steel thermos |

Relit under two environments no run trained on, the IDArb bakes lead on the vase and the plastic
thermos, PBR mode on the binoculars, brass, Bunsen burner and steel thermos, and Pixal3D on the
lighter. IDArb's roughness also beats PBR mode's on six of the seven objects (mean error 0.08
against 0.32 on the brass), but the addon bakes only the base colour.

## What the benchmark shows

All numbers come from the synthetic tier of [benchmark.md](benchmark.md): ten scanned miniatures
rendered from known cameras, one run per method and scene, averaged over the ten scenes. With a
single run each, differences of a few hundredths mean little. Times are wall clock on one RTX 4070
(12 GB). mini-mesh's time covers its pipeline run with the given poses; the generators' times leave
out loading the models, about 2 minutes for Pixal3D and 3 for ReconViaGen, which a batch of figures
pays once.

| method | views | poses | IoU | PSNR | F@0.1 | F@0.25 | F@0.1 vis | F@0.25 vis | NC | CD mm | min |
|---|---|---|---|---|---|---|---|---|---|---|---|
| mini-mesh (neus-facto) | 84 | given | 0.983 | 33.24 | 0.790 | 0.834 | 0.925 | 0.967 | 0.921 | 0.313 | 36.7 |
| Pixal3D | 16 | given | 0.958 | 17.66 | 0.395 | 0.686 | 0.421 | 0.727 | 0.822 | 0.267 | 3.0 |
| Pixal3D | 8 | given | 0.953 | 17.29 | 0.369 | 0.659 | 0.386 | 0.695 | 0.811 | 0.287 | 2.4 |
| Pixal3D | 4 | given | 0.936 | 16.79 | 0.319 | 0.586 | 0.343 | 0.631 | 0.790 | 0.383 | 2.3 |
| ReconViaGen | 8 | estimated | 0.823 | 14.66 | 0.157 | 0.340 | 0.161 | 0.350 | 0.737 | 0.662 | 7.2 |

Both generators read the view subsets of `input/views.json`. [Pixal3D](https://arxiv.org/abs/2605.10922)
ran its multi-view inference (`inference_mv.py`) at 1024 resolution with the benchmark cameras,
converted to the framing of its training renders: the object's bounding box, taken from the visual
hull of the subset's masks, is scaled to a longest side of 1 and centred at the origin, and every
camera is turned to look at the origin. [ReconViaGen](https://arxiv.org/abs/2510.23306) ran its
1024 cascade and estimates its own poses.

On the surfaces a camera sees, Pixal3D reaches 0.39 at F@0.1 with 8 views and 0.42 with 16, against
mini-mesh's 0.93, and at 0.25 mm the gap is still 0.73 against 0.97. Chamfer points the other way
(0.267 to 0.287 against 0.313 mm), because NeuS closes the figure with a cap under the base that no camera
checks. The visible scores drop that cap, so they are the ones to read here. PSNR mixes two
effects: the generators paint their own texture, and TRELLIS.2 aims for a de-lit base colour while
the ground truth keeps the lighting baked into the scan. It says little about geometry.

More views help Pixal3D. F@0.1 vis rises from 0.343 at 4 views to 0.386 at 8 and 0.421 at 16, and
each of the ten scenes improves from 8 to 16 views, by 0.013 to 0.095. A run takes 3.0 instead of
2.4 minutes. Sixteen views only fit in 12 GB after moving the DINOv3 image encoder to the CPU and
freeing the high-resolution feature map once it has been projected.

ReconViaGen trails Pixal3D at F@0.1 vis on every scene. Its alignment residual is also larger (0.41
against 0.17 mm on average), which fits a method that estimates its own poses from 8 views, although
we have not separated pose error from shape error.

### Commercial generators

On the knight scan, with the same four views (front, left, back, right) sent through fal.ai:

| method | views | F@0.1 vis | F@0.25 vis | NC | CD mm | PSNR | min |
|---|---|---|---|---|---|---|---|
| Tripo H3.5 | 4 | 0.564 | 0.930 | 0.848 | 0.325 | 21.30 | 5.8 |
| Meshy 7.5 | 4 | 0.305 | 0.670 | 0.806 | 0.444 | 17.62 | 6.6 |
| Hunyuan 3.6 | 4 | 0.209 | 0.484 | 0.745 | 0.501 | 16.67 | 7.2 |
| Pixal3D | 4 | 0.372 | 0.707 | 0.788 | 0.503 | 16.61 | 1.8 |
| Pixal3D | 8 | 0.445 | 0.757 | 0.803 | 0.416 | 17.51 | 2.7 |
| mini-mesh | 84 | 0.976 | 0.988 | 0.901 | 0.263 | 35.37 | 38.0 |

Tripo with four images beats Pixal3D with eight on this scene and comes within 0.06 of mini-mesh at
0.25 mm, while at 0.1 mm it reaches 0.56 against 0.98. Meshy and Hunyuan trail Tripo on every
metric, so only Tripo ran on two more scenes. F@0.1 vis per scene:

| scene | Tripo H3.5, 4 views | Pixal3D, 4 | Pixal3D, 8 | Pixal3D, 16 | mini-mesh, 84 |
|---|---|---|---|---|---|
| knight scan | 0.564 | 0.372 | 0.445 | | 0.976 |
| infantry scan | 0.607 | 0.418 | 0.489 | 0.504 | 0.964 |
| centaur scan | 0.326 | 0.279 | 0.356 | 0.401 | 0.922 |

At four views each, Tripo leads Pixal3D on all three scenes (0.50 against 0.36 on average). On the
centaur it falls behind Pixal3D with 8 or 16 views, and its silhouette IoU (0.897) is below
Pixal3D's at 8 views (0.925), so the lead depends on the figure. The API times (5.8 to 6.8 minutes)
include queueing. mini-mesh stays free and runs locally, so these services are reference points,
not candidates for the pipeline.

The PBR maps disagree with each other. On the knight scan Meshy's metallic map stays near zero (99th
percentile 0.02), while Hunyuan's reaches 0.67 at the 99th percentile. The benchmark has no material
ground truth, so we cannot say which is closer; that needs captures under known, varied lighting.

### Real scenes

Figure A, a photographed miniature, has no ground-truth geometry and scores only held-out photos. Silhouette IoU is 0.938 for
mini-mesh, 0.934 for Pixal3D at 8 views and 0.939 at 16, and 0.797 for ReconViaGen. PSNR on real
photos penalises de-lit textures (see [benchmark.md](benchmark.md#metrics)), so it does not rank
the methods here.

Six other real captures have a reference mesh, registered to the photos as described in
[benchmark.md](benchmark.md#real) and scaled to a height of 32 mm, so that the thresholds mean the
same as for a miniature. The registered reference sits 0.11 to 0.42 mm from the SfM points (median,
column "ref"), which limits every F-score at 0.1 mm. mini-mesh trained on all frames of each
capture, Pixal3D on 16 of them; its minutes leave out loading the models, as above:

| scene | ref mm | frames | F@0.1 vis mini-mesh | F@0.1 vis Pixal3D | F@0.25 vis mini-mesh | F@0.25 vis Pixal3D | min mini-mesh | min Pixal3D |
|---|---|---|---|---|---|---|---|---|
| mokka | 0.20 | 77 | 0.252 | 0.495 | 0.521 | 0.766 | 40.1 | 6.1 |
| coffee_machine | 0.42 | 112 | 0.203 | 0.289 | 0.439 | 0.551 | 38.0 | 7.0 |
| small plastic robot | 0.27 | 149 | 0.166 | 0.224 | 0.366 | 0.428 | 36.9 | 2.9 |
| glossy plastic figure | 0.11 | 214 | 0.445 | 0.479 | 0.786 | 0.790 | 36.9 | 2.4 |
| group of plastic figures | 0.27 | 147 | 0.233 | 0.213 | 0.494 | 0.429 | 37.4 | 2.4 |
| plastic typewriter model | 0.42 | 178 | 0.171 | 0.154 | 0.377 | 0.294 | 36.5 | 3.1 |

Contrary to the synthetic tier, Pixal3D leads on three of the six scenes at both thresholds, draws level with mini-mesh
on the glossy plastic figure at 0.25 mm, and trails on the group of plastic figures and the plastic typewriter model.
Most real objects are glossy, while the synthetic figures are matte scans rendered without lighting. The widest gap is
on mokka, the glossiest object, where 32% of mini-mesh's samples have a normal off by more than 30 degrees, against 11%
of Pixal3D's. Pixal3D's coffee_machine mesh skips the remesh step of the export, which ran out of memory at 1024
resolution.

The scorer places each mesh by ICP against the SfM points. On mokka that placement ends up 6 px off
at the held-out cameras, with the scale 2.7% small, so its numbers understate every method there:
at the exact pose of the NeuS run, F@0.25 vis is 0.708 for mini-mesh and 0.778 for Pixal3D.

### Changes to mini-mesh's NeuS run

Texture colour now comes from the training cameras. The export used to bake each texel by querying
the colour field from the direction of the surface normal, a direction no camera may have seen; on
mokka that turned a third of the surface black. Taking the colour from the three training cameras
that face the texel most directly raises mokka's held-out PSNR from 8.7 to 17.5 dB and lowers LPIPS
from 0.39 to 0.19, while on the five other real scenes PSNR changes by -0.05 to +0.22 dB. mini-mesh
exports this way since version 0.10.0 of its sdfstudio fork.

On the knight scan, with 2,048 rays per batch and 20,000 steps, Neuralangelo's numerical gradients
lower the share of normals off by more than 30 degrees from 0.191 to 0.148 at about the same F@0.1
vis (0.975 against 0.968), while the run takes 45 instead of 30 minutes. Its coarse-to-fine
schedule on top drops F@0.1 vis to 0.883, which we attribute to the finest hash level opening only
after 15,000 of the 20,000 steps; a curvature loss on top of both changes nothing we can measure.
Halving the batch from mini-mesh's 4,096 rays to 2,048 alone takes the run from 38.0 to 29.7
minutes, with F@0.1 vis 0.968 against 0.976 and F@0.25 vis 0.987 against 0.988.

Ref-NeRF's split of the colour into a diffuse and a specular part (`core-rough`) improves the
geometry of the glossy mokka (Chamfer 0.96 to 0.73 mm, normals off by more than 30 degrees 0.32 to
0.25) and leaves the glossy plastic figure and the knight scan about where they were. Its base colour comes out too dark
on every scene, with figure A's held-out PSNR falling from 15.8 to 9.9 dB, which we attribute to the
specular branch: it also receives the geometry features and takes over the colour. With those
features removed from the specular branch (`core-rough-nogeo`), figure A's base colour scores 15.8
dB against 16.0 for the camera bake, while the glossy plastic figure's stays 2.0 dB below the baseline's.

With version 0.11.0 of its sdfstudio fork, mini-mesh adds what the experiments below support.
Masked runs apply the foreground-mask loss to the object's opacity alone and keep the background
model and mixed precision (item 3 and [Beyond the plan](#beyond-the-plan)). PBR mode
trains neus-facto with a metallic-roughness colour model and occlusion and exports base colour,
roughness and metallic (item 6). SDF exports bake the normal map from finite differences, drop
small components the masks do not support and cut the mesh at the table plane (item 7), and
`--delight idarb` bakes IDArb's base colour, roughness and metallic onto the mesh (item 6).

## Two probes

### The shape VAE keeps a miniature intact

Pinning a generator to a reconstruction means encoding the reconstruction into the generator's
latent space, so the encoder must not lose what we measured. We encoded and decoded two free 28 mm
Two free sculpts by MZ4250 (27.8 and 39.2 mm, one with thin spikes) with the TRELLIS.2 shape
VAE, without sampling. At 1024 resolution a voxel is 27 to 38 µm, the 99th percentile of the
surface distance is 0.16 to 0.18 voxels in both directions, and no point is more than 1.1 voxels
(0.04 mm) off. The thin spikes of the second survive. At 512 resolution the 99th percentile
grows to 0.43 to 0.55 of the same voxels, with at most 2. A round trip takes 25 to 50 s and at most
7.1 GiB of VRAM. Both sculpts are low-poly (43k and 214k faces), so this bounds thin parts and
edges, not fine sculpted texture. As far as these two figures show, the accuracy we lose comes from
generation.

### Feed-forward depth and poses

Feed-forward models could replace SfM and supply the partial geometry within seconds. We ran Depth
Anything 3 (Large) on figure A, 37 views at 504 px, and compared it with the COLMAP points inside
the masks. Its cameras are within 1.3° of COLMAP's (median rotation error), computed in about 3 s.
Fusing its depth maps into a TSDF with the COLMAP cameras puts the median SfM point 0.46 cells from
the surface, where a cell is 1/64 of the figure's longest side (about 0.6 mm for a 40 mm figure);
with DA3's own cameras the median is 1.35 cells. The sword, about 2 px wide at 504 px, is missing
from every fused mesh, so depth cannot mark free space around thin parts. The silhouettes can:
carving the fused cloud with the visual hull of half the views drops the share of occupied cells
outside the other half's hull from 32% to 1.8%.

## What others have done

### Generators conditioned on reconstruction

Most recent work conditions [TRELLIS](https://arxiv.org/abs/2412.01506) or
[TRELLIS.2](https://arxiv.org/abs/2512.14692) on some form of reconstruction. ReconViaGen feeds the
features of a fine-tuned VGGT into TRELLIS and corrects the denoising by rendering against the
input views. Pixal3D generates in the input camera's frame and back-projects image features into
the voxel grid, so each voxel reads the pixels it projects to; we attribute its lead over
ReconViaGen in our runs to that. [RecGen3D](https://arxiv.org/abs/2604.01479) and
[Mix3R](https://arxiv.org/abs/2605.03359) train reconstruction and generation together: RecGen3D
repurposes a branch of the reconstruction model to place its output in the generator's canonical
space, and Mix3R mixes π³ and TRELLIS transformers to predict voxels, point maps and poses jointly.
[CUPID](https://arxiv.org/abs/2510.20776) estimates the pose from generated 2D-3D correspondences
and then conditions on pixel-aligned features. [GenIA](https://arxiv.org/abs/2610.12388) grounds
SAM 3D in the observations at test time, without retraining, through visibility-biased attention
and rendering guidance.

Two papers from TUM move this to TRELLIS.2 at scene scale. [GenRecon](https://arxiv.org/abs/2605.23888)
lifts posed multi-view image features into the generator's voxel grid and tiles a room into
overlapping chunks. [GenComplete](https://arxiv.org/abs/2612.09978) completes scans with it and is
the closest published match to what we want for minis. Its stage 1 sees the scan surface plus, for
each 64³ cell, the fractions of occupied, free and unknown space; its stage 2 sees the scan encoded
by the frozen shape encoder. Both enter through LoRA and projections initialised to zero, with the
base weights frozen. For accurate laser scans a hard constraint follows stage 1: cells the scan saw
empty are removed, and every voxel the scanned surface crosses is added. Image features are read at
the eight octant centres of each voxel instead of only at its centre.

Their ablations bear on our plans. Switching off the learned scan conditions at inference while
keeping the hard constraint drops F@2cm from 89.8 to 64.8, so the constraint alone does not carry
the result (in a model trained with those conditions, which makes this weak evidence about a
training-free constraint on an unmodified generator). Without the free and unknown evidence the
score drops most in the regions the scan missed, and the octant features add 1.3 points. Where the
scan did see the surface, their generated surface is less accurate than methods that keep the
measurements (input-view depth error 0.39 against 0.23 cm for MapAnything fusion), the same pattern
as our visible F-scores.

[AnchorComplete](https://arxiv.org/abs/2611.03228) anchors TRELLIS.2 to partial point clouds; per
GenComplete's description, it starts the observed cells from latents of the input points, marked by
a visibility mask. [T3lescope](https://arxiv.org/abs/2610.03308) runs one fixed-resolution
generator coarse to fine: each finer level re-noises the geometry from the level above and denoises
it in smaller cells.

### Pinning without training

Inpainting in latent space keeps measured regions without training. [SDEdit](https://arxiv.org/abs/2108.01073)
noises an input and denoises it. [RePaint](https://arxiv.org/abs/2201.09865) replaces the known
region with a noised copy of the observation at every step. [VoxHammer](https://arxiv.org/abs/2508.19247)
does this in the TRELLIS latent: it inverts an asset, caches the latents and attention keys and
values along the trajectory, and swaps them in for the preserved region while denoising.
[DetailGen3D](https://arxiv.org/abs/2411.16820) instead trains a flow from coarse to detailed
shapes in the same kind of latent. For us the preserved region would be the voxels the cameras saw,
and the generator would fill the rest.

### Generative priors inside reconstruction

The other direction keeps the reconstruction in charge. With few views, diffusion models supply the
missing views or repair renders. [ReconFusion](https://arxiv.org/abs/2312.02981) and
[CAT3D](https://arxiv.org/abs/2405.10314) generate novel views to regularise or feed a NeRF,
[Difix3D+](https://arxiv.org/abs/2503.01774) cleans up renders with a single-step diffusion model
and distils them back into the 3D representation, and
[GaussianObject](https://arxiv.org/abs/2402.10259) reconstructs objects from four views with a
repair model for Gaussian splats. Difix3D scores its gains on a second capture of each scene along
a different path, following [Nerfbusters](https://arxiv.org/abs/2304.10532) (PSNR 17.66 to 18.14
for 3DGS after distillation), but it masks out the regions no training view saw, so these numbers
do not test the detail it invents there.

Our captures are dense, and their weak spots are dark or shiny paint and thin parts rather than
unseen regions. Monocular geometry priors used as losses target those:
[MonoSDF](https://arxiv.org/abs/2206.00665) adds monocular depth and normals to neural SDFs,
[DN-Splatter](https://arxiv.org/abs/2403.17822) does the same for splats, and
[StableNormal](https://arxiv.org/abs/2406.16864) predicts sharp normals without ensembling. Applied
with a uniform weight, such a prior also flattens detail the views did resolve:
[ND-SDF](https://arxiv.org/abs/2408.12598) reports this for its uniform baseline on indoor scenes
and learns where to ignore the prior. Without any prior, the largest step in
[Neuralangelo](https://arxiv.org/abs/2306.03092)'s ablation on DTU comes from numerical gradients
(Chamfer 0.88 mm with analytic gradients, 0.65 with numerical ones, 0.61 with coarse-to-fine levels
on top), and [HR-NeuS](https://arxiv.org/abs/2302.06793) regularises only the coarse levels of the
SDF, so that smoothing leaves fine detail alone. For speed, [NeuS2](https://arxiv.org/abs/2212.05231)
reaches 0.70 mm on DTU in 5 minutes.

Albedo and materials are the other thing the photos do not measure directly. A phone video under
room lighting bakes that lighting into the texture, and a viewer or game engine that relights the
figure needs it removed. Diffusion models now predict these maps per image:
[IDArb](https://arxiv.org/abs/2412.12083) predicts albedo, normals, metallic and roughness from any
number of views at once, with attention across views, [DiffusionRenderer](https://arxiv.org/abs/2501.18590)
estimates the same buffers from a video, and [Intrinsic Image Diffusion](https://arxiv.org/abs/2312.12274)
samples material explanations for a single image. The per-view predictions disagree, so they have to
be fused in 3D. [Intrinsic Image Fusion](https://arxiv.org/abs/2512.13157) fuses them into a
texture, [MatSpray](https://arxiv.org/abs/2512.18314) lifts them onto Gaussian splats with a learned
merger, and [MaterialFusion](https://arxiv.org/abs/2409.15273) and
[IntrinsicAnything](https://arxiv.org/abs/2404.11593) use diffusion priors to regularise inverse
rendering. [DANTE-W](https://arxiv.org/abs/2606.30677) fuses them into the texture of an existing
mesh; in its quantitative test, lifting DiffusionRenderer's predictions into the texture raises
diffuse-albedo PSNR from 23.4 to 25.7 dB, and its learned refinement adds another 0.3 dB. Painted
miniatures add a twist: the painter's highlights and shadows belong to the albedo, and a model
trained on real objects may remove them as shading. More views do not help there, because under one
fixed light the painted shading and the room's diffuse shading both stay in place as the camera
moves.

### Phone-video scenes

For scenes reconstructed as Gaussian splats from a phone video, the problems are moving people,
changing exposure, blur, and the views someone reaches by leaving the capture path in a viewer.
[SpotLessSplats](https://arxiv.org/abs/2406.20055) ignores distractors during training,
[WildGaussians](https://arxiv.org/abs/2407.08447) models changing appearance and transients, and
[Gaussian Splatting on the Move](https://arxiv.org/abs/2403.13327) compensates motion blur or
rolling shutter; from plain video its code corrects one of the two, and both together need the
exposure and readout times. Nerfbusters also penalises density outside every training camera's
frustum.

## Where this leaves us

A 30-second phone video gives a dense capture, and for a full orbit of a matte or painted figure
NeuS stays the method to use: on the synthetic tier no generator comes within 0.35 of its F@0.1 on
visible surfaces, and GenComplete reports the same loss on observed surfaces at room scale. Where
photometry fails, the generator comes out ahead: on glossy and mirror-like objects, on one-sided
captures and on the parts no camera saw, Pixal3D wins, in a few minutes instead of more than half
an hour. Pinning it to the NeuS surface without training does not combine the two strengths. The
pins hand over NeuS's errors along with its detail, and visibility cannot tell good surface from
bad (item 8).

Materials split along a different line. IDArb's per-view estimates, baked onto either mesh, give the
best base colour on every lit object except dark or mirror-like metal, and PBR mode gives roughness
and metallic maps without an extra model. None of the methods we tried gives a metallic map we
would trust.

None of the papers above tests painted figures, painted metal or objects 30 to 60 mm tall. The
miniatures have no material ground truth either, so whether a de-lit base colour keeps the
painter's highlights rests on the eye, next to the source photos.

## The December 2026 experiments

The plan of 2026-12-11 listed 13 items. Items 1 to 3 and 5 to 8 ran, together with the lit
synthetic scenes from "Later" and a few tests the results called for; items 4 and 9 to 13 did not
run and moved to [Later](#later). The lit scenes are seven Poly Haven objects (a glazed ceramic
vase, brass goblets, a steel thermos, a plastic thermos, a Bunsen burner, binoculars and a chrome
lighter) rendered under an indoor environment map. The benchmark scores their base colour against
the asset's after one brightness scale per run, roughness and metallic by mean absolute error, and
renders each result under two environments no run trained on. Two seeds of NeuS on the glossy plastic figure differ by
0.003 F@0.25 vis, two of Pixal3D by 0.007 to 0.019, and two NeuS runs on the vase by 0.05, which
bounds what one run per variant can show.

### Diagnostics

1. Field or bake. At the exact pose, figure A's trained field renders the held-out views at 19.5 dB
   masked PSNR and its camera bake at 16.3 dB, while both are about as sharp (mean gradient 0.48
   and 0.54 of the photo's). The blur sits in the field, and part of the gap is view-dependent light
   that one texture cannot hold. A bake that averages every photo seeing a texel, weighted by
   cos⁴ and in linear light, reaches 17.3 dB on figure A and 23.3 on mokka (camera bake 16.3 and
   22.6). The same test showed that the scorer's ICP placement had cost mokka's bake 5 dB (see
   [Real scenes](#real-scenes)).
2. Monocular normals against the reference mesh. Median angular error, NeuS / DSINE / Marigold / StableNormal: mokka
   14.2 / 11.1 / 13.4 / 11.4, coffee_machine 10.4 / 16.5 / 11.6 / 11.4, the glossy plastic figure 23.7 / 23.8 / 24.0 /
   25.2, the group of plastic figures 28.2 / 22.1 / 20.5 / 19.3, the plastic typewriter model 14.8 / 13.1 / 10.8 / 11.7
   (the small plastic robot's reference is too rough to score). The three models stay within a few degrees of each other
   and beat NeuS on three of five scenes, and where NeuS is off by more than 30° they are too on 52 to 76% of those
   pixels (mokka 17 to 25%). We counted that as a weak pass and took Marigold to item 5: it needs 3.7 GiB and 0.4 to 0.7
   s per crop, and its ensemble gives a confidence.

### Speed

3. A shorter NeuS run. The gate was a drop of at most 0.01 in F@0.1 vis. On the knight scan, 10,000
   steps with annealing over 5,000 score 0.957 against 0.975 and train in 1,535 instead of 2,277 s;
   with 2,048 rays per batch 0.953 in 982 s; annealing over 15,000 of the 20,000 steps 0.973.
   Held-out PSNR falls from 35.4 to 34.7 and 30.8 dB. None passes, so the default stays. On mokka
   the shorter runs improve the geometry (F@0.25 vis 0.708 to 0.753, 0.758 with 2,048 rays).

   Mixed precision on masked runs: masked runs dropped the background model, and without one a
   fork bug made the gradient scaler fail at step 0, probably why mini-mesh trained them in
   float32. The background model matters more than the precision. Without it, F@0.25 vis on the
   vase falls from 0.800 to 0.66 to 0.72 and on the lighter from 0.712 to 0.62 to 0.64, in either
   precision, and it stays within 0.015 on the other five lit objects. Masked runs now keep the
   background model under mixed precision. A float16 overflow in that model's colour head, which
   sent the glossy plastic figure runs to NaN after 3,700 to 6,300 steps, is gone with the background model in bfloat16,
   at the same 135 ms per step.

### Miniatures

4. Crops at the source resolution did not run. Item 1 pointed to them; a larger colour field ran
   first and showed that capacity does not limit the knight scan (a hash table of 2²¹ entries up to
   resolution 4096 with a four-layer colour head: 35.03 against 35.37 dB held-out PSNR, at 37% more
   time), and the round then moved to materials.
5. A monocular normal prior. Marigold weighted by its confidence, at a constant weight, helps the
   glossy real scan and costs the synthetic figure its detail: mokka's F@0.25 vis rises from 0.708
   to 0.803 (above Pixal3D's 0.778) and its accuracy error falls from 1.55 to 0.82 mm, while
   the knight scan falls from 0.987 to 0.935 and from 0.975 to 0.866 at 0.1 mm, and the glossy plastic figure from 0.786
   to 0.771. On the glossy plastic figure Marigold is off by a median 36° near the surface NeuS misses, at the same
   confidence as elsewhere, so the weight cannot filter it.

   A second round lowered the weight linearly to 0 by step 5000, so that the prior shapes the
   surface early and the photos alone refine it, and compared three estimators. The runs trained
   NeuS on a hash grid with PBR colour for 10,000 steps, on frames cropped to the object. F@0.1 /
   F@0.05 mm on the reference surface the training cameras see, change against the same recipe
   without a prior:

   | prior and weight | tarian | warrior-horseback | glossy plastic figure |
   |---|---|---|---|
   | MoGe-3 normals, Metric3D v2 confidence, 0.064 | +0.011 / +0.014 (seed 7: +0.015 / +0.019) | +0.015 / +0.026 | +0.003 / +0.003 |
   | Metric3D v2, 0.064 | -0.004 / -0.004 | +0.010 / +0.010 | |
   | Marigold, 0.05 | +0.000 / +0.000 | +0.010 / +0.015 | |
   | Marigold, 0.05, constant | -0.024 / -0.060 | -0.088 / -0.180 | |

   Controls at two seeds differ by 0.002 to 0.004 at 0.1 mm. On warrior-horseback MoGe-3 also
   raises normal consistency by 0.018 and lowers the 90th-percentile accuracy error from 0.283 to
   0.126 mm. At 20,000 steps its gain shrinks and holds: tarian +0.006 / +0.007 and +0.007 /
   +0.009, warrior-horseback +0.008 / +0.010 and +0.007 / +0.012, against controls at two seeds;
   Marigold gets -0.003 and +0.007 / +0.009 there. A weight that followed image texture lost as
   well. On the training frames MoGe-3's normals lie closest to the reference (median 17.2, 14.1
   and 21.6° on tarian, warrior-horseback and the glossy plastic figure, Marigold 23.2, 18.3 and 22.7), but inside
   tarian's deep recesses every estimator is off by 36 to 44°, which a constant weight presses
   into the surface. MoGe-3's and Metric3D's confidences average 0.78 of Marigold's, hence 0.064
   instead of 0.05. The decayed prior ships as `train --normal-prior` and stays off by default: the
   gain is small, each model downloads about 5 GB of weights, and MoGe-3's weights are licensed for
   non-commercial use only (see [licences.md](licences.md)).
6. Albedo and materials. Removing the export's factor of 2 on the Ref-NeRF diffuse colour darkens figure A's base colour
   from 15.8 to 14.0 dB, since the specular branch already holds the brightness, so the factor stays. Marigold-IID per
   frame gives a plausible albedo on mokka and the glossy plastic figure, but on the miniatures it removes the painted
   shading, turns figure A's cloak teal and calls plastic handles metal; it stays a comparison.

   The lit scenes made the rest measurable. PBR mode, a metallic-roughness colour model with a
   learned environment light and occlusion traced through the SDF, beats mini-mesh's photo texture
   in base colour by 2.7 to 6.0 dB on five objects and loses on the vase (10.7 against 12.1 dB) and
   the lighter (15.2 against 17.2). Every PBR run closes the vase with a lid at its rim, and the
   lid's base colour carries the darkness of the cavity below. Relit, PBR mode beats the photo
   texture on all seven objects under both environments, by 0.2 to 6.6 dB. Its roughness comes out
   too high, and [brdf_and_shading_effects.md](brdf_and_shading_effects.md#6-pbr-mode-on-the-lit-scenes)
   traces why.

   Of the per-image estimators, IDArb comes closest to the true roughness on the held-out lit frames
   of the vase, brass and steel thermos (mean error 0.05 to 0.08, against 0.17 for Marigold-IID).
   Baked onto Pixal3D's mesh by projecting each training frame's estimate, its base colour gains 4.5
   to 7.0 dB over Pixal3D's own texture on the vase, both thermoses and the Bunsen burner, and as
   much on the NeuS mesh (vase 23.3, steel thermos 22.7, plastic thermos 26.3 dB), so the gain
   comes from IDArb, whichever mesh carries it. It loses on dark or mirror-like metal (see the
   table at the top). Baking 16 frames instead of all costs about 0.6 dB, and IDArb takes about
   6 s per frame on the RTX 4070. On the glossy plastic figure and mokka the bake removes the photos' shading and warm
   cast by eye, with fewer panel lines than the photo texture keeps. IDArb's code is MIT; the model
   card of its weights, fine-tuned from Stable Diffusion 2.1 base (OpenRAIL++-M), states no
   licence.
7. Export clean-up. mokka's accuracy error comes from shells inside the pot (a line through its
   centre crosses the mesh six times), not from a spike under the base; dropping the faces fewer
   than two training cameras see takes its accuracy from 1.54 to 0.24 mm. The export keeps a
   simpler rule. It drops small components unless the training masks support them, which keeps 29
   real parts of the knight scan that a plain 5% area rule drops, and cuts the mesh at the support
   plane with a cap. That plane comes from the SfM points under the object: the dominant plane of a
   scene can be the floor (59 mm under mokka's stool), while the points under the object's
   footprint find the table within 0.08° and 0.07 mm on the lit scenes. Chamfer falls from 0.593
   to 0.539 mm on the brass goblets, from 0.096 to 0.053 on the steel thermos and from 0.228 to
   0.185 on the glossy plastic figure (F@0.25 vis 0.809 to 0.824). Filling the hollows no camera sees would also close
   the plastic thermos (0.455 to 0.031 mm), but it fills the vase's neck and the knight scan's base
   recess (0.366 to 0.461 mm), so the fill stays off. The normal map comes from finite differences of
   the SDF. Their first step of about 0.2 mm removed the ripple of the analytic gradient (the
   per-channel spread of the knight scan's map fell from 15.0 to 8.9), but relief along with it, so the
   default is now a quarter of that ([choosing_settings.md](choosing_settings.md#export)).

### Generation pinned to the reconstruction

8. Masked sampling in TRELLIS.2, through Pixal3D. It fits in 12 GB (86 to 106 s and 8.6 to 9.8 GiB per scene;
   coffee_machine runs out of memory), and the shape VAE reproduces the NeuS mesh to within 0.015 to 0.055 mm. Pinning
   the tokens the cameras saw makes the result track NeuS: at the exact pose F@0.25 vis stays within 0.005 of NeuS on
   five real scenes, so Pixal3D's lead on mokka (0.778 against 0.708) is lost, and the pins pay only on unseen surface
   (all-surface F@0.25 on mokka 0.627 against 0.504). Pins kept only where NeuS lies within 0.25 mm of the reference, an
   oracle, gain 0.03 to 0.05 over the better of NeuS and unpinned Pixal3D (the glossy plastic figure 0.834 against
   0.786, mokka 0.810 against 0.778, the plastic typewriter model 0.415 against 0.381). Visibility does not predict
   NeuS's error; agreement with the unpinned generation does on five of six scenes (AUC 0.61 to 0.81). Releasing the
   pins late helps a little (at t = 0.9, the glossy plastic figure 0.789 to 0.809 and the plastic typewriter model 0.376
   to 0.392), RePaint's resampling adds nothing, and trust tiers recover 5 to 32% of the oracle's gain. Fifty even
   sampler steps instead of the released 12 change F@0.25 vis by at most 0.006, within seed noise. Pinning the texture
   to the photos ties plain generation with a photo bake on top (the glossy plastic figure 18.6 against 18.7 dB) and
   carries the photos' light into the base colour of the lit scenes. Transparency survives up to the export: Pixal3D's
   decoded alpha reaches the texture, and TRELLIS.2's export marks the material opaque. Only the binoculars have any
   (1.54% of voxels, 79% of them on the glass), and exporting them as blended leaves geometry and PSNR as they were.

### Beyond the plan

- The mask loss. Without one, a surface as dark as the black background costs nothing to carve:
  the lit brass goblets lost their darkest goblet, and the Bunsen burner and the binoculars trained
  to an empty field. The fork's loss on the mask brings the goblet back (completeness 7.26 to 0.22
  mm) and trains both empty scenes (F@0.25 vis 0.951 and 0.556). It had counted the background
  model's opacity as the object's; with the object's alone, the seen surface stays within
  run-to-run noise on the glossy plastic figure, the vase, the Bunsen burner and the steel thermos (the lighter gains
  0.05, the binoculars lose 0.04), and base colour and relit scores move by at most 0.5 dB. We keep
  the corrected loss.
- A colour loss weighted towards dark pixels. It fills part of the glossy plastic figure's dark waist (F@0.25 vis 0.820
  to 0.841 on the largest component) and loses seen detail on all eight other objects it ran on
  (mokka 0.708 to 0.560, binoculars 0.528 to 0.432), growing an inner shell in some (37.6% of the
  steel thermos's samples more than 1 mm off, against 2.8%). The waist is a poor target: no camera
  sees 44% of that band.
- Camera poses. A silhouette check finds mokka's COLMAP poses off from frame to frame (the pot's top
  edge swings from -11 to +19 px between neighbouring frames) despite a reprojection error of 0.83
  px. Learned camera refinement during training moves mokka's F@0.25 vis from 0.721 to 0.743,
  within run-to-run noise, and worsens Chamfer from 0.568 to 0.637 mm, so it stays off. Running
  mini-mesh's own SfM instead of the given cameras costs the knight scan nothing (F@0.25 vis 0.988
  and 0.990, Chamfer 0.263 and 0.273 mm), while on the glossy vase Chamfer triples (0.372 to 1.092
  mm) and the worst tenth of the surface moves from 0.68 to 3.2 mm off.
- One-sided captures. On the binoculars filmed along a 120° arc with 16 views, NeuS keeps the
  better seen side (F@0.25 0.511, against 0.436 for Pixal3D and 0.421 for PBR mode) and Pixal3D the
  better whole object (Chamfer 0.852 against 1.221 mm).
- Mask errors. Masks 14 px too small or too large cost both methods: on the vase NeuS falls from
  0.800 to 0.487 and 0.618 F@0.25 vis and Pixal3D from 0.998 to 0.829 and 0.762, on the glossy plastic figure Pixal3D
  from 0.800 to 0.652 and 0.553. Cutting 15% off 5 of Pixal3D's 16 views costs nothing (0.990).
  SAM 3's prompt "figurine" left the black base out on three of the five painted miniatures;
  "figurine with base", now mini-mesh's default, keeps it in all 24 frames we checked.

### Later

- Pinning TRELLIS.2 with a trained adapter. GenComplete conditions TRELLIS.2 on scans through LoRA
  layers; our training-free pins hand over NeuS's errors, and only an oracle trust map lifted them
  (item 8). An adapter trained on reconstructions and their references could learn which tokens to
  keep.
- Pixal3D as mini-mesh's fast path, for glossy objects, one-sided captures and previews. It needs a
  registration of its mesh to the SfM cameras, so that a bake lands in the capture's frame (our
  runs used the benchmark's cameras or a registration to the reference), and the DINOv3 licence
  gates the weights of its image encoder.
- IDArb in Pixal3D's material stage, so that the generated colour of unseen parts is de-lit like
  the baked colour of the seen ones.
- A hole fill gated on occupancy: fill the hollows no camera saw only where Pixal3D says the object
  is solid, so that the thermoses close and the vase's neck stays open (item 7).
- Transparent captures. TRELLIS.2 keeps an opacity channel (item 8), and NeuS has none; a capture
  with glass and a reference would show what that is worth.
- A normal metric for the mesh as it is shown. The benchmark samples the triangles and renders the
  unlit base colour, so it sees neither the baked normal map nor its bumps. The metric would render
  world-space shading normals from the held-out cameras, with the normal map and without it, and
  report the mean angle to the ground truth, the share of pixels under 11.25 degrees and the share
  it could score, so that deleting a difficult surface cannot improve the result. Unlike `NC`, it
  keeps the sign of each normal.
- Colour metrics the lit scenes still lack: a colour error that ignores brightness (CIEDE2000 after
  matching intensity, following [MAW](https://arxiv.org/abs/2306.15662)) for the colour cast of
  indoor light, and the difference between the albedos recovered under two lightings, as in
  [Bi et al.](https://arxiv.org/abs/1807.11226).
- A real tier with appearance ground truth: painted figures filmed twice under different room light,
  close-ups of the brushwork held out for scoring, held-out frames localised against SfM from the
  training frames alone, and scenes filmed a second time along a different path, as in Nerfbusters.
- Object crops at the source resolution (item 4): the figure covers 4% of figure A's frames, and
  crops would give it four times as many pixels.
- Advice before training that names the side or detail a capture missed; a repair has to beat one
  short extra pass in minutes and fidelity. Frame selection (the sharpest frame within each time
  window) is how `video` picks by default; on one capture with a reference mesh it tied uniform frames
  on geometry (F@0.1 mm +0.002, F@0.05 mm -0.002, 10k steps, one seed).
- For Gaussian-splat scenes: a viewer that stays inside the region the training cameras covered,
  splats no camera sees and transients marked for deletion in an editor instead of deleted, and
  deblurring with Gaussian Splatting on the Move on blurred captures against frame selection.
- [PGSR](https://arxiv.org/abs/2406.06521) as a surface backend, if the NeuS surface stays noisy.
  Its licence allows only non-commercial use, so it would ship as an opt-in backend.

### Not pursued

- Merging Pixal3D's faces (16 views) into the NeuS mesh where no camera saw it. On the ten
  synthetic scenes, taking the nearer of the NeuS and Pixal3D surfaces for each ground-truth sample,
  an upper bound on what a merge can recover, raises recall at 0.25 mm by 0.033 on average (0.003
  to 0.117, the most on the robed-figure scan). Adding the Pixal3D faces that no training camera could see
  past the NeuS surface lowers F@0.1 on every scene, by 0.05 to 0.17: precision falls further than
  recall rises.
- VoxHammer's inversion for pinning a generator to the NeuS mesh: it needs at least 40 GB, and
  masked sampling (item 8) ran within 12 GB.
- Generative repair of off-path views (Difix3D) by default, since its published scores mask out
  what it invents. It stays a labelled comparison, judged against the photos.
- Feed-forward PBR reconstruction with [LSRM](https://arxiv.org/abs/2604.05182): its inference
  needs up to 40 GB.
- Flash capture: casual users film under room light.
- A monocular normal prior at a constant weight (item 5): it pulls the surface where Marigold is
  wrong, at full confidence, and flattens detail on the synthetic figure. Decayed to 0 by step
  5000 it helps and ships as `train --normal-prior`.
- A colour loss weighted towards dark pixels: it grows unseen inner surface on most objects.
- Learned camera refinement: its gain on mokka sits within run-to-run noise, and Chamfer worsens.
- Pinning Pixal3D's texture to the photos: the photos' lighting ends up in the base colour.
- IDArb's estimates as priors inside NeuS training: roughness improves, but the brass loses base
  colour (17.3 to 14.8 dB, 15.6 with the roughness prior alone), and relighting gains nothing.
- The support surface as a light source in PBR mode: base colour and light brightness trade off
  against each other, and the steel thermos's metallic error grows (0.23 to 0.38 at a second seed).
- Mixing channels from NeuS and Pixal3D on one mesh: it helped once (plastic thermos relit, 0.3 to
  0.5 dB) and otherwise tied or lost against the better method alone.
- A fit of base colour, roughness and an estimated light in texture space on the finished NeuS mesh,
  and TensoIR as a full inverse renderer: both lose to the IDArb bake on base colour (see
  [brdf_and_shading_effects.md](brdf_and_shading_effects.md#6-pbr-mode-on-the-lit-scenes)).
