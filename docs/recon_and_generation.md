# Reconstruction and generation

mini-mesh reconstructs a miniature from about 80 photos with NeuS, which takes about 37 minutes per
figure on an RTX 4070. Image-to-3D generators built on TRELLIS.2 return a complete textured mesh
from 4 to 16 photos in 2 to 4 minutes once the model is loaded, and they fill in what no photo shows
(under the base, inside a cloak, between the legs), where NeuS can only close the surface with a
smooth cap. Where the photos do show the surface, a generator invents detail instead of measuring
it. This document collects what we have measured on combining the two, what the literature offers,
and which experiments come next. Status: 2026-12-10.

The two can be combined in either direction. A generator can take a partial reconstruction as
condition or constraint, so that it fills the gaps and keeps what was measured. Or the
reconstruction can use generative models as priors: monocular normals and depth as losses, or a
diffusion model that repairs renders, which then go back into the optimisation. The numbers below
suggest that each direction suits a different capture budget.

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

On knight-polearm, with the same four views (front, left, back, right) sent through fal.ai:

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
| knight-polearm | 0.564 | 0.372 | 0.445 | | 0.976 |
| dwarven-thane | 0.607 | 0.418 | 0.489 | 0.504 | 0.964 |
| elven-centaur | 0.326 | 0.279 | 0.356 | 0.401 | 0.922 |

At four views each, Tripo leads Pixal3D on all three scenes (0.50 against 0.36 on average). On the
centaur it falls behind Pixal3D with 8 or 16 views, and its silhouette IoU (0.897) is below
Pixal3D's at 8 views (0.925), so the lead depends on the figure. The API times (5.8 to 6.8 minutes)
include queueing. mini-mesh stays free and runs locally, so these services are reference points,
not candidates for the pipeline.

The PBR maps disagree with each other. On knight-polearm Meshy's metallic map stays near zero (99th
percentile 0.02), while Hunyuan's reaches 0.67 at the 99th percentile. The benchmark has no material
ground truth, so we cannot say which is closer; that needs captures under known, varied lighting.

### Real scene

aragorn has no ground-truth geometry and scores only held-out photos. Silhouette IoU is 0.938 for
mini-mesh, 0.934 for Pixal3D at 8 views and 0.939 at 16, and 0.797 for ReconViaGen. PSNR on real
photos penalises de-lit textures (see [benchmark.md](benchmark.md#metrics)), so it does not rank
the methods here.

## Two probes

### The shape VAE keeps a miniature intact

Pinning a generator to a reconstruction means encoding the reconstruction into the generator's
latent space, so the encoder must not lose what we measured. We encoded and decoded two free 28 mm
D&D sculpts by MZ4250 (Dwarf Veteran, 27.8 mm, and Needle Blight, 39.2 mm) with the TRELLIS.2 shape
VAE, without sampling. At 1024 resolution a voxel is 27 to 38 µm, the 99th percentile of the
surface distance is 0.16 to 0.18 voxels in both directions, and no point is more than 1.1 voxels
(0.04 mm) off. The thin spikes of the Needle Blight survive. At 512 resolution the 99th percentile
grows to 0.43 to 0.55 of the same voxels, with at most 2. A round trip takes 25 to 50 s and at most
7.1 GiB of VRAM. Both sculpts are low-poly (43k and 214k faces), so this bounds thin parts and
edges, not fine sculpted texture. As far as these two figures show, the accuracy we lose comes from
generation.

### Feed-forward depth and poses

Feed-forward models could replace SfM and supply the partial geometry within seconds. We ran Depth
Anything 3 (Large) on aragorn, 37 views at 504 px, and compared it with the COLMAP points inside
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

A 30-second phone video already gives a dense capture, so reconstruction should own every surface a
camera saw. On no scene does a generator we tried come within 0.35 of mini-mesh's F@0.1 on visible
surfaces, and GenComplete reports the same loss on observed surfaces at room scale. Accuracy matters
here because people zoom in on their painted figures. Generators keep three uses: filling what no
camera saw, which on a miniature is little beyond the underside; predicting what the photos cannot
measure, which is the albedo without the room's lighting and a set of PBR materials; and a fast
path. Pixal3D gives a complete figure in 2 to 4 minutes on a 12 GB GPU once the model is loaded,
instead of about 37, at roughly half the visible F@0.1. A short NeuS run may serve the same purpose
with less loss on visible surfaces; we have not measured that yet.

None of the papers above tests painted figures, painted metal or objects 30 to 60 mm tall, so it is
open which of their gains carry over. The benchmark also misses what a user looks at: it scores the
triangles and the unlit base colour, while the exported mesh is viewed with its normal map and under
light. The experiments below therefore start with evaluation.

## Next experiments

The aim is better scans, not a benchmark: we judge real captures by eye and measure only what the
synthetic tier measures without new captures. Within each group, the cheapest experiment comes
first.

### Evaluation

1. A normal metric for the mesh as it is shown. mini-mesh exports a 50,000-face mesh with a normal
   map baked from the NeuS surface, and in normal renders that map shows bumps the ground truth does
   not have. The triangles alone are about as rough as the scan: on knight-polearm, the mean angle
   between normals averaged over 0.1 mm and over 0.5 mm is 9.4 degrees for the mini-mesh mesh and
   9.9 for the ground truth. The benchmark sees neither the map nor its bumps, since the geometry
   metrics sample the triangles and the image metrics render the unlit base colour. The new metric
   renders world-space shading normals from the held-out cameras, with the normal map applied and
   without it, and reports the mean angle to the ground truth, the share of pixels under 11.25
   degrees (the usual measures for normal estimation), and the share of pixels it could score, so
   that deleting a difficult surface cannot improve the result. It keeps the sign of each normal,
   unlike `NC`, whose absolute cosine hides flipped normals.
2. Visual checks on the captures we have. Real figures and scenes are judged by eye in a viewer:
   the variants side by side or flipped in place, from the same view and under the same light, next
   to the source photo taken from that view. The photo matters most for generated or repaired
   surfaces, which can look plausible without matching the figure.
3. Time and memory. Every method reports minutes from video to finished asset with and without
   loading its models, peak VRAM and RAM, and its failures, for one figure and for a batch.

### Miniatures

4. Where the bumps come from. Before changing the training we compare the same mesh with smooth
   shading, with the baked normal map, and against the SDF normals before decimation, and check the
   tangent-space convention of the bake. If the map alone is at fault, the fix belongs in the export.
5. Neuralangelo's parts, one at a time. The benchmark runs used plain neus-facto: analytic
   gradients, no curvature loss, and a hash grid up to 2048 cells. mini-mesh ships Neuralangelo's
   changes as `neus-facto-angelo`, which adds a hash level every 1,000 steps and so has all levels
   active early in a 100,000-step run. We test numerical gradients, the coarse-to-fine schedule, and
   a smoothness term on the coarse levels only (HR-NeuS) separately, at the same number of steps; a
   slower schedule must still finish inside a 20,000-step short run. The normal angle of item 1
   decides, and F@0.1 vis may drop by at most 0.01. A monocular normal prior comes after these, and
   only if its normals hold up on photos of painted metal.
6. A fast path. `neus-facto-min` (10,000 steps) and mini-mesh's NeuS2 configs against Pixal3D on 16
   frames with the texture projected from all frames, compared at the same views and at each
   method's best per minute. Each run states which frames texture its mesh. The scores are F@0.1
   vis, held-out LPIPS and minutes per figure. Whole-mesh Chamfer does not count, because the ground
   truth has holes where a generator adds geometry.
7. Albedo and materials. The de-lit texture is an extra layer, and the captured texture stays
   available next to it. We compare, in this order, the frames projected onto the texture as they
   are, a fusion per texel that rejects inconsistent samples instead of averaging them, and
   per-frame predictions of [Marigold-IID](https://arxiv.org/abs/2505.09358) or IDArb fused the same
   way. Metallic stays 0 and roughness constant unless the user marks real metal. We judge the
   result against the photos: it has to lose the room's light and keep the painter's highlights.
8. Material channels inside the reconstruction (MatSpray or MaterialFusion style), only if fusion
   on the texture stays inconsistent.

### Scenes

9. Viewing limits from the capture. The viewer keeps the camera inside the region the training
   cameras covered, taken from their poses and not from a test path. Blind comparisons of the
   published splats along identical camera paths, at a fixed zoom and at their actual file size,
   judge it.
10. Cleanup as suggestions. Splats that no training camera sees (Nerfbusters' visibility test, which
    ignores occlusion) and transients found by SpotLessSplats or WildGaussians are marked for
    deletion in an editor, where the user confirms or undoes them. The visibility test says nothing
    about splats that few cameras see, so those stay. The measure is the minutes of manual cleanup
    left. Transient removal is tested only where another frame shows the background behind the
    transient.
11. Deblurring with Gaussian Splatting on the Move, on blurred captures only, against frame
    selection (item 12) at the same coverage.

### Both

12. Frame selection: the sharpest frame within each time window, as long as angular coverage,
    elevation and the overlap between feature tracks hold.
13. Advice before training: name the side, the high angle or the blurred detail the capture missed,
    and ask for one short extra pass. Every repair above has to beat that pass in minutes and
    fidelity.

### Later

A benchmark for these questions would help others compare methods, but making good scans does not
need one yet.

- Lit synthetic scenes. The synthetic tier renders its inputs unlit, so NeuS sees no shading from
  which to recover fine relief, and the frames projected as they are make a perfect texture.
  Re-rendering the ten scenes under two indoor environment maps with shadows, with view subsets at
  all three elevations, would give albedo numbers from the intrinsic-image literature against the
  unlit renders, which still carry the scanner's lighting:
  - albedo PSNR and LPIPS after fitting one global scale, at native resolution on the held-out
    views, as in Intrinsic Image Diffusion and IntrinsicAnything; a scale per colour channel would
    hide the colour cast of indoor light;
  - a colour error that ignores brightness (CIEDE2000 after matching intensity), following
    [MAW](https://arxiv.org/abs/2306.15662), for that cast;
  - the difference between the albedos recovered under the two lightings, after one global scale,
    as in [Bi et al.](https://arxiv.org/abs/1807.11226); a constant wrong albedo passes this test,
    so it only counts next to the first two.
- A real tier with appearance ground truth: painted figures filmed twice under different room light,
  close-ups of the brushwork held out for scoring, held-out frames localised against SfM from the
  training frames alone, and scenes filmed a second time along a different path, as in Nerfbusters.

### Not pursued

- Completing the underside with a generator, as GenComplete does for scans: the open bottom of a
  scanned figure cannot check a completion, and a tilted pass or a plain cap under the base is
  cheaper.
- Filling the surfaces no camera saw with Pixal3D (16 views). On the ten synthetic scenes, taking
  the nearer of the NeuS and Pixal3D surfaces for each ground-truth sample, an upper bound on what a
  merge can recover, raises recall at 0.25 mm by 0.033 on average (0.003 to 0.117, the most on
  fizban-wizard). Adding the Pixal3D faces that no training camera could see past the NeuS surface
  lowers F@0.1 on every scene, by 0.05 to 0.17: precision falls further than recall rises.
- Pinning a generator to the NeuS mesh (VoxHammer-style inversion, SDEdit, RePaint): with a dense
  video the reconstruction already owns the visible surfaces, and VoxHammer needs at least 40 GB.
- Generative repair of off-path views (Difix3D) by default, since its published scores mask out
  what it invents. It stays a labelled comparison, judged against the photos.
- Feed-forward PBR reconstruction with [LSRM](https://arxiv.org/abs/2604.05182): its code is
  licensed for non-commercial use only, and its inference needs up to 40 GB.
- [PGSR](https://arxiv.org/abs/2406.06521) as a surface backend: its licence prohibits commercial
  use.
- Flash capture: casual users film under room light.
