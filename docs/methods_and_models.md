# Methods and Models Overview (mini-mesh / SDFStudio / Nerfstudio)

mini-mesh is a thin wrapper around two method families:

- **SDFStudio** for SDF-based surface reconstruction (`sdf-train …`)
- **Nerfstudio** for NeRF-like and Gaussian-splat-based reconstruction (`ns-train …`)

This document assumes you already know **vanilla NeRF** as a continuous radiance field trained with volumetric
rendering. The goal here is to explain how the main methods supported by mini-mesh **layer on top of NeRF**, what
they add, and when you might want each one. Paper links from the original table are kept (and slightly expanded) so
you can dig into the details.

## 0. How mini-mesh maps to SDFStudio and Nerfstudio

`scripts/train.sh` hands an SDF method (`neus`, `neus-facto`, `neus-grid`, `neuralangelo`, ...) to `sdf-train`
from SDFStudio and a NeRF or splat method (`nerfacto`, `splatfacto-mcmc`, ...) to `ns-train` from Nerfstudio. A
preset picks the method and its settings for one use case; `train --model NAME` runs a method with its own
settings. This document is background on how the methods work. Which preset to use, and the measurements behind
it, are in [choosing_settings.md](choosing_settings.md).

SDF exports clean the mesh by default: they drop small components the training masks do not support, cut the mesh at
the table plane fitted to the SfM points under the object and cap the cut, and bake the normal map from finite
differences of the SDF instead of its analytic gradient, which carries a fine ripple.

---

## 1. NeRF and classic NeRF-style baselines

Vanilla NeRF represents a **radiance field** `f(x, d) → (σ, c)` and renders views via volume rendering
[`https://arxiv.org/abs/2003.08934`]. The following methods keep that basic formulation but change how the field is
parameterized or what data it fits.

- `vanilla-nerf` (NeRF, SDFStudio + Nerfstudio)  
  Standard MLP-based NeRF baseline. Good for reproducing classic benchmarks, too slow and brittle for most
  real-capture pipelines.  
  Paper: NeRF – `https://arxiv.org/abs/2003.08934`

- `mipnerf` (Mip-NeRF, SDFStudio + Nerfstudio)  
  Adds **cone tracing and integrated positional encoding** to NeRF to reduce aliasing and handle scale better. Think
  “NeRF, but less aliasy and more robust to resolution changes”.  
  Paper: Mip-NeRF – `https://arxiv.org/abs/2103.13415`

- `dnerf` (D-NeRF, SDFStudio + Nerfstudio)  
  Extends NeRF with a **deformation field over time**, enabling dynamic scenes where geometry changes across frames.  
  Paper: D-NeRF – `https://arxiv.org/abs/2011.13961`

- `tensorf` (TensoRF, SDFStudio + Nerfstudio)  
  Replaces a dense MLP with **factorized 4D tensors**, turning the NeRF volume into a low-rank grid representation.
  This trades memory for much faster rendering and training on static scenes.  
  Paper: TensoRF – `https://arxiv.org/abs/2203.09517`

- `semantic-nerfw` (Semantic-NeRF + NeRF-W, SDFStudio + Nerfstudio)  
  Keeps NeRF-style volume rendering, but adds **per-pixel semantics** plus **NeRF-W-style appearance embeddings** to
  handle in-the-wild images and changing illumination.  
  Papers: Semantic-NeRF / NeRF-W – `https://arxiv.org/abs/2103.15875`, `https://arxiv.org/abs/2008.02268`

- `phototourism` (Nerfacto on PhotoTourism-style data, SDFStudio + Nerfstudio)  
  A config variant that runs Nerfacto (see below) with defaults tuned for sparse internet photos; no dedicated paper.

These baselines are conceptually close to the original NeRF; everything below either **speeds NeRF up**, **adds
stronger priors**, or **switches from volumes to surfaces / Gaussians**.

In mini-mesh you rarely want these directly, except when:

- you are reproducing paper baselines or debugging NeRF behaviour, or  
- you explicitly need D-NeRF or TensoRF for research reasons.

For day-to-day work on real captures, you will almost always be better served by the models in Sections 2, 3, 4, or 6.

---

## 2. Faster and more practical NeRF variants

The next group keeps NeRF-style volume rendering but makes it practical for real scenes via better encodings,
sampling, and supervision.

- `nerfacto` (Nerfstudio’s default NeRF, SDFStudio + Nerfstudio)  
  Builds on NeRF + mip-NeRF but replaces the MLP with **multi-resolution hash / grid encodings** and **proposal
  networks** (coarse-to-fine sampling). This is the “modern NeRF baseline” used in Nerfstudio.  
  Paper: Nerfstudio – `https://arxiv.org/abs/2302.04264`

- `nerfacto-big`, `nerfacto-huge` (Nerfstudio)  
  Same basic architecture as Nerfacto, but with larger capacity and more aggressive schedules for quality over speed.
  Useful if you want better view synthesis and can afford longer training.

- `depth-nerfacto` (Nerfstudio)  
  Nerfacto with an extra **depth loss** from monocular estimators or depth sensors. This anchors the geometry and
  reduces floaty surfaces in challenging regions.

- `instant-ngp`, `instant-ngp-bounded` (Nerfstudio)  
  Starts from NeRF but uses **hash-grid encodings** and a very small MLP with a fixed coarse occupancy grid; this is
  the classic “few-seconds NeRF” implementation. The bounded variant assumes a tight scene AABB and trades flexibility
  for even more speed.  
  Paper: Instant-NGP – `https://arxiv.org/abs/2201.05989`

- `generfacto` (Nerfstudio)  
  Uses Nerfacto-style fields as the reconstruction backbone inside **text-to-3D / generative pipelines**. No standalone
  method paper; it’s mainly relevant if you integrate generative models into mini-mesh.

In mini-mesh, use these when you want **good NeRF-style view synthesis** and interactive tools rather than pure
surface quality. Roughly:

- default NeRF-ish choice: `nerfacto` (the `nerf` preset), or `nerfacto-big` with more VRAM;  
- depth sensors / dense depth priors: `depth-nerfacto`;  
- “quick & dirty” previews: `instant-ngp` / `instant-ngp-bounded`;  
- generative text-to-3D: `generfacto`.

---

## 3. From volumetric NeRF to SDF surfaces

Classic NeRF learns densities, so surfaces are only implicit. The following methods start from NeRF’s volume rendering
but replace densities with **signed distance fields (SDFs) or occupancy**, giving explicit surfaces and better
geometry.

### 3.1 Core SDF models: VolSDF, NeuS, UniSurf

- `volsdf` (SDFStudio)  
  Re-interprets NeRF as an SDF `s(x)` with a known mapping from SDF to opacity, and adds **Eikonal regularization** to
  encourage a valid distance field. Compared to NeRF, you get **crisper surfaces** and clean marching-cubes meshes.  
  Paper: VolSDF – `https://arxiv.org/abs/2106.12052`

- `neus` (SDFStudio)  
  Builds on VolSDF but changes the SDF-to-opacity mapping and sampling to avoid bias around the zero level set. In
  practice: **better surface localization** and fewer “thick shells” than VolSDF.  
  Paper: NeuS – `https://arxiv.org/abs/2106.10689`

- `unisurf` (SDFStudio)  
  Similar goal as NeuS (explicit surfaces), but formulates the field as **occupancy instead of SDF** and learns the
  surface via a classification-style loss combined with volume rendering.  
  Paper: UniSurf – `https://arxiv.org/abs/2104.10078`

- `dto` (SDFStudio)  
  An internal **density-guided occupancy** variant; conceptually between NeRF-style densities and UniSurf-style
  occupancy, mainly used as an extra option in SDFStudio (no external paper).

These methods are the conceptual bridge from “NeRF as a volumetric renderer” to “NeRF-like training but with
high-quality surfaces”.

In practice:

- pick **VolSDF / NeuS** when you want a mesh and have decent multi-view coverage;  
- switch to **UniSurf / dto** if you want occupancy-style behaviour or are experimenting with alternatives;  
- for most mini-mesh users, these are useful mainly as building blocks that the later “big” methods refine.

### 3.2 Adding priors and multi-view constraints: MonoSDF and Geo-NeuS families

Starting from VolSDF/NeuS/UniSurf, the next layer adds **extra geometric priors** or **stronger multi-view
photometric constraints**:

- `monosdf` (SDFStudio)  
  Takes VolSDF-style SDFs and adds **monocular depth and normal supervision** from off-the-shelf predictors. This
  stabilizes indoor and sparse-view reconstructions.  
  Paper: MonoSDF – `https://arxiv.org/abs/2206.00665`

- `mono-neus`, `mono-unisurf` (SDFStudio)  
  MonoSDF-style priors applied on top of NeuS / UniSurf respectively. Conceptually: “NeuS/UniSurf + monocular depth +
  normals” (no separate papers).

- `geo-neus`, `geo-unisurf`, `geo-volsdf` (SDFStudio)  
  Add **Geo-NeuS-style patch warping losses** that explicitly enforce multi-view photometric consistency. These shine
  on calibrated multi-view datasets (e.g. DTU).  
  Paper: Geo-NeuS – `https://arxiv.org/abs/2205.15848`

If you think of NeuS / UniSurf as “NeRF → SDF/occupancy”, these mono/geo variants are **“NeuS/UniSurf + extra
geometry signals”** for harder scenes.

Use these when:

- you have **good monocular depth/normals** (MonoSDF-style) or strong multi-view photometric consistency (Geo-NeuS);  
- base NeuS / VolSDF is too “blobby” or unstable indoors or with sparse views.

In current mini-mesh runs these are not drop-in rescue presets. The normal `train` path invokes SDFStudio with
`nerfstudio-data`, which provides images, masks, cameras, and metadata, but not the monocular prior tensors or
source-view patch-warp inputs these losses need. Treat `mono-*` / `geo-*` as requiring a custom SDFStudio data path
until mini-mesh grows explicit monocular-prior and source-pair generation.

Avoid them when:

- your monocular predictions are clearly garbage (strong motion blur, glass, heavy texture-less walls), or  
- your SfM is weak; the extra losses can then hurt more than they help.

### 3.3 Heritage-focused variant

- `neusW` (SDFStudio)  
  NeuS-style SDF model tailored for cultural heritage scenes; it uses a **precomputed occupancy grid from COLMAP
  points** to focus sampling where geometry exists.  
  Paper: NeuralRecon-W – `https://arxiv.org/abs/2205.12955`

You rarely need this outside reproducing SDFStudio’s heritage experiments.

---

## 4. Large-scale and high-quality surfaces: BakedSDF, Neuralangelo, NeuS2

Once you have SDF-based surfaces, the next step is to make them scale to large outdoor scenes and capture difficult
materials (glass, facades, foliage) efficiently.

- `bakedsdf`, `bakedsdf-mlp` (SDFStudio)  
  Start from a NeuS/VolSDF-like SDF but **bake geometry into a multi-resolution grid representation**, separating
  representation from optimization. This enables higher resolution surfaces and faster inference, especially for
  large scenes.  
  Paper: BakedSDF – `https://arxiv.org/abs/2302.14859`

- `neuralangelo` (SDFStudio)  
  Builds on NeuS-style SDF representations but adds **progressive multi-resolution hash-grid encodings and curvature
  regularization schedules**, tuned for outdoor, large-scale, and highly detailed scenes (e.g. buildings, statues).  
  Paper: Neuralangelo – `https://arxiv.org/abs/2306.03092`

- `bakedangelo` (SDFStudio)  
  Combines **BakedSDF’s baked 3D representation** with **Neuralangelo-like training schedules**. Conceptually:
  “Neuralangelo-quality large-scale reconstruction with BakedSDF-style baked grids”. In mini-mesh this remains a
  large-scene/heritage preset and deliberately keeps upstream-style wide bounds and grid background instead of the
  object-centric SDF defaults.

- `neus2` (SDFStudio)  
  A NeuS-style model that adds **hash-grid encodings and analytic second-order curvature regularization** (via tiny
  CUDA NN double backprop). Compared to NeuS, it sharpens curvature and can better capture fine structures.

These are the “big guns” when you care mostly about **surface quality and detail** and can afford heavier training
and inference.

Concrete guidance:

- start with **`neus2`** if you want a modern NeuS-like SDF with good curvature and hash encodings, without going all
  the way to Neuralangelo;  
- move to **`neuralangelo` / `neus-facto-angelo`** when your scenes are large, outdoor, or highly detailed and you’re
  willing to pay in training time and tuning;  
- consider **`bakedsdf` / `bakedangelo`** when inference speed and baked grid representations matter (e.g. repeated
  rendering or downstream pipelines consuming a baked SDF).

### 4.1 NeuS-family sharpness and bounds (intuitive view)

NeuS-style models (`neus`, `neus-grid`, `neus2`, `neus-facto`, `neuralangelo`, BakedSDF variants) share a few
hyperparameters that control **where the surface lives and how sharp it is**. The exact flag names and recommended
value ranges are listed in the NeuS section of the `README.md`; this subsection is about **what they mean and how
they differ across methods**.

- `bias` (offset of the geometric initialization)  
  With geometric initialization enabled, the SDF MLP starts near `|x| - bias`, the distance to a sphere of radius
  `bias`, plus a positive offset: its Softplus(β=100) hidden activations are positive at zero. With the two 256-wide
  layers of `neus-facto` the offset is about 0.22 at the centre. mini-mesh's default `bias` 0.1 therefore
  starts with no surface at all, only a soft opacity around the scene centre, and the masks and images grow the first
  surface where the object is. Larger values start from an opaque sphere (radius about 0.2 at `bias` 0.3, 0.45 at 0.5)
  that training has to carve back to the object. Without a mask loss that can go wrong: on two of three dark objects
  against black backgrounds, `neus-facto` with `bias` 0.5 erased the sphere within 20 steps and kept the empty field,
  because an all-black render already matched most pixels. A sphere that fills most of the near/far interval also gives
  proposal nets **background slabs** to latch onto.

- `beta_init` (initial transition sharpness)  
  One value seeds two different quantities. The VolSDF Laplace density (`volsdf`, `monosdf`, BakedSDF) takes it as
  `beta`, a width, so smaller values start sharper. The NeuS variance network (`neus`, `neus-facto`, Neuralangelo) takes
  it as a log sharpness, `s_val = exp(10 · beta_init)`, so larger values start sharper: 0.1 gives `s_val` 2.7, a band
  about 0.37 units wide and wider than most objects; mini-mesh's 0.3 gives 20 (0.05 units); 0.4 gives 55 (0.018 units).
  Training learns `s_val`, so `beta_init` shapes the early steps more than the final surface. Both settings are in scene
  units, so the same value is relatively sharper on an object scaled up to fill the bounding sphere. Proposal-based
  models (`neus-facto`, BakedSDF/Neuralangelo variants) are the brittle ones: with the default `bias`, an extremely
  sharp start leaves almost no opacity for the masks and proposal nets to find, while an extremely soft one spreads
  opacity and samples through empty space.

- `near-plane` / `far-plane` (ray segment where the SDF is expected to live)  
  After SDFStudio’s dataparser rescales poses, it logs an **estimated object scale** and suggested **Near/Far plane**
  in normalized units. Those numbers are your best reference: you want NeuS’s near/far to **tightly bracket the object
  shell** indicated there, with a modest safety margin. Huge intervals (orders of magnitude larger than the reported
  Near/Far) mostly hurt proposal-based methods:

  - for `neus-grid` / plain NeuS, you just waste some samples;  
  - for `neus-facto` and other proposal-net models, the proposal networks spend most of their budget marching through
    empty space and may never focus around the object, which is exactly the “background slab” artefact you see in
    normals.

In practice:

- treat `neus-grid` / `neus2` as **robust baselines**: they work reasonably even with sloppy bounds and slightly off
  sharpness settings;  
- when moving to `neus-facto`, Neuralangelo, or BakedSDF-style models, tighten near/far around the dataparser logs and
  keep `bias` / `beta_init` in sane ranges (see `troubleshooting.md`) before touching more exotic losses or schedules;
- for full mathematical definitions, metrics such as `s_val`, and detailed schedules, refer to
  `sdfstudio/docs/sdfstudio-methods.md`.

### 4.2 Foreground vs background modelling

SDFStudio surface models always learn a **foreground SDF**; optionally they can also learn a **separate background
radiance field** behind the unit sphere. This is controlled by `--pipeline.model.background-model`:

- `none` – only the SDF field is used; colors and geometry everywhere (foreground + background) must be explained by
  the SDF, and rays that miss the surface render black. Without a mask loss a dark surface can vanish into the black
  background and leave holes; with cluttered, unmasked scenes it encourages large background slabs in the SDF, which
  show up as colorful normals.
- `mlp` – adds a small NeRF-style MLP background that is rendered behind the SDF foreground. The SDF still defines
  geometry everywhere, but the background MLP can soak up colors in empty space so the SDF is less pressured to fit
  room clutter. This is mini-mesh’s default via `config/defaults.sh`, with or without masks, and is generally
  safest for **unmasked real captures**.
- `grid` – uses a hash-grid `nerfacto`-style background field. This is heavier but more expressive and is primarily
  used by large-scale SDFStudio methods such as `bakedangelo`.

`scripts/run.sh` wires this up to masking:

- when you run `process --mask rembg|sam3|true … train …`, mini-mesh sets `fg_mask_from_alpha` in
  `transforms.json`, and the sdfstudio fork (v0.11.0) adds the foreground-mask loss on the alpha channel
  (`--pipeline.model.fg-mask-loss-mult`, default 0.01). The loss compares the mask with the opacity of the SDF alone,
  so the background field cannot fill a hole in the object, and it penalizes dark surfaces that would otherwise turn
  transparent against the black background;
- `scripts/object_bound.py` carves the object's visual hull from the masks and writes its bound into
  `transforms.json` (`object_bound`); the fork's dataparser centres the object and scales it to radius 0.8 of the
  SDF's unit sphere (`train --object-radius`, 0 restores the camera-based `--scale-factor`);
- `scripts/prep_viewer.py` then writes `prep.html` next to `transforms.json`. It flags a frame whose mask has an
  IoU below 0.6 with the hull's silhouette or holds more than 1% of its pixels outside it, and frames with an empty
  mask, a mask touching the image border, or no pose. A visual hull fills whatever no camera sees around, so even a
  clean frame scores an IoU of only 0.7 to 0.85;
- masked SDF runs keep the `mlp` background model and mixed precision. On the lit benchmark scenes, dropping the
  background model cost about 0.08 F-score at 0.25 mm on the glazed vase and the chrome lighter and changed the other
  five objects by at most 0.015, whichever the precision (earlier releases dropped it and trained in float32);
- without masking (`--mask none`), SDF models keep the same `background-model mlp`, so the SDF does not have to
  reconstruct every wall and piece of clutter as geometry.

NeRF / splat / ngp models do not use `background-model`; for them only `background-color` matters, which mini-mesh
sets to `random` when masks are present so they do not overfit to a fixed solid background.

### 4.3 Positional encoding vs multi-res hash grids

SDFStudio’s `SDFField` can combine two kinds of spatial encoding for positions `x` before the SDF MLP:

- a **NeRF-style positional encoding (PE)**: sinusoidal features `sin(2^k x), cos(2^k x)` up to
  `position_encoding_max_degree`, controlled by `--pipeline.model.sdf-field.use-position-encoding`;  
- a **multi-resolution hash grid**: learned features from a hash-encoded grid hierarchy, enabled with
  `--pipeline.model.sdf-field.use-grid-feature True`.

Intuitively:

- PE alone (no grid) is the classic **Fourier-feature MLP** setup: cheap, works well for small scenes, but struggles to
  represent very fine detail without very deep/wide networks.
- A hash grid alone (no PE) already acts as a learned positional encoding with many more degrees of freedom, especially
  when progressive hash is used.

How to choose in practice:

- For **MLP-only SDFs** (`use-grid-feature False`): keep positional encoding **enabled**. This is the VolSDF / NeuS
  baseline described in `sdfstudio/docs/sdfstudio-methods.md` and gives the MLP the high-frequency capacity it needs.
- For **hash-grid SDFs**:
  - `neus-grid` runs with **PE + hash grid** (`use-position-encoding=True`). This is fine for small
    object-centric scenes and, in practice, avoids some floating-geometry artefacts that appear when you turn PE off
    without using progressive hash.
  - Neuralangelo / NeuS2 / BakedAngelo configs in SDFStudio explicitly set `use_position_encoding=False`, relying on
    the hash grid (plus progressive masks) as the positional encoding. Base `neus-facto` and `bakedsdf` keep PE
    enabled; methods built on them (like `neus-facto-angelo`) decide whether to run “hash only” or
    “hash + PE”. There is no single correct choice; disabling PE mainly trades a bit of expressiveness for simpler,
    often stabler optimization on large scenes.

Interaction with progressive hash:

- When `enable_progressive_hash_encoding=True`, only coarse grid levels are active early in training. If PE is also
  enabled, the network still sees full high-frequency PE features from step 0, which partly defeats the coarse-to-fine
  behavior and makes it easier to overfit noise.
- With PE disabled, capacity really grows as new hash levels are activated. On the miniatures, though, coarse-to-fine
  levels lost to a grid with every level active from the start; see [choosing_settings.md](choosing_settings.md).

Rule of thumb for mini-mesh:

- stick with **`use-position-encoding=True`** for simple MLP/VolSDF-style experiments;  
- for **hash-grid-heavy methods** that already disable PE (Neuralangelo / NeuS2, BakedAngelo, `neus-facto-angelo`),
  it is usually best to keep it off and rely on the hash grid as the positional encoding unless you have a very
  specific reason to change it.

---

## 5. Hybrid SDF + NeRF-style methods

Some models explicitly mix SDF-style surfaces with Nerfstudio-style proposal sampling and encodings:

- `neus-acc` (SDFStudio)  
  NeuS with an **occupancy grid accelerator** (conceptually similar to Instant-NGP/Nerfacto occupancy grids), mainly
  speeding up ray sampling.

- `neus-facto` (SDFStudio)  
  “NeuS + Nerfacto”: SDF-based surfaces from NeuS, but with **proposal networks and hash/grid encodings** inspired by
  Nerfacto / mip-NeRF. This makes NeuS-style training faster and more robust on real scenes.

- `neus-facto-bigmlp` (SDFStudio)  
  A higher-capacity version of `neus-facto` for harder scenes; no separate paper.

- `neus-facto-angelo` (SDFStudio)  
  `neus-facto` with **Neuralangelo-style schedules**, combining SDF + proposal sampling + large-scale training
  heuristics.

Conceptually, these are **SDF models that borrow the engineering tricks from modern NeRF implementations**.

In mini-mesh this family is often the **safest SDF default**:

- `neus-facto` / `neus-facto-bigmlp` for general-purpose SDF reconstruction on real scenes;  
- `neus-acc` when you care a lot about training speed and have reasonably tight bounds;  
- `neus-facto-angelo` when you want `neus-facto` robustness plus Neuralangelo-style large-scale schedules.

---

## 6. Gaussian splatting in mini-mesh

Gaussian splatting abandons continuous volumetric integration and instead represents the scene as a set of **3D
Gaussians** with features and opacities, splatted directly in screen space.

- `splatfacto`, `splatfacto-big`, `splatfacto-mcmc` (Nerfstudio)  
  Nerfstudio’s implementations of **3D Gaussian Splatting**. They layer Gaussian primitives, camera-space splatting,
  and optional MCMC-based densification for higher quality.  
  Paper: 3D Gaussian Splatting – `https://arxiv.org/abs/2308.04079`

In the mini-mesh pipeline, these are the primary **“fast splat”** options; export paths give you splat-based
representations instead of meshes.

Choose splats when:

- you want **fast, photo-realistic view synthesis and inspection**, or want to **embed splats on the web**, and
- you’re OK either consuming Gaussians directly or running a separate mesh extraction step later.

### 6.1 Splatfacto variants

The three variants differ only in a handful of knobs but produce noticeably different splats:

| Variant | `cull_alpha_thresh` | `densify_grad_thresh` | `stop_split_at` | `strategy` | Typical VRAM |
|---|---|---|---|---|---|
| `splatfacto` | 0.1 | 8e-4 | 15000 | default | ~6 GB |
| `splatfacto-big` | 0.005 | 5e-4 | 15000 | default | ~12 GB |
| `splatfacto-mcmc` | 0.005 | — | 25000 | mcmc | ~12 GB |

All three default to 30 000 iterations and initialise from SfM points. None of them apply Mip-Splatting’s 3D
covariance filter; only the 2D opacity compensation is available, and only when `rasterize_mode=antialiased` (see 6.3).

Rule of thumb:

- `splatfacto`: fast iteration, weaker hardware, small objects.
- `splatfacto-big`: same scenes as base but you have the VRAM and want denser splats.
- `splatfacto-mcmc`: best default for quality. Robust to weak init, and the hard splat-count cap doubles as a
  file-size budget.

### 6.2 MCMC strategy and `max_gs_num`

`splatfacto-mcmc` follows the NeurIPS ’24 *3DGS as MCMC* formulation. Instead of cloning/splitting Gaussians by
heuristic gradient rules, it samples positions via Stochastic Gradient Langevin Dynamics and relocates low-opacity
Gaussians to high-density regions while respecting a hard total cap (`--pipeline.model.max-gs-num`, default
1 000 000). Two L1 penalties run alongside SGLD: `mcmc_opacity_reg` (default 0.01) keeps opacities sparse, and
`mcmc_scale_reg` (default 0.01) keeps scale magnitudes bounded.

Sizing guide for `max-gs-num`:

- 200k–500k: mobile-friendly blog assets, single objects.
- 500k–1M: object/room captures, the safe default.
- 1M–3M: large indoor scenes, outdoor close-range.
- > 3M: only worth it with scene partitioning and LoD viewers; otherwise viewer perf and file size dominate.

For mini-mesh you can pass `--pipeline.model.max-gs-num <N>` after `train --preset splat`, or copy the preset to a
file of your own if you run the same budget repeatedly. `splat` keeps the 1M default and `splat-web` caps at 500k.

### 6.3 `rasterize_mode` and viewer compatibility

`--pipeline.model.rasterize-mode` toggles between gsplat’s two rendering modes:

- `classic` (default): screen-space `[0.3, 0.3]` Gaussian blur kernel, no opacity compensation. Matches the original
  3DGS paper; renders correctly in every Gaussian-splat viewer.
- `antialiased`: same dilation plus per-Gaussian opacity scaling by `sqrt(det(Σ_orig) / det(Σ_blurred))`. This is the
  2D side of Mip-Splatting and gives noticeably better quality at non-training resolutions (mobile zoom, distance,
  varying canvas size).

The trade-off is **render-time compatibility**: an antialiased-trained PLY only renders correctly in viewers that
apply the same compensation. The PLY format stores no flag for this; the receiver has to know.

Viewer support for the antialiased compensation (verified 2026-05):

| Viewer | Antialiased support | Notes |
|---|---|---|
| Nerfstudio’s own renderer | yes | renders training-time mode |
| Brush (Arthur Brussee) | yes (opt-in Mip render mode) | `SplatRenderMode::Mip` selects the AA shader variant (`#ifdef MIP_SPLATTING`, `COV_BLUR=0.3`); `Default` is classic |
| Spark (sparkjs.dev) | yes | AA-trained PLY: keep defaults (`blurAmount=0.3` applies the compensation, `preBlurAmount=0.0`). Classic-trained PLY: set `blurAmount=0.0, preBlurAmount=0.3`. |
| PlayCanvas Engine ≥ 2.13 | yes (opt-in) | `GSplatParams.antiAlias = true` |
| SuperSplat editor | partial | inherits from PlayCanvas Engine but does not enable `antiAlias` by default |
| Antimatter15 / Mkkellogg / older WebGL viewers | no | classic only; AA-trained PLY renders too bright on tiny splats |

Recommendation:

- For deliverables shipped as portable PLY to unknown viewers, stay with `classic`.
- When the target viewer is known and verified to support AA compensation (Spark, Brush, PlayCanvas with the flag),
  `antialiased` is the better quality choice.

**Important caveat**: Nerfstudio’s splatfacto only implements Mip-Splatting’s 2D opacity compensation, not the
persistent 3D covariance filter (the per-view sampling-rate computation that gets folded into Gaussian covariances
at training time). To get the full Mip-Splatting effect you need the upstream Mip-Splatting fork or a comparable
custom training pass.

`--pipeline.model.use-ppisp`, `use-calibration-warp` and `use-bilateral-grid` do not have this problem. They correct each
training photo's colours or distortion and are not written to the PLY, but `splatfacto` applies them only while training
and leaves them out of its own renders too, so a viewer shows the same as `ns-render`. The splats keep one common look, which can be a little
brighter or tinted compared with any single photo. [choosing_settings.md](choosing_settings.md#splats-and-nerf) has
the measured effect.

### 6.4 Scale regularization

`--pipeline.model.use-scale-regularization` adds the PhysGaussian anisotropy penalty: every 10 training steps it
pushes Gaussians whose `max_scale / min_scale > max_gauss_ratio` (default 10) back toward isotropy. It suppresses
the needle-like and pancake artifacts that cause spikes and streaks at grazing angles.

It is **off by default** in Nerfstudio for a reason:

- It can soften real thin geometry (wires, leaves, fur, mesh seams, hair).
- With `splatfacto-mcmc` it stacks on top of `mcmc_scale_reg`, which already penalises scale magnitude. The combined
  pressure on anisotropic detail compounds.

Workflow: train once without it, render in your target viewer, and only enable on a re-train if you see specific
needle/spike artifacts — typically around specular highlights, reflections, or sparse-view regions. Enabling
preemptively trades visible quality for an artifact you may not have had.

### 6.5 Splat export path

`scripts/export.sh` writes `splat.ply` for any model whose name contains `splat`, via `ns-export gaussian-splat`. It
does not run TSDF or Poisson auto-meshing for splat models; mesh extraction is a separate step. The exported PLY is
the deliverable, so the portability considerations in 6.3 apply directly.

`splatfacto-w-light` uses `scripts/export_splatfactow.py` for export. The exporter runs the W-light appearance MLP
once and writes a standard SH PLY, so web viewers do not need Splatfacto-W support. By default it bakes the mean
appearance embedding. To freeze a specific training-image appearance, use
`export --appearance-mode index --appearance-idx <N>`.

mini-mesh's SDF defaults also render with the mean appearance embedding rather than image 0's.
Regular splatfacto, splatfacto-mcmc and instant-ngp have no such control.

### 6.6 Blog and web embedding recipe

For splats embedded in a webpage where you control the renderer (Spark, Brush, PlayCanvas with `antiAlias=true`),
the `splat-web` preset trains antialiased and also writes SOG:

```bash
docker/run.sh /path/to/input train --preset splat-web --name blog-export
```

`scripts/export.sh` auto-routes splat models through `ns-export gaussian-splat`, so do not pass
`--method poisson|tsdf|pointcloud` for splat models. The flag accepts those values for NeRF/ngp exporters and
`orbit-frames` as an image-sequence render artifact.
For NeRF/ngp models, repeat the flag or use a comma-separated value when you want multiple outputs, e.g.
`export --method poisson,orbit-frames`.

`export --method orbit-frames` writes a finite RGB frame sequence to `orbit_frames/` for simple web widgets that snap
between views while the reader drags around the object. It uses Nerfstudio's `ns-render spiral --output-format images`
for NeRF/splat/ngp methods and SDFStudio's `sdf-render --traj spiral --output-format images` for NeuS/SDF methods. For
splat and SDF methods this is additive to the normal export; for NeRF/ngp methods it can be combined with mesh or point
exports using repeated or comma-separated `--method` values.

On the Spark side, keep the defaults (`blurAmount=0.3, preBlurAmount=0.0`); they already apply the opacity
compensation the AA-trained PLY expects. After export, compress `splat.ply` via SuperSplat’s compressed-PLY export
or SOGS/SPZ depending on viewer support; aim for 5–20 MB. Don’t ship uncompressed PLY — even 400k Gaussians is over
100 MB raw.

For “download and view in any viewer” deliverables, use the `splat` preset, which trains with classic
rasterization, and accept slightly softer rendering at non-training resolutions. In Spark, classic-trained PLY
needs `blurAmount=0.0, preBlurAmount=0.3`.

**Conservative cleanup before manual editing.** Preserve the raw PLY and make every spatial crop explicit.
`export.sh` writes cleanup results to `splat.clean.ply` rather than overwriting `splat.ply`; when an export
also carries an `uncropped/splat.ply`, use the uncropped file as the input to any later crop. Feeding an
OBB-cropped export into a second automatic crop removes geometry twice, which is rarely what you want.

For object-centric captures followed by a manual editing pass, the safe automatic default is crop-only:
`--crop-quantile 0.95` through `scripts/clean_sog.sh`. In the evaluated captures, SOR selected locally
isolated splats that often had no surviving coverage in their own footprint, while the scale quantile removed
large surface splats that bridged gaps. Both showed up as holes. A manual editor can remove the remaining noise;
it cannot recover an automatically deleted splat.

Keep the manual pass in PLY. Use `--skip-sog --ply-out-dir <dir>` while it is in progress, then encode SOG
once from the final PLY. Every extra sog->ply->sog round trip re-quantizes: SOG stores positions at 16 bits and
uses codebooks plus a k-means palette for other attributes and higher-order SH, so the format is lossy by design.

### 6.7 What the tuning experiments measured

These are results from matched runs on `gaudi_fountain`, the indoor object video and `figure_c`, not defaults inherited
from upstream. Read every LPIPS number here with the ceiling from `docs/evaluation.md`: an LPIPS win predicts a human
preference about two times in three, so these are LPIPS rankings rather than established perceptual rankings.

**Pass `sparse_pc.ply`.** Seeding from SfM points is the largest single win found and costs nothing: LPIPS 0.468 to
0.387 at 10k steps and 0.341 to 0.282 at 30k. Forgetting it once produced a quality gap that read like an RNG noise
floor for a day.

**30k steps pays on cluttered scenes, not clean ones.** On `gaudi_fountain`, 10k to 30k buys 0.105 LPIPS for 26 extra
minutes, about three times the per-image spread. On the transient-free indoor object video the same step buys 0.039
against a 0.039 to 0.049 spread. Longer training appears to spend the extra steps averaging out transients. 30k to 100k
buys 0.014 on gaudi, inside noise, so do not run 100k.

**`splatfacto-mcmc` beats the default ADC densification** on both scenes tested: 0.1838 against 0.1974 on the indoor
object video, 0.0361 against 0.0373 on `figure_c`. Small, same direction twice, no extra cost.

**`splatfacto-w` does not help these captures and its robust mask hurts.** Matched 30k triple on gaudi: mask on gives
0.331 LPIPS, mask off 0.295, plain seeded mcmc 0.282. Renders confirm the ranking rather than a metric artefact. The
mask is built for phototourism, where many unstructured views mean a masked pixel is still supervised elsewhere; a
video walkthrough puts the same person in dozens of consecutive frames, so masking removes all supervision for that
patch. Note that `-light` disables the mask by default, so a `splatfacto-w-light` run tests embeddings only.

**Appearance embeddings buy nothing on this data.** Exposure drift was measured across the staged scenes as the 5th to
95th percentile of log2 frame luminance. `figure_c` tops the range at 3.14 stops, and even there a matched 30k triple
ties: plain splatfacto 0.0373, `splatfacto-w-light` 0.0362, `splatfacto-mcmc` 0.0361, all inside a 0.028 spread. On the
indoor object video at 1.01 stops the embeddings cost 3.3 dB. They may still be worth having for a viewer with an
exposure control. Exposure drift also fails to predict reconstruction difficulty: `figure_c` has the most drift of any
scene and the best numbers of any scene measured.

**Opacity pruning is not free.** Paired per-frame testing moves LPIPS by 0.0007 on gaudi and 0.0059 on the indoor object
video at threshold 0.05, the same sign on every frame, with PSNR and SSIM agreeing. It was called free because the
marginal spread is 0.05 and 0.035, which buried it. From a 1M cap, 0.05 leaves 628k and 619k Gaussians, a cut of roughly
38% in both, and moves the image at the capture poses by 0.0032 and 0.0078 LPIPS against the unpruned export. Threshold
0.1 leaves 446k and 324k, cuts of 55% and 68%, and moves it by 0.020 and 0.054.

**Segmenting transients out of the loss removes them and puts streaks in their place.** Per-frame person masks (SAM 3
or RF-DETR) do remove the people from the render. Scored on the pixels excluded from both render and ground truth the
two runs tie, so the masking itself is not the cost. A walkthrough never sees the background behind a person from
another angle, so the freed Gaussians are unconstrained and the regions fill with smears. Better masks do not fix it:
higher recall makes the smears worse because more area lost supervision.

**Size: pick the container before touching the splats.** One cleaned 250k export (`gaudi_ceiling`, 224,367 Gaussians)
writes 55.6 MB as PLY, 5.9 MB as SPZ and 2.6 MB as SOG, all carrying three SH bands. That is a factor of twenty.
Pruning 38% of the Gaussians is a factor of 1.6 on whichever container you chose, and `max-gs-num` spans 23.8 MB to
232.9 MB from 100k to 1M. Order the levers accordingly: container, then `max-gs-num`, then pruning last.

**How to measure a change.** Two rules earned the hard way, both from `docs/evaluation.md`:

- Compare matched runs as paired per-frame data. `ns-eval` reports the mean and the marginal standard deviation, and
  that spread is dominated by how hard each frame is, which cancels in the differences.
- For any transform applied after training, score against the pre-transform export at the same poses rather than
  against the photographs, and render both sides to PNG. That comparison is exact and paired, and it separates the
  full pruning ladder where the photo-referenced distribution metrics invert. JPEG at quality 95 inflated the smallest
  rung seventeen times, and the contamination grows with the rung instead of sitting under everything as a constant.
  Use `--orbit-image-format png` whenever orbit frames feed a comparison.

## 7. Structure-from-motion backends

We compared the `sfm` methods on four synthetic scenes with exact cameras: three objects without a repeating pattern
(a mounted warrior, brass goblets, a flight helmet) and a ceramic vase whose pattern repeats every 90°. Each scene has
84 sharp frames of 1080x1440, rendered on a textured ground. The table gives the median rotation error in degrees and,
after the slash, how far the true object's points land from their true pixels when projected with the estimated cameras
(median, in pixels). Each value or pair is one run, so differences of a few hundredths of a degree mean little.

| `sfm` arguments | warrior | goblets | helmet | vase |
| --- | --- | --- | --- | --- |
| `--method colmap` | 0.03 / 0.1, 0.02 / 0.1 | 0.04 / 0.2, 0.04 / 0.5 | 0.14 / 0.7, 0.15 / 0.7 | 57, 56 (folded) |
| `--method glomap` | 0.03 / 0.1, 0.03 / 0.1 | 0.07 / 0.2, 0.07 / 0.3 | 0.10 / 0.8, 0.09 / 0.8 | 61, 61 (folded) |
| `--method colmap --extra` | 0.03 / 0.3 | 0.08 / 0.5 | 0.08 / 0.5 | 73 (folded) |
| `--method colmap --pair-prior mapanything` | 0.03 / 0.1 | 0.04 / 0.2 | 0.11 / 0.6 | 0.04 / 0.2, 0.02 / 0.4, 0.04 / 0.5 |
| `--method hloc` | 0.05 / 0.6 | 0.07 / 2.6, wrong, wrong | 0.08 / 0.5, 0.08 / 0.8 | 94 (folded) |
| `--method vggsfm` | 0.06 / 1.8, 0.06 / 1.6 | 0.16 / 3.9, 0.14 / 3.4 | 0.12 / 1.8, 0.13 / 1.8 | 0.18 / 3.9, 0.16 / 3.4 |
| VGGT with bundle adjustment (not in mini-mesh) | 0.06 / 1.2 | 0.22 / 3.3 | 0.15 / 2.1 | 0.16 / 3.5 |

- COLMAP and GLOMAP tie on the three objects without a repeating pattern, and `--extra` brings no consistent gain, so
  COLMAP with exhaustive matching stays the default for small image sets.
- `--pair-prior` keeps COLMAP's precision and repairs the vase, the only scene of eight that COLMAP folds. The numbers
  come from CPU features; plain COLMAP on the same features reaches 0.03 / 0.1, 0.05 / 0.3 and 0.11 / 0.4 on the first
  three scenes. We found the gate on these four scenes and then tested it on four others (two thermos flasks, a tripod
  burner, a knight on a round base). COLMAP gets those right without help, and the option raised their pixel error by
  0.01 to 0.22 px (one run each), so they show that it does little harm and say nothing about repairs.
- The gate has to compare full rotations. Viewing directions alone let false pairs through at 45 and 60°, because
  cameras a quarter turn apart look in similar directions when they film from high above. Mapping only the gated pairs
  repairs the vase too, but doubled to quadrupled the pixel error on the warrior, the helmet, the knight and one of the
  flasks, hence the second mapping. COLMAP's guided matching did not recover it on the helmet.
- MapAnything took 15 s to load and 11 s for 84 frames on an RTX 3090, with a peak of 10 GiB in tensors. That still ran
  out of memory under a limit of 11.2 GiB; 60 frames fit. Its own poses were about 5° off, so they are only good
  enough to choose pairs.
- Without the pair prior, only VGGSfM and VGGT get the vase right. The other methods fold its orbit
  ([troubleshooting.md](troubleshooting.md#all-frames-register-but-the-cameras-stack-up-on-one-side) shows how to spot
  that). VGGSfM pays for it with 2 to 16 times COLMAP's pixel error on the other objects, a focal length 0.5 to
  1.3% off and about 16.5 GiB of GPU memory, and its weights are CC BY-NC.
- HLoc is unreliable on the goblets. Two of three runs registered all 84 frames in one model with a focal length about
  70% off and rotations off by 47 and 126°. COLMAP and GLOMAP had no trouble with the scene, so try them first. In the
  first run on the goblets and on the helmet, HLoc itself kept a model of 2 frames; the table scores the 84-frame model
  that `dl_sfm.sh` now puts in its place.
- VGGT needed changes to run at all. Its demo (`demo_colmap.py --use_ba`, research weights) ran out of memory on
  a 24 GB GPU until we moved the backbone off the GPU before tracking and halved the tracker's chunk size. It then
  refused the bundle adjustment on all four scenes because at least one frame had fewer than 64 tracks within 8 px of
  the network's own prediction. The table shows a gate of 16 px, one seed. Before the adjustment the median errors are
  0.5 to 1.3°. Meta offers a VGGT checkpoint for commercial use (on request, not tested here), but the demo's tracker
  weights are CC BY-NC and its SuperPoint keypoints have a restrictive licence of their own.

Synthetic scenes from one renderer say little about blurred, badly lit or incomplete captures.

### A walkthrough that loses half of its frames

One real capture breaks most of the methods: two videos of a crashed aircraft in a forest, 424 frames at 1920x1080
(380 from a 134 s walk, 44 from a second clip), where the walk pushes through bushes halfway. Each row is one run of
`sfm` in the 0.10.0 image on a rented RTX 3090; hosts differed, so the minutes are rough. "Placed" counts the frames of
the largest model (long video / second clip). Models that were compared against the full one agree with it unless the
notes say otherwise.

| `sfm` arguments | placed | models | error | minutes | peak VRAM | result |
| --- | --- | --- | --- | --- | --- | --- |
| `--method colmap --matcher exhaustive` | 173 / 44 | 3 | 1.25 px | 63 | 1.9 GB | second half only |
| `--method colmap --matcher vocab_tree` | 173 / 44 | 3 | 1.26 px | 44 | 1.9 GB | second half only |
| `--method colmap --matcher sequential` | 173 / 44 | 3 | 1.21 px | 66 | 1.9 GB | second half, camera path broken |
| `--method glomap --matcher exhaustive` (the default here) | 173 / 44 | 1 | 1.38 px | 20 | 1.9 GB | second half only |
| `--method colmap --matcher exhaustive --extra` | none | | | over 60 | | stopped |
| `--method hloc --matcher sequential` (SuperPoint + SuperGlue) | 227 / 0 | 2 | 1.45 px | 39 | 2.1 GB | first half, slightly bent |
| `--method hloc --hloc_feature disk --hloc_matcher disk+lightglue --matcher sequential` | 173 / 44 | 4 | 1.42 px | 43 | 5.1 GB | second half |
| `--method hloc --hloc_feature aliked-n16 --hloc_matcher aliked+lightglue --matcher sequential` | **380 / 44** | **1** | 1.45 px | 54 | 5.9 GB | **all frames** |
| `--method vggsfm --matcher sequential`, 424 frames, and 78 around the gap | none | | | 19, 11 | 17 GB | bundle adjustment failed |
| `--method vggsfm --matcher exhaustive`, 78 around the gap | 56 / 22 | 1 | | 7 | 17 GB | all placed, poses wrong |
| `--method colmap --matcher exhaustive --pair-prior mapanything`, 59 around the gap | none | | | 5 | 9.5 GB | 23 placed, then failed |

- With HLoc, `--matcher sequential` pairs each frame with its 50 most similar frames by NetVLAD retrieval, not with its
  neighbours in time.
- HLoc's default is exhaustive matching with SuperGlue. That is 90,000 pairs here and was not run.
- ALIKED (BSD-3-Clause) and LightGlue (Apache-2.0) are free for commercial use, unlike HLoc's default SuperPoint and
  SuperGlue. The NetVLAD weights that retrieval downloads have terms of their own.
- GLOMAP agreed with the ALIKED model to 0.4° on the frames both placed, so the half it solved was right and merely
  incomplete. COLMAP's three models share no frames, so `model_merger` has nothing to join them with.
- Frames of the walk seen from far away agree with the close-up frames from 250 frames earlier, although the two share
  almost no tracks: the model is not folded.
- This is one scene and one run per row. It shows that learned features can carry a walk that SIFT loses, not that
  ALIKED is better in general: see the folded and failed orbits above.

## References

1. [NeuS: Learning Neural Implicit Surfaces by Volume Rendering](https://arxiv.org/abs/2106.10689)
2. [Ref-NeRF: Structured View-Dependent Appearance](https://arxiv.org/abs/2112.03907)
3. [Instant NGP: Multiresolution Hash Encoding](https://arxiv.org/abs/2201.05989)
4. [Neuralangelo: High-Fidelity Neural Surface Reconstruction](https://arxiv.org/abs/2306.03092)
5. [Mip-NeRF 360: Unbounded Anti-Aliased NeRF](https://arxiv.org/abs/2111.12077)
