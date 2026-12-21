# BRDF and Shading Effects Cheat Sheet

This document summarizes the main shading / BRDF effects we discussed and how they relate to SDFStudio-style configs
(`--pipeline.model.sdf-field.*`). It also lists representative papers for deeper reading, especially works that try to
explicitly model some of these effects in neural fields, reports what mini-mesh's PBR mode measured on the lit
synthetic scenes (section 6), and collects the papers that bear on the questions still open (section 7).

> Superseded on 2026-12-21 by [choosing_settings.md](choosing_settings.md) for which settings to use. This report
> keeps the measurements as they were taken. The sdfstudio fork has since replaced the Ref-NeRF flags of section 5
> with `--pipeline.model.sdf-field.appearance {radiance,reflective,pbr}`, where `reflective` is the core set
> without geometry features in the specular part; the other flags are gone.

---

## 1. Core Shading and BRDF Concepts

- **BRDF (Bidirectional Reflectance Distribution Function)**  
  Describes how light is reflected at a surface as a function of incident and outgoing directions. A BRDF encodes the
  “material” independent of lighting and geometry.

  - Classic intros:  
    - Pharr, Jakob, Humphreys – *Physically Based Rendering (PBRT)*, 3rd ed.  
    - Nicodemus et al. – *Geometrical Considerations and Nomenclature for Reflectance*.

- **Diffuse reflection / Lambertian shading**  
  Ideal matte reflection; outgoing radiance is independent of view direction, proportional to `max(0, n·l)`.

  - Oren, Nayar – *Generalization of Lambert's Reflectance Model* (Oren–Nayar BRDF).

- **Specular reflection / highlights**  
  Mirror-like component concentrated near the reflection direction; responsible for shiny highlights.

  - Early microfacet: Torrance, Sparrow – *Theory for Off-Specular Reflection*.  
  - Practical game/PBR overview: Karis – *Real Shading in Unreal Engine 4*.

- **Diffuse vs specular separation (albedo vs highlights)**  
  Modeling color as a sum of a view-independent “albedo” term and a view-dependent specular term.

  - NeRFactor: Zhang et al. – *NeRFactor: Neural Factorization of Shape and Reflectance under Unknown Illumination*.  
  - Neural Reflectance Fields: Bi et al. – *Deep Reflectance Volumes* / related NeRF-based reflectance works.

- **Specular tint / metallic vs dielectric behavior**  
  Colored specular (metals) vs nearly white specular (dielectrics); in PBR often controlled by a metallic factor and
  F₀ (base reflectivity).

  - Burley – *Physically-Based Shading at Disney*.  
  - Burley – *Extending the Disney BRDF to a BSDF with Integrated Subsurface Scattering*.

- **Roughness**  
  Parameter controlling microfacet orientation distribution. Low roughness → sharp highlights; high roughness → wide,
  blurred highlights.

  - Heitz – *Understanding the Masking-Shadowing Function in Microfacet-Based BRDFs*.  
  - Heitz – *A Survey of Microfacet Models for Rough Surfaces*.

- **Microfacet BRDF models (GGX, Beckmann, etc.)**  
  Physically-based specular models using a normal distribution function (NDF), masking–shadowing, and Fresnel.

  - Walter et al. – *Microfacet Models for Refraction through Rough Surfaces*.  
  - PBRT book again for detailed derivations.

- **Masking–shadowing (geometry term)**  
  Microfacets self-occlude each other, reducing visible specular energy especially at grazing angles.

- **Energy conservation & reciprocity**  
  Physical constraints on BRDFs: total reflected energy ≤ incoming, and swapping light/view directions leaves the BRDF
  unchanged.

---

## 2. Angular / View-Dependent Effects

- **Angle of incidence / `n·v` term**  
  Cosine of the angle between surface normal and view direction; used in shading, foreshortening, Fresnel, and
  orientation losses.

- **Foreshortening**  
  Apparent shrinking / darkening of surfaces as they tilt away from the viewer; mathematically tied to cosines like
  `n·v` or `n·l`.

- **Limb darkening**  
  Generic term for surfaces or objects appearing darker near silhouettes (grazing angles), due to angular effects and
  transport.

- **Fresnel effect**  
  Reflectance increasing at grazing angles; often approximated in graphics by Schlick’s formula.

  - Schlick – *An Inexpensive BRDF Model for Physically-based Rendering*.  
  - Also discussed extensively in PBRT and Disney/UE4 shading notes.

- **View-dependent appearance / view-dependent radiance**  
  Color changes with view direction even for fixed illumination, encompassing specular, Fresnel, anisotropy, etc.

  - Mildenhall et al. – *NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis*.  
  - Barron et al. – *Mip-NeRF* and *Mip-NeRF 360* (better anti-aliasing and unbounded scenes).

---

## 3. Reflection, Refraction, Environment

- **Reflection law (mirror reflection direction)**  
  Outgoing direction `r = v - 2 (n·v) n`; governs where specular highlights and mirror reflections appear.

- **Environment reflections / environment mapping**  
  Reflective objects showing the surrounding scene; often modeled with environment maps or image-based lighting.

  - Ramamoorthi, Hanrahan – *An Efficient Representation for Irradiance Environment Maps*.  
  - Debevec – *Rendering Synthetic Objects into Real Scenes* (light probes).

- **Refraction / transmission**  
  Light bending when passing between media (Snell’s law), plus internal transmission.

  - Walter et al. – *Microfacet Models for Refraction through Rough Surfaces*.  
  - Neural fields with refraction: e.g. Guo et al. – *NeRFReN: Neural Radiance Fields with Reflections and Refractions*.

- **Transparent / refractive objects**  
  Glass, water, etc. require modeling multiple interfaces, refraction, and internal reflections. Standard NeRF/SDF
  pipelines (including SDFStudio/mini-mesh) largely treat these as “out of scope”.

- **Subsurface scattering**  
  Light entering a translucent medium, scattering internally, and exiting at nearby points (skin, wax, marble).

  - Jensen et al. – *A Practical Model for Subsurface Light Transport*.  
  - RenderMan/Disney subsurface models in Burley’s work.

- **Volumetric light transport**  
  Light absorption, scattering, and emission in participating media (fog, smoke, semi-transparent volumes). NeRF’s
  volumetric rendering is a simplified version of this.

  - Kajiya, Von Herzen – *Ray Tracing Volume Densities*.  
  - NeRF again for the simplified volumetric rendering integral.

---

## 4. NeRF / SDF-Specific Modeling Topics

- **SDF normals (`∇SDF`) and geometric gradients**  
  Deriving surface normals from the gradient of a signed distance function; used heavily in NeuS/SDFStudio.

  - Wang et al. – *NeuS: Learning Neural Implicit Surfaces by Volume Rendering for Multi-view Reconstruction*.  
  - Yariv et al. – *VolSDF: Volume Rendering of Signed Distance Functions*.

- **View-direction encoding vs reflection-direction encoding**  
  Feeding the color network either encoded view directions or encoded reflection directions (or both).

  - Mildenhall et al. – *NeRF* (view-direction encoding).  
  - Verbin et al. – *Ref-NeRF: Structured View-Dependent Appearance for Neural Radiance Fields* (reflection dirs,
    diffuse/specular split, tint, `n·v`).

- **Diffuse/specular decomposition in neural fields (Ref-NeRF-style)**  
  Architectures that explicitly separate diffuse and specular components to stabilize geometry + appearance learning.

  - Verbin et al. – *Ref-NeRF*.  
  - Boss et al. – *NeRD: Neural Reflectance Decomposition from Image Collections*.  
  - Zhang et al. – *NeRFactor* (factorization of shape, reflectance, and lighting).

- **Learned roughness and material parameters in NeRF-like models**  
  Predicting roughness, metallic, or other material parameters inside a neural field and using them in a BRDF head.

  - Srinivasan et al. – *NeRV: Neural Reflectance and Visibility Fields for Relighting and View Synthesis*.  
  - Boss et al. – *NeRD*; Hasselgren et al. – *Neural Reflectance Fields*.  
  - Recent “neural PBR” works that combine NeRF with explicit microfacet BRDFs.

- **Lighting / environment estimation in neural fields**  
  Some methods explicitly estimate lighting (environment maps or spherical harmonics) jointly with geometry and
  reflectance.

  - Martin-Brualla et al. – *NeRF in the Wild* (NeRFW).  
  - Srinivasan et al. – *NeRV*.  
  - Boss et al. – *NeRD*.

---

## 5. How This Relates to SDFStudio Flags

In SDFStudio/mini-mesh, the following SDF field flags are loosely inspired by Ref-NeRF and related works:

### Core flags

- `use_diffuse_color`
  Approximates a diffuse/specular decomposition: diffuse color predicted from geometry features; specular learned in
  the view-dependent MLP. Conceptually similar to Ref-NeRF's "diffuse color" head.

- `use_reflections`
  Uses reflection directions as part of the view encoding, following Ref-NeRF's reflection-direction encoding. This
  strongly couples specular highlight position to geometry and normals.

- `use_n_dot_v`
  Supplies `n·v` directly to the color MLP, making Fresnel-like ramps and limb-darkening behavior much easier to learn.
  Ref-NeRF also uses such angular cues.

- `use_fresnel_term`
  Appends a Schlick-style Fresnel scalar as an extra input to the color MLP. More explicit than `use_n_dot_v` for
  Fresnel effects.

- `enable_pred_roughness`
  Predicts a roughness in `[0, 1]`. With `use_reflections=True`, it mixes view-direction and reflection-direction
  encodings. In the current SDFStudio fork, roughness map export also depends on `use_diffuse_color=True`. This is a
  very lightweight proxy for roughness-dependent specular behavior; it is **not** a full analytic microfacet BRDF.

### Material-specific flags

- `use_specular_tint` (**metals only**)
  Adds a learned RGB tint to the specular component, analogous to metallic/colored specular behavior in Disney/UE4
  shading. **Do not use for dielectric materials** (plastic, ceramics) which have white/neutral specular.

- `specular_exclude_geo_features` (requires `use_diffuse_color=True`)
  Excludes geometry features from the specular MLP, forcing the specular branch to be purely view-dependent. All
  spatial color variation goes through diffuse. **Recommended for uniform plastic surfaces like lego.**

- `use_roughness_gated_specular` (requires `enable_pred_roughness=True` + `use_diffuse_color=True`)
  Gates the specular contribution by `(1 - roughness)`, so rough surfaces have minimal specular and smooth surfaces
  have full specular. Enforces physical constraint: rough surfaces scatter diffusely.

### Advanced flags

- `use_roughness_in_color_mlp` (requires `enable_pred_roughness=True`)
  Appends the predicted roughness scalar as an extra input to the color MLP, allowing view-dependent appearance to
  condition on roughness.

- `learned_specular_scale` (requires `use_diffuse_color=True`)
  Replaces the fixed 0.5 specular multiplier with a learned per-point value in `[0, 1]`, allowing the network to
  control specular intensity spatially.

- `roughness_blend_space` (requires `enable_pred_roughness=True` + `use_reflections=True`)
  Controls where to mix view/reflection signals: `"encoding"` (default) encodes separately then blends features;
  `"direction"` blends raw directions first then encodes once.

### Summary table

| Flag | Purpose | Requires | Use for |
|------|---------|----------|---------|
| `use_diffuse_color` | Diffuse/specular split | — | Most scenes |
| `use_reflections` | Reflection-direction encoding | — | Glossy scenes |
| `use_n_dot_v` | Angle of incidence input | — | Most scenes |
| `use_fresnel_term` | Explicit Schlick Fresnel | — | Shiny surfaces |
| `enable_pred_roughness` | Predict roughness [0,1] | Reflection blend: `use_reflections`; export: `use_diffuse_color` | Gloss variation |
| `use_specular_tint` | Colored specular | — | **Metals only** |
| `specular_exclude_geo_features` | Purely view-dependent specular | `use_diffuse_color` | Uniform plastic |
| `use_roughness_gated_specular` | Gate specular by (1-roughness) | `enable_pred_roughness` + `use_diffuse_color` | Plastic |
| `use_roughness_in_color_mlp` | Feed roughness to color MLP | `enable_pred_roughness` | Complex appearance |
| `learned_specular_scale` | Per-point specular intensity | `use_diffuse_color` | Variable specularity |
| `roughness_blend_space` | "encoding" or "direction" | `enable_pred_roughness` + `use_reflections` | Tuning |

These flags give you Ref-NeRF-style signals and biases inside an SDF-based model, while the rendering itself stays
learned by an MLP: they add no explicit microfacet BRDF, environment light or physical constraint.

### PBR mode

PBR mode replaces the learned colour MLP with an explicit model. The measurements below ran it on neus-facto with
masked data; mini-mesh's object presets now train it on `neus-grid`. In the fork's terms:

- `--pipeline.model.sdf-field.appearance pbr` predicts base colour, roughness and metallic, lights them with one
  learned environment shared by all images, and shades them with the split-sum approximation;
- `--pipeline.model.pbr-occlusion True` traces the SDF to find which light directions the object itself blocks
  (as in NeRO) and gives those an indirect light (the `asset-pbr` preset).

The export writes a base colour map, a normal map, and roughness and metallic in an ORM map.

---

## 6. PBR mode on the lit scenes

The benchmark's lit tier renders seven Poly Haven objects (a glazed ceramic vase, brass goblets, a steel thermos, a
plastic thermos, a Bunsen burner, binoculars and a chrome lighter) under one indoor environment map. Base colour is
PSNR against the asset's after one brightness scale per run, roughness and metallic are mean absolute errors against
the asset's maps, and the relit score renders each result under two environments no run trained on.

PBR mode's base colour beats mini-mesh's photo texture by 2.7 to 6.0 dB on five of the seven objects and loses on the
vase (10.7 against 12.1 dB) and the lighter (15.2 against 17.2). Relit, it beats the photo texture on all seven
objects under both environments, by 0.2 to 6.6 dB. It finds the brass's metal (metallic error 0.14) and reads the
mirror-like lighter as a dielectric (metallic error 0.78). For base colour alone, IDArb baked onto the
mesh does better on everything except dark or mirror-like metal; the comparison is in
[recon_and_generation.md](recon_and_generation.md#what-to-use-when).

### The roughness floor

Without occlusion, PBR mode put the vase at roughness 0.36 and the brass at 0.53, where the assets have 0.09 and
0.14, and on pixels whose normals lie within 1° of the truth it still sat at 0.33 and 0.37. We tested the causes on
the vase one at a time:

- the starting value: from 0.1 instead of 0.5, roughness climbs back to 0.34;
- the light's band limit: spherical harmonics up to degree 16 instead of 8 end at 0.367;
- one light per image: a single light for all images makes the vase rougher (0.602), because the per-image lights
  had fitted reflections no distant light holds across views;
- the textured ground plane, masked out of the loss but reflected in about two thirds of the vase's pixels: removing
  it takes roughness from 0.602 to 0.329 and metallic from 0.204 to 0.010 (asset 0.005), half the excess and all of
  the false metal;
- the renderer's denoiser (0.327 on raw 512-sample renders) and the asset's normal map (0.328 without it): no
  effect.

Fitted with the vase's exact geometry and base colour, the same shading model lands at 0.09 to 0.13. Two things NeuS
adds lift it again. Pixels whose reflection hits the vase itself, mostly inside it, where a distant light cannot
darken anything, raise it to 0.15 to 0.28; NeuS's own normals, a median 0.8° off, raise it to 0.13 to 0.24. PBR
mode's roughness therefore tracks the light its shading cannot model and its normal error. Real captures on a
textured table have the same near field.

### Occlusion and the mask loss

Occlusion lowers the roughness error on the vase, brass and steel thermos (0.27 to 0.14, 0.40 to 0.31, 0.12 to 0.07)
and raises the brass's and the thermos's base colour by 0.7 and 1.2 dB before scaling, so PBR mode traces it by
default. The vase keeps its low base colour: every PBR run seals it with a lid at the rim, and with no depth cue in
the dark cavity the lid's base colour carries the darkness. A plain NeuS run raises the vase's floor to a fifth of
its depth, while Pixal3D keeps the opening.

The foreground-mask loss had counted the background model's opacity as the object's, so background density could
stand in for a hole in the surface. Counting the object's opacity alone leaves the material scores where they were:
base colour within 0.5 dB on all seven objects (vase 10.7 to 10.8, brass 17.3 to 16.8), relit within 0.5 dB, and
roughness and metallic errors within 0.034. We keep the fix as the correct loss.

### Closed routes

A fit of base colour and roughness in texture space, with a GGX model and an estimated light, on the finished mesh.
Given the vase's true mesh and light, it reaches 22.7 dB base colour (PBR mode 10.7) and a roughness error of 0.128.
On PBR mode's mesh with a light estimated as spherical Gaussians, it ties PBR mode on the vase (10.8 against 10.7)
and loses on the brass (13.1 against 17.3) and the steel thermos (19.0 against 20.2). Estimating the light is the
step that fails: the joint fit bakes shading into the base colour.

TensoIR, a full inverse renderer, on the vase. 80,000 iterations (3.2 hours, 9.0 GB) give 14.7 dB base colour,
against 23.3 for the IDArb bake on the NeuS mesh, and a mean roughness of 0.76 where the glaze has 0.09. TensoIR
integrates the light over 512 directions, one per cell of a 16 by 32 grid, about 11° apart, and a lobe as sharp as
the glaze's falls inside one cell, which likely makes the fit prefer a rough surface (we have not run a finer grid).
Its BRDF is dielectric only, so it cannot represent metal either. NeILF++ did not run.

IDArb's roughness and metallic as priors in PBR mode's training bring its roughness error down to IDArb's level
(brass 0.314 to 0.073), but the brass loses base colour, and relighting gains nothing; baking IDArb after training
does better. Taking the light from below from the photographed support plane trades base colour against light
brightness, with no net gain.

### Still open

- Metallic. No source we tried is reliable: Pixal3D calls the binoculars and the Bunsen burner metal (metallic error
  0.58 and 0.60), and PBR mode and IDArb put the steel thermos at about half metal where the asset has 0.77.
- Brightness. Under one lighting, base colour and light trade off; neither IDArb's nor Pixal3D's base colour fixes
  the scale (both sit at 0.55 to 0.75 of the asset's), which is why every score above fits one brightness scale.
- The near field. The ground plane and the object's own interreflection lift roughness and fake metal on the lit
  scenes, and a real capture adds a textured table.

Among the per-image estimators, IDArb comes closest on the held-out lit frames (roughness error 0.079, 0.074 and
0.052 on the vase, brass and steel thermos). Marigold-IID scores 0.168 to 0.171 and calls the ceramic vase 30% metal,
and MVInverse, a scene-level model under a non-commercial licence, misreads the isolated objects (brass base colour
5.7 dB).

---

## 7. Further reading for the open questions

Near-field light and interreflection:

- Yao et al. – *NeILF: Neural Incident Light Field for Physically-based Material Estimation* (ECCV 2022), and NeILF++,
  which makes the incident light field inter-reflectable and adds an SDF.
- Wu et al. – *NeFII: Inverse Rendering for Reflectance Decomposition with Near-field Indirect Illumination*
  (CVPR 2023).
- Jin et al. – *TensoIR: Tensorial Inverse Rendering* (CVPR 2023), which reads indirect light from the radiance field
  at the secondary hit.
- PBIR-NIE, whose Envmap++ is a parallax-aware, non-distant environment map.

Light, roughness and their ambiguity:

- Ramamoorthi, Hanrahan – *A Signal-Processing Framework for Inverse Rendering* (SIGGRAPH 2001).
- Zhang et al. – *PhySG: Inverse Rendering with Spherical Gaussians for Physics-based Material Editing and
  Relighting* (CVPR 2021); its spherical-Gaussian light is the one the texture-space fit used.
- Zhang et al. – *IRON: Inverse Rendering by Optimizing Neural SDFs and Materials from Photometric Images* (CVPR 2022).
- Sun et al. – *Neural-PBIR Reconstruction of Shape, Material, and Illumination* (ICCV 2023).
- Wu et al. – *PBR-NeRF: Inverse Rendering with Physics-Based Neural Fields* (2025), the source of the fork's
  NDF-weighted specular loss.

Per-image material estimators: [IDArb](https://arxiv.org/abs/2412.12083), [Marigold-IID](https://arxiv.org/abs/2505.09358),
MVInverse, and StableIntrinsic, which reports a lower roughness error than IDArb but has released no code. LaFiTe and
NaTex predict roughness and metallic conditioned on the albedo.

The shading model itself:

- Karis – *Real Shading in Unreal Engine 4*,
  [course notes](https://blog.selfshadow.com/publications/s2013-shading-course/karis/s2013_pbs_epic_notes_v2.pdf):
  the metal-rough workflow that glTF uses.
- [LearnOpenGL, PBR theory](https://learnopengl.com/PBR/Theory): GGX, Schlick Fresnel and the geometry term in code.
- Burley – *Physically-Based Shading at Disney*,
  [course notes](https://media.disneyanimation.com/uploads/production/publication_asset/48/asset/s2012_pbs_disney_brdf_notes_v3.pdf).
- Zhao, Jakob, Li – *Physics-Based Differentiable Rendering*,
  [SIGGRAPH 2020 course](https://courses.shuangz.com/pbdr-course-sg20/).
