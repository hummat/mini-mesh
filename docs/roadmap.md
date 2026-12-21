# Roadmap

Implementation roadmap for mini-mesh and its upstream forks.
Tracked on the [project board](https://github.com/users/hummat/projects/4).

The December 2026 research round on reconstruction quality, speed and materials is written up in
[recon_and_generation.md](recon_and_generation.md#the-december-2026-experiments), with the
material measurements in [brdf_and_shading_effects.md](brdf_and_shading_effects.md#6-pbr-mode-on-the-lit-scenes).
What it shipped and the directions it left open are below.

## Dependency Graph

```
                    ┌──────────────────────────────────────────────┐
                    │              sdfstudio fork                   │
                    │  #11 anneal-beta ──┐                         │
                    │  #12 focus center ─┤── quality fixes (Ph.1)  │
                    │  #13 bakedsdf priors┘                        │
                    │  #14 audit branches ──── low-effort (Ph.1)   │
                    │  #10 BRDF/PBR ────────── done (v0.11.0)      │
                    └────────────┬─────────────────────────────────┘
                                 │ enables
                    ┌────────────▼─────────────────────────────────┐
                    │               mini-mesh                       │
                    │                                               │
                    │  Phase 1 ─────────────────────────────────── │
                    │  #10 resume training             done         │
                    │                                               │
                    │  Phase 2 ─────────────────────────────────── │
                    │  #11 PBR textures    done (PBR mode)         │
                    │  #13 Gaussian surface recon ← #8       P2    │
                    │  #6  retopology                        P2    │
                    │                                               │
                    │  Phase 3 ─────────────────────────────────── │
                    │  #14 hybrid SDF→GS   ← #13, blocked   P3    │
                    │  #15 GS densification                  P3    │
                    │  #16 Blender integration                P3    │
                    │  #5  E2E validation                    P3    │
                    └───────────────────────────────────────────────┘
```

## Completed with the December 2026 research round

Together with version 0.11.0 of the sdfstudio fork:

| Change | Where it is measured |
|--------|----------------------|
| PBR mode (now the object presets' colour head): neus-facto with a metallic-roughness colour model and occlusion on masked data, exporting base colour, ORM and normal maps | [brdf_and_shading_effects.md](brdf_and_shading_effects.md#6-pbr-mode-on-the-lit-scenes) |
| Masked runs keep the background model and mixed precision; the foreground-mask loss counts the object's opacity alone | [recon_and_generation.md](recon_and_generation.md#speed), item 3 |
| SDF exports drop small components the masks do not support and cut the mesh at the table plane, by default | [recon_and_generation.md](recon_and_generation.md#miniatures), item 7 |
| SDF exports bake the normal map from finite differences, by default | same, item 7 |
| `--delight idarb`: IDArb's per-view base colour, roughness and metallic baked onto the mesh (optional; skip it for dark or mirror-like metal) | [recon_and_generation.md](recon_and_generation.md#what-to-use-when) |
| Benchmark: base-colour, roughness and metallic scores, a relit score, a silhouette pose check, and downloadable scenes | [benchmark.md](benchmark.md) |

## Open research directions

Each is described in [recon_and_generation.md](recon_and_generation.md#later).

- A trained adapter (LoRA) that pins TRELLIS.2 to the reconstruction; training-free pinning hands over NeuS's errors.
- A hole fill gated on a generator's occupancy, so that unseen hollows close only where the object is solid.
- IDArb in Pixal3D's material stage, for a de-lit colour on the parts no camera saw.
- Transparent captures, which TRELLIS.2's opacity channel could represent and NeuS cannot.
- Pixal3D as a fast path for glossy, one-sided or quick captures, once its mesh registers to the SfM cameras.

## Phase 1: Foundation & Unblocking

Independent work streams that unblock everything downstream.

### Completed in v0.4.0

| Issue | Repo | Summary |
|-------|------|---------|
| [#7](https://github.com/hummat/mini-mesh/issues/7) | mini-mesh | Added nvdiffrast to Docker image for GPU-accelerated texturing |
| [#8](https://github.com/hummat/mini-mesh/issues/8) | mini-mesh | Added gsplat to Docker image (built as a wheel in the builder stage) |

### Completed on main

| Issue | Repo | Summary |
|-------|------|---------|
| [#10](https://github.com/hummat/mini-mesh/issues/10) | mini-mesh | Added `train --resume` / `--resume-step` for SDFStudio and Nerfstudio checkpoints |

### SDFStudio quality fixes

| Issue | Repo | Summary |
|-------|------|---------|
| [sdfstudio#11](https://github.com/hummat/sdfstudio/issues/11) | sdfstudio | Add anneal-beta option to base surface model |
| [sdfstudio#12](https://github.com/hummat/sdfstudio/issues/12) | sdfstudio | Add focus centering method to dataparser |
| [sdfstudio#13](https://github.com/hummat/sdfstudio/issues/13) | sdfstudio | Add depth/normal prior support to BakedSDF |
| [sdfstudio#14](https://github.com/hummat/sdfstudio/issues/14) | sdfstudio | Audit upstream branches for unmerged features |

Three upstream PR ports (#11-#13) that improve SDF reconstruction quality. #14 is a low-effort audit that may surface free features.

### Suggested order (if sequential)

1. sdfstudio #11, #12, #13 — small, well-scoped upstream ports
2. mini-mesh #10 (resume) — done on main

The remaining tracks are independent and can be parallelized.

## Phase 2: PBR & Gaussian Surface Recon

Requires Phase 1 completion for key dependencies.

### PBR pipeline

| Issue | Repo | Summary | Status |
|-------|------|---------|--------|
| [sdfstudio#10](https://github.com/hummat/sdfstudio/issues/10) | sdfstudio | Integrate BRDF/PBR into training pipeline | Done: PBR colour model with occlusion (fork v0.11.0) |
| [#11](https://github.com/hummat/mini-mesh/issues/11) | mini-mesh | **Tracking issue**: PBR texture extraction and BRDF-aware training | Done as PBR mode (the object presets) and the `--delight idarb` bake |
| [#19](https://github.com/hummat/mini-mesh/issues/19) | mini-mesh | glTF/GLB exporter with PBR channels (basecolor / ORM / normal) | Done: PBR mode exports all three |
| [#20](https://github.com/hummat/mini-mesh/issues/20) | mini-mesh | UV-space multi-view texel observation builder | Prototyped; the texture-space route is closed (below) |
| [#23](https://github.com/hummat/mini-mesh/issues/23) | mini-mesh | Differentiable GGX dielectric BRDF + UV-space optimizer | Prototyped; closed |
| [#24](https://github.com/hummat/mini-mesh/issues/24) | mini-mesh | Per-view environment lighting estimator (SH + Spherical Gaussians) | Prototyped; closed |
| [#21](https://github.com/hummat/mini-mesh/issues/21) | mini-mesh | PBR-NeRF energy conservation + NDF-weighted specular loss | NDF-weighted loss in the fork, untested on the lit scenes; the energy loss is zero under split-sum shading |
| [#22](https://github.com/hummat/mini-mesh/issues/22) | mini-mesh | Evaluate TensoIR / NeILF++ as inverse-rendering backends | TensoIR evaluated and dropped; NeILF++ not run |

The texture-space fit (#20, #23, #24) reaches 22.7 dB base colour on the lit vase given the true mesh and light, but
with an estimated light it ties PBR mode on the vase and loses on the brass and the steel thermos. TensoIR gives
14.7 dB on the vase against 23.3 for the IDArb bake. Details in
[brdf_and_shading_effects.md](brdf_and_shading_effects.md#closed-routes).

### Gaussian surface reconstruction

| Issue | Repo | Summary | Depends on |
|-------|------|---------|------------|
| [#13](https://github.com/hummat/mini-mesh/issues/13) | mini-mesh | Support Gaussian-based surface recon (2DGS, SuGaR, DN-Splatter) | #8 |

Extends the pipeline to extract meshes from Gaussian methods, not just SDF. Requires updating `train.sh` routing and `export.sh`.

### Mesh quality

| Issue | Repo | Summary | Depends on |
|-------|------|---------|------------|
| [#6](https://github.com/hummat/mini-mesh/issues/6) | mini-mesh | Optional mesh retopology step (quad-dominant remeshing) | — |

Independent, but more valuable after PBR export exists (clean topology improves texturing).

## Phase 3: Research & Integration

Forward-looking features, some research-grade. Less deterministic timelines.

| Issue | Repo | Summary | Depends on |
|-------|------|---------|------------|
| [#14](https://github.com/hummat/mini-mesh/issues/14) | mini-mesh | Hybrid SDF→Gaussian pipeline | #13 |
| [#15](https://github.com/hummat/mini-mesh/issues/15) | mini-mesh | Surface-aware Gaussian densification strategies | #13 |
| [#16](https://github.com/hummat/mini-mesh/issues/16) | mini-mesh | Blender integration for viewing/artistic workflows: opening exports and camera paths is documented in [blender.md](blender.md); a mini-mesh add-on is open | — |
| [#5](https://github.com/hummat/mini-mesh/issues/5) | mini-mesh | End-to-end validation with ground truth meshes | — |

Note: #5 (E2E validation) and #16 (Blender) have no hard dependencies and could be pulled earlier if prioritized.
