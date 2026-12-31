# Dependencies and licences

mini-mesh builds on several open-source projects. We maintain active forks of
libraries where upstream is stale or we need faster iteration.

| Component | Upstream | Fork | Role | Licence |
|-----------|----------|------|------|---------|
| **SDFStudio** | [autonomousvision/sdfstudio](https://github.com/autonomousvision/sdfstudio) | [hummat/sdfstudio](https://github.com/hummat/sdfstudio) | NeuS/VolSDF surface reconstruction, mesh extraction, texture baking. Fork modernizes PyTorch and adds RTX 40XX support, a foreground mask loss on the object's opacity, a bfloat16 NeRF background so mixed precision trains with or without a background model, a PBR colour model with ray-traced occlusion and PBR texture export (base colour + ORM), finite-difference normal baking (`sdf-texture-mesh --normal-fd-step`), masks from the image alpha channel (`"fg_mask_from_alpha": true` in `transforms.json`) and optional monocular normal priors. | Apache-2.0 |
| **IDArb** | [Lizb6626/IDArb](https://github.com/Lizb6626/IDArb) | — | Multi-view albedo, roughness and metallic prediction for `export --delight idarb`. | Code MIT. **The weights state no licence** |
| **nerfstudio** | [nerfstudio-project/nerfstudio](https://github.com/nerfstudio-project/nerfstudio) | [hummat/nerfstudio](https://github.com/hummat/nerfstudio) | NeRF and Gaussian splatting training + export. Fork fixes deprecated PyTorch imports. | Apache-2.0 |
| **BiRefNet** | [ZhengPeng7/BiRefNet](https://github.com/ZhengPeng7/BiRefNet) | — | Background masking (`--mask rembg`), run by [rembg](https://github.com/danielgatis/rembg), which falls back to U²-Net (Apache-2.0) on the CPU. | MIT, code and weights; rembg MIT |
| **SAM 3** | [facebookresearch/sam3](https://github.com/facebookresearch/sam3) | — | Text-prompted segmentation for background masking (`--mask sam3`), run through Hugging Face transformers. The `facebook/sam3` weights are gated. | SAM License (commercial use allowed, with use restrictions) |
| **VGGSfM** | [facebookresearch/vggsfm](https://github.com/facebookresearch/vggsfm) | [hummat/vggsfm](https://github.com/hummat/vggsfm) | Deep-learning SfM. Fork makes it pip-installable and fixes CUDA compatibility. | **CC BY-NC 4.0, non-commercial**, code and weights |
| **HLoc CLI** | — | [hummat/hloc-cli](https://github.com/hummat/hloc-cli) | CLI wrapper for [Hierarchical-Localization](https://github.com/cvg/Hierarchical-Localization) deep-learning SfM. | Apache-2.0, as is HLoc. **Its default SuperPoint and SuperGlue are non-commercial** |
| **COLMAP** | [colmap/colmap](https://github.com/colmap/colmap) | — | Classical SfM (feature extraction, matching, mapping) | BSD-3-Clause. Its bundled GPU SIFT, **SiftGPU, is licensed for educational, research and non-profit use only**; `sfm --extra` runs COLMAP on the CPU without it (much slower) |
| **GLOMAP** | [colmap/glomap](https://github.com/colmap/glomap) | — | Global SfM mapper (faster alternative to COLMAP's incremental mapper) | BSD-3-Clause |
| **Instant Meshes** | [wjakob/instant-meshes](https://github.com/wjakob/instant-meshes) | none | Quad-dominant remeshing for `export --retopo instant` | BSD-3-Clause |
| **glTF Transform** | [donmccurdy/glTF-Transform](https://github.com/donmccurdy/glTF-Transform) | none | Compresses the export's web copy | MIT |
| **Draco** | [google/draco](https://github.com/google/draco) | none | Decoder in the app for Draco-compressed models, as three.js ships it | Apache-2.0 |
| **MoGe-3** | [microsoft/MoGe](https://github.com/microsoft/MoGe) | — | `train --normal-prior moge3` ([weights](https://huggingface.co/microsoft/moge-3-vitg)); its confidence comes from Metric3D | Code MIT. **Weights CC BY-NC-SA 4.0, non-commercial** |
| **Metric3D v2** | [YvanYin/Metric3D](https://github.com/YvanYin/Metric3D) | — | `train --normal-prior metric3d` (`JUGGHM/Metric3D` weights) | Code BSD-2-Clause. **The weights state no licence**; the authors [ask for commercial inquiries](https://github.com/YvanYin/Metric3D#license-and-contact) |
| **Marigold** | [prs-eth/Marigold](https://github.com/prs-eth/Marigold) | — | `train --normal-prior marigold` ([weights](https://huggingface.co/prs-eth/marigold-normals-v1-1)) | CreativeML Open RAIL++-M (commercial use allowed, with use restrictions) |
| **RoMa v2** | [Parskatt/RoMaV2](https://github.com/Parskatt/RoMaV2) | — | `train --dense-points roma` | Code MIT; DINOv3 License for its backbone (commercial use allowed, with use restrictions) |
| **MapAnything** | [facebookresearch/map-anything](https://github.com/facebookresearch/map-anything) | — | `sfm --pair-prior mapanything` (`facebook/map-anything-apache` weights) | Apache-2.0, code and these weights |
| **PSRT** | [XPixelGroup/RethinkVSRAlignment](https://github.com/XPixelGroup/RethinkVSRAlignment) | — | `process --enlarge`: the authors' model files and weights, downloaded on first use. SpyNet and flow warping from [BasicSR](https://github.com/XPixelGroup/BasicSR) (`scripts/psrt_basicsr.py`, Apache-2.0) | **Code and weights state no licence** |
| **SuperPoint, SuperGlue** | [magicleap/SuperGluePretrainedNetwork](https://github.com/magicleap/SuperGluePretrainedNetwork) | — | HLoc's default feature and matcher (`sfm --method hloc`) | **Non-commercial research only** |
| **R2D2** | [naver/r2d2](https://github.com/naver/r2d2) | — | `sfm --method hloc --hloc_feature r2d2` | **CC BY-NC-SA 3.0, non-commercial** |
| **Pixal3D** | [TencentARC/Pixal3D](https://github.com/TencentARC/Pixal3D) | — | `create.py model`, installed separately ([docs](create.md)) | MIT, code and weights. **Non-commercial as installed**, because of nvdiffrast |

Licences as read on 2026-12-27 (PSRT: 2026-12-30); no legal advice. Choosing a model for non-commercial use, or one whose
weights state no licence, logs a warning. One preset chooses such models for you: `miniature-best` takes MoGe-3 and PSRT
and says so when it starts. Neither the image nor the local build installs SuperPoint, SuperGlue, R2D2,
VGGSfM or PSRT: choosing one fetches it, which needs the network once, into `~/.cache/torch/mini-mesh`.
