#!/usr/bin/env python3
"""Generate a textured mesh from posed cut-outs with Pixal3D's multi-view models.

`create.py model` calls this in the environment install.sh made: `generate.py job.json`. The job's
format is in docs/create_design.md. Writes the GLB the job names, in the frame of its cameras, and
`result.json` next to it with what ran, how long and how much memory it took. `--download` fetches
the weights and checks that everything imports.

Pixal3D's `inference_mv.py` expects the framing of its training renders: the object's longest side
is 1 and its centre at the origin, every camera is aimed at the origin, and a square picture whose
field of view just holds the unit cube's bounding sphere. `frame_views` turns the job's cameras into
that.

`fit_12_gb` lowers the memory peak, which 16 views at the released settings exceed on a 12 GB card,
without changing what is computed beyond half precision in one upsampling step.
"""

from __future__ import annotations

import argparse
import functools
import gc
import json
import math
import os
import resource
import sys
import time
from pathlib import Path

HOME = Path(sys.prefix).parent  # install.sh's folder: env/ and src/ side by side
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
sys.path.insert(0, str(HOME / "src" / "Pixal3D"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

REPO, REVISION = "TencentARC/Pixal3D", "b0cb2e1b794cab9aa0ac38a95d794a4d9337437f"
DINOV3, DINOV3_REVISION = (
    "camenduru/dinov3-vitl16-pretrain-lvd1689m",
    "3c276edd87d6f6e569ff0c4400e086807d0f3881",
)
CONFIG = "pipeline_mv.json"
SIZE = 1024  # side of a converted view; the pipeline takes 512 and 1024
GIB = 2**30
# glTF is y-up, Pixal3D's cameras z-up. Its decoded mesh is y-up in a frame of its own (RAW).
YUP_TO_ZUP = np.array([[1.0, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])
ALPHA_SOLID, ALPHA_SHARE = 0.9, 1e-3


def rotation_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Smallest rotation that takes unit vector A to unit vector B."""
    v, c = np.cross(a, b), float(a @ b)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx / (1 + c)


def frame_views(job: dict, out: Path) -> np.ndarray:
    """Write the views and transforms.json that inference_mv.py reads into OUT; return the transform
    from the GLB that o_voxel's exporter makes to the job's frame."""
    centre, unit = np.asarray(job["centre"]), 1 / job["size"]
    out.mkdir(parents=True, exist_ok=True)
    frames, poses = [], []
    for view in job["views"]:
        c2w = YUP_TO_ZUP[:3, :3] @ np.asarray(view["c2w"])  # OpenGL axes: looks down -z
        old, eye = c2w[:, :3], (c2w[:, 3] - YUP_TO_ZUP[:3, :3] @ centre) * unit
        distance = float(np.linalg.norm(eye))
        new = rotation_between(-old[:, 2], -eye / distance) @ old
        fov = 2 * math.asin(min(math.sqrt(3) / 2 / distance, 0.999))
        # Warp at twice the size, then average, so that large photos do not alias.
        focal = SIZE / math.tan(fov / 2)
        target = np.array([[focal, 0, SIZE - 0.5], [0, focal, SIZE - 0.5], [0, 0, 1]])
        source = np.array(
            [[view["fx"], 0, view["cx"] - 0.5], [0, view["fy"], view["cy"] - 0.5], [0, 0, 1]]
        )
        flip = np.diag([1.0, -1.0, -1.0])  # OpenGL to OpenCV axes
        warp = target @ flip @ new.T @ old @ flip @ np.linalg.inv(source)
        rgba = cv2.imread(view["image"], cv2.IMREAD_UNCHANGED).astype(np.float32)
        rgba[..., :3] *= rgba[..., 3:] / 255  # so that no background bleeds into the edge
        big = cv2.warpPerspective(rgba, warp, (2 * SIZE, 2 * SIZE), flags=cv2.INTER_LINEAR)
        small = cv2.resize(big, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
        small[..., :3] /= np.maximum(small[..., 3:], 1e-3) / 255
        name = f"{view['name']}.png"
        cv2.imwrite(str(out / name), small.round().clip(0, 255).astype(np.uint8))
        pose = np.eye(4)
        pose[:3, :3], pose[:3, 3] = new, eye
        poses.append(pose)
        frames.append(
            {
                "file_path": name,
                "name": view["name"],
                "camera_angle_x": fov,
                "transform_matrix": pose.tolist(),
            }
        )
    mesh_scale = 0.49999 / (job["reach"] * unit)
    (out / "transforms.json").write_text(
        json.dumps({"mesh_scale": mesh_scale, "frames": frames}, indent=1)
    )
    # The pipeline generates in the frame where the first view is a front view.
    front = np.array([[1.0, 0, 0, 0], [0, 0, -1, -np.linalg.norm(poses[0][:3, 3])], [0, 1, 0, 0]])
    generated = np.vstack([front, [0, 0, 0, 1]]) @ np.linalg.inv(poses[0])
    unscale = np.diag([1 / mesh_scale] * 3 + [1.0])
    place = np.eye(4)
    place[:3, :3], place[:3, 3] = np.eye(3) / unit, YUP_TO_ZUP[:3, :3] @ centre
    to_yup = np.linalg.inv(YUP_TO_ZUP)
    # The exporter returns to_yup @ raw, hence the two last factors.
    return to_yup @ place @ np.linalg.inv(generated) @ unscale @ YUP_TO_ZUP @ YUP_TO_ZUP


def fit_12_gb(pipe) -> None:
    """Share one image encoder between the four stages and lower the peak of the 1024 px feature
    upsampling (NAF), which otherwise holds several copies of a [1024², 1024] map."""
    import torch
    import torch.nn.functional as F
    from einops import rearrange
    from natten import na2d
    from pixal3d.representations.mesh.base import Mesh
    from pixal3d.trainers.flow_matching.mixins import image_conditioned_proj as projection

    stages = [
        pipe.image_cond_model_ss,
        pipe.image_cond_model_shape_512,
        pipe.image_cond_model_shape_1024,
        pipe.image_cond_model_tex_1024,
    ]
    for stage in stages[1:]:
        stage.model = stages[0].model  # same frozen weights; stages run one after another
    naf = stages[3].naf_model
    encoder, attention = type(naf.image_encoder), type(naf.upsampler)
    encode, attend = encoder.forward, attention.forward

    def encode_bf16(self, *args, **kwargs):
        x = encode(self, *args, **kwargs)
        return x.bfloat16() if x.shape[-2] * x.shape[-1] >= SIZE * SIZE else x

    def attend_bf16(self, q, k, v, *args, **kwargs):
        if q.dtype != torch.bfloat16:
            return attend(self, q, k, v, *args, **kwargs)
        # One call per head and 64 channels of v: natten accumulates wider values in fp32. Each
        # slice depends on its own part of v only and can overwrite it.
        height, width = q.shape[-2:]
        dilation = (height // k.shape[-2], width // k.shape[-1])
        q = rearrange(q, "b (n d) h w -> b h w n d", n=self.num_heads)
        k = self._resize(k.bfloat16(), size=(height, width), dtype=q.dtype)
        v = self._resize(v.bfloat16(), size=(height, width), dtype=q.dtype)
        for i in range(self.num_heads):
            head = slice(i, i + 1)
            qi, ki = q[..., head, :].contiguous(), k[..., head, :].contiguous()
            for c in range(0, v.shape[-1], 64):
                part = v[..., head, c : c + 64].contiguous()
                v[..., head, c : c + 64] = na2d(
                    qi,
                    ki,
                    part,
                    kernel_size=self.kernel_size,
                    dilation=dilation,
                    stride=1,
                    backend="cutlass-fna",
                )
        return rearrange(v, "b h w n d -> b (n d) h w")

    def project_view(self, patches, image, fov, distance, scale, matrix):
        if not self.use_naf_upsample:
            return self.proj_grid(patches, fov, distance, scale, matrix)
        self.model.cpu()  # every view's patches exist before the first call
        self._load_naf()
        fine = self.naf_model(image, patches.permute(0, 3, 1, 2), self.naf_target_size)
        fine_samples = self.proj_grid(fine, fov, distance, scale, matrix, BHWC=False)
        del fine
        return torch.cat([self.proj_grid(patches, fov, distance, scale, matrix), fine_samples], -1)

    def sample_features(fmap, queries):
        grid = queries.view(fmap.shape[0], -1, 1, 2)
        parts = [  # grid_sample needs one precision; bf16 coordinates would be 2 px off
            F.grid_sample(
                part.to(grid.dtype), grid, "bilinear", padding_mode="border", align_corners=False
            )
            for part in fmap.split(128, dim=1)
        ]
        return torch.cat(parts, 1).squeeze(-1)

    fill_holes = Mesh.fill_holes

    def fill_holes_uncached(self, *args, **kwargs):
        torch.cuda.empty_cache()  # CuMesh allocates outside torch's cache
        return fill_holes(self, *args, **kwargs)

    encoder.forward, attention.forward = encode_bf16, attend_bf16
    projection.sample_features = sample_features
    projection.DinoV3ProjMultiViewFeatureExtractor._project_single_view = project_view
    Mesh.fill_holes = fill_holes_uncached


def weights() -> tuple[str, str]:
    """Folders of the Pixal3D and DINOv3 weights, downloaded unless they are cached."""
    from huggingface_hub import snapshot_download

    patterns = [CONFIG, "LICENSE", "NOTICE", "ckpts/*_mv.*", "ckpts/*_dec_*"]
    return (
        snapshot_download(REPO, revision=REVISION, allow_patterns=patterns),
        snapshot_download(DINOV3, revision=DINOV3_REVISION),
    )


def to_card(network, device):
    type(network).to(network, device)
    network.convert_to(network.dtype)  # what copying into the new network would have done
    return network


def load_pipeline():
    import inference_mv
    import torch
    from pixal3d.trainers.flow_matching.mixins import image_conditioned_proj as projection

    model, dinov3 = weights()
    for config in inference_mv.IMAGE_COND_CONFIGS.values():
        config["model_name"] = dinov3

    def load_naf(self):
        if self.naf_model is None:
            self.naf_model = torch.hub.load(str(HOME / "src" / "NAF"), "naf", source="local")
            self.naf_model.eval().requires_grad_(False)

    projection.DinoV3ProjMultiViewFeatureExtractor._load_naf = load_naf
    # The cut-outs are made already. This keeps the pipeline from loading its own matting model,
    # RMBG-2.0, which is gated and for non-commercial use only.
    from pixal3d.pipelines import rembg

    rembg.BiRefNet = lambda **_: None
    # Four networks of 5 GB each. Keep their weights in the mapped files instead of copying them
    # into RAM, halve them on the card, and drop each one after its stage: none is needed twice.
    load_state_dict = torch.nn.Module.load_state_dict

    def load_mapped(self, weights, strict=True, assign=False):
        large = sum(w.numel() for w in weights.values()) > 1e9
        return load_state_dict(self, weights, strict, assign or large)

    torch.nn.Module.load_state_dict = load_mapped
    try:
        pipe = inference_mv.init_pipeline(model, CONFIG, low_vram=True)
    finally:
        torch.nn.Module.load_state_dict = load_state_dict
    for name, network in pipe.models.items():
        if "flow_model" in name:
            network.cpu = functools.partial(network.to, "meta")
            network.to = functools.partial(to_card, network)
    fit_12_gb(pipe)
    gc.collect()
    return pipe


def keep_alpha(glb, alpha) -> None:
    """The exporter writes the decoded opacity into the texture but calls the material opaque. Blend
    it when a real share of the voxels is translucent, with nearly opaque texels made solid."""
    if (alpha < ALPHA_SOLID).float().mean().item() <= ALPHA_SHARE:
        return
    from PIL import Image

    material = glb.visual.material
    rgba = np.asarray(material.baseColorTexture.convert("RGBA")).copy()
    rgba[..., 3][rgba[..., 3] >= round(ALPHA_SOLID * 255)] = 255
    material.baseColorTexture = Image.fromarray(rgba)
    material.alphaMode = "BLEND"


def generate(job: dict, out: Path) -> dict:
    """Run JOB, writing working files next to OUT; return what result.json holds."""
    import inference_mv
    import o_voxel
    import torch

    times, clock = {}, time.perf_counter()

    def lap(name: str) -> None:
        nonlocal clock
        torch.cuda.synchronize()
        times[name], clock = round(time.perf_counter() - clock, 1), time.perf_counter()

    to_job = frame_views(job, out.parent / "pixal3d_views")
    pipe = load_pipeline()
    views = inference_mv.load_views(str(out.parent / "pixal3d_views"))
    lap("load_s")
    torch.manual_seed(job["seed"])
    # inference_mv.py's sampler settings.
    meshes, (_, _, grid) = pipe.run_mv(
        views,
        seed=job["seed"],
        sparse_structure_sampler_params={
            "steps": 12,
            "guidance_strength": 7.5,
            "guidance_rescale": 0.7,
            "rescale_t": 5.0,
        },
        shape_slat_sampler_params={
            "steps": 12,
            "guidance_strength": 7.5,
            "guidance_rescale": 0.5,
            "rescale_t": 3.0,
        },
        tex_slat_sampler_params={
            "steps": 12,
            "guidance_strength": 1.0,
            "guidance_rescale": 0.0,
            "rescale_t": 3.0,
        },
        return_latent=True,
        pipeline_type="1024_cascade",
        max_num_tokens=49152,
    )
    lap("generate_s")
    mesh, layout = meshes[0], pipe.pbr_attr_layout
    del pipe, views, meshes
    gc.collect()
    torch.cuda.empty_cache()

    def export(remesh: bool):
        return o_voxel.postprocess.to_glb(
            vertices=mesh.vertices,
            faces=mesh.faces,
            attr_volume=mesh.attrs,
            coords=mesh.coords,
            attr_layout=layout,
            grid_size=int(grid),
            aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
            decimation_target=job["faces"],
            texture_size=job["texture"],
            remesh=remesh,
            remesh_band=1,
            remesh_project=0,
        )

    remesh = True
    try:
        glb = export(remesh)
    except (torch.OutOfMemoryError, RuntimeError) as error:
        if "out of memory" not in str(error):
            raise
        remesh, glb = False, None
    if glb is None:  # outside the handler, whose traceback holds the failed attempt's tensors
        print("[WARN]: No memory to remesh the surface; exporting it as decoded", flush=True)
        gc.collect()
        torch.cuda.empty_cache()
        glb = export(remesh)
    keep_alpha(glb, mesh.attrs[:, layout["alpha"]])
    glb.apply_transform(to_job)
    glb.export(str(out))  # PNG textures: not every viewer reads WebP in a GLB
    lap("export_s")
    return {
        "models": [f"{REPO}@{REVISION}", f"{DINOV3}@{DINOV3_REVISION}", "valeoai/NAF"],
        "settings": {"resolution": 1024, "steps": 12, "grid": int(grid), "remesh": remesh},
        "times": times,
        "gpu_gib": round(torch.cuda.max_memory_reserved() / GIB, 1),
        "ram_gib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("job", type=Path, nargs="?", help="job.json, written by create.py")
    parser.add_argument("--download", action="store_true", help="Fetch the weights and stop")
    args = parser.parse_args()
    if args.download:
        import inference_mv  # noqa: F401
        import rembg
        import torch

        weights()
        torch.hub.load(str(HOME / "src" / "NAF"), "naf", source="local")
        rembg.new_session("birefnet-general", providers=["CPUExecutionProvider"])
        return
    if args.job is None:
        parser.error("name a job.json or pass --download")
    job = json.loads(args.job.read_text(encoding="utf-8"))
    out = Path(job["output"])
    result = generate(job, out)
    (out.parent / "result.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
