#!/usr/bin/env python3
"""Replace an SDF export's baked colour with IDArb's albedo and material maps.

The texture `sdf-texture-mesh` bakes is the trained radiance: the capture's
lighting, shading and highlights are in it. IDArb (Li et al., "IDArb:
Intrinsic Decomposition for Arbitrary Number of Input Views and
Illuminations") predicts albedo, roughness and metallic for several views of
an object at once. This script runs it on the training frames and bakes its
maps onto the exported mesh's UV layout.

`predict` (GPU, about 11 GB) runs IDArb on a square crop around each frame's
object mask, on white, at 512 px, 50 DDIM steps, seed 0. The frames go in
passes of at most four views, frame i in pass i % passes, so each pass spans
the orbit. Each frame's maps are written to `<maps>/<image stem>.npz` (float16
`albedo` in sRGB, `roughness`, `metallic`, and `valid`: the mask eroded by 2 px
inside the crop). Frames whose maps exist are skipped.

`bake` (CPU) averages the maps over the views that see each texel: facing the
camera, inside the eroded mask and not hidden behind the mesh, weighted by
cos^4 of the viewing angle, in linear light. Seen texels get the albedo as
base colour and roughness and metallic in the glTF metallic-roughness texture;
unseen ones keep the mesh's texture, its own metallic-roughness with the
factors folded in, or else rough dielectric.

Needs masked data. The IDArb code is imported from IDARB_ROOT (default
/opt/git/IDArb); the weights (`lizb6626/IDArb`) come from the Hugging Face hub.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mesh_frame  # noqa: E402

VIEWS = 4  # IDArb's training view count
SIZE = 512
CROP_MARGIN = 0.1  # crop: share of the mask bbox's longer side added on each side
# IDArb's pose for "no camera": spherical (0, 0, radius 1.5 on its log scale, 0)
POSE_RADIUS = (np.log(1.5) - np.log(1.2)) / (np.log(2.2) - np.log(1.2)) * np.pi
POWER = 4  # cos^POWER weighting favours views that face the texel
MIN_COS = 0.1
DEPTH_TOL = 3e-3  # visible if the mesh hit is within this fraction of the distance
ERODE = 2  # mask erosion, px, before a frame's maps count


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Replace an SDF export's baked colour with IDArb's albedo and material maps."
    )
    sub = parser.add_subparsers(dest="command", required=True)
    predict = sub.add_parser("predict", help="Run IDArb on the training frames (GPU)")
    predict.add_argument("--frame", type=Path, required=True, help="mesh_frame.json of the run")
    predict.add_argument("--maps", type=Path, required=True, help="Directory for per-frame maps")
    predict.add_argument("--model", default="lizb6626/IDArb", help="Hugging Face model id")
    predict.add_argument("--overwrite", action="store_true", help="Recompute existing maps")
    bake = sub.add_parser("bake", help="Bake the maps onto a textured GLB (CPU)")
    bake.add_argument("mesh", type=Path, help="Textured GLB in the run's mesh frame")
    bake.add_argument("--frame", type=Path, required=True, help="mesh_frame.json of the run")
    bake.add_argument("--maps", type=Path, required=True, help="Directory of the per-frame maps")
    bake.add_argument("-o", "--output", type=Path, required=True, help="Output GLB")
    return parser.parse_args(argv)


# ---- crops and passes (numpy and PIL only) ----


def passes(count: int) -> list[list[int]]:
    """Frame indices per IDArb pass: at most VIEWS per pass, frame i in pass i % passes."""
    groups = -(-count // VIEWS)
    return [list(range(g, count, groups)) for g in range(groups)]


def crop_box(mask: np.ndarray) -> tuple[int, int, int]:
    """Square crop (x0, y0, side) around the mask's bbox, grown by CROP_MARGIN; may reach past
    the frame."""
    ys, xs = np.nonzero(mask)
    side = round(float(max(np.ptp(xs), np.ptp(ys)) + 1) * (1 + 2 * CROP_MARGIN))
    x0 = int((xs.min() + xs.max() + 1 - side) / 2)
    return x0, int((ys.min() + ys.max() + 1 - side) / 2), side


def crop(rgb: np.ndarray, mask: np.ndarray, box: tuple[int, int, int]) -> np.ndarray:
    """IDArb's input: the BOX of the masked RGB frame on white, SIZE x SIZE, float (3, h, w)."""
    from PIL import Image

    h, w = mask.shape
    x0, y0, side = box
    rgba = np.concatenate([rgb, mask[..., None].astype(np.uint8) * 255], -1)
    canvas = np.zeros((side, side, 4), np.uint8)
    sx, sy = max(x0, 0), max(y0, 0)
    ex, ey = min(x0 + side, w), min(y0 + side, h)
    canvas[sy - y0 : ey - y0, sx - x0 : ex - x0] = rgba[sy:ey, sx:ex]
    image = Image.fromarray(canvas).resize((SIZE, SIZE), Image.Resampling.BICUBIC)
    img = np.asarray(image, np.float32) / 255
    alpha = (img[..., 3:] > 0.5).astype(np.float32)
    return (img[..., :3] * alpha + (1 - alpha)).transpose(2, 0, 1)


def resize(a: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Bilinear resize of a float (h, w[, c]) map to SIZE (w, h)."""
    from PIL import Image

    chans = a[..., None] if a.ndim == 2 else a
    out = np.stack(
        [
            np.asarray(
                Image.fromarray(chans[..., c].astype(np.float32)).resize(
                    size, Image.Resampling.BILINEAR
                )
            )
            for c in range(chans.shape[-1])
        ],
        -1,
    )
    return out[..., 0] if a.ndim == 2 else out


def paste(m: np.ndarray, box: tuple[int, int, int], h: int, w: int) -> np.ndarray:
    """A crop's map resized to its BOX and pasted into an (H, W) frame of zeros."""
    x0, y0, side = box
    big = resize(m, (side, side))
    frame = np.zeros((h, w) + big.shape[2:], np.float32)
    sx, sy = max(x0, 0), max(y0, 0)
    ex, ey = min(x0 + side, w), min(y0 + side, h)
    frame[sy:ey, sx:ex] = big[sy - y0 : ey - y0, sx - x0 : ex - x0]
    return frame


def srgb_to_linear(x: np.ndarray) -> np.ndarray:
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(x: np.ndarray) -> np.ndarray:
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(np.maximum(x, 0), 1 / 2.4) - 0.055)


# ---- predict ----


def load_pipeline(model: str):
    import torch

    sys.path.insert(0, os.environ.get("IDARB_ROOT", "/opt/git/IDArb"))
    from diffusers import AutoencoderKL, DDIMScheduler
    from idarbdiffusion.models.unet_dr2d_condition import UNetDR2DConditionModel
    from idarbdiffusion.pipelines.pipeline_idarbdiffusion import IDArbDiffusionPipeline
    from transformers import CLIPImageProcessor, CLIPTextModel, CLIPTokenizer

    if not torch.cuda.is_available():
        raise SystemExit("[ERROR]: IDArb needs a CUDA GPU")
    pipe = IDArbDiffusionPipeline(
        text_encoder=CLIPTextModel.from_pretrained(model, subfolder="text_encoder"),
        tokenizer=CLIPTokenizer.from_pretrained(model, subfolder="tokenizer"),
        feature_extractor=CLIPImageProcessor.from_pretrained(model, subfolder="feature_extractor"),
        vae=AutoencoderKL.from_pretrained(model, subfolder="vae"),
        unet=UNetDR2DConditionModel.from_pretrained(model, subfolder="unet"),
        safety_checker=None,
        scheduler=DDIMScheduler.from_pretrained(model, subfolder="scheduler"),
    )
    pipe.unet.enable_xformers_memory_efficient_attention()  # its joint attention needs xformers
    pipe.vae.enable_slicing()  # decoding 4 views x 3 domains at once needs more than 12 GB
    pipe.to("cuda")
    return pipe


def predict(frame_path: Path, maps: Path, model: str, overwrite: bool) -> None:
    import torch
    from PIL import Image, ImageFilter

    frames = mesh_frame.load(frame_path)["frames"]
    if not all(c["mask"] for c in frames):
        raise SystemExit("[ERROR]: IDArb needs masked data (process --mask)")
    maps.mkdir(parents=True, exist_ok=True)
    todo = [c for c in frames if overwrite or not (maps / f"{Path(c['image']).stem}.npz").exists()]
    if not todo:
        print(f"[INFO]: IDArb maps for all {len(frames)} frames exist in {maps}; skipping")
        return
    boxes, inputs = [], []
    for camera in todo:
        mask = mesh_frame.read_mask(camera["mask"])
        with Image.open(camera["image"]) as image:
            rgb = np.asarray(image.convert("RGB"))
        boxes.append(crop_box(mask))
        inputs.append(torch.from_numpy(crop(rgb, mask, boxes[-1])))
    pipe = load_pipeline(model)
    pose = torch.tensor([0.0, 0.0, POSE_RADIUS, 0.0])
    for number, group in enumerate(passes(len(todo)), 1):
        imgs = torch.stack([inputs[i] for i in group]).half().cuda()
        with torch.autocast("cuda"):
            result = pipe(
                imgs,
                torch.tensor([0, 1, 2]).repeat(len(group)).cuda(),
                num_views=len(group),
                cam_pose=pose.repeat(len(group), 1)[None].half().cuda(),
                height=SIZE,
                width=SIZE,
                guidance_scale=1.0,
                output_type="pt",
                eta=1.0,
                generator=torch.Generator("cuda").manual_seed(0),
            ).images
        # view, domain (albedo, normal, material: metallic, roughness, -), channel, row, column
        result = result.view(len(group), 3, *result.shape[1:]).float().cpu().numpy()
        for i, r in zip(group, result, strict=True):
            camera = todo[i]
            mask = mesh_frame.read_mask(camera["mask"])
            h, w = mask.shape
            albedo, rough, metal = (
                paste(m, boxes[i], h, w) for m in (r[0].transpose(1, 2, 0), r[2][1], r[2][0])
            )
            eroded = Image.fromarray(mask.astype(np.uint8) * 255).filter(ImageFilter.MinFilter(5))
            valid = paste(np.ones((8, 8), np.float32), boxes[i], h, w) * (np.asarray(eroded) > 127)
            np.savez(
                maps / f"{Path(camera['image']).stem}.npz",
                albedo=albedo.astype(np.float16),
                roughness=rough.astype(np.float16),
                metallic=metal.astype(np.float16),
                valid=valid.astype(np.float16),
            )
        print(f"[INFO]: IDArb pass {number}/{len(passes(len(todo)))}: {len(group)} frames")


# ---- bake ----


def frame_samples(pts: np.ndarray, nrm: np.ndarray, scene, frames: list[dict], maps: Path):
    """Per frame: the indices of the points PTS it sees, their linear albedo, roughness and
    metallic, and cos^POWER weights."""
    import open3d as o3d
    from scipy.ndimage import binary_erosion, map_coordinates

    for camera in frames:
        centre = mesh_frame.camera_centre(camera)
        to_cam = centre - pts
        dist = np.linalg.norm(to_cam, axis=1)
        cos = (nrm * to_cam).sum(1) / dist
        uv, depth = mesh_frame.project(pts, camera)
        u, v = uv[:, 0] - 0.5, uv[:, 1] - 0.5  # pixel-index coordinates
        cand = np.flatnonzero(
            (cos > MIN_COS)
            & (depth > 0)
            & (u >= 0)
            & (u <= camera["w"] - 1)
            & (v >= 0)
            & (v <= camera["h"] - 1)
        )
        mask = binary_erosion(mesh_frame.read_mask(camera["mask"]), iterations=ERODE)
        cand = cand[mask[v[cand].round().astype(int), u[cand].round().astype(int)]]
        d = -to_cam[cand] / dist[cand, None]
        rays = np.c_[np.broadcast_to(centre, d.shape), d].astype(np.float32)
        t_hit = scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()
        vis = cand[t_hit >= dist[cand] * (1 - DEPTH_TOL)]
        z = np.load(maps / f"{Path(camera['image']).stem}.npz")
        if z["albedo"].shape[:2] != mask.shape:
            raise SystemExit(f"[ERROR]: {maps} holds maps of another resolution; rerun predict")
        chans = np.concatenate(
            [
                srgb_to_linear(z["albedo"].astype(np.float32)),
                z["roughness"][..., None].astype(np.float32),
                z["metallic"][..., None].astype(np.float32),
            ],
            -1,
        )
        col = np.stack(
            [map_coordinates(chans[..., c], [v[vis], u[vis]], order=1) for c in range(5)], -1
        )
        yield vis, col, cos[vis] ** POWER


def bake_material(mesh, texel: np.ndarray, colour: np.ndarray, metal_rough: np.ndarray) -> None:
    """Write the linear COLOUR and (roughness, metallic) METAL_ROUGH onto MESH's texels TEXEL."""
    from PIL import Image

    material = mesh.visual.material
    tex = np.asarray(material.baseColorTexture.convert("RGB"), np.float32) / 255
    h, w = tex.shape[:2]
    out = tex.reshape(-1, 3).copy()
    out[texel] = linear_to_srgb(colour).clip(0, 1)
    material.baseColorTexture = Image.fromarray(
        (out.reshape(h, w, 3) * 255).round().astype(np.uint8)
    )
    own = material.metallicRoughnessTexture
    if own is not None:  # unseen texels keep the mesh's own channels, its factors folded in
        mr = np.asarray(own.convert("RGB").resize((w, h)), np.float64).reshape(-1, 3) / 255
        mr[:, 1] *= 1.0 if material.roughnessFactor is None else material.roughnessFactor
        mr[:, 2] *= 1.0 if material.metallicFactor is None else material.metallicFactor
    else:  # unseen texels rough dielectric
        mr = np.zeros((h * w, 3))
        mr[:, 1] = 1.0
    mr[texel, 1:] = metal_rough.clip(0, 1)  # glTF: G roughness, B metallic
    material.metallicRoughnessTexture = Image.fromarray(
        (mr.reshape(h, w, 3) * 255).round().astype(np.uint8)
    )
    material.metallicFactor, material.roughnessFactor = 1.0, 1.0


def bake(mesh_path: Path, frame_path: Path, maps: Path, output: Path) -> None:
    import trimesh
    from clean_mesh import raycaster, texels

    frames = mesh_frame.load(frame_path)["frames"]
    if not all(c["mask"] for c in frames):
        raise SystemExit("[ERROR]: IDArb needs masked data (process --mask)")
    glb = trimesh.load(mesh_path, process=False)
    meshes = list(glb.geometry.values()) if isinstance(glb, trimesh.Scene) else [glb]
    offsets = np.cumsum([0] + [len(m.vertices) for m in meshes])
    verts = np.vstack([m.vertices for m in meshes])
    faces = np.vstack([m.faces + o for m, o in zip(meshes, offsets[:-1], strict=True)])
    scene = raycaster(verts, faces)
    centre = verts.mean(0)
    for mesh in meshes:
        tex = mesh.visual.material.baseColorTexture
        texel, pts, nrm = texels(mesh.visual.uv, mesh.faces, mesh.vertices, tex.height, tex.width)
        if ((pts - centre) * nrm).sum(1).mean() < 0:  # face normals outwards
            nrm = -nrm
        total, weight = np.zeros((len(pts), 5)), np.zeros(len(pts))
        for vis, col, wv in frame_samples(pts, nrm, scene, frames, maps):
            total[vis] += wv[:, None] * col
            weight[vis] += wv
        seen = weight > 0
        mean = total[seen] / weight[seen, None]
        bake_material(mesh, texel[seen], mean[:, :3], mean[:, 3:5])
        print(f"[INFO]: IDArb bake: {seen.mean():.1%} of {len(pts)} texels seen")
    glb.export(output, include_normals=True)
    print(f"[INFO]: IDArb material -> {output}")


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.command == "predict":
        predict(args.frame, args.maps, args.model, args.overwrite)
    else:
        bake(args.mesh, args.frame, args.maps, args.output)


if __name__ == "__main__":
    main()
