"""Checks docker/test.sh runs inside the image under test.

Each subcommand prints what it checked and exits non-zero on the first failure, so test.sh can
report it as one named check. The script runs under the image's interpreters (Python 3.11) and
imports only what the image ships.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import subprocess
import sys
from importlib import metadata
from pathlib import Path

LOCK_DIR = Path("/opt/mini-mesh/lock")
SITE = Path("/opt/conda/lib/python3.11/site-packages")
# The NVIDIA driver mounts libcuda into GPU containers; a CPU container has none.
DRIVER_LIBS = {"libcuda.so.1"}


def fail(message: str) -> None:
    raise SystemExit(f"FAIL: {message}")


def canonical(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def requirement_lines(path: Path) -> list[str]:
    """Requirement lines of a pip requirements file: continuations joined, options dropped."""
    lines = path.read_text(encoding="utf-8").replace("\\\n", " ").splitlines()
    kept = []
    for line in lines:
        line = line.split(" #", 1)[0].strip()
        if not line or line.startswith(("#", "-")):
            continue
        kept.append(re.sub(r"\s--hash[= ]\S+", "", line).strip())
    return kept


def locked_names(path: Path) -> set[str]:
    from packaging.requirements import Requirement

    return {canonical(Requirement(line).name) for line in requirement_lines(path)}


def check_pins(path: Path) -> int:
    """Every pin in a lock file is installed at exactly that version or VCS commit."""
    from packaging.requirements import Requirement

    if not path.is_file():
        fail(f"{path} missing")
    problems = []
    count = 0
    for line in requirement_lines(path):
        req = Requirement(line)
        if req.marker is not None and not req.marker.evaluate():
            continue
        count += 1
        try:
            dist = metadata.distribution(req.name)
        except metadata.PackageNotFoundError:
            problems.append(f"{req.name}: not installed")
            continue
        if req.url:
            commit = req.url.rsplit("@", 1)[-1]
            if not re.fullmatch(r"[0-9a-f]{40}", commit):
                problems.append(f"{req.name}: VCS pin is not a full commit: {req.url}")
                continue
            direct_url = json.loads(dist.read_text("direct_url.json") or "{}")
            installed = direct_url.get("vcs_info", {}).get("commit_id")
            if installed != commit:
                problems.append(f"{req.name}: commit {installed}, locked {commit}")
            continue
        specs = list(req.specifier)
        if len(specs) != 1 or specs[0].operator != "==":
            problems.append(f"{req.name}: not an exact pin: {line}")
        elif not req.specifier.contains(dist.version, prereleases=True):
            problems.append(f"{req.name}: installed {dist.version}, locked {specs[0].version}")
    if problems:
        fail(f"{path}: " + "; ".join(problems))
    return count


def cmd_locks(args: argparse.Namespace) -> None:
    files = ["base.txt", "system.txt", "local.txt"] + (
        ["idarb.txt", "priors.txt"] if args.variant == "full" else []
    )
    missing = [name for name in files if not (LOCK_DIR / name).is_file()]
    if missing:
        fail(f"missing lock files in {LOCK_DIR}: {', '.join(missing)}")
    for name in ("system.txt", "local.txt"):
        print(f"{name}: {check_pins(LOCK_DIR / name)} pins installed as locked")
    listed = set().union(
        *(locked_names(LOCK_DIR / name) for name in ("base.txt", "system.txt", "local.txt"))
    )
    installed = {canonical(dist.metadata["Name"]) for dist in metadata.distributions()}
    unlisted = sorted(installed - listed)
    if unlisted:
        fail(f"installed but in no lock file: {', '.join(unlisted)}")
    print(f"{len(installed)} installed distributions, all listed")


def cmd_idarb_locks(_: argparse.Namespace) -> None:
    print(f"idarb.txt: {check_pins(LOCK_DIR / 'idarb.txt')} pins installed as locked")


def cmd_priors_locks(_: argparse.Namespace) -> None:
    print(f"priors.txt: {check_pins(LOCK_DIR / 'priors.txt')} pins installed as locked")


def cmd_versions(_: argparse.Namespace) -> None:
    import torch

    print(
        f"torch {torch.__version__}, CUDA {torch.version.cuda}, "
        f"cuDNN {torch.backends.cudnn.version()}"
    )
    if torch.version.cuda is None:
        fail("torch is not a CUDA build")
    base = LOCK_DIR / "base.txt"
    if not base.is_file():
        print(f"no {base}; torch not compared with the base image")
        return
    pins = dict(line.split("==", 1) for line in requirement_lines(base) if "==" in line)
    for name in ("torch", "torchvision"):
        if pins.get(name) != metadata.version(name):
            fail(f"{name} {metadata.version(name)} differs from the base image's {pins.get(name)}")
    print("torch and torchvision are the base image's")


def cmd_sdfstudio_commit(_: argparse.Namespace) -> None:
    """Print '<repository URL> <commit>' of the installed sdfstudio."""
    direct_url = json.loads(metadata.distribution("sdfstudio").read_text("direct_url.json") or "{}")
    commit = direct_url.get("vcs_info", {}).get("commit_id")
    if not commit:
        fail(f"sdfstudio was not installed from git: {direct_url}")
    print(direct_url["url"], commit)


def cmd_sdfstudio_origin(_: argparse.Namespace) -> None:
    """The sdfstudio and scripts packages the tests import are the installed ones."""
    import scripts
    import sdfstudio

    for module in (sdfstudio, scripts):
        path = Path(module.__file__ or "").resolve()
        if not path.is_relative_to(SITE):
            fail(f"{module.__name__} imports from {path}, not from {SITE}")
        print(f"{module.__name__}: {path}")


def cmd_imports(_: argparse.Namespace) -> None:
    from transformers import Sam3VideoModel, Sam3VideoProcessor

    print(f"SAM 3: {Sam3VideoModel.__name__}, {Sam3VideoProcessor.__name__}")
    from nerfstudio.configs.method_configs import all_methods

    wanted = {"splatfacto", "splatfacto-w-light", "neus-facto", "nerfacto"}
    if missing := wanted - set(all_methods):
        fail(f"Nerfstudio methods missing: {', '.join(sorted(missing))}")
    print(f"Nerfstudio methods include {', '.join(sorted(wanted))}")
    import hloc
    import vggsfm

    print(f"hloc {hloc.__file__}, vggsfm {vggsfm.__file__}")
    # Some of these CLIs parse sys.argv as soon as they are imported, so each runs on its own.
    for name in ("hloc", "vggsfm-image", "vggsfm-video", "rembg"):
        result = subprocess.run([name, "--help"], capture_output=True, text=True, check=False)
        if result.returncode != 0:
            fail(f"{name} --help exited {result.returncode}: {result.stderr[-2000:]}")
    print("console scripts hloc, vggsfm-image, vggsfm-video, rembg run")


def cmd_idarb_imports(_: argparse.Namespace) -> None:
    sys.path.insert(0, os.environ["IDARB_ROOT"])
    from diffusers import AutoencoderKL, DDIMScheduler
    from idarbdiffusion.models.unet_dr2d_condition import UNetDR2DConditionModel
    from idarbdiffusion.pipelines.pipeline_idarbdiffusion import IDArbDiffusionPipeline
    from transformers import CLIPImageProcessor, CLIPTextModel, CLIPTokenizer

    names = [AutoencoderKL, DDIMScheduler, UNetDR2DConditionModel, IDArbDiffusionPipeline]
    names += [CLIPImageProcessor, CLIPTextModel, CLIPTokenizer]
    print(f"IDArb under {sys.executable}: {', '.join(n.__name__ for n in names)}")


def cmd_priors_imports(_: argparse.Namespace) -> None:
    import mmengine
    import timm
    import torch
    from diffusers import MarigoldIntrinsicsPipeline, MarigoldNormalsPipeline
    from mapanything.models import MapAnything
    from moge.model.v3 import MoGeModel

    names = [MoGeModel.__name__, MapAnything.__name__, MarigoldNormalsPipeline.__name__]
    names += [MarigoldIntrinsicsPipeline.__name__, mmengine.__name__, timm.__name__]
    print(f"priors under {sys.executable}, torch {torch.__version__}: {', '.join(names)}")


def cmd_roma_imports(_: argparse.Namespace) -> None:
    sys.path.insert(0, os.environ["ROMAV2_ROOT"] + "/src")
    from romav2 import RoMaV2

    print(f"{RoMaV2.__name__} under {sys.executable}")


def cmd_libs(args: argparse.Namespace) -> None:
    """Native extensions resolve every shared library except the driver's."""
    # Torch extensions are imported after torch, which has loaded its own and the nvidia-* wheels'
    # libraries by then, so ldd gets their directories. onnxruntime loads its CUDA provider
    # without torch (`rembg p`), so it has to resolve from the image's library path alone.
    lib_dirs = [str(SITE / "torch/lib"), *sorted(glob.glob(str(SITE / "nvidia/*/lib")))]
    after_torch = dict(
        os.environ, LD_LIBRARY_PATH=":".join([*lib_dirs, os.environ.get("LD_LIBRARY_PATH", "")])
    )
    targets = {"tinycudann": (r"\.so$", after_torch), "nvdiffrast": (r"\.so$", after_torch)}
    if args.variant == "full":
        targets["gsplat"] = (r"\.so$", after_torch)
        targets["onnxruntime-gpu"] = (r"libonnxruntime_providers_cuda\.so$", dict(os.environ))
    problems = []
    for dist_name, (pattern, env) in targets.items():
        dist = metadata.distribution(dist_name)
        objects = [
            Path(str(dist.locate_file(f))) for f in dist.files or [] if re.search(pattern, str(f))
        ]
        if not objects:
            problems.append(f"{dist_name}: no shared objects matching {pattern}")
        for obj in objects:
            out = subprocess.run(
                ["ldd", str(obj)], env=env, capture_output=True, text=True, check=True
            ).stdout
            missing = {
                line.split()[0] for line in out.splitlines() if "not found" in line
            } - DRIVER_LIBS
            if missing:
                problems.append(f"{obj.name}: {', '.join(sorted(missing))} not found")
        print(f"{dist_name}: {len(objects)} shared objects checked")
    # A desktop program whose X11 libraries the image only has because ffmpeg pulls them in.
    out = subprocess.run(
        ["ldd", "/usr/local/bin/instant-meshes"], capture_output=True, text=True, check=True
    ).stdout
    if missing := [line.split()[0] for line in out.splitlines() if "not found" in line]:
        problems.append(f"instant-meshes: {', '.join(missing)} not found")
    if problems:
        fail("; ".join(problems))


def cmd_gpu_native(_: argparse.Namespace) -> None:
    import torch

    if not torch.cuda.is_available():
        fail("CUDA is not available")
    print(f"CUDA device: {torch.cuda.get_device_name(0)}")
    import tinycudann as tcnn

    model = tcnn.NetworkWithInputEncoding(
        3,
        4,
        {"otype": "HashGrid", "n_levels": 8, "n_features_per_level": 2, "log2_hashmap_size": 15},
        {
            "otype": "FullyFusedMLP",
            "activation": "ReLU",
            "output_activation": "None",
            "n_neurons": 64,
        },
    )
    x = torch.rand(4096, 3, device="cuda")
    out = model(x)
    # A plain sum: squaring the near-zero outputs of a fresh half-precision network would
    # underflow its gradients to zero.
    out.float().sum().backward()
    grads = [p.grad for p in model.parameters()]
    if not torch.isfinite(out).all() or any(
        g is None or not torch.isfinite(g).all() for g in grads
    ):
        fail("tiny-cuda-nn forward or backward is not finite")
    if all(float(g.abs().sum()) == 0 for g in grads if g is not None):
        fail("tiny-cuda-nn backward produced zero gradients")
    print(f"tiny-cuda-nn forward {tuple(out.shape)} and backward on CUDA")
    import nvdiffrast.torch as dr

    ctx = dr.RasterizeCudaContext()
    pos = torch.tensor(
        [[[-0.8, -0.8, 0.0, 1.0], [0.8, -0.8, 0.0, 1.0], [0.0, 0.8, 0.0, 1.0]]], device="cuda"
    )
    tri = torch.tensor([[0, 1, 2]], dtype=torch.int32, device="cuda")
    rast, _ = dr.rasterize(ctx, pos, tri, resolution=[64, 64])
    covered = int((rast[..., 3] > 0).sum())
    if not 0 < covered < 64 * 64:
        fail(f"nvdiffrast covered {covered} of {64 * 64} pixels")
    print(f"nvdiffrast CUDA rasterization covers {covered} pixels")


def cmd_gpu_full(_: argparse.Namespace) -> None:
    import numpy as np
    import torch
    from gsplat import rasterization

    n = 64
    means = torch.randn(n, 3, device="cuda") * 0.3
    quats = torch.nn.functional.normalize(torch.randn(n, 4, device="cuda"), dim=-1)
    scales = torch.full((n, 3), 0.05, device="cuda")
    opacities = torch.full((n,), 0.8, device="cuda")
    colors = torch.rand(n, 3, device="cuda")
    viewmat = torch.eye(4, device="cuda")
    viewmat[2, 3] = 3.0
    K = torch.tensor([[100.0, 0, 32], [0, 100.0, 32], [0, 0, 1]], device="cuda")
    image, alpha, _ = rasterization(
        means, quats, scales, opacities, colors, viewmat[None], K[None], 64, 64
    )
    if not torch.isfinite(image).all() or float(alpha.max()) <= 0:
        fail("gsplat rasterization produced no finite coverage")
    print(f"gsplat rasterization on CUDA, max alpha {float(alpha.max()):.2f}")

    from PIL import Image
    from rembg import new_session, remove

    session = new_session("u2netp", providers=["CUDAExecutionProvider"])
    providers = session.inner_session.get_providers()
    if providers[0] != "CUDAExecutionProvider":
        fail(f"rembg's onnxruntime session runs on {providers}")
    picture = Image.fromarray((np.random.default_rng(0).random((96, 96, 3)) * 255).astype(np.uint8))
    cutout = remove(picture, session=session)
    print(f"rembg inference on {providers[0]}, output {cutout.size} {cutout.mode}")


def look_at(eye: list[float]) -> list[list[float]]:
    """Camera-to-world matrix (OpenGL axes: x right, y up, looking down -z) aimed at the origin."""
    import numpy as np

    position = np.asarray(eye, dtype=np.float64)
    back = position / np.linalg.norm(position)
    right = np.cross([0.0, 0.0, 1.0], back)
    right /= np.linalg.norm(right)
    up = np.cross(back, right)
    pose = np.eye(4)
    pose[:3, 0], pose[:3, 1], pose[:3, 2], pose[:3, 3] = right, up, back, position
    return pose.tolist()


def cmd_scene(args: argparse.Namespace) -> None:
    """A checkered sphere seen by a ring of cameras, as RGBA frames with transforms.json."""
    import numpy as np
    from PIL import Image

    size, focal = 128, 140.0
    images = args.out / "images"
    images.mkdir(parents=True, exist_ok=False)
    v, u = np.mgrid[0:size, 0:size] + 0.5
    rays_cam = np.stack([(u - size / 2) / focal, -(v - size / 2) / focal, -np.ones_like(u)], -1)
    rays_cam /= np.linalg.norm(rays_cam, axis=-1, keepdims=True)
    frames = []
    for i in range(args.frames):
        azimuth = 2 * math.pi * i / args.frames
        elevation = math.radians(20 + 15 * math.sin(3 * azimuth))
        eye = [
            3 * math.cos(elevation) * math.cos(azimuth),
            3 * math.cos(elevation) * math.sin(azimuth),
        ]
        pose = np.asarray(look_at([*eye, 3 * math.sin(elevation)]))
        dirs = rays_cam @ pose[:3, :3].T
        origin = pose[:3, 3]
        # Unit sphere at the origin: |o + t d| = 1.
        b = dirs @ origin
        disc = b**2 - (origin @ origin - 1)
        hit = disc > 0
        t = -b - np.sqrt(np.where(hit, disc, 0))
        point = origin + t[..., None] * dirs
        lon = np.arctan2(point[..., 1], point[..., 0])
        lat = np.arcsin(np.clip(point[..., 2], -1, 1))
        checker = (np.floor(lon * 4 / math.pi) + np.floor(lat * 4 / math.pi)) % 2
        albedo = np.where(checker[..., None] > 0, [0.85, 0.25, 0.15], [0.9, 0.85, 0.3])
        shade = 0.35 + 0.65 * np.clip(point @ np.array([0.4, 0.3, 0.87]), 0, 1)
        rgb = np.where(hit[..., None], albedo * shade[..., None], 0)
        rgba = np.concatenate([rgb, hit[..., None]], -1)
        name = f"frame_{i + 1:05d}.png"
        Image.fromarray((rgba * 255).round().astype(np.uint8), "RGBA").save(images / name)
        frames.append({"file_path": f"images/{name}", "transform_matrix": pose.tolist()})
    meta = {
        "camera_model": "OPENCV",
        "fl_x": focal,
        "fl_y": focal,
        "cx": size / 2,
        "cy": size / 2,
        "w": size,
        "h": size,
        "fg_mask_from_alpha": True,
        "frames": frames,
    }
    (args.out / "transforms.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"{args.frames} RGBA frames of {size}x{size} and transforms.json in {args.out}")


def cmd_outputs(args: argparse.Namespace) -> None:
    """The pipeline run left finite metrics, an eval image, the last checkpoint, textured GLBs."""
    import trimesh
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    run = args.run
    checkpoint = run / "sdfstudio_models" / f"step-{args.steps - 1:09d}.ckpt"
    if not checkpoint.is_file():
        fail(f"final checkpoint {checkpoint} missing")
    print(f"final checkpoint {checkpoint.name}")

    events = EventAccumulator(str(run), size_guidance={"scalars": 0, "images": 0})
    events.Reload()
    tags = events.Tags()
    scalars = tags["scalars"]
    for prefix in (
        "Train Loss",
        "Eval Loss",
        "Eval Images Metrics/",
        "Eval Images Metrics Dict (all images)/",
    ):
        if not any(tag.startswith(prefix) for tag in scalars):
            fail(f"no logged scalar {prefix!r}; tags: {sorted(scalars)}")
    bad = [tag for tag in scalars if not all(math.isfinite(e.value) for e in events.Scalars(tag))]
    if bad:
        fail(f"non-finite logged metrics: {', '.join(sorted(bad))}")
    if not any(tag.startswith("Eval Images/") for tag in tags["images"]):
        fail(f"no eval image event; image tags: {tags['images']}")
    print(
        f"{len(scalars)} logged scalars all finite; "
        f"eval images: {', '.join(sorted(tags['images']))}"
    )

    for name in ("mesh.glb", "mesh.clean.glb"):
        path = run / name
        if not path.is_file():
            fail(f"{path} missing")
        scene = trimesh.load(path, force="scene")
        meshes = [g for g in scene.geometry.values() if isinstance(g, trimesh.Trimesh)]
        faces = sum(len(m.faces) for m in meshes)
        if not faces:
            fail(f"{name} has no faces")
        textures = [
            m.visual.material.baseColorTexture for m in meshes if hasattr(m.visual, "material")
        ]
        if not any(t is not None for t in textures):
            fail(f"{name} has no base colour texture")
        print(f"{name}: {len(meshes)} meshes, {faces} faces, textured")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name, func in [
        ("locks", cmd_locks),
        ("idarb-locks", cmd_idarb_locks),
        ("priors-locks", cmd_priors_locks),
        ("versions", cmd_versions),
        ("sdfstudio-commit", cmd_sdfstudio_commit),
        ("sdfstudio-origin", cmd_sdfstudio_origin),
        ("imports", cmd_imports),
        ("idarb-imports", cmd_idarb_imports),
        ("priors-imports", cmd_priors_imports),
        ("roma-imports", cmd_roma_imports),
        ("libs", cmd_libs),
        ("gpu-native", cmd_gpu_native),
        ("gpu-full", cmd_gpu_full),
        ("scene", cmd_scene),
        ("outputs", cmd_outputs),
    ]:
        command = sub.add_parser(name, help=func.__doc__)
        command.set_defaults(func=func)
        if name in ("locks", "libs"):
            command.add_argument("--variant", choices=["full", "slim"], required=True)
        if name == "scene":
            command.add_argument("out", type=Path)
            command.add_argument("--frames", type=int, default=24)
        if name == "outputs":
            command.add_argument("run", type=Path)
            command.add_argument("--steps", type=int, required=True)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
