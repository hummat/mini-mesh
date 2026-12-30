#!/usr/bin/env python3
"""Filter a 3D Gaussian Splatting PLY down to what is worth shipping.

``--floaters`` removes the Gaussians that no training photo shows much of and a view beside the
photo path does: streaks and blobs that only turn up once the viewer leaves the path. It renders
the splat with gsplat from every photo camera and from places next to some of them, so it needs
the data directory, the run directory and a GPU. ``export`` turns it on. A Gaussian goes only if
it never paints more than 0.01% of any photo and paints over 0.3% of one of the other views;
docs/evaluation.md has the measurements.

The other stages are off by default. The opacity stage was on at 0.05 until a blind comparison
showed its cost: on a scene where it removed 62% of the Gaussians the unpruned splat won the
video and both stills (docs/evaluation.md).

The crop stage has not been measured. It exists for object-centric captures, where a shell of
background and reconstruction noise is as opaque and as compact as the subject,
so no per-Gaussian statistic separates the two and a spatial crop is the only
stage that removes the shell. The stage masks are each computed on the
unfiltered population and combined with AND; only the crop's cut has a spatial meaning.

The output is always binary_little_endian, whatever the input was.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

# PLY scalar names and their numpy equivalents, both the short and long spellings.
PLY_DTYPES = {
    "char": "i1",
    "int8": "i1",
    "uchar": "u1",
    "uint8": "u1",
    "short": "i2",
    "int16": "i2",
    "ushort": "u2",
    "uint16": "u2",
    "int": "i4",
    "int32": "i4",
    "uint": "u4",
    "uint32": "u4",
    "float": "f4",
    "float32": "f4",
    "double": "f8",
    "float64": "f8",
}

# Every width the reader accepts needs a way back out. Falling back to "float"
# for an unmapped dtype writes a header that misdescribes the payload, and the
# file is then silently misaligned rather than rejected.
PLY_NAMES = {
    "i1": "char",
    "u1": "uchar",
    "i2": "short",
    "u2": "ushort",
    "i4": "int",
    "u4": "uint",
    "f4": "float",
    "f8": "double",
}

SCALE_FIELDS = ("scale_0", "scale_1", "scale_2")
ROTATION_FIELDS = ("rot_0", "rot_1", "rot_2", "rot_3")
CENTRE_FIELDS = ("x", "y", "z")

# Shares of an image's pixels that a Gaussian paints, occlusion included.
PHOTO_SHARE = 1e-4  # a floater never paints more than this of any photo
OFF_PATH_SHARE = 3e-3  # and paints more than this of some view beside the photos
OFF_PATH_CAMERAS = 32  # photo cameras the views beside the path start from
OFF_PATH_STEP = 0.5  # of the cameras' median distance from their centre
RENDER_SIDE = 640  # longer image side of the renders; the shares hardly depend on it


class PlyError(RuntimeError):
    """The file is not a Gaussian splat PLY this script can work with."""


def read_ply(path: Path) -> tuple[np.ndarray, list[str]]:
    """Return the vertex data as a structured array plus the property names."""
    with path.open("rb") as handle:
        if handle.readline().strip() != b"ply":
            raise PlyError(f"{path} does not start with a ply magic line")

        fmt = ""
        count = -1
        fields: list[tuple[str, str]] = []
        in_vertex_element = False
        while True:
            raw = handle.readline()
            if not raw:
                raise PlyError(f"{path} ended before end_header")
            parts = raw.decode("ascii", errors="replace").split()
            if not parts:
                continue
            if parts[0] == "format":
                fmt = parts[1]
            elif parts[0] == "element":
                # Only the vertex element carries Gaussians; anything else would
                # need its own offsets, so refuse rather than silently mangle it.
                in_vertex_element = parts[1] == "vertex"
                if in_vertex_element:
                    count = int(parts[2])
                elif count >= 0:
                    raise PlyError(f"{path} has elements after vertex, which is not supported")
            elif parts[0] == "property" and in_vertex_element:
                if parts[1] == "list":
                    raise PlyError(f"{path} has a list property on vertex, which is not supported")
                if parts[1] not in PLY_DTYPES:
                    raise PlyError(f"{path} has unknown property type {parts[1]!r}")
                fields.append((parts[2], PLY_DTYPES[parts[1]]))
            elif parts[0] == "end_header":
                break

        if count < 0 or not fields:
            raise PlyError(f"{path} has no vertex element")

        names = [name for name, _ in fields]
        if fmt == "binary_little_endian":
            dtype = np.dtype([(name, "<" + kind) for name, kind in fields])
            data = np.frombuffer(handle.read(dtype.itemsize * count), dtype=dtype, count=count)
        elif fmt == "binary_big_endian":
            dtype = np.dtype([(name, ">" + kind) for name, kind in fields])
            data = np.frombuffer(handle.read(dtype.itemsize * count), dtype=dtype, count=count)
        elif fmt == "ascii":
            dtype = np.dtype([(name, "<" + kind) for name, kind in fields])
            flat = np.loadtxt(handle, max_rows=count, ndmin=2)
            data = np.empty(count, dtype=dtype)
            for i, name in enumerate(names):
                data[name] = flat[:, i]
        else:
            raise PlyError(f"{path} has unsupported format {fmt!r}")

    if len(data) != count:
        raise PlyError(f"{path} declares {count} vertices but holds {len(data)}")
    return data, names


def write_ply(path: Path, data: np.ndarray, names: list[str]) -> None:
    """Write a binary little-endian PLY with one vertex element."""
    out = np.empty(
        len(data), dtype=np.dtype([(name, "<" + data.dtype[name].str[1:]) for name in names])
    )
    for name in names:
        out[name] = data[name]

    header = ["ply", "format binary_little_endian 1.0", f"element vertex {len(out)}"]
    for name in names:
        kind = out.dtype[name].str[1:]
        if kind not in PLY_NAMES:
            raise PlyError(f"cannot write property {name!r} of type {kind!r}")
        header.append(f"property {PLY_NAMES[kind]} {name}")
    header.append("end_header")

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        handle.write(("\n".join(header) + "\n").encode("ascii"))
        handle.write(out.tobytes())


def require(names: list[str], needed: tuple[str, ...], stage: str) -> None:
    missing = [name for name in needed if name not in names]
    if missing:
        raise PlyError(f"{stage} needs properties absent from this PLY: {', '.join(missing)}")


def opacity_keep(data: np.ndarray, names: list[str], threshold: float) -> np.ndarray:
    """Keep Gaussians whose opacity is at least the threshold.

    The stored value is a logit, which is what nerfstudio's own export threshold
    (`opacity < logit(1/255)`) compares against, so it is converted rather than
    compared raw.
    """
    require(names, ("opacity",), "opacity filter")
    return 1.0 / (1.0 + np.exp(-data["opacity"].astype(np.float64))) >= threshold


def centres(data: np.ndarray) -> np.ndarray:
    """Per-Gaussian centres as an (N, 3) float64 array."""
    return np.stack([data[name].astype(np.float64) for name in CENTRE_FIELDS], axis=1)


def crop_keep(
    data: np.ndarray,
    names: list[str],
    quantile: float | None,
    radius: float | None,
    centre: tuple[float, ...] | None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Keep Gaussians within a sphere around the subject.

    Object-centric captures carry a shell of background and reconstruction noise that no
    per-Gaussian statistic separates from the subject: the noise is often as opaque and as
    compact as the object. Cropping is the only stage that removes it. Stage masks compose by
    AND on the unfiltered population, so the later quantile stages still describe the whole
    capture rather than the post-crop subject.

    The centre defaults to the per-axis median of the visible Gaussians, which an off-centre
    shell cannot drag the way a mean can. The radius defaults to a quantile of the visible
    population's distance from it.
    """
    require(names, CENTRE_FIELDS, "crop")
    points = centres(data)
    if "opacity" in names:
        visible = 1.0 / (1.0 + np.exp(-data["opacity"].astype(np.float64))) >= 0.1
    else:
        visible = np.ones(len(data), dtype=bool)
    if visible.sum() < max(1, int(0.01 * len(data))):
        visible = np.ones(len(data), dtype=bool)
    origin = (
        np.asarray(centre, dtype=np.float64)
        if centre is not None
        else np.median(points[visible], axis=0)
    )
    distances = np.linalg.norm(points - origin, axis=1)
    cut = float(radius) if radius is not None else float(np.quantile(distances[visible], quantile))
    return distances <= cut, origin, cut


def photo_cameras(data_dir: Path, run_dir: Path) -> list[dict] | None:
    """The training cameras in the splat's frame, scaled to the size they are rendered at.

    None for a lens that a pinhole render cannot stand in for.
    """
    from camera_path import nerfstudio_cameras

    transforms = data_dir / "transforms.json"
    model = str(json.loads(transforms.read_text(encoding="utf-8")).get("camera_model", ""))
    if "FISHEYE" in model or "EQUIRECT" in model:
        return None
    cameras = []
    for camera in nerfstudio_cameras(run_dir / "dataparser_transforms.json", transforms):
        scale = min(1.0, RENDER_SIDE / max(camera["w"], camera["h"]))
        c2w = np.eye(4)
        c2w[:3] = np.asarray(camera["c2w"], dtype=np.float64)[:3]
        c2w[:3, 1:3] *= -1  # Nerfstudio looks down -z with y up, gsplat down +z with y down
        intrinsics = np.array(
            [[camera["fx"], 0, camera["cx"]], [0, camera["fy"], camera["cy"]], [0, 0, 1]],
            dtype=np.float64,
        )
        intrinsics[:2] *= scale
        cameras.append(
            {
                "c2w": c2w,
                "K": intrinsics,
                "w": round(camera["w"] * scale),
                "h": round(camera["h"] * scale),
            }
        )
    return cameras


def off_path_views(cameras: list[dict]) -> list[dict]:
    """Views left of, right of, above and behind some of the photo cameras, looking the same way.

    The step is a fraction of the cameras' own spread, so the scene's scale does not matter.
    """
    positions = np.array([camera["c2w"][:3, 3] for camera in cameras])
    spread = np.median(np.linalg.norm(positions - np.median(positions, axis=0), axis=1))
    views = []
    for camera in cameras[:: max(1, len(cameras) // OFF_PATH_CAMERAS)]:
        right, down, forward = camera["c2w"][:3, :3].T
        for direction in (right, -right, -down, -forward):
            c2w = camera["c2w"].copy()
            c2w[:3, 3] += OFF_PATH_STEP * spread * direction
            views.append({**camera, "c2w": c2w})
    return views


def painted_share(
    data: np.ndarray, names: list[str], views: list[dict], antialiased: bool
) -> np.ndarray:
    """For each Gaussian, the largest share of any view's pixels that it paints.

    The share is the sum of its blending weights over the image, so a hidden Gaussian paints
    nothing. Rendering a value of one per Gaussian and differentiating the image sum gives all
    the sums in one backward pass.
    """
    require(names, CENTRE_FIELDS + SCALE_FIELDS + ROTATION_FIELDS + ("opacity",), "floaters")
    try:
        import torch
        from gsplat import rasterization
    except ModuleNotFoundError as exc:
        raise PlyError(f"--floaters needs {exc.name}; run it where splatfacto trains") from exc

    def tensor(fields: tuple[str, ...]):
        stacked = np.stack([data[name].astype(np.float32) for name in fields], axis=1)
        return torch.from_numpy(stacked).cuda()

    means, quats = tensor(CENTRE_FIELDS), tensor(ROTATION_FIELDS)
    scales, opacities = tensor(SCALE_FIELDS).exp(), tensor(("opacity",))[:, 0].sigmoid()
    largest = torch.zeros(len(data), device="cuda")
    for view in views:
        value = torch.zeros(len(data), 1, device="cuda", requires_grad=True)
        image = rasterization(
            means,
            quats,
            scales,
            opacities,
            value,
            torch.tensor(np.linalg.inv(view["c2w"]), dtype=torch.float32, device="cuda")[None],
            torch.tensor(view["K"], dtype=torch.float32, device="cuda")[None],
            view["w"],
            view["h"],
            rasterize_mode="antialiased" if antialiased else "classic",
        )[0]
        image.sum().backward()
        largest = torch.maximum(largest, value.grad[:, 0] / (view["w"] * view["h"]))
    return largest.cpu().numpy()


def floater_keep(
    data: np.ndarray, names: list[str], cameras: list[dict], antialiased: bool
) -> np.ndarray:
    """Keep what a photo shows, and what stays small from beside the photos."""
    shown = painted_share(data, names, cameras, antialiased) >= PHOTO_SHARE
    off_path = painted_share(data, names, off_path_views(cameras), antialiased)
    return shown | (off_path <= OFF_PATH_SHARE)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("input", type=Path, help="Gaussian splat PLY to filter")
    parser.add_argument(
        "-o", "--output", type=Path, default=None, help="output PLY (default: overwrite input)"
    )
    parser.add_argument(
        "--crop-quantile",
        type=float,
        default=None,
        help=(
            "keep Gaussians within this distance quantile of the subject centre, e.g. 0.85 "
            "(default: off)"
        ),
    )
    parser.add_argument(
        "--crop-radius",
        type=float,
        default=None,
        help="explicit crop radius in world units; overrides --crop-quantile",
    )
    parser.add_argument(
        "--crop-centre",
        type=lambda text: tuple(float(part) for part in text.split(",")),
        default=None,
        metavar="X,Y,Z",
        help="explicit crop centre; default is the median of the visible Gaussians",
    )
    parser.add_argument(
        "--opacity",
        type=float,
        default=0.0,
        help="drop Gaussians below this opacity, e.g. 0.05 (default: off)",
    )
    parser.add_argument(
        "--floaters",
        type=Path,
        default=None,
        metavar="DATA_DIR",
        help="remove floaters, judged against the photo cameras of this data directory",
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="run directory with dataparser_transforms.json and config.yml "
        "(default: the input's directory)",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="report what would be removed and write nothing"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not 0.0 <= args.opacity < 1.0:
        print("[ERROR]: --opacity must be in [0, 1)", file=sys.stderr)
        return 2
    if args.crop_quantile is not None and not 0.0 < args.crop_quantile <= 1.0:
        print("[ERROR]: --crop-quantile must be in (0, 1]", file=sys.stderr)
        return 2
    if args.crop_radius is not None and args.crop_radius <= 0.0:
        print("[ERROR]: --crop-radius must be positive", file=sys.stderr)
        return 2
    if args.crop_centre is not None and len(args.crop_centre) != 3:
        print("[ERROR]: --crop-centre needs three comma-separated numbers", file=sys.stderr)
        return 2

    try:
        data, names = read_ply(args.input)
    except (PlyError, OSError) as exc:
        print(f"[ERROR]: {exc}", file=sys.stderr)
        return 1

    stages: list[tuple[str, np.ndarray]] = []
    try:
        if args.crop_quantile is not None or args.crop_radius is not None:
            keep_crop, origin, cut = crop_keep(
                data, names, args.crop_quantile, args.crop_radius, args.crop_centre
            )
            stages.append(
                (
                    f"crop r>{cut:.3f} @ ({origin[0]:.2f}, {origin[1]:.2f}, {origin[2]:.2f})",
                    keep_crop,
                )
            )
        if args.opacity > 0.0:
            stages.append((f"opacity < {args.opacity}", opacity_keep(data, names, args.opacity)))
        if args.floaters is not None:
            run_dir = args.run_dir or args.input.parent
            cameras = photo_cameras(args.floaters, run_dir)
            if cameras is None:
                print("[clean]: floaters are kept: the stage needs a perspective lens")
            else:
                config = (run_dir / "config.yml").read_text(encoding="utf-8")
                antialiased = "rasterize_mode: antialiased" in config
                stages.append(("floaters", floater_keep(data, names, cameras, antialiased)))
    except (PlyError, OSError) as exc:
        print(f"[ERROR]: {exc}", file=sys.stderr)
        return 1

    total = len(data)
    keep = np.ones(total, dtype=bool)
    for label, stage in stages:
        # Report each stage against what earlier stages left, so the numbers add up
        # to the final count instead of double-counting Gaussians two stages agree on.
        removed = int((keep & ~stage).sum())
        keep &= stage
        print(f"[clean]: {label:<40} -{removed:>9,} ({removed / total:6.2%})")

    survivors = int(keep.sum())
    print(f"[clean]: {'kept':<40}  {survivors:>9,} ({survivors / total:6.2%} of {total:,})")
    if not stages:
        print("[clean]: every stage disabled, nothing to do")

    if args.dry_run:
        print("[clean]: dry run, no file written")
        return 0
    if survivors == 0:
        print(
            "[ERROR]: every Gaussian was filtered out; refusing to write an empty splat",
            file=sys.stderr,
        )
        return 1

    output = args.output or args.input
    before = args.input.stat().st_size
    write_ply(output, data[keep], names)
    after = output.stat().st_size
    print(f"[clean]: {before / 1e6:.1f} MB -> {after / 1e6:.1f} MB  ({output})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
