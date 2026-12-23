# /// script
# requires-python = "==3.11.*"
# dependencies = [
#     "mapanything @ git+https://github.com/facebookresearch/map-anything.git@3d10cf7a3016fc0f9bb13a071ee66c47b10be0d9",
#     "numpy>=2",
#     "torch==2.6.0",
#     "torchaudio==2.6.0",
#     "torchvision==0.21.0",
# ]
# ///
"""Remove false image pairs from a COLMAP database, for `sfm --pair-prior` (called by sfm.sh).

An object that repeats around its axis matches itself across frames taken from different sides,
and SfM then folds the orbit. A pose network does not match features and places those frames
apart, if only to a few degrees.

`poses` predicts camera rotations with MapAnything (needs a GPU and its own environment: the
image's priors venv, or uv with the dependencies above). `gate` drops the pairs whose predicted
relative rotation is too large. `consistent` drops the pairs whose matches disagree with the
rotations of a finished model, so that a second mapping can use all others.

The gate compares full rotations and not viewing directions: seen from high above, two cameras a
quarter turn apart look in similar directions. Turning the phone from portrait to landscape
therefore counts as a rotation of 90 degrees.
"""

from __future__ import annotations

import argparse
import sqlite3
from pathlib import Path
from typing import Callable

import numpy as np

WEIGHTS = "facebook/map-anything-apache"
WEIGHTS_REVISION = "00f9c245bbcb60522d1ed7f9e9d88462c6e3f38a"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
MAX_IMAGE_ID = 2147483647  # COLMAP's pair_id = image_id1 * MAX_IMAGE_ID + image_id2


def rotation_angle(a: np.ndarray, b: np.ndarray) -> float:
    """Angle in degrees between two rotation matrices."""
    return float(np.degrees(np.arccos(np.clip((np.trace(a @ b.T) - 1) / 2, -1, 1))))


def filter_pairs(database: Path, keep: Callable[[int, int, np.ndarray], bool]) -> tuple[int, int]:
    """Delete the pairs for which keep(id1, id2, matches) is false; return (kept, dropped)."""
    db = sqlite3.connect(database)
    kept, dropped = 0, []
    query = "SELECT pair_id, rows, data FROM two_view_geometries WHERE rows > 0"
    for pair_id, rows, data in db.execute(query):
        id1, id2 = divmod(pair_id, MAX_IMAGE_ID)
        if keep(id1, id2, np.frombuffer(data, np.uint32).reshape(rows, 2)):
            kept += 1
        else:
            dropped.append((pair_id,))
    db.executemany("DELETE FROM two_view_geometries WHERE pair_id = ?", dropped)
    db.commit()
    db.close()
    return kept, len(dropped)


def image_names(database: Path) -> dict[int, str]:
    db = sqlite3.connect(database)
    names = dict(db.execute("SELECT image_id, name FROM images"))
    db.close()
    return names


def poses(images: Path, out: Path) -> None:
    """Write MapAnything's world-to-camera rotation of every image, and its field of view in degrees
    over the longer side."""
    import torch
    from mapanything.models import MapAnything
    from mapanything.utils.image import load_images

    paths = sorted(p for p in images.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    model = MapAnything.from_pretrained(WEIGHTS, revision=WEIGHTS_REVISION).to("cuda").eval()
    # The image encoder holds over half of the weights. In bf16 (autocast computes in it anyway),
    # 8 frames at a time and off the GPU before the attention over all frames, it lowers the peak
    # for 84 frames from 14 to 10 GiB.
    encoder = model.encoder.to(torch.bfloat16)
    encode = encoder.forward

    def encode_in_chunks(batch):
        parts = [
            encode(type(batch)(image=images, data_norm_type=batch.data_norm_type))
            for images in batch.image.split(8)
        ]
        encoder.to("cpu")
        torch.cuda.empty_cache()
        out = parts[0]
        out.features = torch.cat([part.features for part in parts]).float()
        if out.registers is not None:
            out.registers = torch.cat([part.registers for part in parts]).float()
        return out

    encoder.forward = encode_in_chunks
    views = load_images([str(p) for p in paths])
    if len(views) != len(paths):
        raise SystemExit(
            f"[ERROR]: MapAnything read {len(views)} of {len(paths)} images in {images}"
        )
    with torch.no_grad():
        predictions = model.infer(
            views,
            memory_efficient_inference=True,
            minibatch_size=1,
            use_amp=True,
            amp_dtype="bf16",
            apply_mask=False,
            mask_edges=False,
        )
    c2w = np.stack([p["camera_poses"][0].float().cpu().numpy() for p in predictions])
    fovs = []
    for p in predictions:
        longer = max(p["img_no_norm"].shape[1:3])
        fovs.append(2 * np.degrees(np.arctan(longer / 2 / float(p["intrinsics"][0][0, 0]))))
    np.savez(
        out,
        names=[p.name for p in paths],
        rotations=c2w[:, :3, :3].transpose(0, 2, 1),
        fovs=fovs,
    )


def gate(database: Path, rotations_file: Path, max_angle: float) -> None:
    """Keep the pairs whose predicted relative rotation is below max_angle."""
    with np.load(rotations_file) as data:
        rotations = dict(zip(data["names"].tolist(), data["rotations"], strict=True))
    names = image_names(database)
    missing = sorted(set(names.values()) - set(rotations))
    if missing:
        raise SystemExit(
            f"[ERROR]: No predicted pose for {len(missing)} images (first: {missing[0]})"
        )
    kept, dropped = filter_pairs(
        database,
        lambda id1, id2, _: (
            rotation_angle(rotations[names[id1]], rotations[names[id2]]) < max_angle
        ),
    )
    print(
        f"[INFO]: Pair prior keeps {kept} of {kept + dropped} pairs (under {max_angle:g} degrees)"
    )


def consistent(database: Path, model: Path, max_error: float) -> None:
    """Keep the pairs whose matches give the model's relative rotation to within max_error."""
    import pycolmap

    reconstruction = pycolmap.Reconstruction(str(model))
    cameras = {
        im.name: reconstruction.cameras[im.camera_id] for im in reconstruction.images.values()
    }
    rotations = {
        im.name: im.cam_from_world.rotation.matrix() for im in reconstruction.images.values()
    }
    names = image_names(database)
    lost = len(set(names.values()) - set(rotations))
    if lost:
        print(f"[WARN]: The gated model lacks {lost} of {len(names)} images; they lose all pairs")
    db = sqlite3.connect(database)
    keypoints = {
        image_id: np.frombuffer(data, np.float32).reshape(rows, cols)[:, :2].astype(float)
        for image_id, rows, cols, data in db.execute(
            "SELECT image_id, rows, cols, data FROM keypoints"
        )
    }
    db.close()
    pycolmap.set_random_seed(0)

    def agrees(id1: int, id2: int, matches: np.ndarray) -> bool:
        name1, name2 = names[id1], names[id2]
        if name1 not in rotations or name2 not in rotations:
            return False
        view1, view2 = (cameras[name1], keypoints[id1]), (cameras[name2], keypoints[id2])
        geometry = pycolmap.estimate_calibrated_two_view_geometry(*view1, *view2, matches)
        if not pycolmap.estimate_two_view_geometry_pose(*view1, *view2, geometry):
            return False
        relative = geometry.cam2_from_cam1.rotation.matrix()
        return rotation_angle(relative, rotations[name2] @ rotations[name1].T) < max_error

    kept, dropped = filter_pairs(database, agrees)
    print(f"[INFO]: {kept} of {kept + dropped} pairs agree with the gated model")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("poses", help=poses.__doc__)
    p.add_argument("images", type=Path)
    p.add_argument("out", type=Path)
    p = commands.add_parser("gate", help=gate.__doc__)
    p.add_argument("database", type=Path)
    p.add_argument("rotations", type=Path)
    p.add_argument("--max-angle", type=float, default=45.0)
    p = commands.add_parser("consistent", help=consistent.__doc__)
    p.add_argument("database", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("--max-error", type=float, default=5.0)
    args = parser.parse_args()
    if args.command == "poses":
        poses(args.images, args.out)
    elif args.command == "gate":
        gate(args.database, args.rotations, args.max_angle)
    else:
        consistent(args.database, args.model, args.max_error)


if __name__ == "__main__":
    main()
