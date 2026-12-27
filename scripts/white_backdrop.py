"""Give a mask back the pieces of the object that the model dropped, such as a figure's base, where
the photo's backdrop makes them certain: clipped white all round, as in a light box or a shop's
turntable set. run.sh calls it after `process --mask rembg`.

An ordinary photo has no border that white, so its mask stays as it is.
"""

import numpy as np
from PIL import Image
from scipy.ndimage import label, maximum_filter, minimum_filter

WHITE = 250  # the lowest channel of a clipped backdrop
NEARLY_ALL = 0.95  # of the border; a turntable set leaves a faint shade along one side
OBJECT = 225  # darker than this is not backdrop
EDGE = 240  # nor, next to a found piece, darker than this
SIDE = 800  # pixels the sizes below refer to: the long side the search works at
WIDTH = 9  # a piece narrower than this is an edge or a whisker
AREA = 400  # a smaller one is noise


def _on_white(rgb: np.ndarray) -> bool:
    rim = max(2, min(rgb.shape[:2]) // 100)
    border = np.concatenate(
        [
            rgb[:rim].reshape(-1, 3),
            rgb[-rim:].reshape(-1, 3),
            rgb[:, :rim].reshape(-1, 3),
            rgb[:, -rim:].reshape(-1, 3),
        ]
    )
    return bool((border.min(axis=1) >= WHITE).mean() >= NEARLY_ALL)


def dropped_pieces(photo: Image.Image, alpha: Image.Image) -> np.ndarray | None:
    """Where the mask ALPHA of the RGB PHOTO lacks a solid piece that touches it, as booleans of the
    photo's size; None when it lacks none or the backdrop is not clipped white."""
    full = np.asarray(photo)
    if not _on_white(full):
        return None
    scale = min(1.0, SIDE / max(photo.size))
    size = (round(photo.width * scale), round(photo.height * scale))
    small = np.asarray(photo.resize(size, Image.Resampling.BOX))
    mask = np.asarray(alpha.resize(size, Image.Resampling.BOX)) > 127
    missing = (small.min(axis=2) < OBJECT) & ~maximum_filter(mask, 5)
    # an opening: what is narrower than WIDTH goes, the rest keeps its shape
    missing = maximum_filter(minimum_filter(missing, WIDTH), WIDTH)
    parts, _ = label(missing)
    keep = np.bincount(parts.ravel()) >= AREA
    keep[0] = False
    touching = np.zeros_like(keep)
    touching[np.unique(parts[maximum_filter(mask, WIDTH)])] = True
    pieces = (keep & touching)[parts]
    if not pieces.any():
        return None
    # up to the object's own edge, which the search stopped short of
    pieces = Image.fromarray(maximum_filter(pieces, 13)).resize(
        photo.size, Image.Resampling.NEAREST
    )
    return np.asarray(pieces) & (full.min(axis=2) < EDGE)
