"""Put a mask right where the photo's backdrop makes it certain: clipped white all round, as in a
light box or a shop's turntable set. The mask gets back the pieces of the object that the model
dropped, such as a figure's base or the pale rim of one, and loses a fringe of clipped backdrop
that it took along. run.sh calls it after `process --mask rembg`.

An ordinary photo has no border that white, so its mask stays as it is.
"""

import numpy as np
from PIL import Image

WHITE = 250  # the lowest channel of a clipped backdrop
NEARLY_ALL = 0.95  # of the border; a turntable set leaves a faint shade along one side
OBJECT = 225  # darker than this is not backdrop
EDGE = 240  # nor, next to a found piece, darker than this
SIDE = 800  # pixels the sizes below refer to: the long side the search works at
WIDTH = 9  # a piece narrower than this is an edge or a whisker
AREA = 400  # a smaller one is noise
RIM = 8  # how far a mask's edge may lie inside the object's (a base's rim) or outside it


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


def repaired(photo: Image.Image, alpha: Image.Image) -> np.ndarray | None:
    """The mask ALPHA of the RGB PHOTO put right, as booleans of the photo's size; None when nothing
    is wrong with it or the backdrop is not clipped white."""
    full = np.asarray(photo)
    if not _on_white(full):
        return None
    # here, not at the top: scipy takes most of a second to load, and most photos end above
    from scipy.ndimage import binary_dilation, label, maximum_filter, minimum_filter

    lowest = full.min(axis=2)
    before = np.asarray(alpha) > 127
    reach = round(RIM * max(1.0, max(photo.size) / SIDE))
    # clipped backdrop inside the mask's edge, reached from outside
    masked = before & ~binary_dilation(~before, iterations=reach, mask=~before | (lowest >= WHITE))
    # what is not backdrop and hangs together with the mask, a few pixels out
    after = binary_dilation(masked, iterations=reach, mask=masked | (lowest < OBJECT))
    scale = min(1.0, SIDE / max(photo.size))
    size = (round(photo.width * scale), round(photo.height * scale))
    small = np.asarray(photo.resize(size, Image.Resampling.BOX))
    shrunk = Image.fromarray(masked.astype(np.uint8) * 255).resize(size, Image.Resampling.BOX)
    mask = np.asarray(shrunk) > 127
    missing = (small.min(axis=2) < OBJECT) & ~maximum_filter(mask, 5)
    # an opening: what is narrower than WIDTH goes, the rest keeps its shape
    missing = maximum_filter(minimum_filter(missing, WIDTH), WIDTH)
    parts, _ = label(missing)
    keep = np.bincount(parts.ravel()) >= AREA
    keep[0] = False
    touching = np.zeros_like(keep)
    touching[np.unique(parts[maximum_filter(mask, WIDTH)])] = True
    pieces = (keep & touching)[parts]
    if pieces.any():
        # up to the object's own edge, which the search stopped short of
        grown = Image.fromarray(maximum_filter(pieces, 13))
        after |= np.asarray(grown.resize(photo.size, Image.Resampling.NEAREST)) & (lowest < EDGE)
    return after if (after != before).any() else None
