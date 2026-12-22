#!/usr/bin/env python3
"""Give pictures the object's mask as alpha, in place: rembg with BiRefNet, on the CPU.

Runs in a generator's environment. The colours stay as they are; rembg's own cut-outs are black off
the object, which shows at the edges.
"""

import sys

import numpy as np
import rembg
from PIL import Image


def main() -> None:
    session = rembg.new_session("birefnet-general", providers=["CPUExecutionProvider"])
    for path in sys.argv[1:]:
        with Image.open(path) as image:
            rgb = image.convert("RGB")
        mask = rembg.remove(rgb, session=session, only_mask=True)
        rgb.putalpha(mask)
        rgb.save(path)
        print(f"{path}: {np.asarray(mask).mean() / 255:.1%} of the picture", flush=True)


if __name__ == "__main__":
    main()
