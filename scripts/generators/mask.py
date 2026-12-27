# /// script
# requires-python = "==3.11.*"
# dependencies = ["numpy", "onnxruntime==1.23.2", "pillow", "rembg==2.0.69"]
# ///
"""Give pictures the object's mask as alpha, in place: rembg with BiRefNet.

create.py runs this with uv on the CPU, or in the Docker image when the graphics card has room. The
colours stay as they are; rembg's own results are black off the object, which shows at the edges.

The full BiRefNet passed 12 GB of RAM on the CPU, and the lite one 10 GB with onnxruntime's memory
arena, so the CPU gets the lite one without the arena (6 GB) and says so.
"""

import shutil
import subprocess
import sys

import numpy as np
import onnxruntime
import rembg
from PIL import Image

LITE = "birefnet-general-lite"


def card_free_mib() -> int:
    if not shutil.which("nvidia-smi"):
        return 0
    query = ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"]
    found = subprocess.run(query, capture_output=True, text=True, check=False).stdout.split()
    return int(found[0]) if found and found[0].isdigit() else 0


def session() -> "rembg.sessions.base.BaseSession":
    free = card_free_mib()
    if "CUDAExecutionProvider" in onnxruntime.get_available_providers() and free >= 7000:
        model = "birefnet-general" if free >= 8000 else LITE
        print(f"[INFO]: masking with {model} on the graphics card", flush=True)
        return rembg.new_session(model, providers=["CUDAExecutionProvider"])
    print(
        f"[WARN]: masking with {LITE} on the CPU, since no graphics card has room for the full "
        "model; its masks are less exact, so look at them",
        flush=True,
    )
    lite = rembg.new_session(LITE, providers=["CPUExecutionProvider"])
    options = onnxruntime.SessionOptions()
    options.enable_cpu_mem_arena = options.enable_mem_pattern = False
    lite.inner_session = onnxruntime.InferenceSession(
        str(type(lite).download_models()), options, providers=["CPUExecutionProvider"]
    )
    return lite


def main() -> None:
    model = session()
    for path in sys.argv[1:]:
        with Image.open(path) as image:
            rgb = image.convert("RGB")
        mask = rembg.remove(rgb, session=model, only_mask=True)
        rgb.putalpha(mask)
        rgb.save(path)
        print(f"{path}: {np.asarray(mask).mean() / 255:.1%} of the picture", flush=True)


if __name__ == "__main__":
    main()
