# /// script
# requires-python = "==3.11.*"
# dependencies = ["fal-client==1.1.1", "httpx>=0.27", "numpy>=2", "pillow>=11"]
# ///
"""Have Nano Banana 3 on fal.ai draw one side of an object from pictures of it. This costs money.

`create.py views --draw` and `create.py photo` call this with uv once the user has confirmed the
price: `generate.py job.json`. FAL_KEY holds the user's key. The job's format is in
docs/create_design.md, the handling of the order in ../fal_order.py.
"""

from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fal_order  # noqa: E402

ENDPOINT = "google/nano-banana-3/edit"
SETTINGS = {"resolution": "2K", "aspect_ratio": "1:1", "output_format": "png", "num_images": 1}


def request_of(job: dict, folder: Path) -> tuple[str, dict]:
    """Upload the pictures in the order the prompt numbers them."""
    sent = folder / "sent"
    sent.mkdir(exist_ok=True)
    urls = []
    for number, image in enumerate(job["images"], 1):
        picture = sent / f"{number}.png"
        fal_order.square(Path(image["image"]), picture)
        urls.append(fal_order.upload(picture))
    return ENDPOINT, {"prompt": job["prompt"], "image_urls": urls} | SETTINGS


def save(job: dict, answer: dict) -> dict:
    output = Path(job["output"])
    part = output.with_name(output.name + ".download")
    urllib.request.urlretrieve(answer["images"][0]["url"], part)
    part.replace(output)
    return {"settings": SETTINGS, "usage": answer.get("usage")}


if __name__ == "__main__":
    fal_order.run(request_of, save)
