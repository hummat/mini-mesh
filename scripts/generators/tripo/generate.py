# /// script
# requires-python = ">=3.11"
# dependencies = ["fal-client==1.1.1", "httpx>=0.27", "numpy>=2", "pillow>=11"]
# ///
"""Order a textured mesh from Tripo H3.5 on fal.ai and download it. This costs money.

`create.py model --backend tripo` calls this with uv once the user has confirmed the price:
`generate.py job.json`. FAL_KEY holds the user's key. The job's format is in docs/create_design.md,
the handling of the order in ../fal_order.py.

The settings are those of the blind comparison behind the one-photo recipe (docs/create.md).
"""

from __future__ import annotations

import math
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import fal_order  # noqa: E402
from create import edit_glb  # noqa: E402

ONE, FOUR = "tripo3d/h3.5/image-to-3d", "tripo3d/h3.5/multiview-to-3d"
SETTINGS = {
    "texture": True,
    "pbr": True,
    "geometry_quality": "detailed",
    "texture_quality": "detailed",
}


def request_of(job: dict, folder: Path) -> tuple[str, dict]:
    """Upload the pictures; the endpoint and arguments of the order."""
    sent = folder / "sent"
    sent.mkdir(exist_ok=True)
    urls = []
    for view in job["views"]:
        picture = sent / f"{view['name']}.png"
        fal_order.square(Path(view["image"]), picture)
        urls.append(fal_order.upload(picture))
    pictures = {"image_url": urls[0]} if len(urls) == 1 else {"image_urls": urls}
    seeds = {"model_seed": job["seed"], "texture_seed": job["seed"]}
    limit = {"face_limit": job["faces"]} if job["faces"] else {}
    return ONE if len(urls) == 1 else FOUR, pictures | SETTINGS | seeds | limit


def face_front(document: dict) -> None:
    """Tripo's models look along +x. Those of mini-mesh look along +z, as glTF asks for."""
    scene = document["scenes"][document.get("scene", 0)]
    turn = {"name": "front", "rotation": [0, -math.sqrt(0.5), 0, math.sqrt(0.5)]}
    document["nodes"].append(turn | {"children": scene["nodes"]})
    scene["nodes"] = [len(document["nodes"]) - 1]


def save(job: dict, answer: dict) -> dict:
    output = Path(job["output"])
    if (
        not output.exists()
    ):  # moved there whole, so a run that stopped later need not fetch it again
        part = output.with_name(output.name + ".download")
        urllib.request.urlretrieve(answer["model_mesh"]["url"], part)
        edit_glb(part, face_front)
        part.replace(output)
    return {"settings": SETTINGS}


if __name__ == "__main__":
    fal_order.run(request_of, save)
