# /// script
# requires-python = ">=3.11"
# dependencies = ["fal-client==1.1.1", "numpy>=2", "pillow>=11"]
# ///
"""Order a textured mesh from Tripo H3.5 on fal.ai and download it. This costs money.

`create.py model --backend tripo` calls this with uv once the user has confirmed the price:
`generate.py job.json`. FAL_KEY holds the user's key. The job's format is in docs/create_design.md.

The order's number goes into `request.json` next to the job before the wait begins. If that file
exists, this fetches the ordered model and orders nothing. A request the service turned down is
renamed to `request.failed.json`, so that the next run may order again.

The settings are those of the blind comparison in docs/recon_and_generation.md.
"""

from __future__ import annotations

import json
import math
import sys
import time
import urllib.request
from pathlib import Path

import fal_client
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from create import edit_glb  # noqa: E402

ONE, FOUR = "tripo3d/h3.5/image-to-3d", "tripo3d/h3.5/multiview-to-3d"
SETTINGS = {
    "texture": True,
    "pbr": True,
    "geometry_quality": "detailed",
    "texture_quality": "standard",
}
SIZE, MARGIN = 1024, 0.08  # of the square pictures sent; the margin is a share of the object
KEEP_S = 24 * 3600  # how long fal.ai keeps the pictures and the model
WAIT_S, POLL_S = 3600, 10


def square(source: Path, target: Path) -> None:
    """The masked SOURCE in the middle of a square picture, white where it is transparent."""
    with Image.open(source) as image:
        rgba = np.asarray(image.convert("RGBA")).copy()
    alpha = rgba[..., 3]
    rgba[alpha == 0, :3] = 255
    ys, xs = np.nonzero(alpha > 127)
    x, y = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
    half = max(np.ptp(xs), np.ptp(ys)) * (0.5 + MARGIN)
    box = (round(x - half), round(y - half), round(x + half), round(y + half))
    picture = Image.fromarray(rgba).crop(box)
    picture.resize((SIZE, SIZE), Image.Resampling.LANCZOS).save(target)


def order(job: dict, folder: Path) -> dict:
    """Upload the pictures and submit the paid request."""
    sent = folder / "sent"
    sent.mkdir(exist_ok=True)
    urls = []
    for view in job["views"]:
        picture = sent / f"{view['name']}.png"
        square(Path(view["image"]), picture)
        keep = fal_client.StorageSettings(expires_in=KEEP_S)
        urls.append(fal_client.upload_file(picture, lifecycle=keep))
    pictures = {"image_url": urls[0]} if len(urls) == 1 else {"image_urls": urls}
    seeds = {"model_seed": job["seed"], "texture_seed": job["seed"]}
    limit = {"face_limit": job["faces"]} if job["faces"] else {}
    endpoint = ONE if len(urls) == 1 else FOUR
    handle = fal_client.submit(
        endpoint,
        arguments=pictures | SETTINGS | seeds | limit,
        headers={
            "X-Fal-Object-Lifecycle-Preference": json.dumps({"expiration_duration_seconds": KEEP_S})
        },
    )
    return {"endpoint": endpoint, "request_id": handle.request_id, "time": time.time()}


def fetch(request: dict) -> tuple[dict | None, str]:
    """Wait for the ordered model: the service's answer, or None and why there will be none."""
    endpoint, number = request["endpoint"], request["request_id"]
    until = time.monotonic() + WAIT_S
    while not isinstance(state := fal_client.status(endpoint, number), fal_client.Completed):
        if time.monotonic() > until:
            sys.exit("[ERROR]: No model yet. The same command later fetches it without a new order")
        time.sleep(POLL_S)
    if state.error:
        return None, state.error
    try:
        return fal_client.result(endpoint, number), ""
    except fal_client.FalClientHTTPError as error:
        if error.status_code not in (400, 422):  # not about the request itself
            raise
        return None, str(error)


def face_front(document: dict) -> None:
    """Tripo's models look along +x. Those of mini-mesh look along +z, as glTF asks for."""
    scene = document["scenes"][document.get("scene", 0)]
    turn = {"name": "front", "rotation": [0, -math.sqrt(0.5), 0, math.sqrt(0.5)]}
    document["nodes"].append(turn | {"children": scene["nodes"]})
    scene["nodes"] = [len(document["nodes"]) - 1]


def main() -> None:
    path = Path(sys.argv[1])
    job, folder, note = json.loads(path.read_text(encoding="utf-8")), path.parent, "request.json"
    if not (folder / note).is_file():
        request = order(job, folder)
        (folder / note).write_text(json.dumps(request, indent=1), encoding="utf-8")
        print(f"Ordered as {request['request_id']}; this takes 5 to 10 minutes", flush=True)
    request = json.loads((folder / note).read_text(encoding="utf-8"))
    answer, reason = fetch(request)
    if answer is None:
        (folder / note).rename(folder / "request.failed.json")
        sys.exit(f"[ERROR]: Tripo made no model: {reason}")
    seconds = round(time.time() - request["time"], 1)
    output = Path(job["output"])
    part = output.with_name(output.name + ".download")
    urllib.request.urlretrieve(answer["model_mesh"]["url"], part)
    edit_glb(part, face_front)
    part.replace(output)
    result = {
        "models": [f"{request['endpoint']} on fal.ai"],
        "settings": SETTINGS | {"request_id": request["request_id"]},
        "times": {"generate_s": seconds},
    }
    (folder / "result.json").write_text(json.dumps(result, indent=1), encoding="utf-8")


if __name__ == "__main__":
    try:
        main()
    except fal_client.FalClientHTTPError as error:  # a wrong key, no credit
        sys.exit(f"[ERROR]: fal.ai refused with {error.status_code}: {error}")
