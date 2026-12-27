"""One paid request on fal.ai, ordered once: shared by the generate.py files that uv runs.

`request.json` next to the job says that an order is going out, before it is sent, and gets the
order's number once fal.ai has given one. With the number, this fetches what was ordered and orders
nothing. Without it, nobody knows whether the order arrived, and only the user can say to order
again (create.py --order-again). A request the service turned down after all is renamed to
`request.failed.json`, so that the next run may order again.
"""

from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
from collections.abc import Callable
from pathlib import Path

import fal_client
import httpx
import numpy as np
from PIL import Image, ImageOps

SIZE, MARGIN = 2048, 0.08  # of the square pictures sent; the margin is a share of the object
KEEP_S = 24 * 3600  # how long fal.ai keeps the pictures and the answer
WAIT_S, POLL_S = 3600, 10


def square(source: Path, target: Path) -> None:
    """SOURCE with its object in the middle of a square picture, white where it is transparent."""
    with Image.open(source) as image:
        rgba = np.asarray(ImageOps.exif_transpose(image).convert("RGBA")).copy()
    alpha = rgba[..., 3]
    rgba[alpha == 0, :3] = 255
    ys, xs = np.nonzero(alpha > 127)
    x, y = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
    half = max(np.ptp(xs), np.ptp(ys)) * (0.5 + MARGIN)
    left, top, side = round(x - half), round(y - half), round(2 * half)
    picture = Image.new("RGBA", (side, side), (255, 255, 255, 0))
    picture.paste(Image.fromarray(rgba), (-left, -top))
    picture.resize((SIZE, SIZE), Image.Resampling.LANCZOS).save(target)


def upload(picture: Path) -> str:
    keep = fal_client.StorageSettings(expires_in=KEEP_S)
    return fal_client.upload_file(picture, lifecycle=keep)


def _write(path: Path, data: dict) -> None:
    part = path.with_name(path.name + ".part")
    part.write_text(json.dumps(data, indent=1), encoding="utf-8")
    part.replace(path)


def _submit(endpoint: str, arguments: dict, note: Path, usd: float) -> None:
    """Send the order once. fal_client.submit would send it again, up to ten times, when the
    connection drops, though fal.ai may have accepted it the first time."""
    marker = {"endpoint": endpoint, "usd": usd, "time": time.time()}
    headers = {
        "Authorization": f"Key {os.environ['FAL_KEY']}",
        "X-Fal-Object-Lifecycle-Preference": json.dumps({"expiration_duration_seconds": KEEP_S}),
    }
    _write(note, marker)
    try:
        response = httpx.post(
            f"https://queue.fal.run/{endpoint}", json=arguments, headers=headers, timeout=120
        )
        code = response.status_code
        if 400 <= code < 500 and code != 408:  # turned down, so not ordered
            note.unlink()
            sys.exit(f"[ERROR]: fal.ai refused with {code}: {response.text}")
        response.raise_for_status()
        _write(note, marker | {"request_id": response.json()["request_id"]})
    except (httpx.HTTPError, ValueError, KeyError) as error:
        sys.exit(f"[ERROR]: No order number came back, though fal.ai may have the order: {error}")


def _fetch(request: dict) -> tuple[dict | None, str]:
    """Wait for what was ordered: the service's answer, or None and why there will be none."""
    endpoint, number = request["endpoint"], request["request_id"]
    until = time.monotonic() + WAIT_S
    while not isinstance(state := fal_client.status(endpoint, number), fal_client.Completed):
        if time.monotonic() > until:
            sys.exit("[ERROR]: No answer yet. The same command later fetches it, without new cost")
        time.sleep(POLL_S)
    if state.error:
        return None, state.error
    try:
        return fal_client.result(endpoint, number), ""
    except fal_client.FalClientHTTPError as error:
        if error.status_code not in (400, 422):  # not about the request itself
            raise
        return None, str(error)


def run(
    request_of: Callable[[dict, Path], tuple[str, dict]], save: Callable[[dict, dict], dict]
) -> None:
    """Order for the job.json named on the command line, followed by the price in USD.
    REQUEST_OF(job, folder) gives endpoint and arguments; SAVE(job, answer) downloads the result and
    returns result.json without the times."""
    path = Path(sys.argv[1])
    job, folder = json.loads(path.read_text(encoding="utf-8")), path.parent
    note = folder / "request.json"
    try:
        if not note.is_file():
            _submit(*request_of(job, folder), note, float(sys.argv[2]))
        request = json.loads(note.read_text(encoding="utf-8"))
        if "request_id" not in request:
            sys.exit(f"[ERROR]: {note} has no order number; create.py says how to go on")
        print(f"Ordered as {request['request_id']}", flush=True)
        answer, reason = _fetch(request)
        if answer is None:
            note.rename(folder / "request.failed.json")
            sys.exit(f"[ERROR]: fal.ai made nothing: {reason}")
        seconds = round(time.time() - request["time"], 1)
        result = save(job, answer)
        result["models"] = [f"{request['endpoint']} on fal.ai"]
        result["settings"] = result.get("settings", {}) | {"request_id": request["request_id"]}
        result["times"] = {"generate_s": seconds}
        _write(folder / "result.json", result)
    except fal_client.FalClientHTTPError as error:  # a wrong key, no credit
        sys.exit(f"[ERROR]: fal.ai refused with {error.status_code}: {error}")
    except urllib.error.URLError as error:
        sys.exit(
            f"[ERROR]: The download failed: {error}. The same command tries again; fal.ai keeps "
            f"files for a day, after that only deleting {folder} orders anew"
        )
