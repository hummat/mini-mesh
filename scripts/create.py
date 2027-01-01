#!/usr/bin/env python3
"""Create a 3D model from one or a few pictures of an object, with a generator instead of a scan.

    create.py photo minis/rider rider.jpg         # one photo of a miniature, online, for money

or step by step:

    create.py install                             # once, for Pixal3D; shows the licences and asks
    create.py new minis/rider front=rider.jpg     # mask the pictures
    create.py views minis/rider                   # optional: ask for the sides no picture shows
    create.py review minis/rider left accept      # decide about each of those (and, with
                                                  # --redraw-front, about the redrawn photo)
    create.py model minis/rider                   # build and clean the mesh
    create.py model minis/rider --backend tripo   # or have it built online, for money
    create.py status minis/rider

A project folder holds everything: `create.json` (pictures, decisions), `pictures/` (untouched
copies), `masked/`, `views/` (prompts and proposed pictures) and one folder per result in
`models/`. Every command takes `--json` and then prints the project's state for a program. The
formats are in docs/create_design.md, the limits of the results in docs/create.md.

Parts no picture shows are invented. Each result says so in its file name, inside the GLB and in
the record next to it.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parent))
import create_cameras as cameras  # noqa: E402
import licences  # noqa: E402
from matte import edit_glb  # noqa: E402
from matte import matte as matte_paint  # noqa: E402
from matte import opaque  # noqa: E402
from smooth_normals import smooth_normals  # noqa: E402

SCRIPTS = Path(__file__).resolve().parent
REPO = SCRIPTS.parent
SUFFIXES = (".png", ".jpg", ".jpeg", ".webp")
MAX_VIEWS = 16
# Degrees around the object from its front towards its own left side.
SIDES = {
    "front": 0,
    "front-left": 45,
    "left": 90,
    "back-left": 135,
    "back": 180,
    "back-right": 225,
    "right": 270,
    "front-right": 315,
}
MAIN_SIDES = ("front", "left", "back", "right")
# The order to ask for them: the two sides are drawn as halfway between the front and the back.
DRAW_ORDER = ("front", "back", "left", "right")
LIKE_FRONT = "This looks like the front again"
# Pictures of a mannequin from its left and right. Without one, drawings often stop half turned.
TURNED = SCRIPTS / "generators" / "nano-banana" / "turned"
# What the camera sees of a rider and mount from the front and back of the mount. The rider's front
# and back say nothing when the photo shows the mount's side.
MOUNTED = {
    "front": "from directly in front of the mount: it comes straight towards the camera, strongly "
    "foreshortened, we see its forehead, both eyes, its chest and both forelegs, and the rider's "
    "chest and face above its head",
    "back": "from directly behind the mount: it walks straight away from the camera, strongly "
    "foreshortened, we see its rump, its tail and both hind legs, and the rider's cloak and the "
    "back of its head above",
}
# Without it the rider looks at the camera in every drawing, and the model gets a second face.
RIDER_KEEPS = (
    "The rider's head stays turned on its body exactly as it is, it does not follow the camera: "
    "from behind that turn the face is hidden. A weapon keeps its direction too: one that points "
    "at the camera or away from it is seen short, one on the far side is hidden."
)
SAME = (
    "It is the same rigid model turned on a turntable: same pose, same height, same camera height "
    "looking slightly down, same paint colours and brushwork, same base. Weapons and shield stay "
    "in the same hands; never mirror the figure. Only this one figure with its base, whole, "
    "centred, plain white background, no text."
)
# For --redraw-front: the given photo of the front again, sharp.
REDRAW = (
    "This is a product photograph of one painted tabletop miniature on its round base, on a plain "
    "white background. Redraw this same photograph at high resolution. Change nothing: identical "
    "pose, proportions, camera angle and framing, identical colours, paint strokes and "
    "highlights, the same face with the same expression, the same trims, emblems, straps and "
    "ornaments, the same base with its stones and grass. Do not add, remove, move, restyle or "
    "smooth any detail. Only remove blur and compression noise so that what is already there is "
    "crisp. Keep the background pure white."
)
# What a redrawn front replaces in its view; the view keeps these of the photo under `photo`.
PHOTO_KEYS = ("picture", "masked", "sha256", "mask", "cropped", "fov")


class Problem(Exception):
    """Something the user has to change; main prints it without a traceback."""


# ---- generators ----


@dataclass(frozen=True)
class Backend:
    """A local 3D generator: scripts/generators/<name>/ with install.sh and generate.py."""

    name: str
    title: str
    disk: str
    licences: tuple[tuple[str, str], ...]  # part, terms


BACKENDS = {
    "pixal3d": Backend(
        "pixal3d",
        "Pixal3D (Tencent ARC Lab and Tsinghua University)",
        "about 40 GB of disk, an NVIDIA card with 12 GB, 16 GB of RAM and one to two hours",
        (
            (
                "European Union",
                "Pixal3D's model card carries the flag `extra_gated_eu_disallowed`: its authors "
                "marked the weights as not for users in the EU. The licence itself (MIT) says "
                "nothing of the kind, and Hugging Face does not enforce the flag while the model "
                "is not gated. If you are in the EU, whether you may use it is for you to settle. "
                "https://huggingface.co/TencentARC/Pixal3D",
            ),
            ("Pixal3D, code and weights", "MIT. https://github.com/TencentARC/Pixal3D"),
            (
                "nvdiffrast, which bakes the textures",
                "NVIDIA Source Code License: research and evaluation only, no commercial use. "
                "https://github.com/NVlabs/nvdiffrast/blob/v0.4.0/LICENSE.txt",
            ),
            (
                "DINOv3 weights, which read the pictures",
                "DINOv3 License: commercial use allowed; no military, nuclear, espionage or "
                "weapons use, no use under trade sanctions. They come from the copy Pixal3D's own "
                "code names, not from Meta's page, which asks for your contact details. "
                "https://ai.meta.com/resources/models-and-libraries/dinov3-license",
            ),
            (
                "Everything else",
                "TRELLIS.2 (o-voxel), CuMesh, FlexGEMM, NATTEN, rembg and BiRefNet: MIT. NAF: "
                "Apache-2.0. FlashAttention: BSD-3-Clause. CUDA toolkit: NVIDIA's EULA.",
            ),
        ),
    ),
}
DEFAULT_BACKEND = "pixal3d"


@dataclass(frozen=True)
class Service:
    """A paid model online, used with the user's own key: scripts/generators/<name>/generate.py,
    which uv runs. `usd` is the price of one `unit` with the settings in there."""

    title: str
    unit: str
    usd: float
    price: str  # where and when it was read
    notice: str
    key: str = "FAL_KEY"  # environment variable
    key_page: str = "https://fal.ai/dashboard/keys"


# 3D generators, for `model --backend`.
SERVICES = {
    "tripo": Service(
        "Tripo H3.5 on fal.ai",
        "model",
        0.65,
        "https://fal.ai/models/tripo3d/h3.5/multiview-to-3d, read 2026-12-25",
        "Your masked pictures are uploaded to fal.ai, which passes them on to Tripo. They and the "
        "model stay on fal.ai for a day, and whoever has their address can open them",
    )
}
# The image model that draws missing sides.
DRAWER = "nano-banana"
DRAWING = Service(
    "Nano Banana 3 on fal.ai",
    "drawing",
    0.10,
    "the mean of 29 drawings on 2026-12-31, from $0.07 to $0.17; "
    "token prices on https://fal.ai/models/google/nano-banana-3/edit",
    "Your pictures, the detail pictures as they are, are uploaded to fal.ai, which passes them on "
    "to Google. They and the drawings stay on fal.ai for a day, and whoever has their address can "
    "open them",
)


def need_key(service: Service) -> None:
    if not os.environ.get(service.key):
        raise Problem(
            f"{service.title} needs your own key in {service.key}; make one at {service.key_page}"
        )


def confirm(service: Service, count: int, project: Path, limit: float | None) -> None:
    """Show what COUNT orders from SERVICE cost and return only once that is confirmed: by typing
    yes, or beforehand by a LIMIT in USD that the price does not exceed."""
    usd, book_file = count * service.usd, project / "costs.jsonl"
    lines = book_file.read_text(encoding="utf-8").splitlines() if book_file.is_file() else []
    before = sum(json.loads(line)["usd"] for line in lines)
    print(
        f"{service.title}: {count} {service.unit}{'s' * (count > 1)} for about ${usd:.2f} "
        f"({service.price}). This project so far: ${before:.2f}.\n{service.notice}.",
        file=sys.stderr,
    )
    if limit is None:
        if not sys.stdin.isatty():
            raise Problem(f"Nothing ordered. Confirm the cost with --max-usd {usd:.2f}")
        print("Order it? Type yes: ", end="", file=sys.stderr, flush=True)
        if input().strip().lower() != "yes":
            raise Problem("Nothing ordered")
    elif usd > limit:
        raise Problem(f"Nothing ordered: the price is above --max-usd {limit:g}")


def book(project: Path, name: str, service: Service) -> None:
    """Count an order in costs.jsonl before it is sent, so that one that fails half-way counts."""
    with (project / "costs.jsonl").open("a", encoding="utf-8") as file:
        file.write(json.dumps({"time": now(), "service": name, "usd": service.usd}) + "\n")


HELD: set[Path] = set()  # projects this command holds for paid steps


@contextmanager
def paying(project: Path, again: bool) -> Iterator[None]:
    """Hold PROJECT for paid steps, so that two commands cannot order the same thing, and go no
    further while an order is unaccounted for, unless the user says to order AGAIN."""
    path = project.resolve()
    if path in HELD:
        yield
        return
    load(project)
    with (path / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise Problem(f"Another command is ordering for {project}; wait for it") from None
        set_aside_lost_orders(path, again)
        HELD.add(path)
        try:
            yield
        finally:
            HELD.discard(path)


def set_aside_lost_orders(project: Path, again: bool) -> None:
    """An order that was going out and has no number may or may not have been paid."""
    notes = [*project.glob("models/[0-9]*/request.json")]
    notes += project.glob("views/orders/[0-9]*/request.json")
    for note in sorted(notes):
        order = json.loads(note.read_text(encoding="utf-8"))
        if "request_id" in order:
            continue
        if not again:
            when = datetime.fromtimestamp(order["time"]).astimezone().isoformat(" ", "seconds")
            raise Problem(
                f"An order was going out and no order number came back: {order['endpoint']}, "
                f"{when}, about ${order['usd']:.2f}. It may have been paid. Look for it at "
                "https://fal.ai/dashboard, in the request history of that model and under billing. "
                f'If it is there, add "request_id": "..." with its number to {note} and run the '
                "command again to fetch it. If it did not go through, run the command again with "
                "--order-again"
            )
        note.rename(note.with_name("request.lost.json"))


def open_order(
    folder: Path, same: Callable[[Path, dict], bool], done: Callable[[Path], bool]
) -> Path | None:
    """The order in FOLDER that was sent for the SAME job and is not DONE with."""
    for out in sorted(folder.resolve().glob("[0-9]*"), reverse=True):
        if (out / "request.json").is_file() and not done(out):
            if same(out, json.loads((out / "job.json").read_text(encoding="utf-8"))):
                print(f"[INFO]: Taking up what was ordered in {out}", file=sys.stderr)
                return out
    return None


def send(name: str, service: Service, out: Path) -> dict:
    """Order the job in OUT from service NAME, or fetch it, and return its result.json."""
    if not (out / "result.json").is_file():
        script = SCRIPTS / "generators" / name / "generate.py"
        run(["uv", "run", "--script", script, out / "job.json", service.usd], out / "log.txt")
    return json.loads((out / "result.json").read_text(encoding="utf-8"))


def backend_home(name: str) -> Path:
    base = os.environ.get("MINI_MESH_CREATE_HOME") or REPO / ".local" / "create"
    return Path(base).expanduser().resolve() / name


def backend_python(name: str) -> Path:
    """The interpreter of an installed backend; Problem when it is not installed."""
    home = backend_home(name)
    if not (home / "installed.json").is_file():
        raise Problem(f"{name} is not installed. Run: uv run scripts/create.py install {name}")
    return home / "env" / "bin" / "python"


# ---- project ----


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def digest(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def write_json(path: Path, data: Any) -> None:
    """Replace PATH in one step: the viewer may read while a command writes."""
    part = path.with_name(path.name + ".part")
    part.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    part.replace(path)


def load(project: Path) -> dict:
    try:
        state = json.loads((project / "create.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise Problem(f"{project} is not a project; start one with `create.py new`") from None
    if state.get("v") != 1:
        raise Problem(f"{project}/create.json is from another version of mini-mesh")
    return state


def save(project: Path, state: dict) -> None:
    write_json(project / "create.json", state)


def side_of(text: str) -> tuple[str, float]:
    """Name and azimuth of a side: one of SIDES or degrees from the front towards its left."""
    if text in SIDES:
        return text, float(SIDES[text])
    if re.fullmatch(r"\d{1,3}", text) and int(text) < 360:
        return next((n for n, a in SIDES.items() if a == int(text)), text), float(text)
    raise Problem(f"{text!r} is no side. Use {', '.join(SIDES)} or degrees from 0 to 359")


def entry(state: dict, side: str) -> dict:
    for view in state["views"]:
        if view["side"] == side:
            return view
    raise Problem(f"The project has no view {side!r}")


def drawable(state: dict) -> list[dict]:
    """What can be drawn and decided on: the views, and in place of a photo that is to be redrawn
    its `redraw`, which has a state, prompt and history like a drawn side."""
    return [v.get("redraw", v) for v in state["views"]]


def picture_problem(path: Path) -> str | None:
    if path.suffix.lower() not in SUFFIXES:
        return f"{path} is not a {', '.join(s[1:] for s in SUFFIXES)} picture"
    try:
        with Image.open(path) as image:
            image.load()
    except (OSError, SyntaxError) as error:
        return f"{path} cannot be read as a picture: {error}"
    return None


def field_of_view(image: Image.Image) -> float | None:
    """Degrees over the longer side, from the 35 mm focal length phones and cameras record."""
    focal = image.getexif().get_ifd(0x8769).get(0xA405)
    return round(float(np.degrees(2 * np.arctan(18 / focal))), 2) if focal else None


def take_picture(project: Path, view: dict, source: Path) -> None:
    """Copy SOURCE into the project as the picture of VIEW."""
    target = project / "pictures" / f"{view['side']}{source.suffix.lower()}"
    target.parent.mkdir(exist_ok=True)
    shutil.copyfile(source, target)
    with Image.open(target) as image:
        view["fov"] = field_of_view(image) if view["origin"] == "given" else None
    view["picture"] = str(target.relative_to(project))
    view["sha256"] = digest(target)


def mask_pictures(project: Path, views: list[dict], mask: str, prompts: list[str]) -> None:
    """Write each view's picture with the object's mask as alpha. Pictures that are transparent
    already keep their own mask."""
    folder = project / "masked"
    folder.mkdir(exist_ok=True)
    opaque = []
    for view in views:
        with Image.open(project / view["picture"]) as image:
            image = ImageOps.exif_transpose(image)
            target = folder / f"{view['side']}.png"
            transparent = "A" in image.getbands() or "transparency" in image.info
            rgba = image.convert("RGBA")
            if transparent and np.asarray(rgba.getchannel("A")).min() < 128:
                rgba.save(target)
                view["mask"] = "own"
            else:
                rgba.convert("RGB").save(target)
                view["mask"] = mask
                opaque.append(target)
        view["masked"] = str(target.relative_to(project))
    if opaque and mask == "sam3":
        in_image(project, opaque, ["/app/scripts/sam3_masks.py"], prompts)
    elif opaque and card_image():
        in_image(project, opaque, ["/app/scripts/generators/mask.py"])
    elif opaque:
        run(["uv", "run", "--script", SCRIPTS / "generators" / "mask.py", *opaque], None)
    for view in views:
        with Image.open(project / view["masked"]) as image:
            alpha = np.asarray(image.getchannel("A")) > 127
        share = float(alpha.mean())
        if share < 0.005 or share > 0.95:
            raise Problem(
                f"The mask of {view['side']} covers {share:.0%} of the picture, so the object "
                f"was not found. Look at {project / view['masked']}; try --mask sam3 with "
                "--mask-prompt, or give a picture with a transparent background"
            )
        rows, columns = alpha.any(1), alpha.any(0)
        view["cropped"] = bool(rows[0] or rows[-1] or columns[0] or columns[-1])


def card_image() -> bool:
    """Whether the Docker image is there and the graphics card has room for rembg's model."""
    if not (shutil.which("docker") and shutil.which("nvidia-smi")):
        return False
    query = ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"]
    free = subprocess.run(query, capture_output=True, text=True, check=False).stdout.split()
    if not (free and free[0].isdigit() and int(free[0]) >= 7000):
        return False
    script = 'source "$1/docker/common.sh" && docker image inspect "$(mini_mesh_select_image)"'
    found = subprocess.run(["bash", "-c", script, "-", str(REPO)], capture_output=True, check=False)
    return found.returncode == 0


def in_image(
    project: Path, targets: list[Path], script: list[str], prompts: list[str] | None = None
) -> None:
    """Mask TARGETS with a script of mini-mesh in its Docker image: SAM 3's writes new pictures
    for PROMPTS, the others change them in place."""
    work = project / "masked" / "docker"
    shutil.rmtree(work, ignore_errors=True)
    (work / "in").mkdir(parents=True)
    for target in targets:
        target.rename(work / "in" / target.name)
    inside = "/data/docker/in"  # start.sh mounts the parent folder
    if prompts:
        arguments = [inside, "/data/docker/out", "--prompt", *prompts]
    else:
        arguments = [f"{inside}/{target.name}" for target in targets]
    try:
        run([REPO / "docker" / "start.sh", work, "python3", *script, *arguments], None)
    except Problem:
        for target in targets:  # leave the pictures where a second try finds them
            (work / "in" / target.name).rename(target)
        raise
    for target in targets:
        (work / ("out" if prompts else "in") / target.name).rename(target)
    shutil.rmtree(work)


def run(command: list[Any], log: Path | None, allow: tuple[int, ...] = ()) -> int:
    """Run COMMAND; what it prints goes to stderr, and to LOG when there is one. Returns its exit
    code, which raises Problem unless it is 0 or one in ALLOW."""
    environment = {k: v for k, v in os.environ.items() if k not in ("VIRTUAL_ENV", "PYTHONPATH")}
    words = [str(word) for word in command]
    print("+ " + " ".join(words), file=sys.stderr, flush=True)
    child = subprocess.Popen(
        words, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=environment
    )
    assert child.stdout is not None
    with (log or Path(os.devnull)).open("ab") as file:
        for line in child.stdout:
            file.write(line)
            sys.stderr.buffer.write(line)
            sys.stderr.flush()
    if child.wait() and child.returncode not in allow:
        where = f"; its output is in {log}" if log else ""
        raise Problem(f"{Path(words[0]).name} failed with exit code {child.returncode}{where}")
    return child.returncode


# ---- commands ----


def install(args: argparse.Namespace) -> None:
    backend, home = BACKENDS[args.backend], backend_home(args.backend)
    print(f"{backend.title} is not part of mini-mesh. This downloads it into\n  {home}\nand needs")
    print(f"{backend.disk}. You accept these terms, not mini-mesh:\n")
    for part, terms in backend.licences:
        print(f"* {part}: {terms}\n")
    if not args.accept_licences:
        if not sys.stdin.isatty():
            raise Problem("Nothing installed. Accept the terms with --accept-licences")
        print("Do you accept them, and may you use the model where you are?")
        if input("Type yes: ").strip().lower() != "yes":
            raise Problem("Nothing installed")
    home.mkdir(parents=True, exist_ok=True)
    run(["bash", SCRIPTS / "generators" / args.backend / "install.sh", home], home / "install.log")
    terms = [{"part": part, "terms": text} for part, text in backend.licences]
    write_json(home / "installed.json", {"accepted": now(), "licences": terms})


def scan_of(picture: Path) -> Path | None:
    """The scan that PICTURE is a photo of: the nearest folder above it with solved cameras."""
    for folder in picture.resolve().parents:
        if (folder / "transforms.json").is_file() or (folder / "sparse").is_dir():
            return folder
    return None


def new(args: argparse.Namespace) -> None:
    project = args.project
    if (project / "create.json").exists():
        raise Problem(f"{project} exists already; choose another folder")
    if len(args.pictures) > MAX_VIEWS:
        raise Problem(f"{len(args.pictures)} pictures given; a generator takes at most {MAX_VIEWS}")
    views: list[dict] = []
    for i, text in enumerate(args.pictures):
        name, _, rest = text.partition("=")
        named = bool(rest) and not Path(text).exists()
        source = Path(rest if named else text)
        if not source.is_file():
            raise Problem(f"No picture at {source}")
        if problem := picture_problem(source):
            raise Problem(problem)
        if named:
            side, azimuth = side_of(name)
        else:
            side, azimuth = ("front", 0.0) if i == 0 else (f"photo-{i + 1}", None)
        if any(v["side"] == side for v in views):
            raise Problem(f"Two pictures for {side}")
        views.append(
            {
                "side": side,
                "azimuth": azimuth,
                "elevation": args.elevation,
                "origin": "given",
                "state": "accepted",
                "source": source.name,
            }
        )
        views[-1]["path"] = source
    details = [Path(text) for text in args.detail]
    for source in details:
        if not source.is_file():
            raise Problem(f"No picture at {source}")
        if problem := picture_problem(source):
            raise Problem(problem)
    project.mkdir(parents=True, exist_ok=True)
    scan = scan_of(views[0]["path"])
    for view in views:
        take_picture(project, view, view.pop("path"))
    mask_pictures(project, views, args.mask, args.mask_prompt)
    kept = [f"pictures/detail-{i}{d.suffix.lower()}" for i, d in enumerate(details, 1)]
    for source, target in zip(details, kept, strict=True):
        shutil.copyfile(source, project / target)
    state = {"v": 1, "generated": True, "about": args.about, "created": now(), "views": views}
    state["details"] = kept
    if scan:  # the app shows the model with the other results of that scan
        state["scan"] = os.path.relpath(scan, project.resolve())
    if args.mounted:
        state["mounted"] = True
    save(project, state)
    folder = project / "masked"
    print(
        f"[INFO]: Look at {folder} before you go on; the model shows what is in there",
        file=sys.stderr,
    )
    for view in views:
        if view["cropped"]:
            print(
                f"[WARN]: {view['side']} touches the picture's edge; what is cut off is invented",
                file=sys.stderr,
            )


def covered(state: dict, azimuth: float) -> bool:
    """Whether an accepted picture looks from within 45 degrees of AZIMUTH."""
    known = [v["azimuth"] for v in state["views"] if v["azimuth"] is not None]
    return any(abs((a - azimuth + 180) % 360 - 180) < 45 for a in known)


def halfway(state: dict, side: str) -> bool:
    """Whether SIDE is asked for as the view halfway between the front and the back. Image models
    asked for "the left side" often turn only 30 to 45 degrees."""
    views = {v["side"]: v for v in state["views"]}
    front = views.get("front", {}).get("state") == "accepted"
    back = views.get("back", {}).get("state", "skipped") != "skipped"
    return not state.get("mounted") and side in ("left", "right") and front and back


def pose_of(side: str) -> str:
    return f"pose/{side}.png"


def example_of(side: str) -> str:
    """A mannequin seen from SIDE, which shows an image model how far to turn the figure."""
    return f"views/turned/{side}.png"


def draw_order(state: dict, side: str) -> int:
    """Which drawing comes first: one needs the ones before it."""
    order = DRAW_ORDER
    if state.get("mounted"):  # the flanks first, then the front and back from both
        order = ("left", "right", "front", "back")
    return order.index(side) if side in order else len(order)


def picture_of(project: Path, views: dict[str, dict], side: str) -> str:
    """The picture of SIDE to attach: the accepted one, else the proposal."""
    if views.get(side, {}).get("state") == "accepted":
        return views[side]["picture"]
    found = proposed(project, side)
    return str(found.relative_to(project)) if found else f"views/{side}.png"


def attached(project: Path, state: dict, side: str) -> list[str]:
    """The pictures an image tool gets with the prompt for SIDE, as paths in the project."""
    views = {v["side"]: v for v in state["views"]}
    accepted = [v for v in state["views"] if v["state"] == "accepted"]
    front = views.get("front", {})
    if side == "front" and "redraw" in front:  # the photo to redraw, nothing else
        return [front.get("photo", front)["picture"]]
    if (project / pose_of(side)).is_file():  # the picture to repaint comes first
        return [pose_of(side)] + [v["picture"] for v in accepted] + state.get("details", [])
    if halfway(state, side):
        example = [example_of(side)] if (project / example_of(side)).is_file() else []
        return [views["front"]["picture"], picture_of(project, views, "back"), *example]
    if state.get("mounted") and side in MOUNTED:
        flanks = [s for s in ("right", "left") if views.get(s, {}).get("state") != "skipped"]
        return [picture_of(project, views, s) for s in flanks]
    if side == "back":  # the sides are drawn after it
        accepted = [v for v in accepted if v["origin"] != "generated"]
    return [v["picture"] for v in accepted] + state.get("details", [])


def prompt_for(state: dict, side: str, hint: str | None, posed: bool = False) -> str:
    """What to ask an image tool for, together with the pictures `attached` lists. The wording for
    the back and the two sides is that of the blind comparison behind the recipe. POSED: the first
    picture is another paint job of the same sculpt from that side."""
    about = state["about"].rstrip(".")
    note = f"In this view: {hint}." if hint else ""
    described = f": {about}" if about else ""
    if posed:
        lines = [
            "Image 1 is a photo of a tabletop miniature. Repaint it; do not turn it, move it or "
            "redraw it: camera, outline, turn of the body and head, arms, legs, weapons and gear "
            "stay exactly where they are in image 1.",
            f"The other images show the same sculpt in the wanted paint{described}. Give image 1 "
            "exactly these colours, this fine brushwork, this skin and hair, and this base, lit "
            "evenly like the other pictures, sharp, on a plain white background. The whole figure "
            "with its base, centred, no text.",
            note,
        ]
    elif state.get("mounted") and side in MOUNTED:
        lines = [
            "Image 1 shows a painted tabletop miniature of a rider and mount from the mount's "
            f"right side, image 2 shows the same rigid miniature from its left side{described}.",
            f"Draw a photograph of it taken {MOUNTED[side]}.",
            RIDER_KEEPS,
            note,
            SAME,
        ]
    elif state.get("mounted") and side in ("left", "right"):
        given = "right" if side == "left" else "left"
        lines = [
            "Image 1 shows a painted tabletop miniature of a rider and mount from the mount's "
            f"{given} side{described}.",
            f"Draw a photograph of exactly this miniature taken from the mount's {side} side: the "
            f"mount's head points to the {'right' if side == 'right' else 'left'} edge of the "
            "picture.",
            RIDER_KEEPS,
            note,
            SAME,
        ]
    elif halfway(state, side):
        near, far = ("LEFT", "RIGHT") if side == "left" else ("RIGHT", "LEFT")
        lines = [
            "Image 1 shows a painted tabletop miniature from the front, image 2 shows the same "
            f"rigid miniature from behind{f': {about}' if about else ''}.",
            "Draw a photograph of it taken from exactly halfway between these two, from the side "
            f"of its {near} shoulder. The camera looks straight at the {near} shoulder; the chest "
            f"points at the {near} edge of the picture and the back at the {far} edge. The face is "
            f"in full profile, the nose pointing {near}, only one eye visible. The hips, belt and "
            "feet are seen from the side; the chest plate is NOT visible from the front.",
            "Image 3 shows a wooden mannequin, only as an example of the wanted camera position: "
            "turn the figure of images 1 and 2 exactly as far as the mannequin is turned, chest "
            "and feet pointing to the same edge of the picture. Take nothing else from it, neither "
            "its pose nor its colours or base.",
            note,
            "It is the same model turned on a turntable: same pose, same camera height looking "
            "slightly down, same paint, same base, weapons in the same hands, never mirrored. One "
            "figure with its base, whole, centred, plain white background, no text.",
        ]
    elif side == "back":
        shown = [
            "a photograph of the figure from the front"
            if v["side"] == "front"
            else f"a photograph of the figure, {v['side']} view"
            for v in state["views"]
            if v["state"] == "accepted" and v["origin"] != "generated"
        ] + ["a close-up or another photograph of the same figure"] * len(state.get("details", []))
        lines = [
            "The attached pictures all show one painted tabletop miniature on its base"
            f"{f': {about}' if about else ''}.",
            " ".join(f"Image {i} is {text}." for i, text in enumerate(shown, 1)),
            "Draw a new product photograph of exactly this miniature seen from directly behind: we "
            "see the figure's back, its right arm is on the RIGHT side of the picture and its left "
            "arm on the left side.",
            note,
            "It is the same rigid model turned on a turntable: same pose, same height, same camera "
            "height looking slightly down, same paint colours and brushwork, same base. Weapons "
            "and shield stay in the same hands; never mirror the figure. Only this one figure with "
            "its base, whole, centred, plain white background, no text.",
        ]
    else:
        seen = {
            "front": "from the front",
            "left": "from its own left side",
            "right": "from its own right side",
        }.get(
            side, f"turned {side_of(side)[1]:g} degrees, from its front towards its own left side"
        )
        lines = [
            f"The same object as in the attached pictures, seen {seen}.",
            f"The object: {about}." if about else "",
            note,
            "Keep its pose, proportions, parts, colours and materials exactly; add nothing. "
            "The camera is at the height of the object's middle and far away (long lens, no "
            "perspective distortion). The whole object is in the picture with a margin, upright, "
            "at the same size as in the first picture, on a plain white background, evenly lit, "
            "without a shadow on the ground. One object, one view, no text.",
        ]
    return "\n".join(line for line in lines if line) + "\n"


def write_requests(project: Path, state: dict) -> None:
    """views/requests.json: what is still wanted, for a person, the viewer or a program."""
    wanted = [
        {
            "side": v["side"],
            "azimuth": v["azimuth"],
            "prompt": v["prompt"],
            "attach": attached(project, state, v["side"]),
            "save_as": f"views/{v['side']}.png",
        }
        for v in drawable(state)
        if v["state"] == "requested"
    ]
    write_json(project / "views" / "requests.json", wanted)


def drawing_job(project: Path, state: dict, view: dict) -> dict | None:
    """What DRAWER gets for VIEW; None while a picture it needs has not been drawn."""
    masked = {v["picture"]: v["masked"] for v in state["views"] if v.get("masked")}
    paths = [(project / masked.get(p, p)).resolve() for p in attached(project, state, view["side"])]
    if not all(path.is_file() for path in paths):
        return None
    return {
        "backend": DRAWER,
        "prompt": (project / view["prompt"]).read_text(encoding="utf-8"),
        "images": [{"image": str(path), "sha256": digest(path)} for path in paths],
        "output": str((project / "views" / f"{view['side']}.png").resolve()),
    }


def draw(project: Path, state: dict, sides: list[str], limit: float | None) -> None:
    """Have the requested SIDES drawn that have no picture yet. Each drawing is a proposal in views/
    like one a user put there."""
    missing = [
        v
        for v in drawable(state)
        if v["side"] in sides and v["state"] == "requested" and not proposed(project, v["side"])
    ]
    missing.sort(key=lambda v: draw_order(state, v["side"]))
    if not missing:
        return
    need_key(DRAWING)
    orders = project / "views" / "orders"

    def sent(job: dict | None) -> Path | None:
        if job is None:
            return None
        # A drawing of this side with this prompt is paid for, whatever was attached to it.
        same = ("output", "prompt")
        return open_order(
            orders,
            lambda _, old: all(old[key] == job[key] for key in same),
            lambda out: (out / "result.json").is_file(),
        )

    new_orders = sum(sent(drawing_job(project, state, view)) is None for view in missing)
    if new_orders:
        confirm(DRAWING, new_orders, project, limit)
    for view in missing:
        job = drawing_job(project, state, view)
        if job is None:
            raise Problem(f"{view['side']} is drawn from other sides; draw and accept those first")
        out = sent(job)
        if out is None:
            book(project, DRAWER, DRAWING)
            out = numbered(orders)
            write_json(out / "job.json", job)
        result = send(DRAWER, DRAWING, out)
        view["drawn"] = {"sha256": digest(Path(job["output"])), "by": result["models"][0]}
        save(project, state)


def views(args: argparse.Namespace) -> None:
    with paying(args.project, args.order_again) if args.draw else nullcontext():
        ask_for_views(args)


def ask_for_views(args: argparse.Namespace) -> None:
    project, state = args.project, load(args.project)
    asked = [side_of(text) for text in args.sides]
    if not asked:
        asked = [(s, float(SIDES[s])) for s in DRAW_ORDER if not covered(state, SIDES[s])]
    asked.sort(key=lambda a: draw_order(state, a[0]))
    if args.pose:
        render_poses(args, asked)
    folder = project / "views"
    folder.mkdir(exist_ok=True)
    for side, azimuth in asked:
        view = next((v for v in state["views"] if v["side"] == side), None)
        if view and view["state"] == "accepted":
            raise Problem(f"{side} has an accepted picture; `review {side} redo` drops it first")
        if view is None:
            view = {
                "side": side,
                "azimuth": azimuth,
                "elevation": 0.0,
                "origin": "generated",
                "prompt": f"views/{side}.txt",
                "history": [],
            }
            state["views"].append(view)
        view["state"] = "requested"
        prompt = project / view["prompt"]
        posed = (project / pose_of(side)).is_file()
        if args.hint or args.pose or not prompt.exists():  # an edited prompt stays
            prompt.write_text(prompt_for(state, side, args.hint, posed), encoding="utf-8")
            if halfway(state, side) and not posed:  # with the prompt that speaks of it
                (project / example_of(side)).parent.mkdir(exist_ok=True)
                shutil.copyfile(TURNED / f"{side}.png", project / example_of(side))
    if len(state["views"]) > MAX_VIEWS:
        raise Problem(f"A generator takes at most {MAX_VIEWS} pictures")
    if args.redraw_front:
        ask_for_redraw(project, state)
    save(project, state)
    if args.draw:
        sides = [a[0] for a in asked] + (["front"] if args.redraw_front else [])
        if not args.sides:
            sides = [v["side"] for v in drawable(state) if v["state"] == "requested"]
        draw(project, state, sides, args.max_usd)
    write_requests(project, state)


def ask_for_redraw(project: Path, state: dict) -> None:
    """Ask for the given photo of the front to be redrawn, unless that has been asked before."""
    front = next((v for v in state["views"] if v["side"] == "front"), None)
    if front is None or front["origin"] == "generated":
        raise Problem(
            "--redraw-front redraws your photo of the figure's front, and this project has none "
            "(a rider and mount photographed from the mount's side has no such photo)"
        )
    if "redraw" in front:
        return
    front["redraw"] = {
        "side": "front",
        "azimuth": front["azimuth"],
        "origin": "redrawn",
        "state": "requested",
        "prompt": "views/front.txt",
        "history": [],
    }
    about = state["about"].rstrip(".")
    prompt = REDRAW + (f" The miniature is {about}." if about else "")
    (project / front["redraw"]["prompt"]).write_text(prompt + "\n", encoding="utf-8")


def render_poses(args: argparse.Namespace, asked: list[tuple[str, float]]) -> None:
    """Pictures of the scan in --pose from the ASKED sides, into pose/ of the project."""
    if not args.pose.is_file():
        raise Problem(f"No scan at {args.pose}")
    sides = [f"{side}={azimuth:g}" for side, azimuth in asked]
    if sides:
        script = ["uv", "run", "--script", SCRIPTS / "pose_picture.py", args.pose.resolve()]
        out = ["--out", args.project.resolve() / "pose", "--up", args.pose_up]
        run([*script, *out, "--turn", args.pose_turn, *sides], None)


def proposed(project: Path, side: str) -> Path | None:
    """The picture someone put into views/ for SIDE."""
    found = [project / "views" / f"{side}{s}" for s in SUFFIXES]
    found = [p for p in found if p.is_file()]
    if len(found) > 1:
        raise Problem(f"Two pictures for {side}: {found[0].name} and {found[1].name}; keep one")
    return found[0] if found else None


def outline(path: Path) -> np.ndarray:
    """The shape in the picture at PATH, the lower part of its base cut off, scaled and placed so
    that the bases of any two pictures lie on each other."""
    with Image.open(path) as image:
        small = ImageOps.exif_transpose(image).convert("RGBA")
    small.thumbnail((384, 384))
    pixels = np.asarray(small).astype(int)
    shape = pixels[..., 3] > 127
    if shape.all():  # opaque, on a plain ground: what differs from the edge of the picture
        rgb = pixels[..., :3]
        edge = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]])
        shape = np.abs(rgb - np.median(edge, axis=0)).max(axis=2) > 16
    rows, columns = np.nonzero(shape)
    if not rows.size:
        return np.zeros((384, 256), bool)
    bottom = rows.max()
    low = shape[bottom - (bottom - rows.min()) * 15 // 100 : bottom + 1]
    ends = [np.flatnonzero(row)[[0, -1]] for row in low if row.any()]
    left, right = max(ends, key=lambda pair: pair[1] - pair[0])  # the width of the base
    scale = max(right - left, 1) / 128
    top = bottom - int(0.15 * (right - left))
    mask = Image.fromarray(shape[: top + 1].astype(np.uint8) * 255)
    move = (scale, 0, (left + right) / 2 - 128 * scale, 0, scale, top - 383 * scale)
    return np.asarray(mask.transform((256, 384), Image.Transform.AFFINE, move)) > 127


def looks_like_front(project: Path, state: dict, side: str) -> bool:
    """Whether the drawing of the left or right SIDE has the outline of the front or the back, or of
    their mirror images: image models often draw those instead. On 72 such drawings, 20 of them
    wrong, this named 6 wrong ones and no right one."""
    offered = proposed(project, side) if side in ("left", "right") else None
    if offered is None:
        return False
    drawn = outline(offered)
    views = {v["side"]: v for v in state["views"]}
    for name in ("front", "back"):
        view = views.get(name, {})
        if view.get("state") == "accepted":
            other = project / view["masked"]
        elif (other := proposed(project, name)) is None:
            continue
        shape = outline(other)
        for mirrored in (shape, shape[:, ::-1]):
            if (drawn & mirrored).sum() > 0.82 * (drawn | mirrored).sum():
                return True
    return False


def review(args: argparse.Namespace) -> None:
    project, state = args.project, load(args.project)
    side = side_of(args.side)[0]
    view = entry(state, side)
    item = view.get("redraw", view)  # what is decided on: a redrawn photo, else the view
    if item["origin"] == "given":
        raise Problem(f"{side} is your own picture; start a new project to change it")
    offered = proposed(project, side)
    if args.decision == "replace":
        if args.picture is None:
            raise Problem("replace needs --picture FILE")
        source = args.picture
    else:
        source = offered
        if args.decision == "accept" and source is None:
            raise Problem(f"There is no picture for {side}; save one as {project}/views/{side}.png")
    note = {"time": now(), "decision": args.decision, "note": args.note, "by": args.by}
    if args.decision in ("redo", "skip"):
        # Of a photo to be redrawn, the view holds the redrawn picture only once it was accepted.
        held = view.get("picture") if item is view or "photo" in view else None
        dropped = source or (project / held if held else None)
        if dropped is None and args.decision == "redo" and item["state"] != "skipped":
            raise Problem(f"There is no picture for {side} to redo")
        if dropped is not None:
            old = project / "views" / "rejected"
            old.mkdir(exist_ok=True)
            kept = old / f"{side}-{len(item['history']) + 1}{dropped.suffix}"
            dropped.rename(kept)
            note |= {"sha256": digest(kept), "picture": str(kept.relative_to(project))}
        if item is view:
            if view.get("masked"):
                (project / view["masked"]).unlink(missing_ok=True)
            for key in (*PHOTO_KEYS, "by"):
                view.pop(key, None)
        elif "photo" in view:  # back to the photo, whose files were never touched
            for key in ("picture", "masked"):
                (project / view[key]).unlink(missing_ok=True)
            view |= view.pop("photo") | {"origin": "given"}
            view.pop("by")
        item.pop("drawn", None)
        if args.decision == "skip" and side == "back":
            # The prompts of sides not drawn yet speak of the back: have them written again.
            for other in state["views"]:
                undrawn = other["state"] == "requested" and not proposed(project, other["side"])
                if undrawn and halfway(state, other["side"]):
                    (project / other["prompt"]).unlink(missing_ok=True)
        item["state"] = "skipped" if args.decision == "skip" else "requested"
        if args.note and args.decision == "redo":
            with (project / item["prompt"]).open("a", encoding="utf-8") as file:
                file.write(f"Correct this from the last attempt: {args.note}\n")
    else:
        assert source is not None
        if not source.is_file():
            raise Problem(f"No picture at {source}")
        if problem := picture_problem(source):
            raise Problem(problem)
        # An accepted picture stays as it is unless the new one gets a usable mask.
        old = [project / view[key] for key in ("picture", "masked") if view.get(key)]
        kept = {path: path.read_bytes() for path in old if path.is_file()}
        # A redrawn photo gets files of its own, beside those of the photo.
        new = view if item is view else {"side": f"{side}-redrawn", "origin": "redrawn"}
        try:
            take_picture(project, new, source)
            mask_pictures(project, [new], args.mask, args.mask_prompt)
        except BaseException:
            if kept:
                for key in ("picture", "masked"):
                    if view.get(key) and project / view[key] not in kept:
                        (project / view[key]).unlink(missing_ok=True)
                for path, content in kept.items():
                    path.write_bytes(content)
            raise
        if offered:
            offered.unlink()
        drawn = item.get("drawn", {})
        by = args.by or (drawn["by"] if drawn.get("sha256") == new["sha256"] else None)
        note |= {"sha256": new["sha256"], "by": by}
        if item is not view:
            view.setdefault("photo", {key: view[key] for key in PHOTO_KEYS})
            view |= {key: new[key] for key in (*PHOTO_KEYS, "origin")}
        item["state"] = "accepted"
        view["by"] = by
    item["history"].append(note)
    save(project, state)
    write_requests(project, state)


def estimated(project: Path, given: list[dict], out: Path) -> tuple[list[np.ndarray], list[float]]:
    """Camera axes and fields of view that MapAnything predicts for the GIVEN pictures. It sees them
    whole: what surrounds the object helps it more than a masked picture would."""
    folder = out / "poses"
    folder.mkdir()
    for i, view in enumerate(given):
        with Image.open(project / view["picture"]) as image:
            upright = ImageOps.exif_transpose(image).convert("RGB")
        upright.thumbnail((1536, 1536))
        upright.save(folder / f"{i:02d}.png")
    script = ["uv", "run", "--script", SCRIPTS / "pair_prior.py", "poses", folder]
    run([*script, out / "poses.npz"], out / "log.txt")
    with np.load(out / "poses.npz") as data:
        flip = np.diag([1.0, -1.0, -1.0])  # OpenCV to OpenGL axes
        turns = [r.T @ flip for r in data["rotations"]]
        fovs = data["fovs"].tolist()
    return cameras.upright(turns, given[0]["elevation"]), fovs


def pose(
    project: Path, used: list[dict], masks: list[np.ndarray], how: str, out: Path
) -> tuple[list[dict], str, float | None]:
    """Cameras of the USED views, how they were found and how well they explain the MASKS. `auto`
    tries both ways on several photos and keeps the one whose outlines agree better."""
    given = [v for v in used if v["origin"] != "generated"]
    unnamed = [v["side"] for v in given if v["azimuth"] is None]
    if how == "sides" and unnamed:
        raise Problem(f"--cameras sides needs a side for every picture: {', '.join(unnamed)}")
    fovs = {v["side"]: v.get("fov") for v in used}
    ways: dict[str, dict[str, np.ndarray]] = {}
    if how != "sides" and len(given) > 1:
        axes, wide = estimated(project, given, out)
        ways["estimate"] = {v["side"]: a for v, a in zip(given, axes, strict=True)}
        for view, fov in zip(given, wide, strict=True):
            fovs[view["side"]] = fovs[view["side"]] or fov
    if not ways or (how == "auto" and not unnamed):
        ways["sides"] = {}
    best = None
    for name, turns in ways.items():
        axes = [
            turns[v["side"]]
            if v["side"] in turns
            else cameras.rotation(v["azimuth"], v["elevation"])
            for v in used
        ]
        found = cameras.place(axes, masks, [fovs[v["side"]] or cameras.FOV for v in used])
        fits = cameras.agreement(found, masks) if len(used) > 1 else None
        if len(ways) > 1:
            print(f"[INFO]: Outlines agree to {fits:.0%} with cameras from {name}", file=sys.stderr)
        if best is None or (fits or 0) > (best[2] or 0):
            best = found, name, fits
    assert best is not None
    return best


def label(glb: Path, record: dict) -> None:
    """Write RECORD into the `asset.extras` of the GLB, which every glTF tool keeps readable."""

    def change(document: dict) -> None:
        document["asset"].setdefault("extras", {})["mini_mesh"] = record

    edit_glb(glb, change)


def to_build_from(project: Path, state: dict, drop: list[str]) -> list[dict]:
    """The accepted views without those to DROP."""
    # A side without a drawing is built without; a photo to be redrawn waits for its decision.
    waiting = [
        v["side"]
        for v in drawable(state)
        if v["state"] == "requested"
        and (v["origin"] == "redrawn" or proposed(project, v["side"]) is not None)
    ]
    if waiting:
        raise Problem(f"Decide first about {', '.join(waiting)}: create.py review {project} ...")
    left_out = [v["side"] for v in drawable(state) if v["state"] == "requested"]
    if left_out:
        names = ", ".join(left_out)
        print(f"[INFO]: No picture yet for {names}; building without", file=sys.stderr)
    dropped = {side_of(side)[0] for side in drop}
    if unknown := dropped - {v["side"] for v in state["views"]}:
        raise Problem(f"--drop: there is no view {', '.join(sorted(unknown))} here")
    used = [v for v in state["views"] if v["state"] == "accepted" and v["side"] not in dropped]
    if not used:
        raise Problem("No accepted picture is left")
    return used


def numbered(folder: Path) -> Path:
    """A new folder in FOLDER, named after the next number."""
    number = max([int(p.name) for p in folder.glob("[0-9]*")], default=0) + 1
    out = (folder / f"{number:03d}").resolve()
    out.mkdir(parents=True)
    return out


def final_name(project: Path) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", project.resolve().name) + ".generated.glb"


def build(args: argparse.Namespace, project: Path, used: list[dict]) -> tuple[Path, dict]:
    """Make the model on this machine. Returns its folder and the generator's result.json with the
    `directions` of the cameras added."""
    python = backend_python(args.backend)
    faces, texture, cameras_from = args.faces or 300_000, args.texture or 2048, args.cameras
    out = numbered(project / "models")
    log = out / "log.txt"
    pictures = [str((project / v["masked"]).resolve()) for v in used]
    masks = []
    for path in pictures:
        with Image.open(path) as image:
            masks.append(np.asarray(image.getchannel("A")) > 127)
    found, how, fits = pose(project, used, masks, cameras_from or "auto", out)
    if fits is not None and fits < 0.75:
        print(
            f"[WARN]: The outlines agree on one shape only to {fits:.0%}. Check the sides, or "
            "leave a picture out with --drop",
            file=sys.stderr,
        )
    try:
        place = cameras.bounds(found, masks)
    except ValueError as error:
        raise Problem(str(error)) from None
    raw = out / "raw.glb"
    job = place | {
        "output": str(raw),
        "seed": args.seed,
        "faces": faces,
        "texture": texture,
        "views": [
            camera | {"name": view["side"], "image": path}
            for camera, view, path in zip(found, used, pictures, strict=True)
        ],
    }
    write_json(out / "job.json", job)
    # The same file a scan's export writes, for the same clean-up.
    frame = {
        "transform": np.eye(4)[:3].tolist(),
        "scale_factor": 1.0,
        "masked": True,
        "frames": [c | {"image": p, "mask": p} for c, p in zip(found, pictures, strict=True)],
    }
    write_json(out / "mesh_frame.json", frame)
    run([python, SCRIPTS / "generators" / args.backend / "generate.py", out / "job.json"], log)
    result = json.loads((out / "result.json").read_text(encoding="utf-8"))
    final = out / final_name(project)
    # No mask trim: the pictures of a generated model, partly drawn, agree with it too loosely.
    clean = [
        SCRIPTS / "clean_mesh.py",
        raw,
        "--frame",
        out / "mesh_frame.json",
        "--no-mask-trim",
        "-o",
        final,
    ]
    run([python, *clean], log)
    result["settings"] |= {"faces": faces, "texture": texture, "cameras": how}
    result["directions"] = [direction(camera) for camera in found]
    result["outlines_agree"] = None if fits is None else round(fits, 3)
    return out, result


def tripo_sides(used: list[dict]) -> list[dict]:
    """USED in the order Tripo takes it: one picture, or the front with any of the other three main
    sides. Its list is [front, left, back, right], without the ones there are no pictures of."""
    if len(used) == 1:
        return used
    named = {v["side"]: v for v in used}
    if "front" not in named or not set(named) <= set(MAIN_SIDES):
        raise Problem(
            f"Tripo takes one picture, or the front with any of {', '.join(MAIN_SIDES[1:])}; here "
            f"there is {', '.join(named)}. Name the photos in `new`, or leave some out with --drop"
        )
    return [named[side] for side in MAIN_SIDES if side in named]


def buy(args: argparse.Namespace, project: Path, used: list[dict]) -> tuple[Path, dict]:
    """Have the model made by an online service, once the user has confirmed the price. The same
    order again, after a wait that was cut off, fetches the model without paying twice."""
    service = SERVICES[args.backend]
    if args.texture or args.cameras:
        raise Problem(f"--texture and --cameras have no effect with {args.backend}; leave them out")
    need_key(service)
    used[:] = tripo_sides(used)
    job = {
        "backend": args.backend,
        "seed": args.seed,
        "faces": args.faces,
        "views": [
            {"name": v["side"], "image": str(path), "sha256": digest(path)}
            for v in used
            for path in [(project / v["masked"]).resolve()]
        ],
    }

    def asked(out: Path) -> dict:
        return job | {"output": str(out / final_name(project))}

    # Done with only once its record is written: until then the paid model is finished from disk.
    out = open_order(
        project / "models",
        lambda out, old: old == asked(out),
        lambda out: (out / final_name(project)).with_suffix(".json").is_file(),
    )
    if out is None:
        confirm(service, 1, project, args.max_usd)
        book(project, args.backend, service)
        out = numbered(project / "models")
        write_json(out / "job.json", asked(out))
    result = send(args.backend, service, out)
    result["settings"] |= {"faces": args.faces}
    result["directions"] = [(v["azimuth"], v["elevation"]) for v in used]
    return out, result


def model(args: argparse.Namespace) -> None:
    licences.warn(args.backend)
    with paying(args.project, args.order_again) if args.backend in SERVICES else nullcontext():
        make_model(args)


def make_model(args: argparse.Namespace) -> None:
    project, state = args.project, load(args.project)
    used = to_build_from(project, state, args.drop)
    started = time.monotonic()
    out, result = (buy if args.backend in SERVICES else build)(args, project, used)
    final = out / final_name(project)
    if args.round_base or (args.round_base is None and args.base_diameter):
        result["settings"]["round_base"] = round_the_base(args, final)
    if args.backend in SERVICES:
        edit_glb(final, opaque)
        if args.faces:
            smooth_normals(final)
    matte = args.backend in SERVICES if args.matte is None else args.matte
    if matte:
        edit_glb(final, matte_paint)
    result["settings"]["matte"] = matte
    record = {
        "generated": True,
        "notice": "Generated by an AI model from pictures. Parts no picture shows are invented.",
        "time": now(),
        "backend": args.backend,
        "models": result["models"],
        "seed": args.seed,
        "settings": result["settings"],
        "views": [
            {k: v.get(k) for k in ("side", "origin", "by", "sha256")}
            | dict(zip(("azimuth", "elevation"), angles, strict=True))
            for v, angles in zip(used, result["directions"], strict=True)
        ],
    }
    label(final, record)
    record |= {
        "about": state["about"],
        "file": final.name,
        "outlines_agree": result.get("outlines_agree"),
        "times": result["times"] | {"total_s": round(time.monotonic() - started, 1)},
        "gpu_gib": result.get("gpu_gib"),
        "ram_gib": result.get("ram_gib"),
        "mini_mesh": revision(),
    }
    write_json(final.with_suffix(".json"), record)
    shutil.copyfile(project / "create.json", out / "create.json")
    extras(args, out, final)


def round_the_base(args: argparse.Namespace, model: Path) -> dict | None:
    """Give MODEL an exact round base, scaled to --base-diameter; None if it has none."""
    rounded = model.with_name(model.stem + ".round.glb")
    command = ["uv", "run", "--script", SCRIPTS / "round_base.py", model, "--output", rounded]
    if args.base_diameter:
        command += ["--diameter", args.base_diameter]
    if run(command, None, allow=(3,)) == 3:
        print(
            "[WARN]: No round base found: the figure keeps its own base and has no real size",
            file=sys.stderr,
        )
        return None
    rounded.replace(model)
    return {"diameter_mm": args.base_diameter}


def extras(args: argparse.Namespace, out: Path, final: Path) -> None:
    """The web copy and the picture sheet of FINAL. A model without them is still a result."""
    if not args.no_web_copy:
        try:
            run([sys.executable, SCRIPTS / "web_copy.py", final], None)
        except Problem as problem:
            print(f"[WARN]: no web copy: {problem}", file=sys.stderr)
    if args.no_sheet:
        return
    frame = out / "mesh_frame.json"  # the pictures' cameras, which only a local generator leaves
    if frame.is_file():
        compared = ["--frame", frame]
    else:  # a model that looks along +z, as glTF asks, beside the pictures of its sides
        views = json.loads((out / "create.json").read_text(encoding="utf-8"))["views"]
        compared = ["--pictures"] + [
            f"{v['side']}={(args.project / v['masked']).resolve()}"
            for v in views
            if v["state"] == "accepted" and v["side"] in MAIN_SIDES
        ]
    try:
        run(["uv", "run", "--script", SCRIPTS / "sheet.py", final, *compared], None)
    except Problem as problem:
        print(f"[WARN]: no picture sheet: {problem}", file=sys.stderr)


def finished_model(project: Path) -> Path | None:
    """The newest Tripo model made of exactly the pictures PROJECT has accepted now, once each of
    the four sides is accepted or left out."""
    state = load(project)
    accepted = {v["side"]: v["sha256"] for v in state["views"] if v["state"] == "accepted"}
    decided = {v["side"] for v in drawable(state) if v["state"] in ("accepted", "skipped")}
    if not set(MAIN_SIDES) <= decided:
        return None
    for path in sorted((project / "models").glob("[0-9]*/*.generated.json"), reverse=True):
        record = json.loads(path.read_text(encoding="utf-8"))
        model = path.with_name(record["file"])
        used = {v["side"]: v["sha256"] for v in record["views"]}
        if record["backend"] == "tripo" and used == accepted and model.is_file():
            return model
    return None


def photo(args: argparse.Namespace) -> None:
    """One photo of a miniature to a model: draw the back and the two sides, have the user look at
    them and order the model from Tripo. Run again, it carries on where it stopped, and orders
    nothing once the model of these pictures is finished."""
    project, service = args.project, SERVICES["tripo"]
    started = (project / "create.json").exists()
    side = args.shows.removeprefix("mount-")
    if args.redraw_front and args.shows != "front":
        raise Problem("--redraw-front needs a photo of the figure's front")
    redraw = None
    if started:
        view = entry(load(project), side)
        redraw = view.get("redraw")
        given = view.get("photo", view)["sha256"]
        if not args.picture.is_file() or digest(args.picture) != given:
            raise Problem(f"{project} was started from another picture; choose another folder")
        new_redraw = args.redraw_front and not redraw
        if not new_redraw and (done := finished_model(project)):
            print(
                f"[INFO]: Nothing ordered: the model of these pictures is finished: {done}\n"
                f"For a second try, a new order: create.py model {project} --backend tripo "
                "--seed 1",
                file=sys.stderr,
            )
            return
    redrawn = redraw["state"] != "skipped" if redraw else args.redraw_front
    total = (3 + redrawn) * DRAWING.usd + service.usd
    if args.max_usd is not None and total > args.max_usd:
        raise Problem(f"Nothing ordered: about ${total:.2f} is above --max-usd {args.max_usd:g}")
    need_key(service)
    if not started:
        options = vars(args) | {
            "pictures": [f"{side}={args.picture}"],
            "elevation": 0.0,
            "mounted": args.shows != "front",
        }
        new(argparse.Namespace(**options))
    extra = [v["side"] for v in load(project)["views"] if v["side"] not in MAIN_SIDES]
    if extra:
        raise Problem(
            f"Nothing ordered: `photo` takes front, left, back and right, and {project} also has "
            f"{', '.join(extra)}. Choose another folder, or go on step by step and leave them out "
            f"with `model --backend tripo --drop {' '.join(extra)}`"
        )
    with paying(project, args.order_again):
        draw_and_order(args)


def draw_and_order(args: argparse.Namespace) -> None:
    project, service = args.project, SERVICES["tripo"]
    views(argparse.Namespace(**vars(args), sides=[], hint=None, draw=True))
    offered = [
        (v["side"], found)
        for v in drawable(load(project))
        if v["state"] == "requested" and (found := proposed(project, v["side"]))
    ]
    limit = args.max_usd
    if offered:
        print(f"[INFO]: Look at {', '.join(str(found) for _, found in offered)}", file=sys.stderr)
        state = load(project)
        for side, _ in offered:
            if looks_like_front(project, state, side):
                print(f"[WARN]: {side}: {LIKE_FRONT}", file=sys.stderr)
        redo = (
            f"`create.py review {project} SIDE redo --note ...` draws it again and "
            f"`... SIDE skip` leaves that side out"
        )
        front = next((v for v in state["views"] if v["side"] == "front"), {})
        redrawn = "front" in dict(offered) and "redraw" in front
        if redrawn:
            redo += " (`... front skip` keeps your photo)"
        if not sys.stdin.isatty():
            print(
                f"[INFO]: Nothing built yet: look at the drawings first. `create.py review "
                f"{project} SIDE accept` takes one, {redo}; then run this again",
                file=sys.stderr,
            )
            return
        if redrawn:
            print("Compare the redrawn front with your photo, above all the face.", file=sys.stderr)
        print(
            "Is each the same figure, seen from its side? Type yes to build the model from them "
            f"for about ${service.usd:.2f} ({service.title}; your masked pictures are uploaded): ",
            end="",
            file=sys.stderr,
            flush=True,
        )
        if input().strip().lower() != "yes":
            print(
                f"[INFO]: Nothing built. {redo}; the same `photo` command draws it again",
                file=sys.stderr,
            )
            return
        for side, _ in offered:
            decision = {"side": side, "decision": "accept", "picture": None, "note": None}
            review(argparse.Namespace(**(vars(args) | decision | {"by": None})))
        limit = service.usd
    order = {"backend": "tripo", "texture": None, "cameras": None, "drop": []}
    model(argparse.Namespace(**(vars(args) | order | {"max_usd": limit})))


def direction(camera: dict) -> tuple[int, int]:
    azimuth, elevation = cameras.angles(np.asarray(camera["c2w"])[:, :3])
    return round(azimuth) % 360, round(elevation)


def revision() -> str | None:
    command = ["git", "-C", str(REPO), "describe", "--always", "--dirty"]
    found = subprocess.run(command, capture_output=True, text=True, check=False)
    return found.stdout.strip() or None


def summary(project: Path) -> dict:
    """The project as the viewer reads it: create.json, what waits for a decision, the results."""
    state = load(project)
    for view in drawable(state):
        if view["state"] == "requested" and (offered := proposed(project, view["side"])):
            view |= {"state": "proposed", "proposal": str(offered.relative_to(project))}
            view["looks_like_front"] = looks_like_front(project, state, view["side"])
    results = []
    for path in sorted((project / "models").glob("[0-9]*/*.generated.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        results.append(record | {"file": str(path.with_name(record["file"]).relative_to(project))})
    return state | {"models": results}


def prices(args: argparse.Namespace) -> None:
    """What the paid steps cost and whether the key is there, for a person or the viewer."""
    found = {
        "key": DRAWING.key,
        "key_set": bool(os.environ.get(DRAWING.key)),
        "key_page": DRAWING.key_page,
    }
    for name, service in (("drawing", DRAWING), ("model", SERVICES["tripo"])):
        found[name] = {k: getattr(service, k) for k in ("title", "unit", "usd", "notice")}
    if args.json:
        print(json.dumps(found))
        return
    for name in ("drawing", "model"):
        service = found[name]
        print(f"{name:8} ${service['usd']:.2f}  {service['title']}")
    print(f"{found['key']} is {'set' if found['key_set'] else 'not set'}: {found['key_page']}")


def show(state: dict, project: Path) -> None:
    lines = []
    for view in state["views"]:
        lines.append((view["side"], view))
        if (redraw := view.get("redraw")) and redraw["state"] != "accepted":
            lines.append(("front redraw", redraw))
    for name, view in lines:
        accepted = {
            "given": "ready",
            "generated": "generated, accepted",
            "redrawn": f"your photo redrawn by {view.get('by') or 'an unnamed tool'}, accepted",
        }
        text = {
            "accepted": accepted[view["origin"]],
            "proposed": f"look at {view.get('proposal')}, then accept, redo, replace or skip it",
            "requested": f"wanted: prompt in {view.get('prompt')}, save the picture as "
            f"views/{view['side']}.png",
            "skipped": "you keep your photo" if view["origin"] == "redrawn" else "left out",
        }[view["state"]]
        if view.get("looks_like_front"):
            text += f". {LIKE_FRONT}"
        print(f"{name:12} {text}")
    for result in state["models"]:
        times = result["times"]
        print(f"model        {project / result['file']} ({times['total_s'] / 60:.1f} min)")
    if not state["models"]:
        print("model        none yet")


def parser() -> argparse.ArgumentParser:
    top = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = top.add_subparsers(dest="command", required=True)

    def command(name: str, run: Callable, text: str) -> argparse.ArgumentParser:
        sub = commands.add_parser(name, help=text, description=text)
        sub.set_defaults(run=run)
        return sub

    def masking(sub: argparse.ArgumentParser) -> None:
        sub.add_argument(
            "--mask",
            choices=("rembg", "sam3"),
            default="rembg",
            help="How to mask the object: rembg with BiRefNet, or SAM 3 in the Docker image "
            "with --mask-prompt. A transparent picture keeps its own mask",
        )
        sub.add_argument("--mask-prompt", nargs="+", default=["figurine with base", "weapon"])

    def ordering(sub: argparse.ArgumentParser) -> None:
        sub.add_argument(
            "--max-usd", type=float, help="Confirm the price of what is ordered up front"
        )
        sub.add_argument(
            "--order-again",
            action="store_true",
            help="An order that got no number back did not go through: order it again",
        )

    def posing(sub: argparse.ArgumentParser) -> None:
        sub.add_argument(
            "--pose",
            type=Path,
            metavar="SCAN.glb",
            help="A scan of the same sculpt in any paint: each side is drawn by repainting a "
            "picture of it from that side, which stops half turned drawings",
        )
        sub.add_argument("--pose-up", choices=("y", "z"), default="y", help="The scan's up axis")
        sub.add_argument(
            "--pose-turn",
            type=float,
            default=0.0,
            help="Degrees to turn the scan by when its front does not face the camera",
        )

    def finishing(sub: argparse.ArgumentParser) -> None:
        sub.add_argument(
            "--seed", type=int, default=0, help="Another seed invents other hidden parts"
        )
        sub.add_argument(
            "--base-diameter",
            type=float,
            metavar="MM",
            help="Width of a miniature's round base: the model's real size and an exact base",
        )
        sub.add_argument(
            "--round-base",
            action=argparse.BooleanOptionalAction,
            help="Replace the rim and underside of a round base by exact ones. Default: with "
            "--base-diameter",
        )
        sub.add_argument("--no-web-copy", action="store_true", help="Skip the compressed web copy")
        sub.add_argument("--no-sheet", action="store_true", help="Skip the picture sheet")
        sub.add_argument(
            "--faces", type=int, help="Triangles. Default: 300000, or up to 5 million from tripo"
        )
        sub.add_argument(
            "--matte",
            action=argparse.BooleanOptionalAction,
            help="Matt paint (metalness 0, roughness 0.72), for painted objects; --no-matte keeps "
            "the maps of a real metal object. Default: matte with tripo",
        )

    def redrawing(sub: argparse.ArgumentParser) -> None:
        sub.add_argument(
            "--redraw-front",
            action="store_true",
            help="Also have your photo of the front redrawn sharp at 2K, for a figure that is "
            f"small or blurred in it (one more drawing, about ${DRAWING.usd:.2f}). You decide "
            "about it like about a drawn side: review PROJECT front",
        )

    def describing(sub: argparse.ArgumentParser) -> None:
        sub.add_argument(
            "--about",
            default="",
            help="What the object is and which hand holds what, for the prompts",
        )
        sub.add_argument(
            "--detail",
            nargs="+",
            default=[],
            metavar="PICTURE",
            help="More pictures of the same figure (face, back), for the drawings only",
        )

    sub = command(
        "photo",
        photo,
        "One photo of a miniature to a model: draws the back and both sides, then orders from "
        f"Tripo. About ${3 * DRAWING.usd + SERVICES['tripo'].usd:.2f}, with your key in FAL_KEY",
    )
    sub.add_argument("project", type=Path)
    sub.add_argument("picture", type=Path, help="The photo, taken as --shows says")
    redrawing(sub)
    sub.add_argument(
        "--shows",
        choices=("front", "mount-left", "mount-right"),
        default="front",
        help="What the photo shows: the figure's front (default), or a rider and mount from the "
        "mount's left or right side",
    )
    describing(sub)
    masking(sub)
    posing(sub)
    finishing(sub)
    ordering(sub)

    sub = command("install", install, "Install a generator, after showing its licences")
    sub.add_argument("backend", nargs="?", choices=BACKENDS, default=DEFAULT_BACKEND)
    sub.add_argument("--accept-licences", action="store_true", help="Accept the terms it shows")

    sub = command("new", new, "Start a project from 1 to 16 pictures of one object")
    sub.add_argument("project", type=Path)
    sub.add_argument(
        "pictures",
        nargs="+",
        metavar="[SIDE=]PICTURE",
        help=f"SIDE is {', '.join(SIDES)} or degrees; left and right are the object's own. "
        "The first picture is the front unless you say otherwise",
    )
    describing(sub)
    sub.add_argument(
        "--elevation", type=float, default=0.0, help="Degrees the camera looked down (0: level)"
    )
    sub.add_argument(
        "--mounted",
        action="store_true",
        help="A rider and mount: left and right are the mount's sides, and the front and back are "
        "asked for in front of and behind the mount",
    )
    masking(sub)

    sub = command("views", views, "Ask for pictures of the sides that are missing")
    sub.add_argument("project", type=Path)
    sub.add_argument("sides", nargs="*", metavar="SIDE", help="Default: those no picture shows")
    sub.add_argument("--hint", help="Where parts end up in this view, e.g. 'the shield is hidden'")
    sub.add_argument(
        "--draw",
        action="store_true",
        help=f"Have {DRAWING.title} draw them, about ${DRAWING.usd:.2f} each",
    )
    redrawing(sub)
    posing(sub)
    ordering(sub)

    sub = command(
        "review",
        review,
        "Accept, redo, replace or leave out a missing side; for a redrawn front, skip keeps the "
        "photo",
    )
    sub.add_argument("project", type=Path)
    sub.add_argument("side")
    sub.add_argument("decision", choices=("accept", "redo", "replace", "skip"))
    sub.add_argument("--picture", type=Path, help="The file to use instead (replace)")
    sub.add_argument("--note", help="Why; with redo it is added to the prompt")
    sub.add_argument("--by", help="The tool or model that made the picture, for the record")
    masking(sub)

    sub = command("model", model, "Build the mesh from the accepted pictures and clean it")
    sub.add_argument("project", type=Path)
    sub.add_argument(
        "--backend",
        choices=(*BACKENDS, *SERVICES),
        default=DEFAULT_BACKEND,
        help=f"Default: {DEFAULT_BACKEND}, on this machine, non-commercial as installed. tripo: "
        f"online, about ${SERVICES['tripo'].usd:.2f} a model, with your key in "
        f"{SERVICES['tripo'].key}",
    )
    ordering(sub)
    finishing(sub)
    sub.add_argument(
        "--texture", type=int, choices=(1024, 2048, 4096), help="Pixels a side. Default: 2048"
    )
    sub.add_argument("--drop", nargs="+", default=[], metavar="SIDE", help="Leave these out")
    sub.add_argument(
        "--cameras",
        choices=("auto", "estimate", "sides"),
        help="estimate: predict where photos were taken from; sides: trust the sides they are "
        "named after; auto, the default: for several photos, what fits their outlines better",
    )

    sub = command("status", lambda _: None, "Show the project")
    sub.add_argument("project", type=Path)
    command("prices", prices, "Show what the paid steps cost and whether your key is set")
    for name, sub in commands.choices.items():
        if name != "install":
            sub.add_argument("--json", action="store_true", help="Print the state for a program")
    return top


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        args.run(args)
        if args.command not in ("install", "prices"):
            state = summary(args.project)
            print(json.dumps(state)) if args.json else show(state, args.project)
    except Problem as problem:
        print(f"[ERROR]: {problem}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
