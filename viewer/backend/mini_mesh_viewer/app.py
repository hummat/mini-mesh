"""The web service: commands, event streams and artifacts over HTTP, for one user's browser.

It runs commands and serves files, so every request passes `Guard`: even on loopback, any web page
the user visits could otherwise reach it.
"""

from __future__ import annotations

import asyncio
import hmac
import itertools
import json
import logging
import re
import secrets
import shlex
import shutil
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from http.cookies import CookieError, SimpleCookie
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel, ValidationError
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import Headers, MutableHeaders
from starlette.exceptions import HTTPException
from starlette.requests import Request
from starlette.responses import FileResponse, Response, StreamingResponse
from starlette.routing import BaseRoute, Route, WebSocketRoute
from starlette.staticfiles import StaticFiles
from starlette.types import ASGIApp, Message, Receive, Scope, Send
from starlette.websockets import WebSocket

from . import export, journal, live, pictures, registry, runs
from .artifacts import IMAGES, Gone, thumbnail
from .gallery import Catalog
from .nerf import NerfView
from .onephoto import Studio
from .removal import Removals
from .service import VIDEOS, Problem, Service, package_version
from .protocol import (
    ApiError,
    OwnMasks,
    CommandPreview,
    ExportRequest,
    LogDelta,
    PhotoDraw,
    PhotoOrder,
    PhotoRef,
    PhotoReview,
    Preset,
    ResumeRequest,
    Root,
    RunRef,
    RunSpec,
    Session,
    StopRequest,
    UploadResult,
    dump,
)

STATIC = Path(__file__).with_name("static")
UPLOAD_LIMIT = 16 << 30  # bytes
PHOTO_LIMIT = 50 << 20  # bytes of one photo
BODY_LIMIT = 1 << 20  # bytes of a JSON request
CHUNK = 1 << 20  # bytes read at a time
POLL = 0.2  # seconds between looks at a growing journal or log
KEEP_ALIVE = 15  # seconds after which a quiet stream sends a comment
THUMB_LIMIT = 2048  # pixels
HDRIS = "https://dl.polyhaven.org"
HEADERS = {
    "Content-Security-Policy": (
        f"default-src 'self'; script-src 'self' 'wasm-unsafe-eval'; worker-src 'self' blob:; "
        "media-src 'self' blob:; "
        f"style-src 'self' 'unsafe-inline'; img-src 'self' blob: data: {HDRIS}; "
        f"connect-src 'self' blob: data: {HDRIS}; object-src 'none'; base-uri 'none'; "
        f"form-action 'none'; frame-ancestors 'none'"
    ),
    "Cross-Origin-Resource-Policy": "same-origin",
    "Referrer-Policy": "no-referrer",
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
}
TYPES = {
    ".glb": "model/gltf-binary",
    ".gltf": "model/gltf+json",
    ".json": "application/json",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
    ".txt": "text/plain; charset=utf-8",
}

log = logging.getLogger("mini_mesh_viewer")
M = TypeVar("M", bound=BaseModel)


def reply(model: BaseModel, status: int = 200) -> Response:
    return Response(dump(model), status, media_type="application/json")


# ---- security ----


@dataclass
class Access:
    """Who may use the service: browsers on one of the ORIGINS that opened the start-up address."""

    origins: list[str]  # scheme://host[:port]
    token: str = field(default_factory=lambda: secrets.token_urlsafe(32))
    session: str = field(default_factory=lambda: secrets.token_urlsafe(32))
    csrf: str = field(default_factory=lambda: secrets.token_urlsafe(32))

    @property
    def cookie(self) -> str:
        # Cookies ignore the port, so two viewers on one host need names of their own.
        return f"mini_mesh_{self.origins[0].rpartition(':')[2].strip('/')}"

    def refusal(self, scope: Scope) -> tuple[int, str] | None:
        """Why the request of SCOPE is refused, with its status; None when it may go on."""
        headers = Headers(scope=scope)
        socket = scope["type"] == "websocket"
        changes = socket or scope["method"] not in ("GET", "HEAD")
        # DNS rebinding makes a foreign page same-origin; its Host still names the foreign site.
        if headers.get("host") not in [o.partition("://")[2] for o in self.origins]:
            return 421, "The app does not serve this address. Start it with --origin to allow it."
        origin = headers.get("origin")
        if (origin or changes) and origin not in self.origins:
            return 403, "the request comes from another site"
        if not (socket or scope["path"].startswith(("/api/", "/artifacts/"))):
            return None  # the app's own code, the same for everyone
        if headers.get("sec-fetch-site") in ("cross-site", "same-site"):
            return 403, "the request comes from another site"
        if scope["path"] == "/api/session" and not changes:
            return None  # checks the token itself
        if not self.has_session(headers):
            return 401, "Open the address that the app printed when it started."
        csrf = headers.get("x-csrf-token", "")
        if changes and not socket and not hmac.compare_digest(csrf.encode(), self.csrf.encode()):
            return 403, "the request lacks its CSRF token"
        return None

    def has_session(self, headers: Headers) -> bool:
        try:
            cookie = SimpleCookie(headers.get("cookie", "")).get(self.cookie)
        except CookieError:
            return False
        value = cookie.value if cookie else ""
        return hmac.compare_digest(value.encode(), self.session.encode())


class Guard:
    """Applies `Access` to every request and WebSocket handshake, and adds the security headers."""

    def __init__(self, app: ASGIApp, access: Access) -> None:
        self.app = app
        self.access = access

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return

        async def send_guarded(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                for name, value in HEADERS.items():
                    headers.setdefault(name, value)
            await send(message)

        refused = self.access.refusal(scope)
        if refused is None:
            await self.app(scope, receive, send_guarded)
        elif scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 4403, "reason": refused[1]})
        else:
            error = "session" if refused[0] == 401 else "forbidden"
            response = reply(ApiError(error=error, message=refused[1]), refused[0])
            await response(scope, receive, send_guarded)


# ---- handlers ----


async def body(request: Request, model: type[M]) -> M:
    data = b""
    async for chunk in request.stream():
        data += chunk
        if len(data) > BODY_LIMIT:
            raise Problem(413, "too_large", "the request is too large")
    return model.model_validate_json(data)


def number(request: Request, key: str) -> int | None:
    value = request.query_params.get(key)
    if value is None:
        return None
    if not re.fullmatch(r"\d{1,18}", value):
        raise Problem(400, "invalid", f"{key} must be a number", key)
    return int(value)


async def session(request: Request) -> Response:
    access: Access = request.app.state.access
    service: Service = request.app.state.service
    token = request.query_params.get("token", "")
    fresh = hmac.compare_digest(token.encode(), access.token.encode())
    if not fresh and not access.has_session(request.headers):
        message = "open the address that mini-mesh-viewer printed when it started"
        raise Problem(401, "session", message)
    response = reply(
        Session(
            csrf=access.csrf,
            version=package_version(),
            roots=[Root(label=label, name=path.name) for label, path in service.roots.items()],
            launcher=bool(service.catalogue),
            mode="docker" if not shutil.which("sdf-train") and shutil.which("docker") else "local",
            preview_export=export.tools(service.repo) is not None,
            upload_limit=UPLOAD_LIMIT,
        )
    )
    if fresh:
        response.set_cookie(access.cookie, access.session, httponly=True, samesite="strict")
    return response


async def presets(request: Request) -> Response:
    items = [json.loads(dump(p)) for p in request.app.state.service.catalogue]
    return Response(json.dumps(items), media_type="application/json")


async def run_index(request: Request) -> Response:
    return reply(await run_in_threadpool(request.app.state.service.index))


async def gallery(request: Request) -> Response:
    return reply(await run_in_threadpool(request.app.state.catalog.gallery))


async def run_settings(request: Request) -> Response:
    catalog: Catalog = request.app.state.catalog
    return reply(await run_in_threadpool(catalog.run_settings, request.path_params["run"]))


async def result_settings(request: Request) -> Response:
    catalog: Catalog = request.app.state.catalog
    recorded = await run_in_threadpool(catalog.settings, request.path_params["id"])
    return reply(recorded.settings)


async def settings_diff(request: Request) -> Response:
    catalog: Catalog = request.app.state.catalog
    a, b = (request.query_params.get(key, "") for key in ("a", "b"))
    return reply(await run_in_threadpool(catalog.diff, a, b))


async def result_picture(request: Request) -> Response:
    catalog: Catalog = request.app.state.catalog
    id = request.path_params["id"]
    picture = await run_in_threadpool(catalog.picture, id)
    etag = f'"{picture.mtime_ns}"'
    headers = {"ETag": etag, "Cache-Control": "private, no-cache"}
    if request.headers.get("if-none-match") == etag:
        return Response(status_code=304, headers=headers)
    try:
        data = await run_in_threadpool(pictures.read, picture)
    except OSError as error:
        raise Problem(404, "not_found", "there is no picture of this result") from error
    return Response(data, media_type=TYPES[picture.path.suffix], headers=headers)


async def store_picture(request: Request) -> Response:
    catalog: Catalog = request.app.state.catalog
    id = request.path_params["id"]
    content_type = request.headers.get("content-type", "")
    if content_type not in pictures.TYPES:
        kinds = " or ".join(pictures.TYPES)
        raise Problem(415, "invalid", f"a picture is sent as {kinds}", "content-type")
    await run_in_threadpool(catalog.writable, id)  # before the body is read
    data = bytearray()
    async for chunk in request.stream():
        data += chunk
        if len(data) > pictures.MAX_BYTES:
            raise Problem(413, "too_large", "the picture is too large")
    await run_in_threadpool(catalog.store_picture, id, bytes(data), content_type)
    return Response(status_code=201)


async def dataset_photo(request: Request) -> Response:
    catalog: Catalog = request.app.state.catalog
    path, identity = await run_in_threadpool(catalog.photo, request.path_params["id"])
    headers = {"ETag": f'"{identity}"', "Cache-Control": "private, no-cache"}
    if request.headers.get("if-none-match") == headers["ETag"]:
        return Response(status_code=304, headers=headers)
    small = await run_in_threadpool(catalog.photo_jpeg, path)
    return Response(small, media_type="image/jpeg", headers=headers)


async def run_start(request: Request) -> Response:
    service: Service = request.app.state.service
    spec = await body(request, RunSpec)
    run_dir, attempt = await run_in_threadpool(
        runs.create_run, spec, service.roots, service.repo, service.catalogue
    )
    return reply(RunRef(run=run_dir.name, attempt=attempt), 201)


async def run_preview(request: Request) -> Response:
    service: Service = request.app.state.service
    spec = await body(request, RunSpec)
    argv = await run_in_threadpool(
        runs.preview, spec, service.roots, service.repo, service.catalogue
    )
    return reply(CommandPreview(command=shlex.join(argv), argv=argv))


async def run_own_masks(request: Request) -> Response:
    service: Service = request.app.state.service
    spec = await body(request, RunSpec)
    own = await run_in_threadpool(runs.own_masks, spec, service.roots, service.repo)
    return reply(OwnMasks(own=own))


async def run_detail(request: Request) -> Response:
    service: Service = request.app.state.service
    id, attempt = request.path_params["run"], number(request, "attempt")
    return reply((await run_in_threadpool(service.run_detail, id, attempt))[0])


async def run_stop(request: Request) -> Response:
    service: Service = request.app.state.service
    asked = await body(request, StopRequest)
    status = await run_in_threadpool(service.stop, request.path_params["run"], asked.attempt)
    if status in ("running", "cleaning"):
        raise Problem(504, "stopping", "The run is still stopping.")
    return reply(RunRef(run=request.path_params["run"], attempt=asked.attempt))


async def run_resume(request: Request) -> Response:
    service: Service = request.app.state.service
    asked = await body(request, ResumeRequest)
    run_dir = await run_in_threadpool(service.run_dir, request.path_params["run"])
    attempt = await run_in_threadpool(
        runs.resume_run, run_dir, service.roots, service.repo, service.catalogue, asked.step
    )
    return reply(RunRef(run=run_dir.name, attempt=attempt), 201)


async def dataset_detail(request: Request) -> Response:
    service: Service = request.app.state.service
    return reply((await run_in_threadpool(service.dataset_detail, request.path_params["id"]))[0])


async def dataset_prep(request: Request) -> Response:
    service: Service = request.app.state.service
    dataset = await run_in_threadpool(service.dataset, request.path_params["id"])
    await run_in_threadpool(service.library.build_prep, dataset)
    return reply((await run_in_threadpool(service.dataset_detail, dataset.id))[0], 202)


async def dataset_remove(request: Request) -> Response:
    removals: Removals = request.app.state.removals
    return reply(await run_in_threadpool(removals.remove, request.path_params["id"]))


async def removal_undo(request: Request) -> Response:
    removals: Removals = request.app.state.removals
    return reply(await run_in_threadpool(removals.undo, request.path_params["removal"]))


async def browse(request: Request) -> Response:
    query = request.query_params
    listing = await run_in_threadpool(
        request.app.state.service.browse, query.get("root", ""), query.get("path", "")
    )
    return reply(listing)


def _safe(name: str, fallback: str) -> str:
    """NAME with nothing in it that a path or a shell could stumble over."""
    return re.sub(r"[^A-Za-z0-9._-]+", "-", name).lstrip("._-")[:60] or fallback


def _new_folder(root: Path, stem: str) -> Path:
    for i in range(1, 1000):
        folder = root / (stem if i == 1 else f"{stem}-{i}")
        try:
            folder.mkdir()
            return folder
        except FileExistsError:
            continue
    raise Problem(409, "exists", f"There are too many scans called {stem}. Rename the file.")


def _uploaded_photos(root: Path, name: str) -> Path:
    """The folder of an earlier photo upload: it holds nothing but its photos."""
    folder = root / name
    if (
        _safe(name, "") != name
        or folder.resolve() != folder
        or not folder.is_dir()
        or [(entry.name, entry.is_symlink()) for entry in folder.iterdir()] != [("images", False)]
    ):
        raise Problem(409, "exists", "These photos cannot be added to that scan.", "folder")
    return folder


async def upload(request: Request) -> Response:
    """Stream the request's body into a new dataset directory; it appears there only complete. A
    video is one upload; photos are one upload each, the later ones with the `folder` that the
    first one's `input` names."""
    service: Service = request.app.state.service
    query = request.query_params
    label, name = query.get("root", ""), query.get("name", "")
    root = service.inside_root(label, "")
    suffix = Path(name).suffix.lower()
    if suffix not in (*VIDEOS, *IMAGES):
        takes = ", ".join((*VIDEOS, *IMAGES))
        raise Problem(400, "invalid", f"The app takes videos and photos in {takes}.", "name")
    photo = suffix in IMAGES
    added = query.get("folder") if photo else None
    into = _uploaded_photos(root, added) if added else None
    stem = _safe(Path(name).stem, "photo" if photo else "video")
    room = shutil.disk_usage(root).free
    size = int(request.headers.get("content-length") or 0)
    if size > min(UPLOAD_LIMIT, room):
        raise Problem(
            413, "too_large", "The file is larger than the upload limit or the free disk space."
        )
    temporary = root / f".upload-{secrets.token_hex(8)}"
    try:
        with temporary.open("xb") as f:
            async for chunk in request.stream():
                if f.tell() + len(chunk) > UPLOAD_LIMIT:
                    raise Problem(413, "too_large", "The file is larger than the upload limit.")
                await run_in_threadpool(f.write, chunk)
            if f.tell() == 0 or f.tell() != size:
                raise Problem(400, "incomplete", "The upload ended early. Try again.")
        if not photo:
            folder = _new_folder(root, stem)
            temporary.rename(folder / f"{folder.name}{suffix}")
            input = f"{folder.name}/{folder.name}{suffix}"
        else:
            folder = into or _new_folder(root, _safe(query.get("scan", ""), "photos"))
            (folder / "images").mkdir(exist_ok=True)
            taken = {entry.stem.lower() for entry in (folder / "images").iterdir()}
            names = (stem if i == 1 else f"{stem}-{i}" for i in itertools.count(1))
            free = next(n for n in names if n.lower() not in taken)
            temporary.rename(folder / "images" / f"{free}{suffix}")
            input = f"{folder.name}/images"
    finally:
        temporary.unlink(missing_ok=True)
    return reply(UploadResult(root=label, input=input), 201)


async def photo_index(request: Request) -> Response:
    return reply(await run_in_threadpool(request.app.state.studio.index))


async def photo_start(request: Request) -> Response:
    studio: Studio = request.app.state.studio
    query = request.query_params
    data = bytearray()
    async for chunk in request.stream():
        data += chunk
        if len(data) > PHOTO_LIMIT:
            raise Problem(413, "too_large", "the photo is too large")
    name = Path(query.get("name", ""))
    args = (query.get("root", ""), name.stem, name.suffix.lower(), query.get("shows", "front"))
    made = await run_in_threadpool(studio.create, *args, query.get("about", ""), bytes(data))
    return reply(PhotoRef(root=args[0], name=made), 201)


def photo_key(request: Request) -> tuple[Studio, str, str]:
    return request.app.state.studio, request.path_params["root"], request.path_params["name"]


async def photo_project(request: Request) -> Response:
    studio, root, name = photo_key(request)
    return reply(await run_in_threadpool(studio.project, root, name))


async def photo_draw(request: Request) -> Response:
    studio, root, name = photo_key(request)
    asked = await body(request, PhotoDraw)
    await run_in_threadpool(studio.draw, root, name, asked.max_usd, asked.redraw_front)
    return reply(PhotoRef(root=root, name=name), 202)


async def photo_review(request: Request) -> Response:
    studio, root, name = photo_key(request)
    asked = await body(request, PhotoReview)
    await run_in_threadpool(studio.review, root, name, asked.side, asked.decision, asked.note)
    return reply(PhotoRef(root=root, name=name), 202)


async def photo_order(request: Request) -> Response:
    studio, root, name = photo_key(request)
    asked = await body(request, PhotoOrder)
    await run_in_threadpool(studio.order, root, name, asked.max_usd, asked.base_diameter)
    return reply(PhotoRef(root=root, name=name), 202)


async def photo_file(request: Request) -> Response:
    studio, root, name = photo_key(request)
    path = await run_in_threadpool(studio.file, root, name, request.path_params["path"])
    headers = {"Cache-Control": "private, no-cache"}
    if path.suffix == ".glb":
        headers["Content-Disposition"] = f'attachment; filename="{path.name}"'
    return FileResponse(path, headers=headers, media_type=TYPES[path.suffix.lower()])


async def make_export(request: Request) -> Response:
    service: Service = request.app.state.service
    result = await run_in_threadpool(
        export.for_browser, service, await body(request, ExportRequest)
    )
    return reply(result)


# ---- streams ----


async def follow(read: Callable[[], list[tuple[str, str]]]) -> AsyncIterator[str]:
    """Server-sent events of what READ returns, (id, data) pairs, until the client leaves."""
    yield "retry: 1000\n\n"
    quiet = 0.0
    while True:  # the response ends this when the client is gone
        messages = await run_in_threadpool(read)
        if messages:
            yield "".join(f"id: {id}\ndata: {data}\n\n" for id, data in messages)
            quiet = 0.0
        elif quiet >= KEEP_ALIVE:
            yield ":\n\n"
            quiet = 0.0
        await asyncio.sleep(POLL)
        quiet += POLL


def stream(read: Callable[[], list[tuple[str, str]]]) -> Response:
    headers = {"Cache-Control": "no-store", "X-Accel-Buffering": "no"}
    return StreamingResponse(follow(read), media_type="text/event-stream", headers=headers)


async def run_events(request: Request) -> Response:
    service: Service = request.app.state.service
    asked = number(request, "attempt")
    attempt_dir = await run_in_threadpool(service.attempt_dir, request.path_params["run"], asked)
    since = number(request, "since") or 0
    seen = re.fullmatch(r"(\d{1,9}):(\d{1,18})", request.headers.get("last-event-id", ""))
    if seen and seen[1] == attempt_dir.name:  # a browser that reconnects by itself
        since = int(seen[2])
    tail = journal.Tail(attempt_dir, since)
    sound = await run_in_threadpool(runs.sound, attempt_dir.parents[1])

    def read() -> list[tuple[str, str]]:
        if not sound:
            return []
        return [
            (f"{line['attempt']}:{line['seq']}", service.event(attempt_dir, line))
            for line in tail.read()
        ]

    return stream(read)


async def run_log(request: Request) -> Response:
    service: Service = request.app.state.service
    asked = number(request, "attempt")
    attempt_dir = await run_in_threadpool(service.attempt_dir, request.path_params["run"], asked)
    seen = request.headers.get("last-event-id", "")
    position = int(seen) if re.fullmatch(r"\d{1,18}", seen) else number(request, "from") or 0
    sound = await run_in_threadpool(runs.sound, attempt_dir.parents[1])

    def read() -> list[tuple[str, str]]:
        nonlocal position
        if not sound:
            return []
        text, end = journal.read_log(attempt_dir, position)
        if end == position:
            return []
        delta = LogDelta.model_validate({"from": position, "to": end, "text": text})
        position = end
        return [(str(end), dump(delta))]

    return stream(read)


async def run_live(websocket: WebSocket) -> None:
    """The live preview of a run's last attempt: see `Live messages` in protocol.py."""
    service: Service = websocket.app.state.service
    await websocket.accept()
    try:
        attempt_dir = await run_in_threadpool(
            service.attempt_dir, websocket.path_params["run"], None
        )
    except Problem as error:
        await websocket.close(live.NOT_LIVE, error.body.message)
        return
    folder = runs.live_dir(websocket.path_params["run"], int(attempt_dir.name))
    await live.relay(websocket, folder / "live.sock" if folder else None)


async def run_nerf(websocket: WebSocket) -> None:
    """The finished NeRF of a run, which answers as a training does that the browser holds."""
    nerf: NerfView = websocket.app.state.nerf
    await websocket.accept()
    try:
        path = await nerf.open(websocket.path_params["run"])
    except (Problem, runs.Refused, runs.SpecError) as error:
        # A close frame holds 123 bytes of text.
        reason = str(error).encode()[:123].decode(errors="ignore")
        await websocket.close(live.REFUSED, reason)
        return
    await live.relay(websocket, path)


# ---- artifacts ----


def byte_range(header: str | None, size: int) -> tuple[int, int] | None:
    """The one range [start, end) that HEADER asks for; None for the whole file."""
    match = re.fullmatch(r"bytes=(\d*)-(\d*)", header or "")
    if match is None or match[0] == "bytes=-":
        return None
    if not match[1]:
        start, end = max(0, size - int(match[2])), size
    else:
        start, end = int(match[1]), min(size, int(match[2]) + 1) if match[2] else size
    if start >= end:
        raise Problem(416, "range", f"the file has {size} bytes")
    return start, end


async def artifact(request: Request) -> Response:
    service: Service = request.app.state.service
    id, rev, name = (request.path_params[key] for key in ("id", "rev", "name"))
    entry = await run_in_threadpool(service.entry, id, rev)
    known = entry.served.entry(name)
    if known is None:
        raise Problem(404, "not_found", f"the artifact has no {name}")
    try:
        file = await run_in_threadpool(entry.served.open, name)
    except Gone as error:
        await run_in_threadpool(service.report_superseded, entry)
        raise Problem(410, "superseded", str(error)) from error

    streaming = False
    try:
        side = number(request, "thumb")
        suffix = Path(name).suffix.lower()
        as_thumb = side is not None and suffix in IMAGES
        etag = f'"{known.identity}{f"-{side}" if as_thumb else ""}"'
        headers = {"ETag": etag, "Cache-Control": "private, no-cache"}
        if request.headers.get("if-none-match") == etag:
            return Response(status_code=304, headers=headers)
        if as_thumb and side is not None:
            small = await run_in_threadpool(thumbnail, file, max(16, min(side, THUMB_LIMIT)))
            return Response(small, media_type="image/jpeg", headers=headers)
        media_type = TYPES.get(suffix, "application/octet-stream")
        if media_type == "application/octet-stream":  # never rendered, whatever it holds
            headers["Content-Disposition"] = "attachment"
            headers["Content-Security-Policy"] = "sandbox"
        headers["Accept-Ranges"] = "bytes"
        part = byte_range(request.headers.get("range"), known.size)
        start, end = part or (0, known.size)
        headers["Content-Length"] = str(end - start)
        if part:
            headers["Content-Range"] = f"bytes {start}-{end - 1}/{known.size}"
        if request.method == "HEAD":
            return Response(headers=headers, media_type=media_type)

        async def chunks() -> AsyncIterator[bytes]:
            try:
                file.seek(start)
                left = end - start
                while left and (chunk := await run_in_threadpool(file.read, min(CHUNK, left))):
                    left -= len(chunk)
                    yield chunk
            finally:
                file.close()

        streaming = True
        return StreamingResponse(chunks(), 206 if part else 200, headers, media_type)
    finally:
        if not streaming:
            file.close()


# ---- the app ----


async def refuse(_: Request, error: Exception) -> Response:
    """Every error a handler raises on purpose, as `ApiError`."""
    if isinstance(error, Problem):
        return reply(error.body, error.status)
    if isinstance(error, ValidationError):
        first = error.errors()[0]
        where = ".".join(str(part) for part in first["loc"]) or None
        return reply(ApiError(error="invalid", message=first["msg"], field=where), 400)
    if isinstance(error, runs.SpecError):
        body = ApiError(
            error="invalid", message=str(error), field=error.field, suggestion=error.suggestion
        )
        return reply(body, 400)
    if isinstance(error, HTTPException):
        return reply(ApiError(error="http", message=error.detail), error.status_code)
    if isinstance(error, runs.Refused):
        return reply(ApiError(error=error.code, message=str(error)), 409)
    if isinstance(error, registry.Unreadable):
        return reply(ApiError(error="record", message=str(error)), 409)
    code = "too_large" if isinstance(error, export.TooLarge) else "export"
    return reply(ApiError(error=code, message=str(error)), 409)


async def watch_supervisors() -> None:
    """Give attempts whose supervisor died a new one, now and while the service runs."""
    while True:
        try:
            await run_in_threadpool(runs.ensure_supervisors)
        except Exception:  # one damaged run must not end the watch over the others
            log.exception("could not check the runs' supervisors")
        await asyncio.sleep(5)


def create_app(
    roots: Mapping[str, Path],
    repo: Path,
    catalogue: Sequence[Preset],
    access: Access,
    create: list[str] | None = None,
) -> Starlette:
    """CREATE is the command that the one-photo page runs, scripts/create.py of REPO by default."""
    service = Service(roots, repo, catalogue)

    @asynccontextmanager
    async def lifespan(app: Starlette) -> AsyncIterator[None]:
        watch = asyncio.create_task(watch_supervisors())
        yield
        watch.cancel()
        await app.state.nerf.close()

    routes: list[BaseRoute] = [
        Route("/api/session", session),
        Route("/api/presets", presets),
        Route("/api/gallery", gallery),
        Route("/api/settings/diff", settings_diff),
        Route("/api/results/{id}/settings", result_settings),
        Route("/api/results/{id}/picture", result_picture),
        Route("/api/results/{id}/picture", store_picture, methods=["PUT"]),
        Route("/api/runs/{run}/settings", run_settings),
        Route("/api/datasets/{id}/photo", dataset_photo),
        Route("/api/runs", run_index),
        Route("/api/runs", run_start, methods=["POST"]),
        Route("/api/runs/preview", run_preview, methods=["POST"]),
        Route("/api/runs/own-masks", run_own_masks, methods=["POST"]),
        Route("/api/runs/{run}", run_detail),
        Route("/api/runs/{run}/events", run_events),
        Route("/api/runs/{run}/log", run_log),
        WebSocketRoute("/api/runs/{run}/live", run_live),
        WebSocketRoute("/api/runs/{run}/nerf", run_nerf),
        Route("/api/runs/{run}/stop", run_stop, methods=["POST"]),
        Route("/api/runs/{run}/resume", run_resume, methods=["POST"]),
        Route("/api/datasets/{id}", dataset_detail),
        Route("/api/datasets/{id}/prep", dataset_prep, methods=["POST"]),
        Route("/api/datasets/{id}/remove", dataset_remove, methods=["POST"]),
        Route("/api/removals/{removal}/undo", removal_undo, methods=["POST"]),
        Route("/api/browse", browse),
        Route("/api/uploads", upload, methods=["POST"]),
        Route("/api/exports", make_export, methods=["POST"]),
        Route("/api/photo", photo_index),
        Route("/api/photo", photo_start, methods=["POST"]),
        Route("/api/photo/{root}/{name}", photo_project),
        Route("/api/photo/{root}/{name}/draw", photo_draw, methods=["POST"]),
        Route("/api/photo/{root}/{name}/review", photo_review, methods=["POST"]),
        Route("/api/photo/{root}/{name}/order", photo_order, methods=["POST"]),
        Route("/api/photo/{root}/{name}/files/{path:path}", photo_file),
        Route("/artifacts/{id}/{rev:int}/{name:path}", artifact),
    ]
    if STATIC.is_dir():
        routes.append(Route("/{path:path}", StaticFiles(directory=STATIC, html=True)))
    problems = (
        Problem, ValidationError, HTTPException,
        runs.SpecError, runs.Refused, registry.Unreadable, export.ExportError,
    )  # fmt: skip
    app = Starlette(
        routes=routes, lifespan=lifespan, exception_handlers={kind: refuse for kind in problems}
    )
    app.add_middleware(Guard, access=access)
    app.state.service, app.state.access = service, access
    app.state.catalog = Catalog(service)
    app.state.removals = Removals(service)
    app.state.studio = Studio(service.roots, repo, create)
    app.state.nerf = NerfView(service)
    return app
