"""Command line: serve the viewer, or write one run or dataset as a single HTML file."""

from __future__ import annotations

import argparse
import os
import sys
from contextlib import suppress
from pathlib import Path
from urllib.parse import urlsplit

from . import export
from .datasets import dataset_id, find_datasets
from .protocol import ExportRequest
from .runs import dataset_of, load_catalogue
from .service import Problem, Service

LOOPBACK = ("127.0.0.1", "localhost")


def find_repo(given: Path | None) -> Path:
    """The mini-mesh checkout whose scripts run the pipeline."""
    candidates = [given] if given else [Path(__file__).resolve().parents[3]]
    if not given and (home := os.environ.get("MINI_MESH_HOME")):
        candidates.append(Path(home))
    for repo in candidates:
        if (repo / "scripts" / "run.sh").is_file():
            return repo.resolve()
    raise SystemExit("[ERROR]: no scripts/run.sh found; pass --repo with a mini-mesh checkout")


def label_roots(paths: list[Path]) -> dict[str, Path]:
    """The root directories by label: their names, numbered where two share one."""
    roots: dict[str, Path] = {}
    for path in dict.fromkeys(p.resolve() for p in paths):
        if not path.is_dir():
            raise SystemExit(f"[ERROR]: {path} is not a directory")
        name = label = path.name or "root"
        number = 2
        while label in roots:
            label, number = f"{name}-{number}", number + 1
        roots[label] = path
    return roots


def parse_origin(value: str) -> str:
    parts = urlsplit(value)
    if parts.scheme not in ("http", "https") or not parts.netloc or parts.path not in ("", "/"):
        raise argparse.ArgumentTypeError("expected an address such as https://viewer.example.org")
    return f"{parts.scheme}://{parts.netloc}"


def serve(args: argparse.Namespace) -> None:
    import uvicorn

    from .app import STATIC, Access, create_app

    repo = find_repo(args.repo)
    roots = label_roots(args.root)
    names = list(LOOPBACK)
    if args.host not in (*LOOPBACK, "0.0.0.0", "::"):
        names.insert(0, args.host)
    access = Access([f"http://{name}:{args.port}" for name in names] + args.origin)
    app = create_app(roots, repo, load_catalogue(repo), access)
    if not (STATIC / "index.html").is_file():
        print("[WARN]: the web app is not built; run `make web`", file=sys.stderr)
    # Event streams never end by themselves, so a stop does not wait for them.
    config = uvicorn.Config(
        app,
        host=args.host,
        port=args.port,
        log_level="warning",
        timeout_graceful_shutdown=2,
        ws_max_size=1 << 14,  # bytes of a browser's message
        ws_per_message_deflate=False,  # frames are compressed already
    )
    # Connections wait from here on, so an address can be opened as soon as it is printed.
    listener = config.bind_socket()
    listener.listen(config.backlog)
    for address in (access.origins[0], *args.origin):
        print(f"[INFO]: open {address}/?token={access.token}", flush=True)
    with suppress(KeyboardInterrupt):
        uvicorn.Server(config).run(sockets=[listener])


def write_export(args: argparse.Namespace) -> None:
    folder = args.source.resolve()
    if (folder / "run.json").is_file():
        root, source = dataset_of(folder), folder.name
    else:
        root, source = folder, dataset_id(folder)
        if not any(d.path == folder for d in find_datasets({"data": folder})):
            raise SystemExit(f"[ERROR]: {folder} is no dataset, run or benchmark comparison")
    # The label becomes part of the page; the full path must not.
    roots = {root.name: root} | {str(i): path for i, path in enumerate(args.root)}
    service = Service(roots, find_repo(args.repo), [])
    request = ExportRequest(
        source=source,
        attempt=args.attempt,
        mode=args.mode,
        with_gt=args.with_gt,
        with_snapshots=args.with_snapshots,
        max_mb=args.max_mb,
    )
    try:
        size, sections = export.write_page(service, request, args.out, not args.inputs_only)
    except (export.ExportError, Problem) as error:
        raise SystemExit(f"[ERROR]: {error}") from error
    print(f"[INFO]: {args.out}: {export.breakdown(size, sections)}")


def export_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mini-mesh-viewer export",
        description="Write a dataset, run or benchmark comparison as one HTML file that opens "
        "offline.",
    )
    parser.add_argument(
        "source",
        type=Path,
        help="dataset directory, run directory (DATASET/.mini-mesh/runs/RUN) or the --out "
        "directory of scripts/benchmark_viewer.py",
    )
    parser.add_argument("-o", "--out", type=Path, required=True, help="HTML file to write")
    parser.add_argument(
        "--root",
        type=Path,
        action="append",
        default=[],
        help="another directory the source may refer to, as a comparison does to its runs and "
        "scenes (repeatable); files elsewhere are not read",
    )
    parser.add_argument("--attempt", type=int, help="attempt of the run (default: the last)")
    parser.add_argument(
        "--mode",
        choices=("fidelity", "preview"),
        default="fidelity",
        help="embed the original files, or compressed copies (needs Node)",
    )
    parser.add_argument(
        "--inputs-only",
        action="store_true",
        help="leave out meshes, splats and scores: only the capture, cameras and data preview",
    )
    parser.add_argument(
        "--with-gt",
        action="store_true",
        help="include scores and ground-truth meshes, whose licence may forbid sharing",
    )
    parser.add_argument(
        "--with-snapshots",
        action="store_true",
        help="include the mesh snapshots and all evaluation images of the training, not only the "
        "last ones",
    )
    parser.add_argument("--max-mb", type=float, help="fail when the file would be larger")
    parser.add_argument("--repo", type=Path, help="mini-mesh checkout")
    return parser


def serve_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mini-mesh-viewer",
        description="Browser viewer for mini-mesh: start runs, follow them and inspect results. "
        "`mini-mesh-viewer export --help` describes the one-file export.",
    )
    parser.add_argument(
        "--root",
        type=Path,
        nargs="+",
        required=True,
        help="directories with datasets; the browser reaches nothing outside them",
    )
    parser.add_argument("--host", default="127.0.0.1", help="address to listen on")
    parser.add_argument("--port", type=int, default=8008)
    parser.add_argument(
        "--origin",
        type=parse_origin,
        action="append",
        default=[],
        help="address the browser uses when a reverse proxy serves this (repeatable)",
    )
    parser.add_argument(
        "--repo", type=Path, help="mini-mesh checkout (default: this one, or $MINI_MESH_HOME)"
    )
    return parser


def main() -> None:
    argv = sys.argv[1:]
    if argv[:1] == ["export"]:
        write_export(export_parser().parse_args(argv[1:]))
    else:
        serve(serve_parser().parse_args(argv))


if __name__ == "__main__":
    main()
