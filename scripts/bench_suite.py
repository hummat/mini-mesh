#!/usr/bin/env python3
"""Fill the table of the fixed benchmark (docs/benchmark.md, "The fixed suite").

    bench_suite.py run --image IMG --data DIR --runs DIR --hooks DIR [--only SPEC ...]
    bench_suite.py summary --runs DIR

Each row of bench_cells.tsv runs into RUNS/<test>/<scene>/<method>-s<seed>/ and ends in cell.json;
a cell that says "ok" is skipped, so the command is repeated until the table is full. Rows of the
core stage run by default, rows of the extended stage only when --only names them. Every GPU step
holds --lock.

Methods outside mini-mesh, and the DTU and Tanks and Temples scorers, are executables named after
them in --hooks. They read BENCH_SCENE, BENCH_RUN, BENCH_SEED, BENCH_STEPS and BENCH_IMAGE and may
write RUN/hook.json with the "image" and "options" they used. A test A or C method writes
RUN/mesh.glb; a test B method trains on RUN/work/transforms.json (its BENCH_SCENE is RUN/work, whose
SfM points come from the training photos only) and writes RUN/renders/test/{gt-rgb,rgb}/ and
RUN/model.*. MINI_MESH_DOCKER_ARGS adds `docker run` options.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import shlex
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

from bench_table import cell_dir, read_cells, read_json, scores, selected, summary

SCRIPTS = Path(__file__).resolve().parent
REPO = SCRIPTS.parent
RUNNER = REPO / "docker/run.sh"
# The train arguments of the mini-mesh methods; every other method is a hook. "object-prior"
# takes the prior of --prior; neus-facto is plain NeuS with masks and radiance colour, no preset.
OBJECT_METHODS = {
    "object": ["--preset", "object"],
    "object-best": ["--preset", "object-best"],
    "object-prior": ["--preset", "object", "--normal-prior", "{prior}"],
    "object-fixed-light": ["--preset", "object", "--fixed-light"],
    "neus-facto": [
        "--model", "neus-facto",
        "--pipeline.model.fg-mask-loss-mult", "0.1",
        "--pipeline.model.sdf-field.appearance", "radiance",
        "--trainer.max-num-iterations", "20000",
    ],
}  # fmt: skip
SCENE_METHODS = {
    "splat": ["--preset", "splat"],
    "splat-web": ["--preset", "splat-web"],
    "nerfacto": ["--model", "nerfacto"],
}
STEP_FLAGS = {"neus-facto": "--trainer.max-num-iterations", "nerfacto": "--max-num-iterations"}
HELD_OUT_EVERY = 8


# --- GPU ------------------------------------------------------------------------------------------


def gpu_used_mib() -> int | None:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    return int(out.split()[0])


def gpu_run(command: list[str], lock: Path | None, out: Path, log: Path | None = None, env=None):
    """Run COMMAND under an flock of LOCK and add to OUT the seconds it held the card and the peak
    rise of the card's memory use over the start, sampled twice a second."""
    handle = lock.open("a") if lock else None
    if handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
    try:
        before, peak, stop = gpu_used_mib(), [0], threading.Event()

        def sample() -> None:
            while not stop.wait(0.5):
                used = gpu_used_mib()
                if used is not None and before is not None:
                    peak[0] = max(peak[0], used - before)

        sampler = threading.Thread(target=sample, daemon=True)
        sampler.start()
        start = time.time()
        with log.open("a") if log else os.fdopen(os.dup(1), "w") as sink:
            code = subprocess.run(
                command, stdout=sink, stderr=subprocess.STDOUT, env=env
            ).returncode
        seconds = time.time() - start
        stop.set()
        sampler.join()
        previous = read_json(out)
        record = {
            "seconds": round(previous.get("seconds", 0) + seconds),
            "peak_mib": max(previous.get("peak_mib", 0), peak[0]),
        }
        out.write_text(json.dumps(record))
    finally:
        if handle:
            handle.close()
    if code:
        raise RuntimeError(f"{command[0]} exited {code}" + (f", log in {log}" if log else ""))


# --- One cell -------------------------------------------------------------------------------------


class Cell:
    def __init__(self, args: argparse.Namespace, row: dict):
        self.args, self.row = args, row
        self.run = cell_dir(args.runs, row).resolve()
        self.scene = args.data / row["test"] / row["scene"]
        self.method, self.seed = row["method"], row["seed"]
        self.hook_scene = self.scene.resolve()
        self.log = self.run / "log.txt"
        self.gpu = self.run / "gpu.json"
        self.env = os.environ | {"MINI_MESH_DOCKER_TTY": "off", "MINI_MESH_DOCKER_PORT": "none"}
        self.env["MINI_MESH_IMAGE"] = args.image

    def call(self, command: list[str], env: dict | None = None) -> None:
        with self.log.open("a") as sink:
            subprocess.run(command, check=True, stdout=sink, stderr=subprocess.STDOUT, env=env)

    def run_hook(self, name: str, *extra: str, gpu: bool = False) -> None:
        path = self.args.hooks / name
        if not path.exists():
            raise RuntimeError(f"no hook {name!r} in --hooks")
        env = self.env | {
            "BENCH_SCENE": str(self.hook_scene),
            "BENCH_RUN": str(self.run),
            "BENCH_SEED": self.seed,
            "BENCH_STEPS": str(self.args.steps or ""),
            "BENCH_IMAGE": self.args.image,
        }
        if gpu:
            gpu_run([str(path), *extra], self.args.lock, self.gpu, self.log, env)
        else:
            self.call([str(path), *extra], env)

    def train_args(self) -> list[str]:
        template = (OBJECT_METHODS | SCENE_METHODS)[self.method]
        args = [a.format(prior=self.args.prior) for a in template]
        if self.args.steps:
            steps = str(self.args.steps)
            if args[0] == "--preset":
                args[2:2] = ["--steps", steps]
            elif STEP_FLAGS[self.method] in args:
                args[args.index(STEP_FLAGS[self.method]) + 1] = steps
            else:
                args += [STEP_FLAGS[self.method], steps]
        if self.method == "nerfacto":
            args += shlex.split(self.args.nerfacto_args)
        return ["train", *args, "--machine.seed", self.seed]

    def pipeline(self, work: Path, *args: str) -> None:
        command = [str(RUNNER), str(work / "images"), *args]
        gpu_run(command, self.args.lock, self.gpu, self.log, self.env)

    def copy_inputs(self, *names: str) -> Path:
        work = self.run / "work"
        for name in names:
            if not (work / name).exists():
                shutil.copytree(self.scene / name, work / name)
        return work

    def bench(self, *args: str) -> None:
        self.call(["uv", "run", "--script", str(SCRIPTS / "benchmark.py"), *args])

    # --- test A: objects with a ground-truth mesh, and DTU ---

    def object(self) -> None:
        dtu = self.row["scene"].startswith("dtu-")
        mesh = self.run / "mesh.glb"
        if self.method not in OBJECT_METHODS:
            if not mesh.exists():
                self.run_hook(self.method, gpu=True)
        elif dtu:
            work = self.copy_inputs("images", "masks", "sparse")
            if not list(work.glob("train/**/mesh.clean.glb")):
                self.pipeline(work, "process", "--mask", "true", *self.train_args())
            mesh = next(work.glob("train/**/mesh.clean.glb"))
        else:
            self.validate()
            return
        if dtu:
            frame = mesh.parent / "mesh_frame.json"
            extra = [str(frame)] if frame.exists() else []
            self.run_hook("score-dtu", str(mesh), str(self.run / "score"), *extra)
        else:
            self.score_mesh(mesh)

    def validate(self) -> None:
        """scripts/validate.sh stages the scene, runs the pipeline and scores; its runner is this
        script's `gpu` command, so that only the pipeline holds the lock."""
        runner = self.run / "locked-runner.sh"
        lock = ["--lock", str(self.args.lock)] if self.args.lock else []
        command = [
            sys.executable, str(Path(__file__).resolve()), "gpu", *lock,
            "--out", str(self.gpu), "--", str(RUNNER),
        ]  # fmt: skip
        runner.write_text(f'#!/usr/bin/env bash\nexec {shlex.join(command)} "$@"\n')
        runner.chmod(0o755)
        self.call(
            [
                str(SCRIPTS / "validate.sh"), "--runs", str(self.run), "--name", self.method,
                "--poses", "given", "--runner", str(runner), str(self.scene), "--",
                *self.train_args(),
            ],
            self.env,
        )  # fmt: skip

    def score_mesh(self, mesh: Path) -> None:
        """Score a hook's mesh, which is in the scene's own frame and units."""
        cameras = json.loads((self.scene / "input/cameras.json").read_text())["frames"]
        frame = self.run / "mesh_frame.json"
        frames = [
            {"image": f"frame_{i + 1:05d}.png", "c2w": c["c2w"][:3]} for i, c in enumerate(cameras)
        ]
        identity = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]]
        frame.write_text(
            json.dumps({"transform": identity, "scale_factor": 1, "masked": True, "frames": frames})
        )
        meta = self.run / "method.json"
        meta.write_text(json.dumps({"name": self.method, "views": len(cameras), "poses": "given"}))
        self.bench(
            "score", str(self.scene), str(mesh), "--frame", str(frame),
            "--meta", str(meta), "--out", str(self.run / "score"),
        )  # fmt: skip

    # --- test B: new views of scenes ---

    def training_sparse(self, work: Path) -> None:
        """WORK/sparse: the scene's poses with SfM points from the training photos only, so that no
        method starts from anything the held-out photos show."""
        if (work / "sparse").exists():
            return
        names = sorted(p.name for p in (self.scene / "images").iterdir())
        # `process` renames the photos to frame_00001 ... in name order.
        frames = {f"frame_{i:05d}{Path(n).suffix}": n for i, n in enumerate(names, 1)}
        train, _ = split_photos(list(frames), self.scene / "split.json")
        photos = self.run / "train_photos.json"
        photos.write_text(json.dumps([frames[f] for f in train]))
        part = work / "sparse.part"
        self.bench(
            "train-points", str(self.scene / "sparse"), str(self.scene / "images"), str(part),
            "--train", str(photos),
        )  # fmt: skip
        part.rename(work / "sparse")

    def views(self) -> None:
        work = self.copy_inputs("images")
        self.training_sparse(work)
        renders = self.run / "renders"
        transforms = work / "transforms.json"
        if not transforms.exists():
            self.pipeline(work, "process", "train", "--skip", "export", "--skip")
        hold_out(transforms, self.scene / "split.json")
        if self.method in SCENE_METHODS:
            # The pipeline knows whether training reached its last step, and skips what is done.
            # Splats are exported for their size; a radiance field's export is a point cloud that
            # nothing here reads.
            export = ["export", "--skip"] if self.method == "nerfacto" else []
            self.pipeline(work, "process", *self.train_args(), *export)
        # Written after the renderer ended well: without it the renders may be a part.
        complete = renders / "complete"
        if not complete.exists():
            if renders.exists():
                shutil.rmtree(renders)
            if self.method in SCENE_METHODS:
                self.render(work)
            else:
                self.hook_scene = work
                self.run_hook(self.method, gpu=True)
            complete.touch()
        meta = self.run / "method.json"
        meta.write_text(json.dumps({"name": self.method, "model_bytes": model_bytes(self.run)}))
        self.bench(
            "photos", str(renders / "test/gt-rgb"), str(renders / "test/rgb"),
            "--split", str(transforms), "--scene", self.row["scene"], "--meta", str(meta),
            "--out", str(self.run / "score"),
        )  # fmt: skip

    def render(self, work: Path) -> None:
        """Held-out renders and their photos of a nerfstudio run, as the trainer saw the images."""
        config = next(work.glob("train/**/config.yml"))
        renders = self.run / "renders"
        renders.mkdir()
        # The pipeline mounts the dataset, work/, at /data, and the run's config says so. torch
        # looks the user up by name, and this uid has none in the image.
        command = [
            "docker", "run", "--rm", "--gpus", "all", "--user", f"{os.getuid()}:{os.getgid()}",
            "-e", "HOME=/tmp", "-e", "USER=bench",
            *shlex.split(os.environ.get("MINI_MESH_DOCKER_ARGS", "")),
            "-v", f"{work}:/data", "-v", f"{renders}:/renders",
            "--entrypoint", "ns-render", self.args.image,
            "dataset", "--load-config", f"/data/{config.relative_to(work)}", "--split", "test",
            "--rendered-output-names", "rgb", "gt-rgb", "--image-format", "png",
            "--output-path", "/renders",
        ]  # fmt: skip
        gpu_run(command, self.args.lock, self.gpu, self.log, self.env)

    # --- test C: surfaces of whole scenes ---

    def surface(self) -> None:
        if not list(self.run.glob("mesh.*")):
            self.run_hook(self.method, gpu=True)
        self.run_hook("score-tnt", str(next(self.run.glob("mesh.*"))), str(self.run / "score"))

    def execute(self) -> None:
        self.run.mkdir(parents=True, exist_ok=True)
        if self.method in OBJECT_METHODS | SCENE_METHODS:
            options = shlex.join(self.train_args()[:-2])
        else:
            options = f"hook {self.method}"
        record: dict = dict(
            self.row, status="failed", image=self.args.image, options=options,
            steps=self.args.steps, commit=commit(),
        )  # fmt: skip
        try:
            {"A": self.object, "B": self.views, "C": self.surface}[self.row["test"]]()
            record["status"] = "ok"
        except Exception as error:
            record["error"] = str(error)
            raise
        finally:
            record |= read_json(self.gpu) | read_json(self.run / "hook.json")
            record["scores"] = scores(self.run)
            record["export_bytes"] = (
                model_bytes(self.run) if self.row["test"] == "B" else mesh_bytes(self.run)
            )
            (self.run / "cell.json").write_text(json.dumps(record, indent=1))


def split_photos(paths: list[str], split: Path) -> tuple[list[str], list[str]]:
    """PATHS as (train, test): by the file names in SPLIT's "train" and "test" if the scene has
    one (a photo in neither is used for nothing), else every eighth by name from the first on is
    held out, as in the Mip-NeRF 360 and 3DGS papers."""
    paths = sorted(paths)
    if not split.exists():
        test = paths[::HELD_OUT_EVERY]
        return [p for p in paths if p not in set(test)], test
    names = json.loads(split.read_text())
    lists = {k: [p for p in paths if Path(p).name in set(names[k])] for k in ("train", "test")}
    for k, found in lists.items():
        if len(found) != len(names[k]):
            raise RuntimeError(f"{split} names {k} photos that are not among the scene's")
    return lists["train"], lists["test"]


def hold_out(transforms: Path, split: Path) -> None:
    """Write the split lists nerfstudio's dataparser reads."""
    meta = json.loads(transforms.read_text())
    train, test = split_photos([f["file_path"] for f in meta["frames"]], split)
    meta |= {"train_filenames": train, "val_filenames": test, "test_filenames": test}
    transforms.write_text(json.dumps(meta, indent=1))


def first_bytes(run: Path, *patterns: str) -> int | None:
    """Summed size of the files of the first of PATTERNS that matches under RUN."""
    for pattern in patterns:
        files = list(run.glob(pattern))
        if files:
            return sum(f.stat().st_size for f in files)
    return None


def model_bytes(run: Path) -> int | None:
    """Size of the model a view method hands the user: the web splats or the exported splats, else
    the checkpoint."""
    return first_bytes(
        run, "work/train/**/splat.sog", "work/train/**/splat.ply", "work/train/**/*.ckpt", "model.*"
    )


def mesh_bytes(run: Path) -> int | None:
    """Size of the mesh a surface method hands the user."""
    return first_bytes(run, "**/train/**/mesh.clean.glb", "**/train/**/mesh.glb", "mesh.*")


def commit() -> str:
    out = subprocess.run(
        ["git", "-C", str(REPO), "describe", "--always", "--dirty"], capture_output=True, text=True
    )
    return out.stdout.strip()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run", help="run and score the unfinished cells")
    p.add_argument("--image", required=True, help="mini-mesh Docker image")
    p.add_argument("--data", type=Path, required=True, help="holds A/, B/ and C/<scene>")
    p.add_argument("--hooks", type=Path, required=True)
    p.add_argument("--lock", type=Path, help="flock file held around each GPU step")
    p.add_argument("--prior", default="marigold", help="normal prior of object-prior")
    p.add_argument("--nerfacto-args", default="", help="train arguments of nerfacto")
    p.add_argument("--only", nargs="+", metavar="SPEC", help="test[/scene[/method[/seed]]]")
    p.add_argument("--dry-run", action="store_true", help="list the cells that would run")
    p.add_argument("--steps", type=int, help="short canary runs; write them to their own --runs")
    p.add_argument("--runs", type=Path, required=True)
    sub.add_parser("summary", help="print the table").add_argument(
        "--runs", type=Path, required=True
    )
    p = sub.add_parser("gpu", help="run one command as a locked, measured GPU step")
    p.add_argument("--lock", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    if args.cmd == "gpu":
        gpu_run(args.command[args.command[:1] == ["--"] :], args.lock, args.out)
        return 0
    cells = read_cells()
    failed = 0
    if args.cmd == "run":
        args.data, args.runs = args.data.resolve(), args.runs.resolve()
        args.hooks = args.hooks.resolve()
        for row in cells:
            run = cell_dir(args.runs, row)
            if not selected(row, args.only) or read_json(run / "cell.json").get("status") == "ok":
                continue
            name = "/".join(row[k] for k in ("test", "scene", "method", "seed"))
            if args.dry_run:
                print(name)
                continue
            print(f"[bench] {name}", flush=True)
            try:
                Cell(args, row).execute()
            except Exception as error:  # noqa: BLE001  one broken cell must not stop the queue
                failed += 1
                print(f"[bench] {name} failed: {error}", flush=True)
        if args.dry_run:
            return 0
    sys.stdout.write(summary(cells, args.runs))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
