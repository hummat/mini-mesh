"""Random commands on one project, killed at random points, with the user's own files in between.

Whatever happens, no file of the user is gone or altered, what was usable is still there or was
replaced by something newer that is complete, and a run that says "Model: X" shows one made from the
data, checkpoint and options of its command. Every stub tool writes down what it read.

SEQUENCES=300 plays seeds 0 to 299 with longer sequences instead of the few short ones of the suite.
"""

import json
import os
import random
import shutil
import signal
import subprocess
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from tests.test_rerun import REMBG, REPO, Dataset

TOOL = """import json, os, shutil, sys, time, uuid, zipfile
from pathlib import Path

name, args = Path(sys.argv[0]).name, sys.argv[1:]


def point():
    count = Path(os.environ["STUB_COUNT"])
    number = int(count.read_text()) + 1
    count.write_text(str(number))
    if number == int(os.environ.get("KILL_AT", 0)):
        os.killpg(0, int(os.environ["KILL_SIGNAL"]))
        time.sleep(5)


def arg(*names, default=""):
    return next((args[args.index(n) + 1] for n in names if n in args), default)


def put(path, text):
    # A tool that is stopped leaves half a file.
    point()
    Path(path).write_text(text[: len(text) // 2])
    point()
    Path(path).write_text(text)


def read(path):
    try:
        return json.loads(Path(path).read_text())
    except ValueError:
        return {"edited": Path(path).read_text()}


def checkpoint(run):
    saved = sorted(run.glob("*_models/step-*.ckpt"))
    if not saved:
        sys.exit("no checkpoint")
    with zipfile.ZipFile(saved[-1]) as archive:
        made = json.loads(archive.read("made"))
    # ns-export finds the data through the training's config.
    data = Path(arg("--data") or run.parents[3])
    if made["data"] != read(data / "transforms.json")["data"]:
        Path(os.environ["STUB_COUNT"]).with_name("mismatch").write_text(name)
    return made


def train():
    method = arg("--method-name", default=args[0].removesuffix("-big"))
    run = Path(arg("--output-dir"), arg("--experiment-name"), method, "run")
    models = run / ("nerfstudio_models" if name == "ns-train" else "sdfstudio_models")
    steps = int(arg("--trainer.max-num-iterations", "--max-num-iterations", default="100"))
    load = arg("--trainer.load-dir", "--load-dir")
    point()
    models.mkdir(parents=True, exist_ok=True)
    put(run / "config.yml", f"max_num_iterations: {steps}\\n")
    data = read(Path(arg("--data")) / "transforms.json")["data"]
    first = max((int(p.stem[5:]) for p in Path(load).glob("step-*")), default=0) if load else 0
    for step in sorted({(first + steps) // 2, steps - 1}):
        path = models / f"step-{step:09d}.ckpt"
        if path.exists():
            continue
        part = run / f"{path.name}.part"  # as the forks save it
        part.write_text("PK half")
        point()
        made = {"data": data, "token": uuid.uuid4().hex, "steps": steps, "step": step}
        with zipfile.ZipFile(part, "w") as archive:
            archive.writestr("made", json.dumps(made))
        part.replace(path)
        for old in models.glob("step-*"):
            if old != path:
                old.unlink()
        point()


def main():
    if name in ("sdf-train", "ns-train"):
        train()
    elif name == "sdf-process-data":
        out = Path(arg("--output_dir"))
        for folder in ("images", "images_1", "images_2", "images_4", "images_8"):
            shutil.rmtree(out / folder, ignore_errors=True)
            point()
        shutil.copytree(arg("--data"), out / "images")
        shutil.copytree(arg("--data"), out / "images_2")
        put(out / "transforms.json", json.dumps({"frames": [], "data": uuid.uuid4().hex}))
    elif name == "sdf-extract-mesh":
        made = {"from": checkpoint(Path(arg("--load-config")).parent)}
        put(arg("--output-path"), json.dumps(made | {"resolution": arg("--resolution")}))
    elif name == "sdf-texture-mesh":
        out, made = Path(arg("--output-dir")), read(arg("--input-mesh-filename"))
        checkpoint(Path(arg("--load-config")).parent)
        put(out / "mesh.obj", json.dumps(made))
        put(out / "mesh.glb", json.dumps(made | {"textured": uuid.uuid4().hex}))
    elif name == "ns-export":
        out = Path(arg("--output-dir"))
        made = {"from": checkpoint(Path(arg("--load-config")).parent)}
        put(out / "point_cloud.ply", json.dumps(made))
        if args[0] == "poisson":
            put(out / "poisson_mesh.ply", json.dumps(made))
    elif name == "python" and "--output" in args:
        source = Path(args[1])
        put(arg("--output"), source.read_text() if source.is_file() else "{}")


main()
"""
TOOLS = ("sdf-train", "ns-train", "sdf-process-data", "sdf-extract-mesh", "sdf-texture-mesh")
TOOLS += ("ns-export", "python")

SPLIT = "process --mask rembg train --preset object --steps"
NERF = "process --mask rembg train --model nerfacto --max-num-iterations"
FIRST = f"{SPLIT} 200 export"
COMMANDS = {
    "first": FIRST,
    "again": "train --preset object --steps 200",
    "resume": "train --preset object --steps 300 --resume",
    "resume 200": "train --preset object --steps 200 --resume",
    "other name": f"{SPLIT} 200 --name other",
    "train overwrite": f"{SPLIT} 200 --overwrite",
    "other steps": f"{SPLIT} 300 --overwrite",
    "all overwrite": f"--overwrite {SPLIT} 200",
    "export overwrite": "train --skip export --overwrite",
    "export options": "train --preset object --steps 200 export --resolution 512",
    "export options overwrite": "train --skip export --resolution 512 --overwrite",
    "mesh only": "train --skip export --mesh-only",
    "texture only": "train --skip export --texture-only",
    "no clean": "train --skip export --no-clean --overwrite",
    "reprocess": "process --mask rembg --overwrite train --skip export --skip",
    "reprocess, export": "process --mask rembg --overwrite train --skip export --overwrite",
    "undistort": "sfm --undistort --overwrite train --skip export --skip",
    "nerf": f"{NERF} 100 export --method pointcloud",
    "nerf resume": f"{NERF} 200 --resume export --method pointcloud",
    "nerf poisson": f"{NERF} 100 export",
    "nerf overwrite": f"{NERF} 100 --overwrite export --method poisson,pointcloud",
}
# Why a run may end without being killed: each of these tells the user what to do.
REFUSALS = (
    "Move or rename it",
    "holds files you made or changed",
    "train --overwrite",
    "for --resume",
    "is not processed to the end",
    "add process --mask",
    "config.yml not found",
    "needs masked data",
    "mesh.ply not found",
    "of an earlier checkpoint",
    "no checkpoint",
)


class Project(Dataset):
    def __init__(self, root: Path, choose: random.Random) -> None:
        super().__init__(root)
        self.root, self.choose = root, choose
        self.source = root / "bin"
        for tool in TOOLS:
            (self.source / tool).write_text(f"#!{sys.executable} -IS\n{TOOL}", encoding="utf-8")
            (self.source / tool).chmod(0o755)
        (self.source / "rembg").write_text(REMBG, encoding="utf-8")
        python = self.source / "python3"  # undistort.py keeps the frames readable
        text = python.read_text(encoding="utf-8")
        python.write_text(text.replace('echo "bicubic" > "$5/$(basename "$f")"', 'cp "$f" "$5/"'))
        self.photos = [p.read_bytes() for p in (self.path / "images").iterdir()]
        self.mine: dict[Path, bytes] = {}
        self.loose = choose.random() < 0.3
        if self.loose:
            for photo in (self.path / "images").iterdir():
                photo.rename(self.path / photo.name)
            (self.path / "images").rmdir()

    def files(self) -> list[Path]:
        return [p for p in self.path.rglob("*") if p.is_file()]

    def call(self, command: str, kill: tuple[str, float, int] | None = None) -> tuple[int, str]:
        for name in ("count", "mismatch"):
            (self.root / name).unlink(missing_ok=True)
        (self.root / "count").write_text("0")
        env = os.environ | self.env | {"STUB_COUNT": str(self.root / "count")}
        env |= {"MINI_MESH_LOCAL_PREFIX": "/nonexistent", "MINI_MESH_VENV_BIN": "/nonexistent"}
        if kill and kill[0] == "call":
            env |= {"KILL_AT": str(int(kill[1])), "KILL_SIGNAL": str(kill[2])}
        run = subprocess.Popen(
            ["bash", str(REPO / "scripts" / "run.sh"), str(self.path), *command.split()],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
        try:
            output = run.communicate(timeout=kill[1] if kill and kill[0] == "time" else 60)[0]
        except subprocess.TimeoutExpired:
            assert kill and kill[0] == "time", f"{command} hangs"
            os.killpg(run.pid, kill[2])
            output = run.communicate(timeout=60)[0]
        return run.returncode, output

    def edit(self) -> str:
        """The user adds a file, or changes one."""
        content = f"mine {self.choose.random()}".encode()
        runs = sorted(self.path.glob("train/*/*/run"))
        new = [self.path / "images_2" / "own.jpg", self.path / "images_unrepaired" / "own.jpg"]
        new = [p for p in new if not p.parent.exists()] + [self.path / "masks.txt"]
        new += [run / name for run in runs for name in ("mesh_edited.glb", "notes/a.txt")]
        there = [run / name for run in runs for name in ("mesh.ply", "mesh.glb", "mesh.clean.glb")]
        there += [self.path / "masks" / "0.png"]
        path = self.choose.choice(new + [p for p in there if p.is_file()] * 2)
        path.parent.mkdir(exist_ok=True)
        now = path.read_bytes() if path.exists() else b""
        self.mine = {p: c for p, c in self.mine.items() if c != now}
        path.write_bytes(content)
        self.mine[path] = content
        return str(path.relative_to(self.path))

    def tidy(self) -> None:
        """As the refusal says, the user moves the files of their own away."""
        wanted = set(self.mine.values())
        for path in self.files():
            if "elsewhere" not in path.parts and path.read_bytes() in wanted:
                target = self.path / "elsewhere" / str(len(list(self.path.glob("elsewhere/*"))))
                target.parent.mkdir(exist_ok=True)
                path.rename(target)
                if not any(path.parent.iterdir()):
                    path.parent.rmdir()

    def forget_records(self) -> None:
        """As v0.9.0 left it."""
        if (self.path / "sparse").exists():
            (self.path / "database.db").touch()  # COLMAP's, which the stubs do not write
        if (self.path / "images_orig").exists() and not (self.path / "transforms.json").exists():
            shutil.rmtree(self.path / "images", ignore_errors=True)  # came with transforms.json
        for name in ("mini_mesh_*", "final_mesh.txt", "previous_export"):
            for path in list(self.path.rglob(name)):
                shutil.rmtree(path) if path.is_dir() else path.unlink()

    def usable(self) -> dict[Path, tuple[int, int, int]]:
        """Of each training: whether one is there, whether a finished one is, the models."""
        found = {}
        for folder in self.path.glob("train/*/*"):
            made = [read_checkpoint(p) for p in folder.rglob("step-*.ckpt")]
            made = [m for m in made if m]
            models = [p for p in folder.rglob("*") if p.name in ("mesh.glb", "poisson_mesh.ply")]
            whole = [p for p in models if lineage(p)]
            done = [m for m in made if m["step"] >= m["steps"] - 1]
            found[folder] = (bool(made), bool(done), bool(whole))
        return found


def read_checkpoint(path: Path) -> dict:
    if not zipfile.is_zipfile(path):
        return {}
    with zipfile.ZipFile(path) as archive:
        return json.loads(archive.read("made"))


def lineage(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except ValueError:
        return {}


def check_model(project: Project, command: str, output: str) -> None:
    """The model that OUTPUT names is of the current data, checkpoint and options."""
    for line in output.splitlines():
        if not line.startswith("Model: "):
            continue
        model = Path(line.removeprefix("Model: "))
        made = lineage(model)
        if not made or "edited" in made:
            assert "mine" in model.read_text()
            continue
        newest = read_checkpoint(max(model.parent.glob("*_models/step-*.ckpt")))
        data = json.loads((project.path / "transforms.json").read_text())["data"]
        assert made["from"] == newest
        assert newest["data"] == data
        words = command.split()
        asked = next((words[words.index(w) + 1] for w in ("--steps",) if w in words), "")
        assert not asked or newest["steps"] == int(asked) or "has other settings" in output
        resolution = words[words.index("--resolution") + 1] if "--resolution" in words else ""
        told = "Kept the existing export" in output or "no record of its options" in output
        assert made.get("resolution", "") == resolution or told or "--texture-only" in words


def play(root: Path, seed: int, steps: int) -> None:
    choose = random.Random(seed)
    project = Project(root, choose)
    history: list[str] = []

    def step(name: str, command: str, kill: tuple[str, float, int] | None = None) -> None:
        if " export" not in command:
            command += " export"
        if "export --skip" not in command:
            command += " --no-sheet" if steps > 1 else " --no-sheet --no-clean --no-web-copy"
        history.append(f"{name}: {command}, killed {kill}")
        before = project.usable()
        status, output = project.call(command, kill)
        story = "\n".join([f"seed {seed}", *history, output])
        try:
            assert not (root / "mismatch").exists(), "a tool read other data than the training's"
            contents = {p.read_bytes() for p in project.files()}
            assert contents.issuperset(project.photos), "a photo is gone"
            lost = [str(p) for p, content in project.mine.items() if content not in contents]
            assert not lost, f"lost {lost}"
            after = project.usable()
            for folder, (some, done, model) in before.items():
                now = after.get(folder, (False, False, False))
                assert now[0] or not some, f"no training is left in {folder}"
                assert now[1] or not done or "--resume" in command, f"no finished one in {folder}"
                assert now[2] or not model or now[1], f"no model in {folder}"
            if status == 0:
                check_model(project, command, output)
            elif not kill:
                assert name != "last", "nothing gets the project going again"
                assert any(reason in output for reason in REFUSALS), "failed"
            assert 'run_record.py", line' not in output or "KeyboardInterrupt" in output
        except AssertionError as error:
            raise AssertionError(f"{error}\n{story}") from error
        if status and not kill and ("Move or rename" in output or "holds files you" in output):
            project.tidy()

    step("first", COMMANDS["first"], None if choose.random() < 0.7 else pick_kill(choose))
    if choose.random() < 0.2 and not project.loose:  # v0.9.0 took no folder of loose photos
        project.forget_records()
        history.append("records of v0.9.0")
    for _ in range(steps):
        if choose.random() < 0.4:
            history.append(f"the user writes {project.edit()}")
        name = choose.choice(list(COMMANDS))
        kill = pick_kill(choose) if choose.random() < 0.5 else None
        step(name, COMMANDS[name], kill)
        if kill and choose.random() < 0.5:
            step(f"{name} again", COMMANDS[name])
    project.tidy()
    step("last", COMMANDS["all overwrite"])


def pick_kill(choose: random.Random) -> tuple[str, float, int]:
    how = choose.choice([signal.SIGINT, signal.SIGKILL, signal.SIGTERM])
    if os.environ.get("SEQUENCES") and choose.random() < 0.6:
        return "time", choose.uniform(0.1, 3), how
    return "call", choose.randint(1, 25), how


def test_no_sequence_loses_a_file_or_shows_an_old_model(tmp_path: Path) -> None:
    seeds = range(int(os.environ.get("SEQUENCES", "4")))
    steps = 8 if "SEQUENCES" in os.environ else 1

    def failure(seed: int) -> str:
        root = tmp_path / str(seed)
        root.mkdir()
        try:
            play(root, seed, steps)
        except AssertionError as error:
            return str(error)
        shutil.rmtree(root)
        return ""

    with ThreadPoolExecutor(max_workers=min(14, os.cpu_count() or 1)) as pool:
        failures = [story for story in pool.map(failure, seeds) if story]

    assert not failures, f"{len(failures)} of {len(seeds)} failed\n" + "\n\n".join(failures)


@pytest.mark.parametrize("stop", [signal.SIGINT, signal.SIGTERM])
@pytest.mark.parametrize("target", ["all", "run.sh"])
@pytest.mark.parametrize("app", [False, True])
def test_a_stopped_run_says_so_and_never_success(
    tmp_path: Path, stop: signal.Signals, target: str, app: bool
) -> None:
    """A real signal: to every process of the run, or to run.sh alone while its tool goes on and
    ends well."""
    project = Project(tmp_path, random.Random(0))
    ready, subject = tmp_path / "ready", tmp_path / "subject"
    trainer = project.source / "sdf-train"
    trainer.rename(project.source / "trainer")
    for name, body in (
        ("sdf-train", f'touch "{ready}"\nsleep 1\nexec "{project.source / "trainer"}" "$@"\n'),
        ("mail", f'echo "$2" >"{subject}"\n'),
    ):
        (project.source / name).write_text(f"#!/usr/bin/env bash\n{body}", encoding="utf-8")
        (project.source / name).chmod(0o755)
    env = os.environ | project.env | {"STUB_COUNT": str(tmp_path / "count")}
    env |= {"MINI_MESH_LOCAL_PREFIX": "/nonexistent", "MINI_MESH_VENV_BIN": "/nonexistent"}
    if app:
        env["MINI_MESH_ATTEMPT_DIR"] = str(tmp_path / "attempt")
    (tmp_path / "count").write_text("0")
    command = f"--mail me@example.org {SPLIT} 200 --name scan export --skip".split()
    log = tmp_path / "log.txt"
    with log.open("w") as out:
        run = subprocess.Popen(
            ["bash", str(REPO / "scripts" / "run.sh"), str(project.path), *command],
            env=env,
            stdout=out,
            stderr=out,
            start_new_session=True,
        )
        deadline = time.monotonic() + 60
        while not ready.exists() and run.poll() is None and time.monotonic() < deadline:
            time.sleep(0.02)
        assert ready.exists(), log.read_text()
        (os.killpg if target == "all" else os.kill)(run.pid, stop)
        run.wait(timeout=60)
    while not subject.exists() and time.monotonic() < deadline:
        time.sleep(0.02)

    output = log.read_text()
    assert run.returncode == 128 + stop, output
    assert "SUCCESS" not in output
    assert f"STOPPED by {stop.name}" in output
    assert f"STOPPED by {stop.name}" in subject.read_text()


if __name__ == "__main__":
    # One sequence without pytest: python -m tests.test_sequences FOLDER SEED STEPS
    play(Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]))
