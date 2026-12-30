"""What scripts/run.sh does when it is run again on a dataset, with stub tools."""

import json
import os
import shutil
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pytest
from PIL import Image

from tests.test_scripts_cli import TestRunScript as RunScript
from tests.test_scripts_cli import _run_script

pytestmark = pytest.mark.slow

REPO = Path(__file__).resolve().parents[1]
BASE = "process --mask rembg train --preset object --steps 200 export --skip"

# Trainers that leave a finished run behind: config.yml and the checkpoint of the last step, a zip
# archive as torch.save writes it. STUB_FAIL stops them before the config, after it, or while the
# checkpoint is half written. STUB_STATES says for each training of the command whether its surface
# is "fog" or "soft" at the step where the fork may stop it.
TRAINER = r"""#!/usr/bin/env bash
echo "$0 $*" >>"$STUB_LOG"
all=" $* " states=(${STUB_STATES:-})
state=${states[$(grep -c "^[^ ]*-train " "$STUB_LOG") - 1]:-}
model=$1 steps=100 method="" load="" warp=""
while [ $# -gt 0 ]; do
  case "$1" in
    --output-dir) out=$2 ;;
    --experiment-name) name=$2 ;;
    --method-name) method=$2 ;;
    --trainer.max-num-iterations|--max-num-iterations) steps=$2 ;;
    --trainer.load-dir|--load-dir) load=$2 ;;
    --pipeline.model.use-calibration-warp) warp=$([ "$2" != True ] || echo true) ;;
  esac
  shift
done
[ "${STUB_FAIL:-}" != before_config ] || exit 1
# The trainers name the folder after the method: the -big variants are called like the small.
[ -n "$method" ] || method=${model%-big}
run=$out/$name/$method/run
models=$run/$([[ $0 == *ns-train ]] && echo nerfstudio_models || echo sdfstudio_models)
mkdir -p "$models"
{
  echo "max_num_iterations: $steps"
  [ -z "$warp" ] || echo "    use_calibration_warp: true"
  [[ $all != *"hull-init True "* ]] || echo "    hull_init: true"
} >"$run/config.yml"
[ "${STUB_FAIL:-}" != after_config ] || exit 1
[[ $state != fog || $all != *"stop-on-fog True "* ]] || exit 86
if [ -n "$state" ] && [[ $all == *"stop-on-soft True "* ]]; then
  printf 'PK\5\6\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0' >"$models/step-000000050.ckpt"
  exit 87
fi
last=$models/$(printf 'step-%09d.ckpt' $((steps - 1)))
if [ "${STUB_FAIL:-}" = in_checkpoint ]; then
  printf 'PK half' >"$last"
  exit 1
fi
# Nothing left to train.
[ -z "$load" ] || [ ! -f "$last" ] || exit 0
rm -f "$models"/* # all of it, as sdfstudio does
printf 'PK\5\6\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0' >"$last"
"""

# Like rembg, turns a photo by its EXIF orientation before masking the middle of it.
REMBG = """#!/usr/bin/env python3
import sys
from pathlib import Path
from PIL import Image, ImageOps

source, target = map(Path, sys.argv[-2:])
target.mkdir(exist_ok=True)
for photo in source.glob("*.jpg"):
    with Image.open(photo) as image:
        image = ImageOps.exif_transpose(image).convert("RGBA")
    alpha = Image.new("L", image.size)
    alpha.paste(255, (4, 4, image.width - 4, image.height - 4))
    image.putalpha(alpha)
    image.save(target / f"{photo.stem}.png")
"""

# Like the fork's converter: it deletes the folders of the scaled photos before it fills images/.
PROCESS = """#!/usr/bin/env python3
import json
import os
import shutil
import sys
from pathlib import Path

args = sys.argv
with open(os.environ["STUB_LOG"], "a") as log:
    print(*args, file=log)
data, out = (Path(args[args.index(name) + 1]) for name in ("--data", "--output_dir"))
for name in ("images", "images_1", "images_2", "images_4", "images_8"):
    shutil.rmtree(out / name, ignore_errors=True)
shutil.copytree(data, out / "images")
frames = [{}] * int(os.environ.get("STUB_FRAMES", 0))
(out / "transforms.json").write_text(json.dumps({"frames": frames}))
"""

TOOLS = {
    "sdf-process-data": PROCESS,
    "ns-export": """#!/usr/bin/env bash
echo "$0 $*" >>"$STUB_LOG"
method=$1
while [ "$1" != --output-dir ]; do shift; done
echo points >"$2/point_cloud.ply"
[ "$method" != poisson ] || echo mesh >"$2/poisson_mesh.ply"
""",
    "sdf-train": TRAINER,
    "ns-train": TRAINER,
    "rembg": REMBG,
    "nvidia-smi": "#!/usr/bin/env bash\necho 20000\n",
    "sdf-extract-mesh": """#!/usr/bin/env bash
echo "$0 $*" >>"$STUB_LOG"
while [ $# -gt 0 ]; do
  [ "$1" != --output-path ] || {
    echo ply >"$2"
    [ "${STUB_FAIL:-}" != extracting ] || exit 1
  }
  shift
done
""",
    "sdf-texture-mesh": """#!/usr/bin/env bash
echo "$0 $*" >>"$STUB_LOG"
while [ $# -gt 0 ]; do
  [ "$1" != --output-dir ] || {
    echo obj >"$2/mesh.obj"
    [ "${STUB_FAIL:-}" != baking ] || exit 1
    echo glb >"$2/mesh.glb"
  }
  shift
done
""",
}


class Dataset:
    def __init__(self, root: Path, size: tuple[int, int] = (16, 16)) -> None:
        self.path = root / "scan"
        self.log = root / "calls.log"
        bin_dir = root / "bin"
        RunScript()._make_pipeline_stubs(bin_dir, self.log)
        for name, body in TOOLS.items():
            (bin_dir / name).write_text(body, encoding="utf-8")
            (bin_dir / name).chmod(0o755)
        # The stub dataset has no frames to bound or check.
        python = bin_dir / "python3"
        text = python.read_text(encoding="utf-8").replace(
            "#!/usr/bin/env bash\n",
            "#!/usr/bin/env bash\n"
            "[[ $1 != *object_bound.py && $1 != *camera_check.py && $1 != *prep_viewer.py"
            ' && "$*" != *mini_mesh_viewer* ]] || exit 0\n',
        )
        logged = '|| { echo "python3 $*" >>"$STUB_LOG"; exit 0; }\n'
        python.write_text(text.replace("|| exit 0\n", logged), encoding="utf-8")
        self.env = {
            "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
            "STUB_LOG": str(self.log),
        }
        (self.path / "images").mkdir(parents=True)
        for index in range(3):
            Image.new("RGB", size, (90, 40, index)).save(self.path / "images" / f"{index}.jpg")

    def run(self, command: str) -> tuple[int, str, str]:
        """Exit status, output and the tools called by `run.sh DATASET COMMAND`."""
        self.log.write_text("", encoding="utf-8")
        result = _run_script(REPO, "scripts/run.sh", [str(self.path), *command.split()], self.env)
        return result.returncode, result.stdout + result.stderr, self.log.read_text("utf-8")

    def done(self, command: str) -> str:
        status, output, calls = self.run(command)
        assert status == 0, output
        return calls

    def run_dir(self, model: str = "neus-grid", name: str = "scan") -> Path:
        return self.path / "train" / name / model / "run"


# The tools that postprocess a mesh. STUB_REFUSE names those that write nothing, with their status.
MESH_TOOL = """#!/usr/bin/env python3
import os
import sys
from pathlib import Path

args, tool = sys.argv[2:], Path(sys.argv[1]).name
refusals = dict(r.split("=") for r in os.environ.get("STUB_REFUSE", "").split())
if tool in refusals:
    sys.exit(int(refusals[tool]))
if tool == "matte.py":
    for mesh in (Path(a) for a in args if a != "--off"):
        before = mesh.stat()
        mesh.write_text(mesh.read_text().replace(" matt", "").replace("\\n", " matt\\n"))
        os.utime(mesh, ns=(before.st_atime_ns, before.st_mtime_ns))
elif tool == "lod.py":
    mesh = Path(args[0])
    mesh.with_suffix(f".lod{args[1]}.glb").write_text(mesh.read_text())
elif "--output" in args:
    source = next((Path(a) for a in args if a.endswith(".glb")), None)
    Path(args[args.index("--output") + 1]).write_text(source.read_text() if source else "{}")
elif "--maps" in args:
    maps = Path(args[args.index("--maps") + 1])
    maps.mkdir()
    (maps / "0.png").write_text("albedo")
"""

# As the fork's mono_priors.py and dense_points.py: a folder beside the data, named in
# transforms.json, which is replaced.
PRIOR_TOOL = """#!/usr/bin/env python3
import json
import os
import shutil
import sys
from pathlib import Path

if os.environ.get("STUB_REFUSE") == "priors=1":
    sys.exit("stub priors refuses")
data = next(Path(a) for a in sys.argv[2:] if Path(a, "transforms.json").is_file())
model = sys.argv[sys.argv.index("--model") + 1] if "--model" in sys.argv else ""
folders = [f"normals-{model}"] if model else ["dense-points-roma"]
folders += ["normals-metric3d"] if model == "moge3" else []
for folder in folders:
    if not model:
        shutil.rmtree(data / folder, ignore_errors=True)
    (data / folder).mkdir(exist_ok=True)
    if not (data / folder / "0.npz").exists():
        (data / folder / "0.npz").write_text("prior")
meta = json.loads((data / "transforms.json").read_text())
part = data / "transforms.json.tmp"
part.write_text(json.dumps(meta | {"prior": folders}))
part.replace(data / "transforms.json")
"""


def add_mesh_tools(data: Dataset) -> None:
    tool = data.log.with_name("bin") / "python"
    tool.write_text(MESH_TOOL, encoding="utf-8")
    tool.chmod(0o755)


def add_fork(data: Dataset) -> None:
    root = data.log.with_name("fork")
    scripts = root / "scripts" / "datasets"
    components = root / "sdfstudio" / "model_components"
    for folder in (components, scripts, root / "src" / "romav2"):
        folder.mkdir(parents=True)
    for module in (root / "sdfstudio" / "__init__.py", components / "__init__.py"):
        module.touch()
    (components / "lib_ppisp.py").touch()
    (root / "sdfstudio" / "models").mkdir()
    (root / "sdfstudio" / "models" / "neus.py").write_text(
        "SHARPNESS_STEP = 2000\nFOG = 100.0\nWEAK = 200.0\n"
        "stop_on_fog: bool = False\nstop_on_soft: bool = False\n"
    )
    (scripts / "mono_priors.py").touch()
    # Called as `python dense_points.py DATA`; the priors' python gets the script's name first.
    (scripts / "dense_points.py").write_text(
        PRIOR_TOOL.replace("sys.argv[2:]", "sys.argv[1:]"), encoding="utf-8"
    )
    python = root / "python"
    python.write_text(PRIOR_TOOL, encoding="utf-8")
    python.chmod(0o755)
    data.env |= {
        "PYTHONPATH": str(root),
        "MONO_PRIORS_PYTHON": str(python),
        "ROMAV2_ROOT": str(root),
    }


def forget_record(data: Dataset) -> None:
    (data.run_dir() / "mini_mesh_run.json").unlink()


def cut_off_sfm(data: Dataset) -> None:
    (data.path / "sparse" / "points3D.bin").unlink()


def cut_off_processing(data: Dataset) -> None:
    record = data.path / "mini_mesh_process.json"
    record.write_text(json.dumps(json.loads(record.read_text()) | {"done": False}))


def leave_derived_files(data: Dataset) -> None:
    (data.path / "normals-moge3").mkdir()
    (data.path / "images_2").mkdir()
    # As the runs that make them record them.
    with (data.path / "mini_mesh_made.txt").open("a") as record:
        record.write("normals-*\nimages_2\n")


@dataclass
class Rerun:
    """A second command on the dataset that BEFORE made. CALLS and NOT_CALLS name stub tools."""

    command: str
    status: int = 0
    says: str = ""
    calls: tuple[str, ...] = ()
    not_calls: tuple[str, ...] = ()
    before: str = BASE
    prepare: Callable[[Dataset], None] | None = None
    gone: tuple[str, ...] = ()


ALL = ("colmap feature_extractor", "sdf-process-data", "sdf-train", "sdf-extract-mesh")
REMADE = ("colmap feature_extractor", "sdf-process-data")
RERUNS = {
    "same settings": Rerun(BASE, not_calls=ALL),
    "nothing asked": Rerun("export --skip", not_calls=ALL),
    "export only": Rerun("export --mesh-only", calls=("sdf-extract-mesh",), not_calls=ALL[:3]),
    "other preset": Rerun(
        "train --preset object-best export --skip",
        status=1,
        says="preset object, not object-best",
        not_calls=ALL,
    ),
    "other steps": Rerun(
        "train --preset object --steps 300", status=1, says="steps 200, not 300", not_calls=ALL
    ),
    "other train argument": Rerun(
        "train --pipeline.model.fg-mask-loss-mult 0.1",
        status=1,
        says="not trained with --pipeline.model.fg-mask-loss-mult 0.1",
        not_calls=ALL,
    ),
    "another name": Rerun(
        "train --name b --preset object-best export --skip", calls=("sdf-train",)
    ),
    "overwrite": Rerun(
        "train --preset object --steps 300 --overwrite export --skip", calls=("sdf-train",)
    ),
    "unrecorded run": Rerun(BASE, prepare=forget_record, not_calls=ALL),
    "unrecorded run, other steps": Rerun(
        "train --preset object --steps 300",
        prepare=forget_record,
        status=1,
        says="steps 200, not 300",
    ),
    "sfm again over a training": Rerun(
        "sfm --overwrite", status=1, says="train --overwrite", not_calls=ALL
    ),
    "global overwrite": Rerun(
        "--overwrite export --skip",
        prepare=leave_derived_files,
        calls=(*REMADE, "sdf-train"),
        gone=("normals-moge3", "images_2"),
    ),
    "sfm again": Rerun(
        "sfm --overwrite train --skip export --skip",
        before="train --skip export --skip",
        calls=REMADE,
    ),
    "cut-off sfm": Rerun(
        "train --skip export --skip",
        before="train --skip export --skip",
        prepare=cut_off_sfm,
        calls=REMADE,
    ),
    "cut-off processing": Rerun(
        "train --skip export --skip",
        before="train --skip export --skip",
        prepare=cut_off_processing,
        calls=("sdf-process-data",),
        not_calls=("colmap feature_extractor",),
    ),
    "resumed training is exported again": Rerun(
        "train --preset object --steps 300 --resume export --mesh-only",
        before=f"{BASE.removesuffix(' --skip')} --mesh-only",
        calls=("sdf-train", "sdf-extract-mesh"),
    ),
    "a nerfacto variant": Rerun(
        "train --model nerfacto-big export --skip",
        before="train --model nerfacto export --skip",
        calls=("--method-name nerfacto-big",),
    ),
}


@pytest.mark.parametrize("case", RERUNS.values(), ids=RERUNS.keys())
def test_rerun(tmp_path: Path, case: Rerun) -> None:
    data = Dataset(tmp_path)
    data.done(case.before)
    if case.prepare:
        case.prepare(data)

    status, output, calls = data.run(case.command)

    assert status == case.status, output
    assert case.says in output
    for tool in case.calls:
        assert tool in calls, output
    for tool in case.not_calls:
        assert tool not in calls, output
    assert not [name for name in case.gone if (data.path / name).exists()]


def test_masks_of_the_pipeline_are_replaced_and_the_users_are_not(tmp_path: Path) -> None:
    data = Dataset(tmp_path)
    command = "train --preset miniature --skip export --skip"
    data.done(command)
    cut_off_processing(data)
    data.done(command)
    data.done(f"--overwrite {command}")

    mask = data.path / "masks" / "0.png"
    later = (data.path / "masks" / ".mini-mesh").stat().st_mtime + 10
    os.utime(mask, (later, later))  # the user repaired it
    status, output, _ = data.run(f"--overwrite {command}")

    assert status == 1
    assert "process --mask true uses them" in output
    assert mask.exists()


def test_a_folder_of_photos_is_a_project_and_stays_as_it_is(tmp_path: Path) -> None:
    data = Dataset(tmp_path)
    (data.path / "images").rename(data.path / "photos")
    for photo in list((data.path / "photos").iterdir()):
        photo.rename(data.path / photo.name)
    (data.path / "photos").rmdir()
    turned_photo(data.path / "0.jpg", 6)
    original = (data.path / "0.jpg").read_bytes()

    data.done("train --skip export --skip")
    calls = data.done("train --skip export --skip")

    assert "feature_extractor" not in calls
    assert (data.path / "0.jpg").read_bytes() == original
    assert len(list((data.path / "images_orig").iterdir())) == 3
    (data.path / "images_orig").rename(data.path / "elsewhere")
    (data.path / ".mini-mesh-photos").unlink()
    (data.path / "images").mkdir(exist_ok=True)
    status, output, _ = data.run("train --skip export --skip")
    assert status == 1
    assert "holds photos and an images folder" in output


def test_sam3_needs_the_object_named_before_any_stage(tmp_path: Path) -> None:
    status, output, calls = Dataset(tmp_path).run("process --mask sam3")

    assert status == 1
    assert "--mask rembg" in output
    assert "colmap" not in calls


def test_redone_processing_keeps_the_mask_method(tmp_path: Path) -> None:
    data = Dataset(tmp_path)
    data.done("process --mask rembg train --skip export --skip")
    shutil.rmtree(data.path / "masks")
    data.done("sfm --overwrite train --skip export --skip")

    assert (data.path / "masks" / "0.png").is_file()


def turned_photo(path: Path, orientation: int) -> None:
    exif = Image.Exif()
    exif[0x0112] = orientation
    Image.new("RGB", (40, 24), (90, 40, 20)).save(path, exif=exif)


@pytest.mark.parametrize("solved", [False, True], ids=["before SfM", "solved on stored pixels"])
def test_exif_orientation_is_applied_once_for_every_stage(tmp_path: Path, solved: bool) -> None:
    data = Dataset(tmp_path, (40, 24))
    turned_photo(data.path / "images" / "0.jpg", 6)
    turned_photo(data.path / "images" / "1.jpg", 3)
    command = "process --mask rembg train --skip export --skip"
    if solved:
        (data.path / "sparse").mkdir()
        for name in ("cameras", "images", "points3D"):
            (data.path / "sparse" / f"{name}.bin").write_text("model")

    data.done(command)

    with Image.open(data.path / "images_orig" / "0.jpg") as photo:
        assert photo.getexif().get(0x0112, 1) == 1
        assert photo.size == ((40, 24) if solved else (24, 40))
    with Image.open(data.path / "masks" / "0.png") as mask:
        assert mask.size == photo.size
    with Image.open(data.path / "images_exif" / "0.jpg") as original:
        assert original.getexif()[0x0112] == 6
