"""mini-mesh deletes only what it made, keeps what is usable until it is replaced, and knows what
each result was made from. Stub tools."""

import json
import random
import zipfile
from pathlib import Path

import pytest
from mini_mesh_viewer import registry

from tests.test_rerun import REPO, Dataset
from tests.test_scripts_cli import TestBatchScript as BatchScript
from tests.test_scripts_cli import _run_script

TRAIN = "process --mask rembg train --preset object --steps 200"
EXPORT = "export --no-clean --no-sheet --no-web-copy"


def checkpoints(run: Path) -> list[str]:
    return sorted(path.name for path in run.rglob("step-*.ckpt"))


@pytest.mark.parametrize("name", ["images_distorted", "camera_check.jpg"])
def test_a_photo_folder_keeps_what_mini_mesh_did_not_make(tmp_path: Path, name: str) -> None:
    data = Dataset(tmp_path)
    for photo in (data.path / "images").iterdir():
        photo.rename(data.path / photo.name)
    (data.path / "images").rmdir()
    theirs = data.path / name
    if name.endswith(".jpg"):
        theirs.write_text("mine")
    else:
        theirs.mkdir()
        (theirs / "original.jpg").write_text("mine")

    status, output, calls = data.run("process --mask rembg train --skip export --skip")

    assert status == 1, output
    assert name in output
    assert "colmap" not in calls and theirs.exists()
    assert name.endswith(".jpg") or (theirs / "original.jpg").read_text() == "mine"


def test_a_half_written_checkpoint_does_not_replace_the_set_aside_one(tmp_path: Path) -> None:
    data = Dataset(tmp_path)
    data.done(f"{TRAIN} export --skip")
    models = data.run_dir() / "sdfstudio_models"
    (models / "step-000000199.ckpt").rename(models / "step-000000099.ckpt")  # cut off
    data.env["STUB_FAIL"] = "in_checkpoint"

    data.run(f"{TRAIN} export --skip")

    assert checkpoints(data.run_dir()) == ["step-000000099.ckpt"]


def test_resume_refuses_data_that_was_processed_again(tmp_path: Path) -> None:
    data = Dataset(tmp_path)
    data.done(f"{TRAIN} --name a export --skip")
    data.done("process --mask rembg --overwrite train --preset object --name b export --skip")

    status, output, calls = data.run(
        "train --preset object --steps 300 --name a --resume export --skip"
    )

    assert status == 1, output
    assert "--overwrite" in output and "sdf-train" not in calls


def test_a_resume_with_no_step_left_changes_nothing(tmp_path: Path) -> None:
    data = Dataset(tmp_path)
    data.done(f"{TRAIN} export --skip")
    files = [data.run_dir() / name for name in ("config.yml", "mini_mesh_run.json")]
    before = [path.read_text() for path in files]

    calls = data.done("train --preset preview --steps 100 --resume export --skip")

    assert "sdf-train" not in calls
    assert [path.read_text() for path in files] == before


def test_a_mesh_only_export_after_a_resume_retires_the_old_texture(tmp_path: Path) -> None:
    data = Dataset(tmp_path)
    data.done(f"{TRAIN} {EXPORT}")
    final = data.run_dir() / "final_mesh.txt"
    assert final.read_text().strip() == "mesh.glb"

    status, output, _ = data.run(f"train --preset object --steps 300 --resume {EXPORT} --mesh-only")

    assert status == 0, output
    assert "Model: " in output and output.rsplit("Model: ", 1)[1].split()[0].endswith("mesh.ply")
    assert not final.exists() and not (data.run_dir() / "mesh.glb").exists()
    assert "sdf-texture-mesh" in data.done(EXPORT)


def test_redone_processing_keeps_the_repair_choices(tmp_path: Path) -> None:
    data = Dataset(tmp_path)
    data.done(
        "process --mask rembg --camera-repair off --mask-repair off train --skip export --skip"
    )

    calls = data.done("sfm --overwrite train --skip export --skip")

    checked = next(line for line in calls.splitlines() if "camera_check.py" in line)
    assert "--repair off --mask-repair off" in checked


def test_the_nerf_preset_turns_the_camera_optimizer_off(tmp_path: Path) -> None:
    calls = Dataset(tmp_path).done("train --preset nerf export --skip")

    assert "--pipeline.model.camera-optimizer.mode off" in calls


def test_batch_refuses_the_photos_of_another_source(tmp_path: Path) -> None:
    repo = BatchScript._make_batch_repo(tmp_path, REPO, tmp_path / "batch.log")
    for source in ("a", "b"):
        (tmp_path / source / "rider").mkdir(parents=True)
        (tmp_path / source / "rider" / "1.jpg").write_text(source)

    def batch(source: str) -> int:
        args = ["--runner", "local", "--work-root", str(tmp_path / "work")]
        args += [str(tmp_path / source / "rider"), "--", "train"]
        return _run_script(repo, "scripts/batch.sh", args).returncode

    assert batch("a") == 0
    assert batch("a") == 0
    assert batch("b") != 0


@pytest.mark.parametrize("folder", ["run.previous", "run/previous_training"])
def test_the_app_checks_what_recovery_can_promote(tmp_path: Path, folder: str) -> None:
    files = tmp_path / "train" / "a" / "neus-grid" / folder
    (files / "sdfstudio_models").mkdir(parents=True)
    (files / "config.yml").write_text("x")
    (files / "sdfstudio_models" / "step-000000001.ckpt").write_text("x")

    found = registry.training_files(tmp_path, "train/a/neus-grid/run")

    assert len(found) == 2


# What a user may type next, and where a run may be stopped.
COMMANDS = {
    "reprocess": "process --mask rembg --overwrite train --skip export --skip",
    "resume": f"train --preset object --steps 300 --resume {EXPORT}",
    "again": f"train --preset object --steps 200 {EXPORT}",
    "other name": f"train --preset object --steps 200 --name other {EXPORT}",
    "overwrite": f"train --preset object --steps 200 --overwrite {EXPORT}",
    "mesh only": f"train --skip {EXPORT} --mesh-only",
}
STOPS = [None, None, "before_config", "after_config", "in_checkpoint", "extracting"]


def complete(run: Path) -> list[Path]:
    """The complete checkpoints of RUN, the set aside ones included."""
    folders = (run, run.with_name("run.previous"))
    return [p for folder in folders for p in folder.rglob("step-*.ckpt") if zipfile.is_zipfile(p)]


@pytest.mark.parametrize("seed", range(2))  # more take longer than a fast test may
def test_no_sequence_of_runs_loses_a_training_or_shows_a_stale_model(
    tmp_path: Path, seed: int
) -> None:
    data = Dataset(tmp_path)
    data.done(f"{TRAIN} {EXPORT}")
    choose = random.Random(seed)
    runs = [data.run_dir(), data.run_dir(name="other")]
    trained: set[Path] = set()
    for _ in range(3):
        command, stop = choose.choice(list(COMMANDS)), choose.choice(STOPS)
        trained |= {run for run in runs if complete(run)}
        data.env["STUB_FAIL"] = stop or ""
        status, output, calls = data.run(COMMANDS[command])
        step = f"{command}, stopped {stop}: {output}"

        assert all(complete(run) for run in trained), step
        for line in output.splitlines():
            if status == 0 and line.startswith("Model: "):
                model = Path(line.removeprefix("Model: "))
                newest = max(p.stat().st_mtime_ns for p in complete(model.parent))
                assert model.stat().st_mtime_ns >= newest, step
        if status == 0 and ("--load-dir" in calls or "sdf-extract-mesh" in calls):
            run = runs[command == "other name"]
            record = json.loads((run / "mini_mesh_run.json").read_text())
            processed = json.loads((data.path / "mini_mesh_process.json").read_text())
            assert record["data"] == processed["id"], step
    # Whatever happened, training anew gets there.
    data.env["STUB_FAIL"] = ""
    data.done(COMMANDS["overwrite"])
