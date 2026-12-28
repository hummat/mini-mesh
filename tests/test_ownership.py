"""mini-mesh deletes only what it made, keeps what is usable until it is replaced, and knows what
each result was made from. Stub tools."""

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


def test_the_users_own_scaled_photos_stop_the_first_processing(tmp_path: Path) -> None:
    data = Dataset(tmp_path)
    theirs = data.path / "images_2" / "own.jpg"
    theirs.parent.mkdir()
    theirs.write_text("mine")

    status, output, _ = data.run("train --skip export --skip")

    assert theirs.read_text() == "mine"
    assert status == 1 and "images_2" in output


def test_a_mesh_the_user_saved_beside_the_exports_stays(tmp_path: Path) -> None:
    data = Dataset(tmp_path)
    data.done(f"{TRAIN} {EXPORT}")
    theirs = data.run_dir() / "mesh_edited.glb"
    theirs.write_text("mine")

    data.done(f"{EXPORT} --overwrite")
    data.done(f"{EXPORT} --overwrite")
    data.done(f"train --preset object --steps 200 --overwrite {EXPORT}")

    assert theirs.read_text() == "mine"


def test_an_export_that_the_user_changed_is_used_but_not_replaced(tmp_path: Path) -> None:
    data = Dataset(tmp_path)
    data.done(f"{TRAIN} {EXPORT}")
    mesh = data.run_dir() / "mesh.ply"
    mesh.write_text("sculpted")

    assert "sdf-texture-mesh" in data.done(f"{EXPORT} --texture-only")
    status, output, _ = data.run(f"{EXPORT} --overwrite")

    assert status == 1 and "mesh.ply" in output
    assert mesh.read_text() == "sculpted"


def test_an_export_never_reads_data_that_was_processed_after_the_training(tmp_path: Path) -> None:
    data = Dataset(tmp_path)
    data.done(f"{TRAIN} {EXPORT}")
    again = "process --mask rembg --overwrite train --skip"

    status, output, calls = data.run(f"{again} {EXPORT} --overwrite")
    assert status == 1 and "train --overwrite" in output
    assert "sdf-process-data" not in calls and "sdf-extract-mesh" not in calls

    data.done(f"{again} export --skip")
    result = _run_script(REPO, "scripts/export.sh", [str(data.run_dir()), "--overwrite"], data.env)
    assert result.returncode == 1 and "processed again" in result.stderr


def test_a_stopped_texture_bake_is_made_again(tmp_path: Path) -> None:
    data = Dataset(tmp_path)
    data.env["STUB_FAIL"] = "baking"
    status, output, _ = data.run(f"{TRAIN} {EXPORT}")
    assert status == 1, output

    data.env["STUB_FAIL"] = ""
    calls = data.done(EXPORT)

    assert "sdf-texture-mesh" in calls and "sdf-extract-mesh" not in calls
    assert (data.run_dir() / "mesh.glb").is_file()

    data.env["STUB_FAIL"] = "baking"
    for _ in range(2):
        data.run(f"{EXPORT} --overwrite")
    assert (data.run_dir() / "previous_export" / "mesh.glb").is_file()  # until the next is complete


def test_photos_of_a_loose_folder_are_undistorted_again(tmp_path: Path) -> None:
    data = Dataset(tmp_path)
    for photo in (data.path / "images").iterdir():
        photo.rename(data.path / photo.name)
    (data.path / "images").rmdir()
    command = "sfm --undistort train --skip export --skip"
    data.done(command)

    calls = data.done(f"--overwrite {command}")

    assert "image_undistorter" in calls
    assert (data.path / "images_distorted" / "0.jpg").samefile(data.path / "0.jpg")


def test_a_first_training_that_failed_does_not_block_the_next(tmp_path: Path) -> None:
    data = Dataset(tmp_path)
    data.env["STUB_FAIL"] = "before_config"
    assert data.run(f"{TRAIN} export --skip")[0] == 1
    assert data.run(f"{TRAIN} --overwrite export --skip")[0] == 1

    data.env["STUB_FAIL"] = ""
    data.done(f"{TRAIN} --overwrite export --skip")


def test_each_export_knows_the_checkpoint_it_was_made_from(tmp_path: Path) -> None:
    data = Dataset(tmp_path)
    train = "train --model nerfacto --max-num-iterations"
    data.done(f"{train} 100 export --no-clean")

    calls = data.done(f"{train} 200 --resume export --method pointcloud")
    assert "ns-export pointcloud" in calls

    assert "ns-export poisson" in data.done("train --model nerfacto export")
    assert "ns-export" not in data.done("train --model nerfacto export")


def test_a_project_of_v0_9_0_goes_on_without_questions(tmp_path: Path) -> None:
    data = Dataset(tmp_path)
    data.done(f"{TRAIN} {EXPORT}")
    names = ("mini_mesh_*", "final_mesh.txt", ".mini-mesh", "previous_export")
    for path in [path for name in names for path in data.path.rglob(name)]:
        path.unlink()
    (data.run_dir() / "mesh.glb").write_text("of v0.9.0")

    calls = data.done(f"train --preset object {EXPORT}")
    assert not [tool for tool in ("colmap", "sdf-") if tool in calls]
    data.done(f"{EXPORT} --overwrite")
    data.done(f"process --mask rembg {TRAIN.removeprefix('process --mask rembg')} {EXPORT}")
    data.done(f"--overwrite {TRAIN} {EXPORT}")

    kept = data.path / "train" / "scan" / "neus-grid" / "run" / "mini_mesh_kept" / "mesh.glb"
    assert kept.read_text() == "of v0.9.0"


def test_frames_of_a_stopped_extraction_are_extracted_again(tmp_path: Path) -> None:
    data = Dataset(tmp_path)
    for photo in (data.path / "images").iterdir():
        photo.unlink()
    (data.path / "images").rmdir()
    ffmpeg = tmp_path / "bin" / "ffmpeg"
    ffmpeg.write_text(
        '#!/usr/bin/env bash\n[ "$1" = -i ] || exit 0\nfor last; do :; done\n'
        'echo 1 >"${last%/*}/0001.jpg"\n[ -z "$STUB_FAIL" ] || exit 1\n'
        'echo 2 >"${last%/*}/0002.jpg"\n'
    )
    ffmpeg.chmod(0o755)
    data.path = data.path / "clip.mp4"
    data.path.write_text("video")
    command = "video --uniform --no-hdr sfm --skip process --skip train --skip export --skip"
    data.env["STUB_FAIL"] = "extracting"
    assert data.run(command)[0] == 1

    data.env["STUB_FAIL"] = ""
    data.done(command)

    assert len(list((data.path.parent / "images").iterdir())) == 2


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


def test_a_batch_that_was_killed_while_it_copied_does_not_mix_photos(tmp_path: Path) -> None:
    repo = BatchScript._make_batch_repo(tmp_path, REPO, tmp_path / "batch.log")
    source, work = tmp_path / "rider", tmp_path / "work"
    (work / "rider" / ".images.part").mkdir(parents=True)
    (work / "rider" / ".images.part" / "old.jpg").write_text("old")
    source.mkdir()
    (source / "1.jpg").write_text("new")

    args = ["--runner", "local", "--work-root", str(work), str(source), "--", "train"]

    assert _run_script(repo, "scripts/batch.sh", args).returncode == 0
    assert [p.name for p in (work / "rider" / "images").iterdir()] == ["1.jpg"]


@pytest.mark.parametrize("folder", ["run.previous", "run/previous_training"])
def test_the_app_checks_what_recovery_can_promote(tmp_path: Path, folder: str) -> None:
    files = tmp_path / "train" / "a" / "neus-grid" / folder
    (files / "sdfstudio_models").mkdir(parents=True)
    (files / "config.yml").write_text("x")
    (files / "sdfstudio_models" / "step-000000001.ckpt").write_text("x")

    found = registry.training_files(tmp_path, "train/a/neus-grid/run")

    assert len(found) == 2


def test_a_mesh_saved_beside_the_run_is_no_sign_that_a_new_training_finished(
    tmp_path: Path,
) -> None:
    data = Dataset(tmp_path)
    data.done(f"{TRAIN} export --skip")
    (data.run_dir() / "mesh_edited.glb").write_text("mine")
    data.env["STUB_FAIL"] = "after_config"

    data.run(f"{TRAIN} --overwrite export --skip")

    assert checkpoints(data.run_dir()) == ["step-000000199.ckpt"]
    assert (data.run_dir() / "mesh_edited.glb").read_text() == "mine"


def test_the_texture_of_an_earlier_checkpoint_is_not_made(tmp_path: Path) -> None:
    data = Dataset(tmp_path)
    data.done(f"{TRAIN} {EXPORT}")
    data.done("train --preset object --steps 300 --resume export --skip")

    status, output, calls = data.run(f"{EXPORT} --texture-only")

    assert status == 1 and "of an earlier checkpoint" in output
    assert "sdf-texture-mesh" not in calls
