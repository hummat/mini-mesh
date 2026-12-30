"""mini-mesh deletes only what it made, keeps what is usable until it is replaced, and knows what
each result was made from. Stub tools."""

import json
import subprocess
import sys
from pathlib import Path

import pytest
from mini_mesh_viewer import registry

from tests.test_rerun import REPO, Dataset, add_fork, add_mesh_tools
from tests.test_scripts_cli import TestBatchScript as BatchScript
from tests.test_scripts_cli import _run_script

pytestmark = pytest.mark.slow

TRAIN = "process --mask rembg train --preset object --steps 200"
EXPORT = "export --no-clean --no-sheet --no-web-copy"


def checkpoints(run: Path) -> list[str]:
    return sorted(path.name for path in run.rglob("step-*.ckpt"))


@pytest.mark.parametrize("name", ["images_distorted", "camera_check.jpg", "prep.jpg"])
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


@pytest.mark.parametrize("folder", ["run.previous", "run.previous/previous_training"])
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


@pytest.mark.parametrize("refusal", ["round_base.py=3", "round_base.py=1", "web_copy.py=1"])
def test_a_step_that_makes_nothing_leaves_the_meshes_before_it(
    tmp_path: Path, refusal: str
) -> None:
    data = Dataset(tmp_path)
    add_mesh_tools(data)
    data.env["STUB_REFUSE"] = refusal

    status, output, _ = data.run(f"{TRAIN} export --matte --round-base --no-sheet")

    assert (status == 0) == refusal.endswith("3"), output
    for name in ("mesh.glb", "mesh.clean.glb"):
        assert (data.run_dir() / name).read_text().endswith("matt\n")


@pytest.mark.parametrize(
    "name",
    [
        "previous_training/config.yml",
        "mini_mesh_notes.json",
        "previous_training/sdfstudio_models/step-000000199.ckpt",
        "wandb/notes.txt",
        ".mini-mesh-aside/notes.txt",
        "previous_export/notes.txt",
        "../run_backup/config.yml",
        "../run.next/config.yml",
        "../.run.dropped/config.yml",
    ],
)
def test_a_file_of_the_user_is_not_ours_because_of_its_name(tmp_path: Path, name: str) -> None:
    data = Dataset(tmp_path)
    add_mesh_tools(data)
    train = "train --preset object --steps"
    data.done(f"{TRAIN} {EXPORT}")
    theirs = data.run_dir() / name
    theirs.parent.mkdir(exist_ok=True, parents=True)
    theirs.write_text("mine")

    data.done(f"{EXPORT} --overwrite")
    data.done(f"{train} 300 --resume {EXPORT}")
    data.done(f"{train} 200 --overwrite {EXPORT}")
    data.done(f"process --mask rembg --overwrite {train} 200 --overwrite {EXPORT}")

    assert theirs.read_text() == "mine"
    assert not name.startswith("..") or list(theirs.parent.iterdir()) == [theirs]


@pytest.mark.parametrize(
    "name", ["mesh.glb", "sdfstudio_models/step-000000050.ckpt", "sdfstudio_models/notes.txt"]
)
def test_a_new_training_stops_at_a_file_of_the_user_in_its_way(tmp_path: Path, name: str) -> None:
    data = Dataset(tmp_path)
    data.done(f"{TRAIN} export --skip")
    (data.run_dir() / name).write_text("mine")

    status, output, calls = data.run(f"{TRAIN} --overwrite export --skip")

    assert status == 1 and name in output
    assert "sdf-train" not in calls
    assert (data.run_dir() / name).read_text() == "mine"

    data.done("train --preset object --steps 300 --resume export --skip")
    copies = [data.run_dir() / name, data.run_dir() / "mini_mesh_kept" / name]
    assert "mine" in [path.read_text() for path in copies if path.exists()]


@pytest.mark.parametrize("name", [".undistort", ".mini-mesh-part"])
def test_a_folder_of_the_user_is_no_scratch_space(tmp_path: Path, name: str) -> None:
    data = Dataset(tmp_path)
    for photo in (data.path / "images").iterdir():
        photo.rename(data.path / photo.name)
    (data.path / "images").rmdir()
    (data.path / name).mkdir()
    (data.path / name / "notes.txt").write_text("mine")

    data.run("sfm --undistort train --skip export --skip")

    assert (data.path / name / "notes.txt").read_text() == "mine"


def test_a_resume_the_trainer_refuses_leaves_the_configuration(tmp_path: Path) -> None:
    data = Dataset(tmp_path)
    train = "train --model splatfacto"
    data.done(f"{train} --max-num-iterations 100 export --skip")
    config = data.run_dir("splatfacto") / "config.yml"
    before = config.read_text()
    data.env["STUB_FAIL"] = "after_config"
    warp = "--max-num-iterations 200 --pipeline.model.use-calibration-warp True --resume"
    assert data.run(f"{train} {warp} export --skip")[0] == 1
    assert config.read_text() == before

    data.env["STUB_FAIL"] = ""
    calls = data.done(f"{train} --max-num-iterations 200 --resume export --skip")

    assert "use-calibration-warp True" not in calls


@pytest.mark.parametrize("prior", ["--normal-prior moge3", "--dense-points roma"])
def test_what_the_priors_write_is_no_file_of_the_user(tmp_path: Path, prior: str) -> None:
    data = Dataset(tmp_path)
    add_fork(data)
    data.done(f"{TRAIN} {prior} export --skip")
    assert "prior" in (data.path / "transforms.json").read_text()

    data.done("process --mask rembg --overwrite train --skip export --skip")

    assert "prior" not in (data.path / "transforms.json").read_text()
    assert not list(data.path.glob("normals-*")) and not list(data.path.glob("dense-*"))


def test_a_resume_trains_with_the_options_the_run_has(tmp_path: Path) -> None:
    data = Dataset(tmp_path)
    add_fork(data)
    rays = "--pipeline.datamanager.train-num-rays-per-batch"
    data.done(f"{TRAIN} {rays} 1024 --fixed-light --normal-prior moge3 export --skip")

    calls = data.done("train --preset object --steps 300 --resume export --skip")
    trained = next(line for line in calls.splitlines() if "sdf-train" in line)
    assert f"{rays} 1024" in trained and "mono-normal-loss-mult" in trained
    assert "max-num-iterations 300" in trained and trained.count("use-ppisp True") == 1

    calls = data.done(f"train --preset object --steps 400 {rays}=512 --resume export --skip")
    trained = next(line for line in calls.splitlines() if "sdf-train" in line)
    assert f"{rays}=512" in trained and "1024" not in trained
    recorded = json.loads((data.run_dir() / "mini_mesh_run.json").read_text())
    assert "512" in str(recorded) and "1024" not in str(recorded)


@pytest.mark.parametrize("command", ["aside", "settle-training"])
def test_a_training_that_was_moved_halfway_is_whole_again(tmp_path: Path, command: str) -> None:
    """Killed after every single move, whether it was being set aside or brought back."""
    record = str(REPO / "scripts" / "run_record.py")
    code = f"""import os, runpy, sys
from pathlib import Path
left, whole = int(sys.argv.pop(1)), Path.rename
def rename(self, target):
    global left
    if not left:
        os._exit(9)
    left -= 1
    return whole(self, target)
Path.rename = Path.replace = rename
sys.argv[0] = {record!r}
runpy.run_path({record!r}, run_name="__main__")
"""
    data = Dataset(tmp_path)
    data.done(f"{TRAIN} {EXPORT}")
    run = data.run_dir()
    (run / "notes.txt").write_text("mine")
    files = {p.relative_to(run): p.read_bytes() for p in run.rglob("*.*") if p.is_file()}
    files = {p: c for p, c in files.items() if not p.name.startswith("mini_mesh_")}

    left, status = -1, 9
    while status:
        left += 1
        if command == "settle-training":
            subprocess.run([sys.executable, record, "aside", str(run)], check=True)
        kill = [sys.executable, "-c", code, str(left), command, str(run)]
        status = subprocess.run(kill, check=False).returncode
        assert (run / "notes.txt").read_text() == "mine"

        subprocess.run([sys.executable, record, "settle-training", str(run), "--late"], check=True)

        assert {p: (run / p).read_bytes() for p in files} == files
        assert [p.name for p in run.parent.iterdir()] == ["run"]
    assert left > len(files)


def test_a_mesh_that_may_be_the_users_is_painted_only_after_a_copy(tmp_path: Path) -> None:
    data = Dataset(tmp_path)
    add_mesh_tools(data)
    data.done(f"{TRAIN} {EXPORT}")
    (data.run_dir() / "mini_mesh_made.txt").unlink()  # as v0.9.0 left it
    (data.run_dir() / "mesh.glb").write_text("mine\n")

    data.done(f"{EXPORT} --matte")

    assert (data.run_dir() / "mesh.glb").read_text() == "mine matt\n"
    assert (data.run_dir() / "mini_mesh_kept" / "mesh.glb").read_text() == "mine\n"


def test_a_mesh_that_was_moved_away_is_textured_again(tmp_path: Path) -> None:
    data = Dataset(tmp_path)
    data.done(f"{TRAIN} {EXPORT}")
    (data.run_dir() / "mesh.glb").rename(data.path / "mine.glb")

    data.done(EXPORT)

    assert (data.run_dir() / "mesh.glb").is_file()


def test_a_refusal_names_the_folder_of_the_user_and_no_photos(tmp_path: Path) -> None:
    data = Dataset(tmp_path)
    data.done("process --mask rembg train --skip export --skip")
    (data.path / "images_distorted").mkdir()
    (data.path / "images_distorted" / "own.jpg").write_text("mine")

    status, output, _ = data.run("--overwrite train --skip export --skip")

    assert status == 1 and "holds images_distorted, which" in output


def test_a_failed_export_names_the_folder_of_the_earlier_one(tmp_path: Path) -> None:
    data = Dataset(tmp_path)
    data.env["STUB_FAIL"] = "baking"
    status, output, _ = data.run(f"{TRAIN} {EXPORT}")
    assert status != 0 and "The earlier export" not in output, "there is none"
    del data.env["STUB_FAIL"]
    data.done(f"{TRAIN} {EXPORT}")
    data.env["STUB_FAIL"] = "baking"

    status, output, _ = data.run(f"train --skip {EXPORT} --overwrite")

    folder = data.run_dir() / "previous_export"
    assert status != 0 and f"The earlier export is in {folder}\n" in output
    assert (folder / "mesh.glb").is_file()


def test_the_final_mesh_is_the_one_the_options_ask_for(tmp_path: Path) -> None:
    data = Dataset(tmp_path)
    add_mesh_tools(data)
    data.done(f"{TRAIN} export --delight idarb --no-sheet")
    final = data.run_dir() / "final_mesh.txt"
    assert final.read_text() == "mesh.clean.idarb.glb\n"

    data.done("export --delight none --photo-detail --lod 1000 --no-sheet")

    assert final.read_text() == "mesh.clean.photo.glb\n"
    assert (data.run_dir() / "mesh.clean.photo.lod1000.glb").exists()
    assert (data.run_dir() / "mesh.clean.photo.web.glb").exists()

    data.done("export --delight idarb --no-sheet")
    assert final.read_text() == "mesh.clean.idarb.glb\n"
