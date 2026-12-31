"""A browser's run request against run.sh's own preset catalogue."""

from __future__ import annotations

import json
import os
import zipfile
from pathlib import Path

import pytest
from mini_mesh_viewer.protocol import Preset, RunSpec
from mini_mesh_viewer.runs import (
    SpecError,
    build_argv,
    create_run,
    load_catalogue,
    own_masks,
    preview,
)

REPO = Path(__file__).resolve().parents[1]
INPUT = Path("/data/warrior/warrior.mp4")


@pytest.fixture(autouse=True)
def state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))


@pytest.fixture(scope="module")
def catalogue() -> list[Preset]:
    return load_catalogue(REPO)


def _spec(**fields) -> RunSpec:
    base = {"root": "minis", "input": "warrior/warrior.mp4", "mode": "local", "preset": "object"}
    return RunSpec.model_validate(base | {"overrides": {"process": {"mask": "rembg"}}} | fields)


def test_a_spec_becomes_the_command_one_would_type(catalogue: list[Preset]) -> None:
    spec = _spec(
        steps=10000,
        overrides={
            "export": {"resolution": "1024"},
            "process": {"mask": "sam3", "mask_prompt": ["figurine with base", "a sword"]},
            "sfm": {"undistort": True},
            "video": {"fps": 2.0, "uniform": True},
        },
        overwrite=["sfm"],
        skip=["export"],
    )
    typed = (
        "video --fps 2 --uniform sfm --undistort --overwrite process --mask sam3"
        " --mask-prompt figurine_with_base --mask-prompt a_sword"
        " train --preset object --steps 10000 --name warrior export --resolution 1024 --skip"
    )
    expected = [word.replace("_", " ") for word in typed.split()]
    argv = build_argv(spec, catalogue, REPO, INPUT)
    assert argv == [str(REPO / "scripts" / "run.sh"), str(INPUT), *expected]
    docker = build_argv(spec.model_copy(update={"mode": "docker"}), catalogue, REPO, INPUT)
    assert docker == [str(REPO / "docker" / "run.sh"), *argv[1:]]


def test_a_switch_the_preset_turns_on_can_be_turned_off(catalogue: list[Preset]) -> None:
    overrides = {"process": {"mask": "rembg"}, "export": {"matte": False, "base_diameter": 25}}
    argv = build_argv(_spec(preset="miniature", overrides=overrides), catalogue, REPO, INPUT)
    assert argv[argv.index("export") + 1 :] == ["--no-matte", "--base-diameter", "25"]
    miniature = next(p for p in catalogue if p.name == "miniature")
    defaults = {f"{o.context}.{o.name}": o.default for o in miniature.overrides}
    assert defaults["process.mask"] == "rembg"
    assert defaults["train.mask_loss"] == 0.01
    assert defaults["export.target_num_faces"] == 40000
    assert defaults["export.matte"] is True and defaults["export.round_base"] is True
    best = next(p for p in catalogue if p.name == "miniature-best")
    defaults = {f"{o.context}.{o.name}": o.default for o in best.overrides}
    assert (defaults["process.enlarge"], defaults["train.normal_prior"]) == ("auto", "moge3")
    assert defaults["export.target_num_faces"] == 100000


def test_a_resumed_run_overwrites_only_the_export(catalogue: list[Preset]) -> None:
    # v0.9.0 saved `video.sharpest`, which run.sh no longer takes.
    spec = _spec(
        overwrite=["video", "sfm", "train"],
        overrides={"process": {"mask": "sam3"}, "video": {"sharpest": True}},
    )
    argv = build_argv(spec, catalogue, REPO, INPUT, resume_step=400, resume=True)
    assert (
        argv[2:]
        == (
            "process --mask sam3 train --preset object --name warrior --resume-step 400"
            " export --overwrite"
        ).split()
    )


@pytest.mark.parametrize(
    ("fields", "field"),
    [
        ({"preset": "/tmp/evil.sh"}, "preset"),
        ({"overrides": {"train": {"extra_args": "--data /etc"}}}, "overrides.train.extra_args"),
        ({"overrides": {"video": {"frames": 100, "fps": 2}}}, "overrides.video.frames"),
        ({"overrides": {"video": {"frames": 0}}}, "overrides.video.frames"),
        ({"overrides": {"video": {"frames": 2.5}}}, "overrides.video.frames"),
        ({"overrides": {"video": {"fps": True}}}, "overrides.video.fps"),
        ({"overrides": {"video": {"fps": float("nan")}}}, "overrides.video.fps"),
        ({"overrides": {"process": {"mask": "none"}}}, "overrides.process.mask"),
        ({"overrides": {"process": {"mask": "rembg", "mask_prompt": ["a"]}}},
         "overrides.process.mask_prompt"),
        ({"overrides": {"process": {"mask": "sam3", "mask_prompt": ["--output"]}}},
         "overrides.process.mask_prompt"),
        ({"overrides": {"export": {"resolution": "256"}}}, "overrides.export.resolution"),
        ({"overwrite": ["score"]}, "overwrite"),
        ({"overwrite": ["train"], "skip": ["train"]}, "skip"),
    ],
)  # fmt: skip
def test_what_the_catalogue_does_not_allow_is_refused(
    catalogue: list[Preset], fields: dict, field: str
) -> None:
    with pytest.raises(SpecError) as error:
        build_argv(_spec(**fields), catalogue, REPO, INPUT)
    assert error.value.field == field


def test_an_experiment_needs_a_name_that_can_name_a_directory(catalogue: list[Preset]) -> None:
    video = Path("/data/my scene/video.mp4")
    with pytest.raises(SpecError) as error:
        build_argv(_spec(), catalogue, REPO, video)
    assert error.value.field == "name"
    assert "scene" in build_argv(_spec(name="scene"), catalogue, REPO, video)


def test_the_input_and_its_directory_must_lie_in_the_root(
    tmp_path: Path, catalogue: list[Preset]
) -> None:
    root = tmp_path / "root"
    (root / "scene").mkdir(parents=True)
    (tmp_path / "outside").mkdir()
    for video in (root / "scene" / "a.mp4", tmp_path / "outside" / "b.mp4"):
        video.touch()
    (root / "scene" / "images").mkdir()

    def argv(path: str) -> list[str]:
        return preview(_spec(input=path), {"minis": root}, REPO, catalogue)

    assert argv("scene/a.mp4")[1] == str(root / "scene" / "a.mp4")
    (root / "photos" / "images").mkdir(parents=True)
    (root / "photos" / "images" / "a.jpg").touch()
    assert argv("photos")[1] == argv("photos/images")[1] == str(root / "photos" / "images")
    (root / "linked").mkdir()
    (tmp_path / "outside" / "images").mkdir()
    (tmp_path / "outside" / "images" / "a.jpg").touch()
    (root / "linked" / "images").symlink_to(tmp_path / "outside" / "images")
    (root / "scene" / "link.mp4").symlink_to(tmp_path / "outside" / "b.mp4")
    refused = ("../outside/b.mp4", "scene/link.mp4", ".", "scene/none.mp4", "scene", "linked")
    for path in refused:
        with pytest.raises(SpecError) as error:
            argv(path)
        assert error.value.field == "input"


def test_masks_that_an_earlier_release_marked_as_its_own_are_not_the_users(tmp_path: Path) -> None:
    (tmp_path / "scene" / "masks").mkdir(parents=True)
    (tmp_path / "scene" / "a.mp4").touch()
    spec = _spec(input="scene/a.mp4")
    roots = {"minis": tmp_path}
    assert not own_masks(spec, roots, REPO)

    mask = tmp_path / "scene" / "masks" / "a.png"
    mask.touch()
    os.utime(mask, (1000, 1000))
    assert own_masks(spec, roots, REPO)
    marker = tmp_path / "scene" / "masks" / ".mini-mesh"
    marker.write_text("rembg\n")  # cut off while masking
    assert not own_masks(spec, roots, REPO)
    marker.write_text("rembg\ndone\n")
    os.utime(marker, (2000, 2000))
    assert not own_masks(spec, roots, REPO)
    os.utime(mask, (3000, 3000))  # edited since
    assert own_masks(spec, roots, REPO)


def test_a_finished_training_is_not_started_again_with_other_settings(
    tmp_path: Path, catalogue: list[Preset]
) -> None:
    (tmp_path / "scene").mkdir()
    (tmp_path / "scene" / "a.mp4").touch()
    run = tmp_path / "scene" / "train" / "scene" / "neus-grid" / "run"
    (run / "sdfstudio_models").mkdir(parents=True)
    (run / "config.yml").write_text("max_num_iterations: 10000\n")
    with zipfile.ZipFile(run / "sdfstudio_models" / "step-000009999.ckpt", "w"):
        pass  # a complete checkpoint is a zip archive
    record = {"preset": "object", "model": "neus-grid", "steps": None, "train_args": []}
    (run / "mini_mesh_run.json").write_text(json.dumps(record))
    (tmp_path / "scene" / "train" / "scene-2").mkdir()
    roots = {"minis": tmp_path}

    with pytest.raises(SpecError, match="preset object, not preview") as error:
        preview(_spec(input="scene/a.mp4", preset="preview"), roots, REPO, catalogue)
    assert (error.value.field, error.value.suggestion) == ("name", "scene-3")

    replace = _spec(input="scene/a.mp4", preset="preview", overwrite=["train"])
    preview(replace, roots, REPO, catalogue)
    (run / "sdfstudio_models" / "step-000009999.ckpt").rename(
        run / "sdfstudio_models" / "step-000002000.ckpt"
    )
    with pytest.raises(SpecError) as unfinished:  # run.sh trains it again, whatever the preset
        preview(_spec(input="scene/a.mp4", preset="preview"), roots, REPO, catalogue)
    assert unfinished.value.suggestion is None  # only the refusal of a training not started here


def test_any_folder_of_photos_is_a_project_of_its_own(
    tmp_path: Path, catalogue: list[Preset]
) -> None:
    (tmp_path / "vase").mkdir()
    (tmp_path / "vase" / "a.jpg").touch()
    roots = {"minis": tmp_path}
    argv = preview(_spec(input="vase"), roots, REPO, catalogue)
    assert argv[1] == str(tmp_path / "vase")
    assert argv[argv.index("--name") + 1] == "vase"
    (tmp_path / "vase" / "images").mkdir()  # run.sh refuses to guess which photos are meant
    with pytest.raises(SpecError, match="photos and an images folder"):
        preview(_spec(input="vase"), roots, REPO, catalogue)


def test_sam3_asks_for_the_object_and_for_access_before_the_start(
    tmp_path: Path, catalogue: list[Preset]
) -> None:
    (tmp_path / "data" / "vase").mkdir(parents=True)
    (tmp_path / "data" / "vase" / "a.mp4").touch()
    roots = {"minis": tmp_path / "data"}
    sam3 = {"process": {"mask": "sam3"}}
    with pytest.raises(SpecError) as unnamed:
        preview(_spec(input="vase/a.mp4", overrides=sam3), roots, REPO, catalogue)
    assert unnamed.value.field == "overrides.process.mask_prompt"

    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / "sam3_masks.py").write_text(
        "import sys\nsys.exit('[ERROR]: no access to the weights')\n"
    )
    (tmp_path / "scripts" / "run_record.py").symlink_to(REPO / "scripts" / "run_record.py")
    sam3["process"]["mask_prompt"] = ["vase"]
    with pytest.raises(SpecError, match="^no access to the weights$"):
        create_run(_spec(input="vase/a.mp4", overrides=sam3), roots, tmp_path, catalogue)
    assert not (tmp_path / "data" / "vase" / ".mini-mesh").exists()


def test_a_preset_that_needs_masks_asks_for_them(tmp_path: Path, catalogue: list[Preset]) -> None:
    (tmp_path / "scene").mkdir()
    (tmp_path / "scene" / "a.mp4").touch()
    spec = _spec(input="scene/a.mp4", overrides={})
    with pytest.raises(SpecError) as error:
        preview(spec, {"minis": tmp_path}, REPO, catalogue)
    assert error.value.field == "overrides.process.mask"
    (tmp_path / "scene" / "transforms.json").write_text("{}")  # may hold an earlier run's masks
    preview(spec, {"minis": tmp_path}, REPO, catalogue)
