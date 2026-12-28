"""The app reads what the pipeline made from scripts/run_record.py, on projects that run.sh made
with the stub tools of tests/test_sequences.py."""

import os
import random
import shutil
import signal
from pathlib import Path

import pytest
from mini_mesh_viewer import app as web
from mini_mesh_viewer import registry, runs
from mini_mesh_viewer.datasets import Library, find_datasets
from mini_mesh_viewer.protocol import Preset, RunSpec
from starlette.testclient import TestClient

from tests.test_sequences import REPO, Project

ORIGIN = "http://127.0.0.1:8008"
NO_EXPORT = "export --skip"
TRAIN = "train --preset object --steps 200 --name scan"
FIRST = f"process --mask rembg {TRAIN}"


@pytest.fixture(scope="module")
def catalogue() -> list[Preset]:
    return runs.load_catalogue(REPO)


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Project:
    """A folder of photos, tmp_path/scan, which the app is opened on tmp_path."""
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    return Project(tmp_path, random.Random(0))


def done(project: Project, command: str) -> str:
    status, output = project.call(command)
    assert status == 0, output
    return output


def spec(steps: int = 200, **train: object) -> RunSpec:
    overrides = {"process": {"mask": "rembg"}, "train": train}
    fields = {"root": "data", "input": "scan", "mode": "local", "preset": "object"}
    return RunSpec.model_validate(fields | {"steps": steps, "overrides": overrides})


def refusal(project: Project, asked: RunSpec, catalogue: list[Preset]) -> str:
    with pytest.raises(runs.SpecError) as error:
        runs.preview(asked, {"data": project.root}, REPO, catalogue)
    return str(error.value)


def test_masks_are_the_users_once_one_is_replaced(project: Project) -> None:
    done(project, f"{FIRST} {NO_EXPORT}")
    access = web.Access([ORIGIN])
    client = TestClient(web.create_app({"data": project.root}, REPO, [], access), base_url=ORIGIN)
    csrf = client.get("/api/session", params={"token": access.token}).json()["csrf"]
    client.headers.update({"Origin": ORIGIN, "X-CSRF-Token": csrf})

    def own() -> bool:
        body = spec().model_dump(mode="json")
        return client.post("/api/runs/own-masks", json=body).json()["own"]

    assert not own()
    # The user's mask in place of one of them, with the time it had, as cp -p and unzip keep it.
    mask = project.path / "masks" / "0.png"
    mask.write_bytes(b"painted elsewhere")
    os.utime(mask, (1000, 1000))
    assert own()


def test_a_cut_off_training_is_not_taken_for_a_finished_one(
    project: Project, catalogue: list[Preset]
) -> None:
    # Killed after config.yml, before the first checkpoint.
    project.call(f"{FIRST} {NO_EXPORT}", ("call", 11, signal.SIGKILL))
    run = project.path / "train" / "scan" / "neus-grid" / "run"
    assert (run / "config.yml").is_file() and not list(run.glob("*_models/*.ckpt"))
    (run / "mesh_edited.glb").write_text("mine")

    assert "did not start" in refusal(project, spec(steps=300), catalogue)


def test_a_training_of_data_processed_again_since_is_not_taken_up(
    project: Project, catalogue: list[Preset]
) -> None:
    done(project, f"{FIRST} {NO_EXPORT}")
    done(project, "process --mask rembg --overwrite train --skip export --skip")

    assert "processed again" in refusal(project, spec(), catalogue)


def test_app_and_command_line_compare_as_equal(project: Project, catalogue: list[Preset]) -> None:
    asked = spec(live_train_share=0.6)
    argv = runs.preview(asked, {"data": project.root}, REPO, catalogue)
    done(project, " ".join([*argv[2:], NO_EXPORT]))
    # The command line takes up what the app trained.
    assert "other settings" not in done(project, f"{TRAIN} {NO_EXPORT}")

    # And the app what the command line trained: all that stands in the way is who started it.
    done(project, f"{TRAIN} --overwrite {NO_EXPORT}")
    assert "did not start" in refusal(project, asked, catalogue)


def test_a_training_is_finished_when_the_record_says_so(project: Project) -> None:
    done(project, f"{FIRST} export --no-sheet --no-clean --no-web-copy")
    # Deleted after the export, to free the space.
    shutil.rmtree(project.path / "train" / "scan" / "neus-grid" / "run" / "sdfstudio_models")

    roots = {"data": project.root}
    scan = next(d for d in find_datasets(roots) if d.relpath == "scan")
    [experiment] = Library(roots, REPO).scan(scan)[0].experiments

    assert experiment.complete


def test_what_the_pipeline_put_aside_is_no_scan(project: Project) -> None:
    done(project, f"{FIRST} {NO_EXPORT}")
    project.forget_records()  # as v0.9.0 left it, so what is replaced is kept
    done(project, "process --mask rembg --overwrite train --skip export --skip")
    kept = project.path / "mini_mesh_kept"
    assert (kept / "transforms.json").is_file()
    for path in project.path.iterdir():
        if path != kept:
            shutil.rmtree(path) if path.is_dir() else path.unlink()

    assert [d.relpath for d in find_datasets({"data": project.root})] == []


def test_a_training_that_run_sh_may_bring_back_counts_as_one_to_load(project: Project) -> None:
    done(project, f"{FIRST} {NO_EXPORT}")
    model = project.path / "train" / "scan" / "neus-grid"
    # A dataset from elsewhere may arrive in this state, which run.sh moves back into run/.
    (model / "run").rename(model / "run.next")

    found = registry.training_files(project.path, "train/scan/neus-grid/run")

    assert "train/scan/neus-grid/run.next/config.yml" in found
