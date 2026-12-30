"""When a neus-grid training gets normals by itself: from the start with few photos, or in a second
start when its surface stays soft. Stub tools."""

import json
from pathlib import Path

import pytest

from tests.test_rerun import Dataset, add_fork
from tests.test_soft_surface import write_events

pytestmark = pytest.mark.slow

TRAIN = "process --mask rembg train --preset object --steps 200"
HULL = "--pipeline.model.hull-init True"


def soft_dataset(root: Path, states: str) -> Dataset:
    data = Dataset(root)
    add_fork(data)
    data.env["STUB_STATES"] = states
    return data


def starts(calls: str) -> list[str]:
    """How each training of a command started."""
    trained = [f"{line} " for line in calls.splitlines() if "sdf-train " in line]
    return [
        ("hull" if f"{HULL} " in line else "sphere")
        + (" normals" if "--pipeline.model.mono-normal-loss-mult 0.05 " in line else "")
        + (" resumed" if "--trainer.load-dir" in line else "")
        for line in trained
    ]


def recorded_prior(data: Dataset) -> bool:
    record = json.loads((data.run_dir() / "mini_mesh_run.json").read_text())
    return "--normal-prior" in record["train_args"]


@pytest.mark.parametrize(
    ("states", "options", "expected"),
    [
        ("sharp", "", ["sphere"]),
        ("soft", "", ["sphere", "sphere normals"]),
        ("soft soft soft", "", ["sphere", "sphere normals"]),
        ("soft fog fog fog", "", ["sphere", "sphere normals", "hull normals"]),
        ("fog", "", ["sphere", "hull"]),
        ("fog soft", "", ["sphere", "hull", "hull normals"]),
        ("fog fog fog fog", "", ["sphere", "hull", "hull normals"]),
        ("soft", HULL, ["hull", "hull normals"]),
        ("fog fog", HULL, ["hull", "hull normals"]),
        ("fog", "--pipeline.model.hull-init False", ["sphere", "sphere normals"]),
    ],
)
def test_the_order_of_the_restarts(
    tmp_path: Path, states: str, options: str, expected: list[str]
) -> None:
    # The stub reads every state but fog and soft as a good surface.
    data = soft_dataset(tmp_path, "" if states == "sharp" else states)

    calls = data.done(f"{TRAIN} {options} export --skip")

    assert starts(calls) == expected
    assert recorded_prior(data) == expected[-1].endswith("normals")
    assert (data.run_dir() / "sdfstudio_models" / "step-000000199.ckpt").is_file()
    assert not data.run_dir().with_name("run.previous").exists()
    # The same command again keeps the result, and a resume keeps its prior.
    assert not starts(data.done(f"{TRAIN} {options} export --skip"))
    resumed = data.done("train --preset object --steps 300 --resume export --skip")
    assert [("normals" in start) for start in starts(resumed)] == [recorded_prior(data)]


@pytest.mark.parametrize(
    "options",
    [
        "--normal-prior none",
        "--normal-prior marigold",
        "--pipeline.model.mono-normal-loss-mult 0.1",
        "--pipeline.model.stop-on-fog False",
        "--pipeline.model.stop_on_soft=False",
        "--trainer.load-config old.yml",
    ],
)
def test_the_options_of_the_user_rule_it_out(tmp_path: Path, options: str) -> None:
    data = soft_dataset(tmp_path, "soft soft")

    calls = data.done(f"{TRAIN} {options} export --skip")

    assert len(starts(calls)) == 1 and "stop-on-soft True" not in calls
    assert not starts(data.done(f"{TRAIN} {options} export --skip"))


def test_no_restart_from_a_transforms_json_of_the_user(tmp_path: Path) -> None:
    data = soft_dataset(tmp_path, "soft")
    data.done("process --mask rembg train --skip export --skip")
    transforms = data.path / "transforms.json"
    mine = json.dumps(json.loads(transforms.read_text()) | {"mine": True})
    transforms.write_text(mine)

    calls = data.done("train --preset object --steps 200 export --skip")

    assert starts(calls) == ["sphere"]
    assert transforms.read_text() == mine


@pytest.mark.parametrize(
    ("states", "expected"),
    [("soft", ["sphere", "sphere resumed"]), ("fog soft", ["sphere", "hull", "hull resumed"])],
)
def test_without_marigold_the_training_goes_on(
    tmp_path: Path, states: str, expected: list[str]
) -> None:
    data = soft_dataset(tmp_path, states)
    data.env["STUB_REFUSE"] = "priors=1"

    status, output, calls = data.run(f"{TRAIN} export --skip")

    assert status == 0, output
    assert starts(calls) == expected
    assert "could not be computed (exit code 1): training goes on without them" in output
    assert not recorded_prior(data)
    assert not starts(data.done(f"{TRAIN} export --skip"))


@pytest.mark.parametrize(
    ("photos", "options", "normals"),
    [
        (16, "", True),
        (17, "", False),
        (16, "--normal-prior none", False),
        (16, "--pipeline.model.mono-normal-loss-mult 0.1", False),
        (16, "--model neus-facto", False),
    ],
)
def test_few_photos_train_with_normals_from_the_start(
    tmp_path: Path, photos: int, options: str, normals: bool
) -> None:
    data = soft_dataset(tmp_path, "")
    data.env |= {"STUB_FRAMES": str(photos), "MINI_MESH_ATTEMPT_DIR": str(tmp_path / "attempt")}
    train = f"{TRAIN} {options}".replace("--preset object --steps 200 --model", "--model")

    status, output, calls = data.run(f"{train} export --skip")

    assert status == 0, output
    assert ["normals" in start for start in starts(calls)] == [normals]
    assert ("train --normal-prior none turns this off" in output) is normals
    events = "".join(p.read_text() for p in (tmp_path / "attempt").rglob("*.jsonl"))
    assert ("so the training used normals read from them" in events) is normals
    assert (data.path / "normals-marigold").exists() is normals
    if "neus-facto" not in options:
        record = (data.run_dir() / "mini_mesh_run.json").read_text()
        assert ('"--normal-prior", "marigold"' in " ".join(record.split())) is normals
    assert not starts(data.done(f"{train} export --skip"))


def test_few_photos_without_marigold_train_once_and_say_so_once(tmp_path: Path) -> None:
    data = soft_dataset(tmp_path, "soft soft")
    data.env |= {"STUB_FRAMES": "8", "STUB_REFUSE": "priors=1"}

    status, output, calls = data.run(f"{TRAIN} export --skip")

    assert status == 0, output
    assert starts(calls) == ["sphere"]
    assert output.count("could not be computed") == output.count("stub priors refuses") == 1
    assert "--normal-prior marigold --overwrite" in output
    assert not recorded_prior(data)


def test_a_run_from_before_keeps_its_result_and_resumes_without_a_prior(tmp_path: Path) -> None:
    data = soft_dataset(tmp_path, "")
    data.env["STUB_FRAMES"] = "8"
    data.done(f"{TRAIN} --normal-prior none export --skip")
    path = data.run_dir() / "mini_mesh_run.json"
    record = json.loads(path.read_text())
    at = record["train_args"].index("--normal-prior")
    del record["train_args"][at : at + 2]
    path.write_text(json.dumps(record))

    assert not starts(data.done(f"{TRAIN} export --skip"))
    resumed = data.done("train --preset object --steps 300 --resume export --skip")

    assert starts(resumed) == ["sphere resumed"]
    assert not recorded_prior(data)


@pytest.mark.parametrize("fails", [False, True])
def test_a_surface_that_came_apart_is_named_also_when_the_export_fails(
    tmp_path: Path, fails: bool
) -> None:
    data = soft_dataset(tmp_path, "")
    data.done(f"{TRAIN} --normal-prior marigold export --skip")
    with (data.run_dir() / "config.yml").open("a") as config:
        config.write("anneal_end: 5000\nmono_normal_loss_mult: 0.05\nuse_grid_feature: true\n")
    write_events(data.run_dir(), {2000: 1268.0, 9990: 11.0})
    data.env |= {"MINI_MESH_ATTEMPT_DIR": str(tmp_path / "attempt")}
    data.env |= {"STUB_FAIL": "extracting"} if fails else {}

    status, output, _ = data.run("train --skip export --mesh-only")

    assert (status != 0) is fails
    assert "[WARN]: The surface came apart during training (s_val 11" in output
    events = "".join(p.read_text() for p in (tmp_path / "attempt").rglob("*.jsonl"))
    told = [json.loads(line)["data"] for line in events.splitlines() if "came apart" in line]
    assert [d for d in told if "text" in d]
    # The app shows no notices without a result, so the reason of the failure says it too.
    assert bool([d for d in told if d.get("state") == "failed"]) is fails


def test_the_app_is_told_why_the_training_started_again(tmp_path: Path) -> None:
    data = soft_dataset(tmp_path, "fog soft")
    data.env["MINI_MESH_ATTEMPT_DIR"] = str(tmp_path / "attempt")

    data.done(f"{TRAIN} export --skip")

    events = "".join(p.read_text() for p in (tmp_path / "attempt").rglob("*.jsonl"))
    assert "started again from the outlines in the masks" in events
    assert "started again with normals read from the photos" in events
