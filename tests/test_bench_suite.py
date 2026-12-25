from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load_module() -> ModuleType:
    sys.path.insert(0, str(SCRIPTS))  # bench_suite imports bench_table from next to itself
    try:
        spec = importlib.util.spec_from_file_location("bench_suite", SCRIPTS / "bench_suite.py")
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.remove(str(SCRIPTS))


suite = _load_module()


def _cell(tmp_path: Path):
    args = argparse.Namespace(
        runs=tmp_path / "runs",
        data=tmp_path / "data",
        image="x",
        prior="marigold",
        steps=None,
        nerfacto_args="",
    )
    cell = suite.Cell(args, {"test": "B", "scene": "phone", "method": "splat", "seed": "42"})
    (cell.scene / "images").mkdir(parents=True)
    for i in range(1, 6):
        (cell.scene / "images" / f"{i:04d}.jpg").touch()
    # A sector split names the processed frames; frame 3 is in neither list.
    split = {"train": [f"frame_0000{i}.jpg" for i in (1, 2, 4)], "test": ["frame_00005.jpg"]}
    (cell.scene / "split.json").write_text(json.dumps(split))
    return cell


def test_points_are_made_from_the_training_photos_of_the_split(tmp_path: Path) -> None:
    cell = _cell(tmp_path)
    work = cell.run / "work"
    work.mkdir(parents=True)
    used: list[str] = []

    def bench(*args: str) -> None:
        used.extend(json.loads(Path(args[args.index("--train") + 1]).read_text()))
        Path(args[3]).mkdir()

    cell.bench = bench
    cell.training_sparse(work)
    assert used == ["0001.jpg", "0002.jpg", "0004.jpg"]


def test_a_split_that_names_other_photos_is_refused(tmp_path: Path) -> None:
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"train": ["a.jpg"], "test": ["gone.jpg"]}))
    with pytest.raises(RuntimeError, match="test photos"):
        suite.split_photos(["a.jpg", "b.jpg"], split)


def test_an_interrupted_cell_asks_the_pipeline_again_and_renders_again(tmp_path: Path) -> None:
    """A periodic checkpoint and part of the renders are left behind; neither counts as done."""
    cell = _cell(tmp_path)
    work = cell.run / "work"
    (work / "sparse").mkdir(parents=True)
    (work / "train/x/splatfacto/run").mkdir(parents=True)
    (work / "train/x/splatfacto/run/config.yml").touch()
    frames = [{"file_path": f"images/frame_0000{i}.jpg"} for i in range(1, 6)]
    (work / "transforms.json").write_text(json.dumps({"frames": frames}))
    part = cell.run / "renders/test/rgb/frame_00005.png"
    part.parent.mkdir(parents=True)
    part.touch()
    trained: list[bool] = []
    rendered: list[bool] = []

    def render(_: Path) -> None:
        rendered.append(part.exists())
        (cell.run / "renders").mkdir()

    cell.pipeline = lambda _, *args: trained.append("train" in args)
    cell.render = render
    cell.bench = lambda *args: None
    cell.views()
    assert trained == [True], "run.sh decides whether training is complete"
    assert rendered == [False], "the part is removed and rendered again"
    cell.views()
    assert rendered == [False], "complete renders are kept"
