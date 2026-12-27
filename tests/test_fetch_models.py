"""The non-commercial models are fetched only when one is chosen (scripts/fetch_models.py)."""

from __future__ import annotations

import sys
from importlib.machinery import ModuleSpec
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import fetch_models  # noqa: E402


@pytest.fixture
def hloc(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, list[str]]:
    """An installed HLoc with its uninitialized submodules, an empty cache and no network."""
    third_party = tmp_path / "hloc_repo" / "third_party"
    (third_party / "SuperGluePretrainedNetwork").mkdir(parents=True)
    spec = ModuleSpec("hloc", None, origin=str(tmp_path / "hloc_repo" / "hloc" / "__init__.py"))
    monkeypatch.setattr(fetch_models.importlib.util, "find_spec", lambda name: spec)
    monkeypatch.setenv("TORCH_HOME", str(tmp_path / "torch"))
    downloads: list[str] = []

    def checkout(url: str, commit: str, folder: Path) -> None:
        downloads.append(url)
        (folder / "weights").write_text(commit, encoding="utf-8")

    monkeypatch.setattr(fetch_models, "checkout", checkout)
    return third_party, downloads


def test_a_chosen_feature_and_matcher_are_linked_into_hloc_and_downloaded_once(
    hloc: tuple[Path, list[str]],
) -> None:
    third_party, downloads = hloc
    for _ in range(2):
        fetch_models.main(["superpoint_aachen", "superglue", "r2d2"])
    assert (third_party / "SuperGluePretrainedNetwork" / "weights").is_file()
    assert (third_party / "r2d2" / "weights").is_file()
    assert len(downloads) == 2


def test_other_choices_download_nothing(hloc: tuple[Path, list[str]]) -> None:
    fetch_models.main(["disk", "disk+lightglue", "NN-mutual", "netvlad"])
    assert not hloc[1]


def test_an_interrupted_download_is_not_taken_for_a_whole_one(
    hloc: tuple[Path, list[str]], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def fail(url: str, commit: str, folder: Path) -> None:
        (folder / "half").write_text("", encoding="utf-8")
        raise OSError("connection lost")

    monkeypatch.setattr(fetch_models, "checkout", fail)
    with pytest.raises(OSError):
        fetch_models.main(["r2d2"])
    assert not list((tmp_path / "torch" / "mini-mesh").iterdir())
