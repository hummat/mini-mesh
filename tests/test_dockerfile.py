"""Regression tests for the Docker image's dependency wiring."""

from __future__ import annotations

import re
import runpy
import shutil
import subprocess
import tomllib
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
DOCKERFILE = (REPO_ROOT / "docker" / "Dockerfile").read_text(encoding="utf-8")
RUNTIME = DOCKERFILE[DOCKERFILE.index("AS runtime") :]


def _run_commands(stage: str) -> list[str]:
    """RUN instructions of a stage, continuation lines joined."""
    joined = stage.replace("\\\n", " ")
    return [line for line in joined.splitlines() if line.startswith("RUN ")]


class TestDockerfile:
    def test_buildkit_cache_mounts_are_enabled(self) -> None:
        """Heavy rebuilds should reuse compiler and pip caches across invalidated layers."""
        assert DOCKERFILE.startswith("# syntax=docker/dockerfile:1.7\n")
        assert DOCKERFILE.count("target=/root/.cache/ccache,sharing=locked") >= 3
        assert DOCKERFILE.count("-DCMAKE_C_COMPILER_LAUNCHER=ccache") == 3
        assert DOCKERFILE.count("-DCMAKE_CXX_COMPILER_LAUNCHER=ccache") == 3

    def test_cuda_arch_lists_are_quoted_in_shell_commands(self) -> None:
        """CMake/tiny-cuda-nn and PyTorch extensions use different arch formats."""
        assert "ARG CMAKE_CUDA_ARCHITECTURES=75;80;86;89;90" in DOCKERFILE
        assert "ARG TORCH_CUDA_ARCH_LIST=7.5;8.0;8.6;8.9;9.0+PTX" in DOCKERFILE
        assert '-DCMAKE_CUDA_ARCHITECTURES="${CMAKE_CUDA_ARCHITECTURES}"' in DOCKERFILE
        assert 'TCNN_CUDA_ARCHITECTURES="${CMAKE_CUDA_ARCHITECTURES}"' in DOCKERFILE
        assert 'TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST}"' in DOCKERFILE

    def test_runtime_installs_never_resolve(self) -> None:
        """Every runtime install takes its versions from the locks, never from a resolver run."""
        installs = [
            part
            for command in _run_commands(RUNTIME)
            for part in re.split(r"&&|;", command)
            if re.search(r"\bpip install\b", part) and "binutils" not in part
        ]
        assert installs
        for install in installs:
            assert "--no-deps" in install, install
            if "-e ." not in install and ".whl" not in install:
                requirements = r'-r "?/tmp/req/(pylock\.\S+\.toml|\S+-vcs\.txt)'
                assert re.search(requirements, install), install

    def test_vcs_packages_come_after_the_heavy_layers(self) -> None:
        """A new fork commit must not rebuild torch, the registry packages or the venvs."""
        forks = RUNTIME.index('-r "/tmp/req/$variant-vcs.txt"')
        for heavy in ("torch", "core", "full", "idarb", "priors"):
            assert RUNTIME.index(f"-r /tmp/req/pylock.{heavy}.toml") < forks

    def test_labels_come_after_every_layer(self) -> None:
        """A new commit must not invalidate the dependency layers."""
        revision_arg = RUNTIME.index("ARG REVISION")
        assert RUNTIME.rindex("RUN ") < revision_arg
        assert RUNTIME.rindex("COPY ") < revision_arg
        assert 'org.opencontainers.image.revision="${REVISION}"' in RUNTIME[revision_arg:]
        assert 'io.github.hummat.mini-mesh.variant="${VARIANT}"' in RUNTIME[revision_arg:]

    def test_runtime_image_contains_late_copy_of_app_scripts(self) -> None:
        """Image mode should have app files without invalidating heavy dependency layers."""
        scripts_copy = RUNTIME.index("COPY scripts /opt/mini-mesh/scripts")
        assert RUNTIME.rindex("pip check") < scripts_copy
        assert scripts_copy < RUNTIME.index("COPY config /opt/mini-mesh/config")

    def test_static_libraries_stay_in_the_builder(self) -> None:
        """COLMAP and FAISS static libraries only serve the GLOMAP link."""
        glomap_build = DOCKERFILE.index("git clone https://github.com/colmap/glomap.git")
        strip = DOCKERFILE.index("find /workspace/colmap /workspace/glomap -name '*.a' -delete")
        assert glomap_build < strip < DOCKERFILE.index("AS runtime")

    def test_build_context_excludes_python_caches(self) -> None:
        dockerignore = (REPO_ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
        assert dockerignore[dockerignore.index("*") :].count("**/__pycache__") == 1


@pytest.mark.skipif(shutil.which("uv") is None, reason="needs uv")
def test_requirement_export_splits_the_lock(tmp_path: Path) -> None:
    """docker/requirements.sh turns the locks into the files the image installs."""
    subprocess.run([REPO_ROOT / "docker" / "requirements.sh", tmp_path], check=True)

    def lines(name: str) -> list[str]:
        text = (tmp_path / name).read_text(encoding="utf-8")
        return [line for line in text.splitlines() if line[:1].isalnum()]

    def pins(name: str) -> dict[str, str]:
        return dict(line.split()[0].split("==") for line in lines(name) if "==" in line)

    # Every registry group installs from the locked files, with hashes, exactly its pins.
    groups = {}
    for group in ("torch", "core", "full", "idarb", "priors"):
        lock = tomllib.loads((tmp_path / f"pylock.{group}.toml").read_text(encoding="utf-8"))
        groups[group] = pins(f"{group}.txt")
        assert {p["name"]: p["version"] for p in lock["packages"]} == groups[group], group
        for package in lock["packages"]:
            files = package.get("wheels", []) or [package["sdist"]]
            assert files and all("sha256" in f["hashes"] for f in files), package["name"]

    # The image's layers do not overlap, and only the full image has triton.
    torch, core, full = groups["torch"], groups["core"], groups["full"]
    assert not (torch.keys() & core.keys() | torch.keys() & full.keys() | core.keys() & full.keys())
    assert {"torch", "torchvision"} <= torch.keys()
    assert "triton" in full and "triton" not in core
    assert not (core.keys() | full.keys()) & {"gsplat", "hloc", "fpsample", "opencv-python"}
    assert [re.split(r"[ =]", line)[0] for line in lines("sources.txt")] == [
        "fpsample",
        "gsplat",
        "hloc",
    ]

    # Both venvs link what the main environment holds at the same version and install the rest,
    # so there is one torch.
    main = torch | core | full
    for venv in ("idarb", "priors"):
        linked = pins(f"{venv}-linked.txt")
        assert linked.items() <= main.items(), venv
        assert {"torch", "torchvision", "triton"} <= linked.keys(), venv
        assert not [name for name, v in groups[venv].items() if main.get(name) == v], venv

    for name in ("core-vcs.txt", "full-vcs.txt", "priors-vcs.txt"):
        assert all(re.search(r" @ git\+\S+@[0-9a-f]{40} ", line) for line in lines(name)), name
    assert any(line.startswith("lightglue ") for line in lines("full-vcs.txt"))


def test_link_shared_shares_only_what_the_venv_asks_for(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A directory two distributions share is not linked whole, and each dist-info directory
    stays a real directory, which uv needs to see the distribution."""
    main_site, venv_site = tmp_path / "main", tmp_path / "venv"
    venv_site.mkdir()
    dists = {"wanted": ["solo/a.py", "space/wanted.py"], "other": ["space/other.py"]}
    for name, files in dists.items():
        info = f"{name}-1.0.dist-info"
        files = [*files, f"{info}/METADATA", f"{info}/RECORD"]
        for file in files:
            (main_site / file).parent.mkdir(parents=True, exist_ok=True)
            (main_site / file).write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: 1.0\n")
        (main_site / info / "RECORD").write_text("".join(f"{file},,\n" for file in files))
    (tmp_path / "linked.txt").write_text("wanted==1.0\n")
    monkeypatch.setattr("sysconfig.get_path", lambda _: str(main_site))
    monkeypatch.setattr("sys.argv", ["link_shared", str(tmp_path / "linked.txt"), str(venv_site)])

    runpy.run_path(str(REPO_ROOT / "docker" / "link_shared.py"), run_name="__main__")

    assert (venv_site / "solo").is_symlink()
    assert (venv_site / "space" / "wanted.py").is_symlink()
    assert not (venv_site / "space" / "other.py").exists()
    assert not (venv_site / "wanted-1.0.dist-info").is_symlink()
    assert (venv_site / "wanted-1.0.dist-info" / "METADATA").is_symlink()
    assert not (venv_site / "other-1.0.dist-info").exists()
