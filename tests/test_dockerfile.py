"""Regression tests for the Docker image's dependency wiring."""

from __future__ import annotations

import re
import shutil
import subprocess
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

    def test_runtime_pip_installs_never_resolve(self) -> None:
        """Every runtime install takes its versions from the locks, never from a resolver run."""
        installs = [
            part
            for command in _run_commands(RUNTIME)
            for part in re.split(r"&&|;", command)
            if re.search(r"\bpip install\b", part)
        ]
        assert installs
        for install in installs:
            assert "--no-deps" in install, install
            if "--no-index" not in install and "-e ." not in install and ".whl" not in install:
                assert re.search(r"-r /tmp/req/\S+\.txt", install), install
            if re.search(r"-r /tmp/req/(core|full|idarb|priors)\.txt", install):
                assert "--require-hashes" in install, install

    def test_base_torch_stack_is_checked_before_and_after_installs(self) -> None:
        """The lock's torch, torchvision and nvidia-* versions must be the base image's."""
        check = "pip install --no-deps --no-index -r /tmp/req/base-pins.txt"
        first_check = RUNTIME.index(check)
        last_check = RUNTIME.rindex(check)
        assert first_check < RUNTIME.index("-r /tmp/req/core.txt")
        assert RUNTIME.rindex("-r /tmp/req/idarb.txt") < last_check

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
    joined = {
        path.name: path.read_text(encoding="utf-8").replace("\\\n", " ").splitlines()
        for path in tmp_path.iterdir()
    }

    def names(name: str) -> set[str]:
        return {re.split(r"[ =@;\[]", line)[0] for line in joined[name] if line[:1].isalnum()}

    for name in ("core.txt", "full.txt", "idarb.txt"):
        registry = [line for line in joined[name] if line[:1].isalnum()]
        assert registry, name
        assert all(re.match(r"\S+==\S+ .*--hash=sha256:", line) for line in registry), name
        assert not names(name) & {"torch", "torchvision", "triton", "gsplat", "hloc"}, name
    for name in ("core-vcs.txt", "full-vcs.txt"):
        assert all(re.search(r" @ git\+\S+@[0-9a-f]{40} ", line) for line in joined[name]), name
    assert names("core.txt") <= names("full.txt")
    assert "opencv-python" not in names("full.txt")
    assert "opencv-python-headless" in names("core.txt")
    assert "lightglue" in names("full-vcs.txt")
    assert {"torch", "torchvision", "triton"} <= names("base-pins.txt")
    assert names("sources.txt") == {"gsplat", "hloc"}

    # The priors venv brings its own torch and links in the base's nvidia-* at the same version.
    registry = [line for line in joined["priors.txt"] if line[:1].isalnum()]
    assert all(re.match(r"\S+==\S+ .*--hash=sha256:", line) for line in registry)
    assert {"torch", "torchvision", "triton"} <= names("priors.txt")
    assert names("priors-base-pins.txt")
    assert set(joined["priors-base-pins.txt"]) <= set(joined["base-pins.txt"])
    assert not names("priors.txt") & names("priors-base-pins.txt")
    assert "moge" in names("priors-vcs.txt")
    assert all(re.search(r" @ git\+\S+@[0-9a-f]{40} ", line) for line in joined["priors-vcs.txt"])
