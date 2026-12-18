"""Checks for the Docker image build wrapper."""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
IMAGE_ID = "sha256:" + "ab" * 32


@dataclass
class BuildRun:
    result: subprocess.CompletedProcess[str]
    docker_args: list[str]
    buildkit: str
    tested: str


def _run_build(
    tmp_path: Path, *args: str, env: dict[str, str] | None = None, test_status: int = 0
) -> BuildRun:
    """Run docker/build.sh from a scratch checkout with fake docker and docker/test.sh.

    The scratch checkout keeps the run from touching the real .docker-build/ records.
    """
    checkout = tmp_path / "checkout"
    (checkout / "docker").mkdir(parents=True)
    shutil.copy2(REPO_ROOT / "docker" / "build.sh", checkout / "docker" / "build.sh")
    tested = tmp_path / "tested.txt"
    fake_test = checkout / "docker" / "test.sh"
    fake_test.write_text(
        f"#!/usr/bin/env bash\nprintf '%s\\n' \"$*\" > {tested}\nexit {test_status}\n",
        encoding="utf-8",
    )
    fake_test.chmod(0o755)
    git = ["git", "-c", "user.name=mini-mesh-test", "-c", "user.email=test@example.invalid"]
    subprocess.run([*git, "init", "-q"], cwd=checkout, check=True)
    subprocess.run([*git, "commit", "-q", "--allow-empty", "-m", "init"], cwd=checkout, check=True)

    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    docker_args = tmp_path / "docker-args.txt"
    buildkit = tmp_path / "buildkit.txt"
    fake_docker = fake_bin / "docker"
    fake_docker.write_text(
        "#!/usr/bin/env bash\n"
        f"printf '%s\\n' \"$@\" > {docker_args}\n"
        f"printf '%s\\n' \"$DOCKER_BUILDKIT\" > {buildkit}\n"
        'while (($#)); do [[ "$1" = --iidfile ]] && '
        f"printf '%s' {IMAGE_ID} > \"$2\"; shift; done\n",
        encoding="utf-8",
    )
    fake_docker.chmod(0o755)

    result = subprocess.run(
        ["bash", str(checkout / "docker" / "build.sh"), *args],
        cwd=checkout,
        env={
            **os.environ,
            "PATH": f"{fake_bin}{os.pathsep}{os.environ.get('PATH', '')}",
            **(env or {}),
        },
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )

    def read(path: Path) -> str:
        return path.read_text(encoding="utf-8") if path.exists() else ""

    return BuildRun(result, read(docker_args).splitlines(), read(buildkit).strip(), read(tested))


def test_docker_build_shell_syntax() -> None:
    """The Docker build wrapper should stay shell-parseable."""
    result = subprocess.run(
        ["bash", "-n", str(REPO_ROOT / "docker" / "build.sh")],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr


def test_docker_build_enables_buildkit_by_default(tmp_path: Path) -> None:
    """Dockerfile cache mounts require BuildKit unless the caller overrides it."""
    run = _run_build(tmp_path, "slim")

    assert run.result.returncode == 0, run.result.stderr
    assert run.buildkit == "1"


def test_docker_build_tests_the_built_image(tmp_path: Path) -> None:
    """The image built is the image tested, and its ID stays on record."""
    run = _run_build(tmp_path, "slim")

    assert run.result.returncode == 0, run.result.stderr
    assert run.tested.strip() == IMAGE_ID
    iidfile = Path(run.docker_args[run.docker_args.index("--iidfile") + 1])
    assert iidfile == tmp_path / "checkout" / ".docker-build" / "slim.iid"
    assert iidfile.read_text(encoding="utf-8") == IMAGE_ID
    assert "VARIANT=slim" in run.docker_args


def test_docker_build_fails_when_the_image_test_fails(tmp_path: Path) -> None:
    run = _run_build(tmp_path, "full", test_status=1)

    assert run.result.returncode != 0
    assert run.tested.strip() == IMAGE_ID


def test_docker_build_rejects_unknown_option(tmp_path: Path) -> None:
    run = _run_build(tmp_path, "full", "--bogus")

    assert run.result.returncode == 2
    assert "Usage" in run.result.stderr
    assert run.docker_args == []


def test_docker_build_accepts_network_override(tmp_path: Path) -> None:
    """Local Docker DNS problems should be fixable without editing the Dockerfile."""
    run = _run_build(tmp_path, "slim", env={"MINI_MESH_DOCKER_BUILD_NETWORK": "host"})

    assert run.result.returncode == 0, run.result.stderr
    args = run.docker_args
    assert "--network" in args
    assert "host" in args
    assert args.index("--network") < args.index("--build-arg")


def test_local_build_passes_cmake_and_torch_cuda_arch_formats(tmp_path: Path) -> None:
    """Local builds need CMake/tiny-cuda-nn archs as 89 and PyTorch archs as 8.9."""
    run = _run_build(tmp_path, "local", "--cuda-arch", "89", "--max-jobs", "1")

    assert run.result.returncode == 0, run.result.stderr
    assert "--build-arg" in run.docker_args
    assert "CMAKE_CUDA_ARCHITECTURES=89" in run.docker_args
    assert "TORCH_CUDA_ARCH_LIST=8.9" in run.docker_args
    assert "TORCH_CUDA_ARCH_LIST=89" not in run.docker_args


def test_local_build_accepts_torch_style_cuda_arch(tmp_path: Path) -> None:
    """Users may pass the PyTorch-style dotted arch manually or via env."""
    run = _run_build(tmp_path, "local", "--cuda-arch", "8.9", "--max-jobs", "1")

    assert run.result.returncode == 0, run.result.stderr
    assert "CMAKE_CUDA_ARCHITECTURES=89" in run.docker_args
    assert "TORCH_CUDA_ARCH_LIST=8.9" in run.docker_args


def test_local_build_accepts_multi_arch_with_ptx(tmp_path: Path) -> None:
    """Multi-arch release-style input should be converted for CMake and PyTorch."""
    run = _run_build(tmp_path, "local", "--cuda-arch", "75;80;86;89+PTX", "--max-jobs", "1")

    assert run.result.returncode == 0, run.result.stderr
    assert "CMAKE_CUDA_ARCHITECTURES=75;80;86;89" in run.docker_args
    assert "TORCH_CUDA_ARCH_LIST=7.5;8.0;8.6;8.9+PTX" in run.docker_args


def test_local_build_rejects_invalid_cuda_arch(tmp_path: Path) -> None:
    """A one-digit compute capability is almost certainly a typo."""
    run = _run_build(tmp_path, "local", "--cuda-arch", "9")

    assert run.result.returncode != 0
    assert "unsupported CUDA arch '9'" in run.result.stderr
