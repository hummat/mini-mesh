"""Tests for Docker runtime wrappers."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path


def _write_fake_docker(bin_dir: Path, log_path: Path, local_exists: bool = False) -> None:
    """Create a docker stub that supports image inspect and records docker run."""
    inspect_status = "0" if local_exists else "1"
    script = f"""#!/usr/bin/env bash
if [[ "$1" = "image" && "$2" = "inspect" ]]; then
  exit {inspect_status}
fi
printf '%s\\n' "$@" > "{log_path}"
"""
    docker = bin_dir / "docker"
    docker.write_text(script, encoding="utf-8")
    docker.chmod(0o755)


def _write_fake_xhost(bin_dir: Path, log_path: Path) -> None:
    """Create an xhost stub that records allow/revoke calls."""
    xhost = bin_dir / "xhost"
    xhost.write_text(
        f'#!/usr/bin/env bash\nprintf \'%s\\n\' "$*" >> "{log_path}"\n',
        encoding="utf-8",
    )
    xhost.chmod(0o755)


def _run_wrapper(
    repo_root: Path,
    script_name: str,
    args: list[str],
    tmp_path: Path,
    *,
    local_exists: bool = False,
    env_overrides: dict[str, str] | None = None,
) -> tuple[subprocess.CompletedProcess[str], list[str], str]:
    """Run a Docker wrapper with fake docker/xhost binaries."""
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    docker_log = tmp_path / "docker-args.txt"
    xhost_log = tmp_path / "xhost.log"
    _write_fake_docker(fake_bin, docker_log, local_exists=local_exists)
    _write_fake_xhost(fake_bin, xhost_log)

    env = {
        **os.environ,
        "PATH": f"{fake_bin}{os.pathsep}{os.environ.get('PATH', '')}",
        "DISPLAY": ":99",
        "MINI_MESH_DOCKER_X11": "off",
        "MINI_MESH_DOCKER_TTY": "off",
    }
    if env_overrides:
        env.update(env_overrides)

    result = subprocess.run(
        ["bash", str(repo_root / "docker" / script_name), *args],
        cwd=repo_root,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )

    docker_args = docker_log.read_text(encoding="utf-8").splitlines() if docker_log.exists() else []
    xhost_calls = xhost_log.read_text(encoding="utf-8") if xhost_log.exists() else ""
    return result, docker_args, xhost_calls


def test_run_wrapper_uses_repo_scripts_and_normalizes_relative_input(tmp_path: Path) -> None:
    """docker/run.sh should keep the checkout-mounted script contract by default."""
    repo_root = Path(__file__).resolve().parents[1]
    data_dir = tmp_path / "data with spaces"
    data_dir.mkdir()
    input_path = data_dir / "input.mp4"
    input_path.write_bytes(b"")
    relative_input = os.path.relpath(input_path, repo_root)

    result, docker_args, _ = _run_wrapper(
        repo_root,
        "run.sh",
        [relative_input, "video", "--fps", "1"],
        tmp_path,
        env_overrides={"MINI_MESH_IMAGE": "hummat/mini-mesh:test"},
    )

    assert result.returncode == 0, result.stderr
    assert docker_args[:2] == ["run", "--rm"]
    assert "hummat/mini-mesh:test" in docker_args
    assert f"{data_dir.resolve()}:/data" in docker_args
    assert f"{repo_root}:/app" in docker_args
    assert "/app/scripts/run.sh" in docker_args
    assert f"/data/{input_path.name}" in docker_args
    assert "video" in docker_args
    assert "--fps" in docker_args
    assert "1" in docker_args
    command_display = next(
        arg for arg in docker_args if arg.startswith("MINI_MESH_COMMAND_DISPLAY=")
    )
    assert "docker/run.sh" in command_display
    assert "video" in command_display
    assert "--fps" in command_display
    assert "-it" not in docker_args


def test_run_wrapper_masks_host_checkout_dependency_paths(tmp_path: Path) -> None:
    """Mounted repo scripts should still use the container Python and system deps."""
    repo_root = Path(__file__).resolve().parents[1]
    input_path = tmp_path / "input.mp4"
    input_path.write_bytes(b"")

    result, docker_args, _ = _run_wrapper(
        repo_root,
        "run.sh",
        [str(input_path), "--help"],
        tmp_path,
        env_overrides={"MINI_MESH_IMAGE": "hummat/mini-mesh:test"},
    )

    assert result.returncode == 0, result.stderr
    assert f"{repo_root}:/app" in docker_args
    assert "/app/scripts/run.sh" in docker_args
    assert "MINI_MESH_VENV_BIN=/opt/conda/bin" in docker_args
    assert "MINI_MESH_LOCAL_PREFIX=/usr/local" in docker_args
    assert "USER=mini-mesh" in docker_args
    assert "LOGNAME=mini-mesh" in docker_args
    assert "TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor" in docker_args


def test_run_wrapper_forwards_hugging_face_credentials(tmp_path: Path) -> None:
    """Gated SAM 3 weights need the host token without putting its value on the command line."""
    repo_root = Path(__file__).resolve().parents[1]
    input_path = tmp_path / "input.mp4"
    input_path.write_bytes(b"")

    result, docker_args, _ = _run_wrapper(
        repo_root,
        "run.sh",
        [str(input_path), "--help"],
        tmp_path,
        env_overrides={"MINI_MESH_IMAGE": "hummat/mini-mesh:test", "HF_TOKEN": "hf_secret"},
    )

    assert result.returncode == 0, result.stderr
    assert "HF_TOKEN" in docker_args
    assert not any("hf_secret" in arg for arg in docker_args)
    # HF_HOME inside the mounted host cache picks up the token from `hf auth login`
    # and keeps downloaded weights across runs.
    assert "HF_HOME=/.cache/huggingface" in docker_args
    assert f"{Path.home()}/.cache:/.cache" in docker_args


def test_run_wrapper_can_use_baked_image_scripts(tmp_path: Path) -> None:
    """Image app mode should not bind-mount the checkout."""
    repo_root = Path(__file__).resolve().parents[1]
    input_path = tmp_path / "input.mp4"
    input_path.write_bytes(b"")

    result, docker_args, _ = _run_wrapper(
        repo_root,
        "run.sh",
        [str(input_path), "--help"],
        tmp_path,
        env_overrides={
            "MINI_MESH_IMAGE": "hummat/mini-mesh:test",
            "MINI_MESH_DOCKER_APP": "image",
        },
    )

    assert result.returncode == 0, result.stderr
    assert f"{repo_root}:/app" not in docker_args
    assert "/opt/mini-mesh/scripts/run.sh" in docker_args


def test_run_wrapper_mounts_sdfstudio_checkout_over_installed_copy(tmp_path: Path) -> None:
    """A fork checkout must replace the packages Python imports, or runs use the image's code."""
    repo_root = Path(__file__).resolve().parents[1]
    input_path = tmp_path / "input.mp4"
    input_path.write_bytes(b"")
    checkout = tmp_path / "sdfstudio"
    (checkout / "sdfstudio").mkdir(parents=True)
    (checkout / "scripts").mkdir()
    sdfstudio_mount = f"{checkout}/sdfstudio:/opt/conda/lib/python3.11/site-packages/sdfstudio:ro"
    scripts_mount = f"{checkout}/scripts:/opt/conda/lib/python3.11/site-packages/scripts:ro"

    result, docker_args, _ = _run_wrapper(
        repo_root,
        "run.sh",
        [str(input_path), "--help"],
        tmp_path,
        env_overrides={
            "MINI_MESH_IMAGE": "hummat/mini-mesh:test",
            "MINI_MESH_SDFSTUDIO_SRC": str(checkout),
        },
    )

    assert result.returncode == 0, result.stderr
    assert scripts_mount in docker_args
    # docker reads options only before the image name
    assert docker_args.index(sdfstudio_mount) < docker_args.index("hummat/mini-mesh:test")


def test_wrapper_uses_latest_by_default_even_when_local_image_exists(tmp_path: Path) -> None:
    """A stale local image should not silently override the release image."""
    repo_root = Path(__file__).resolve().parents[1]
    input_path = tmp_path / "input.mp4"
    input_path.write_bytes(b"")

    result, docker_args, _ = _run_wrapper(
        repo_root,
        "run.sh",
        [str(input_path), "--help"],
        tmp_path,
        local_exists=True,
    )

    assert result.returncode == 0, result.stderr
    assert "hummat/mini-mesh:latest" in docker_args
    assert "hummat/mini-mesh:local" not in docker_args
    assert "Using local Docker image" not in result.stderr


def test_wrapper_can_opt_into_local_image(tmp_path: Path) -> None:
    """Local image selection should be explicit."""
    repo_root = Path(__file__).resolve().parents[1]
    input_path = tmp_path / "input.mp4"
    input_path.write_bytes(b"")

    result, docker_args, _ = _run_wrapper(
        repo_root,
        "run.sh",
        [str(input_path), "--help"],
        tmp_path,
        local_exists=True,
        env_overrides={"MINI_MESH_USE_LOCAL_IMAGE": "1"},
    )

    assert result.returncode == 0, result.stderr
    assert "hummat/mini-mesh:local" in docker_args
    assert "Using local Docker image: hummat/mini-mesh:local" in result.stderr


def test_wrapper_errors_when_local_image_requested_but_missing(tmp_path: Path) -> None:
    """Explicit local image mode should fail loudly if the image is absent."""
    repo_root = Path(__file__).resolve().parents[1]
    input_path = tmp_path / "input.mp4"
    input_path.write_bytes(b"")

    result, docker_args, _ = _run_wrapper(
        repo_root,
        "run.sh",
        [str(input_path), "--help"],
        tmp_path,
        local_exists=False,
        env_overrides={"MINI_MESH_USE_LOCAL_IMAGE": "1"},
    )

    assert result.returncode != 0
    assert not docker_args
    assert "hummat/mini-mesh:local does not exist" in result.stderr


def test_explicit_image_overrides_local_auto_selection(tmp_path: Path) -> None:
    """MINI_MESH_IMAGE should take precedence over local image detection."""
    repo_root = Path(__file__).resolve().parents[1]
    input_path = tmp_path / "input.mp4"
    input_path.write_bytes(b"")

    result, docker_args, _ = _run_wrapper(
        repo_root,
        "run.sh",
        [str(input_path), "--help"],
        tmp_path,
        local_exists=True,
        env_overrides={"MINI_MESH_IMAGE": "example/image:tag"},
    )

    assert result.returncode == 0, result.stderr
    assert "example/image:tag" in docker_args
    assert "hummat/mini-mesh:local" not in docker_args


def test_x11_auto_mode_allows_and_revokes_access(tmp_path: Path) -> None:
    """X11 auto mode should clean up the xhost permission it adds."""
    repo_root = Path(__file__).resolve().parents[1]
    input_path = tmp_path / "input.mp4"
    input_path.write_bytes(b"")

    result, docker_args, xhost_calls = _run_wrapper(
        repo_root,
        "run.sh",
        [str(input_path), "--help"],
        tmp_path,
        env_overrides={
            "MINI_MESH_IMAGE": "hummat/mini-mesh:test",
            "MINI_MESH_DOCKER_X11": "auto",
        },
    )

    assert result.returncode == 0, result.stderr
    assert "-e" in docker_args
    assert "DISPLAY=:99" in docker_args
    assert "/tmp/.X11-unix:/tmp/.X11-unix" in docker_args
    assert "+local:" in xhost_calls
    assert "-local:" in xhost_calls


def test_start_wrapper_passes_optional_command(tmp_path: Path) -> None:
    """docker/start.sh should allow a command after the input path."""
    repo_root = Path(__file__).resolve().parents[1]
    input_path = tmp_path / "input.mp4"
    input_path.write_bytes(b"")

    result, docker_args, _ = _run_wrapper(
        repo_root,
        "start.sh",
        [str(input_path), "python", "-c", "print('ok')"],
        tmp_path,
        env_overrides={"MINI_MESH_IMAGE": "hummat/mini-mesh:test"},
    )

    assert result.returncode == 0, result.stderr
    assert "python" in docker_args
    assert "-c" in docker_args
    assert "print('ok')" in docker_args
