"""Lightweight behavioural tests for Bash scripts.

These tests stub external binaries so we can exercise the CLI plumbing
without requiring COLMAP, ffmpeg, nerfstudio, GPUs, etc.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import pytest


def _run_script(
    repo_root: Path,
    script_rel_path: str,
    args: list[str],
    env_overrides: dict[str, str] | None = None,
    cwd: Path | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run a Bash script from the repository with a minimal environment."""
    cmd = ["bash", str(repo_root / script_rel_path), *args]
    env = os.environ.copy()
    env.setdefault("MINI_MESH_LOCAL_PREFIX", str(repo_root / ".local-does-not-exist-for-tests"))
    env.setdefault("MINI_MESH_VENV_BIN", str(repo_root / ".venv-does-not-exist-for-tests" / "bin"))
    if env_overrides:
        env.update(env_overrides)
    return subprocess.run(
        cmd,
        env=env,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )


def _make_simple_stub(bin_dir: Path, name: str, log_path: Path) -> None:
    """Create a simple stub that logs its invocation and exits successfully."""
    bin_dir.mkdir(parents=True, exist_ok=True)
    script_path = bin_dir / name
    script_body = "\n".join(
        [
            "#!/usr/bin/env bash",
            f'echo "$0 $*" >> "{log_path}"',
        ]
    )
    script_path.write_text(script_body, encoding="utf-8")
    script_path.chmod(0o755)


def _save_checkpoint(path: Path) -> None:
    """A checkpoint as complete as a trainer leaves it: torch writes zip archives."""
    zipfile.ZipFile(path, "w").close()


class TestFfmpegScript:
    """Tests for scripts/ffmpeg.sh."""

    def test_ffmpeg_invocation_and_args(self, tmp_path: Path) -> None:
        """ffmpeg.sh should call ffmpeg with expected filters and create images dir."""
        repo_root = Path(__file__).resolve().parents[1]
        video_path = tmp_path / "video.mp4"
        video_path.write_bytes(b"dummy")

        log_path = tmp_path / "stub_ffmpeg.log"
        bin_dir = tmp_path / "bin"
        _make_simple_stub(bin_dir, "ffmpeg", log_path)

        env_overrides = {
            "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
        }

        result = _run_script(
            repo_root,
            "scripts/ffmpeg.sh",
            [
                str(video_path),
                "--fps",
                "3",
                "--time_slice",
                "1,2",
                "--hdr",
                "--uniform",
                "--overwrite",
            ],
            env_overrides,
        )
        assert result.returncode == 0, result.stderr

        images_dir = tmp_path / "images"
        assert images_dir.is_dir()

        log = log_path.read_text(encoding="utf-8")
        assert "ffmpeg" in log
        assert "-i" in log
        assert str(video_path) in log
        assert "fps=3" in log
        assert "between(t,1,2)" in log

    def test_ffmpeg_extracts_the_frames_sharp_frames_picks(self, tmp_path: Path) -> None:
        """By default one window is scored per output frame and exactly the picked frames of the
        time slice are extracted."""
        repo_root = Path(__file__).resolve().parents[1]
        video_path = tmp_path / "video.mp4"
        video_path.write_bytes(b"dummy")

        log_path = tmp_path / "stub.log"
        bin_dir = tmp_path / "bin"
        _make_simple_stub(bin_dir, "ffmpeg", log_path)
        python = bin_dir / "python3"
        python.write_text(
            f'#!/usr/bin/env bash\necho "python3 $*" >> "{log_path}"\n'
            '[[ "$1" == *sharp_frames.py ]] && printf "2\\n7\\n13\\n"\nexit 0\n',
            encoding="utf-8",
        )
        python.chmod(0o755)

        result = _run_script(
            repo_root,
            "scripts/ffmpeg.sh",
            [str(video_path), "--fps", "1.5", "--time_slice", "1,3", "--overwrite"],
            {"PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}"},
        )
        assert result.returncode == 0, result.stderr

        log = log_path.read_text(encoding="utf-8")
        assert f"sharp_frames.py {video_path} --windows 3 --time_slice 1,3" in log
        assert "select='between(t,1,3)',select='((eq(n,2)+eq(n,7))+eq(n,13))'" in log
        assert "fps=" not in log

    @pytest.mark.skipif(
        shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="needs ffmpeg"
    )
    def test_ffmpeg_extracts_more_picked_frames_than_ffmpeg_nests(self, tmp_path: Path) -> None:
        """Recent ffmpeg refuses select expressions nested deeper than 100; 150 picked frames
        must still all come out."""
        repo_root = Path(__file__).resolve().parents[1]
        video_path = tmp_path / "video.mp4"
        subprocess.run(
            ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=32x32:rate=30:duration=10"]
            + ["-pix_fmt", "yuv420p", str(video_path)],
            check=True,
        )
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir()
        python = bin_dir / "python3"
        python.write_text(
            '#!/usr/bin/env bash\n[[ "$1" == *sharp_frames.py ]] && seq 0 2 298\nexit 0\n',
            encoding="utf-8",
        )
        python.chmod(0o755)

        result = _run_script(
            repo_root,
            "scripts/ffmpeg.sh",
            [str(video_path), "--fps", "15", "--overwrite"],
            {"PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}"},
        )
        assert result.returncode == 0, result.stderr
        assert len(list((tmp_path / "images").iterdir())) == 150

    @pytest.mark.skipif(
        shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="needs ffmpeg"
    )
    def test_ffmpeg_shots_names_the_frames_by_shot(self, tmp_path: Path) -> None:
        """A red shot of two seconds and a white one of one share six frames as 4 and 2."""
        repo_root = Path(__file__).resolve().parents[1]
        video_path = tmp_path / "video.mp4"
        subprocess.run(
            ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=red:s=64x64:r=10:d=2"]
            + ["-f", "lavfi", "-i", "color=white:s=64x64:r=10:d=1", "-filter_complex", "concat"]
            + ["-pix_fmt", "yuv420p", str(video_path)],
            check=True,
        )

        result = _run_script(
            repo_root, "scripts/ffmpeg.sh", [str(video_path), "--fps", "2", "--shots"]
        )

        assert result.returncode == 0, result.stderr
        assert sorted(path.name for path in (tmp_path / "images").iterdir()) == [
            *(f"s01_{i:04d}.jpg" for i in range(1, 5)),
            *(f"s02_{i:04d}.jpg" for i in range(1, 3)),
        ]

    def test_ffmpeg_frames_target_uses_video_duration(self, tmp_path: Path) -> None:
        """--frames should convert a target frame count to an ffmpeg fps filter."""
        repo_root = Path(__file__).resolve().parents[1]
        video_path = tmp_path / "video.mp4"
        video_path.write_bytes(b"dummy")

        log_path = tmp_path / "stub_ffmpeg_frames.log"
        bin_dir = tmp_path / "bin"
        _make_simple_stub(bin_dir, "ffmpeg", log_path)
        ffprobe = bin_dir / "ffprobe"
        ffprobe.write_text("#!/usr/bin/env bash\necho 10.000000\n", encoding="utf-8")
        ffprobe.chmod(0o755)

        env_overrides = {
            "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
        }

        result = _run_script(
            repo_root,
            "scripts/ffmpeg.sh",
            [str(video_path), "--frames", "30", "--uniform", "--overwrite"],
            env_overrides,
        )
        assert result.returncode == 0, result.stderr

        log = log_path.read_text(encoding="utf-8")
        assert "fps=3.000000" in log

    def test_ffmpeg_rejects_fps_and_frames_together(self, tmp_path: Path) -> None:
        """--fps and --frames describe the same sampling choice and should not be combined."""
        repo_root = Path(__file__).resolve().parents[1]
        video_path = tmp_path / "video.mp4"
        video_path.write_bytes(b"dummy")

        log_path = tmp_path / "stub_ffmpeg_reject_frames.log"
        bin_dir = tmp_path / "bin"
        _make_simple_stub(bin_dir, "ffmpeg", log_path)

        env_overrides = {
            "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
        }

        result = _run_script(
            repo_root,
            "scripts/ffmpeg.sh",
            [str(video_path), "--fps", "2", "--frames", "30", "--overwrite"],
            env_overrides,
        )
        assert result.returncode != 0
        assert "--fps and --frames cannot be used together" in result.stderr

    def test_ffmpeg_max_frames_caps_requested_fps(self, tmp_path: Path) -> None:
        """--max-frames should lower FPS only when the requested FPS would exceed the cap."""
        repo_root = Path(__file__).resolve().parents[1]
        video_path = tmp_path / "video.mp4"
        video_path.write_bytes(b"dummy")

        log_path = tmp_path / "stub_ffmpeg_max_frames.log"
        bin_dir = tmp_path / "bin"
        _make_simple_stub(bin_dir, "ffmpeg", log_path)
        ffprobe = bin_dir / "ffprobe"
        ffprobe.write_text("#!/usr/bin/env bash\necho 10.000000\n", encoding="utf-8")
        ffprobe.chmod(0o755)

        env_overrides = {
            "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
        }

        result = _run_script(
            repo_root,
            "scripts/ffmpeg.sh",
            [str(video_path), "--fps", "10", "--max-frames", "30", "--uniform", "--overwrite"],
            env_overrides,
        )
        assert result.returncode == 0, result.stderr

        log = log_path.read_text(encoding="utf-8")
        assert "fps=3.000000" in log

    def test_ffmpeg_rejects_frames_and_max_frames_together(self, tmp_path: Path) -> None:
        """--frames and --max-frames are two frame-budget modes and should not be combined."""
        repo_root = Path(__file__).resolve().parents[1]
        video_path = tmp_path / "video.mp4"
        video_path.write_bytes(b"dummy")

        log_path = tmp_path / "stub_ffmpeg_reject_max_frames.log"
        bin_dir = tmp_path / "bin"
        _make_simple_stub(bin_dir, "ffmpeg", log_path)

        env_overrides = {
            "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
        }

        result = _run_script(
            repo_root,
            "scripts/ffmpeg.sh",
            [str(video_path), "--frames", "30", "--max-frames", "60", "--overwrite"],
            env_overrides,
        )
        assert result.returncode != 0
        assert "--frames and --max-frames cannot be used together" in result.stderr


class TestEnvBootstrap:
    """Tests for scripts/env.sh local dependency bootstrap."""

    def test_env_bootstrap_prefers_local_prefix(self, tmp_path: Path) -> None:
        """env.sh should put local build outputs before stale user binaries."""
        repo_root = Path(__file__).resolve().parents[1]
        prefix = tmp_path / "mini-mesh"
        venv_bin = tmp_path / "venv" / "bin"
        (prefix / "bin").mkdir(parents=True)
        (prefix / "lib").mkdir()
        (prefix / "lib64").mkdir()
        venv_bin.mkdir(parents=True)
        command = (
            "source scripts/env.sh; "
            'printf \'%s\n%s\n%s\n\' "$PATH" "$LD_LIBRARY_PATH" "$CMAKE_PREFIX_PATH"'
        )

        result = subprocess.run(
            [
                "bash",
                "-c",
                command,
            ],
            cwd=repo_root,
            env={
                **os.environ,
                "MINI_MESH_LOCAL_PREFIX": str(prefix),
                "MINI_MESH_VENV_BIN": str(venv_bin),
                "PATH": "/stale/bin:/usr/bin",
                "LD_LIBRARY_PATH": "/cuda/lib64",
                "CMAKE_PREFIX_PATH": "/other/prefix",
            },
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )

        assert result.returncode == 0, result.stderr
        path, ld_library_path, cmake_prefix_path = result.stdout.splitlines()
        assert path.startswith(f"{prefix / 'bin'}:{venv_bin}:")
        assert ld_library_path.startswith(f"{prefix / 'lib'}:{prefix / 'lib64'}:")
        assert cmake_prefix_path.startswith(f"{prefix}:")

    def test_env_bootstrap_warns_for_explicit_missing_local_prefix(self, tmp_path: Path) -> None:
        """An explicitly configured but missing prefix should fail loudly enough to diagnose."""
        repo_root = Path(__file__).resolve().parents[1]
        missing_prefix = tmp_path / "missing-prefix"

        result = subprocess.run(
            [
                "bash",
                "-c",
                "source scripts/env.sh; printf '%s' \"$PATH\"",
            ],
            cwd=repo_root,
            env={
                **os.environ,
                "MINI_MESH_LOCAL_PREFIX": str(missing_prefix),
                "MINI_MESH_VENV_BIN": str(tmp_path / "missing-venv" / "bin"),
                "PATH": "/usr/bin",
            },
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )

        assert result.returncode == 0
        assert result.stdout == "/usr/bin"
        assert f"MINI_MESH_LOCAL_PREFIX is set but missing: {missing_prefix}" in result.stderr
        assert "Run 'make build' or unset MINI_MESH_LOCAL_PREFIX." in result.stderr

    def test_env_bootstrap_enables_python_startup_hooks(self, tmp_path: Path) -> None:
        """env.sh should expose mini-mesh Python startup hooks to child commands."""
        repo_root = Path(__file__).resolve().parents[1]
        existing_pythonpath = tmp_path / "existing-pythonpath"

        result = subprocess.run(
            [
                "bash",
                "-c",
                "source scripts/env.sh; printf '%s' \"$PYTHONPATH\"",
            ],
            cwd=repo_root,
            env={
                **os.environ,
                "MINI_MESH_LOCAL_PREFIX": str(tmp_path / "missing-prefix"),
                "MINI_MESH_VENV_BIN": str(tmp_path / "missing-venv" / "bin"),
                "PYTHONPATH": str(existing_pythonpath),
            },
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )

        assert result.returncode == 0
        assert result.stdout.startswith(f"{repo_root / 'scripts' / 'python'}:")
        assert result.stdout.endswith(str(existing_pythonpath))

    def test_python_startup_sets_torch_matmul_precision(self, tmp_path: Path) -> None:
        """Python commands launched through env.sh should enable TF32 matmul by default."""
        repo_root = Path(__file__).resolve().parents[1]
        fake_torch_dir = tmp_path / "fake" / "torch"
        fake_torch_dir.mkdir(parents=True)
        precision_log = tmp_path / "precision.log"
        (fake_torch_dir / "__init__.py").write_text(
            "\n".join(
                [
                    "import os",
                    "from pathlib import Path",
                    "",
                    "def set_float32_matmul_precision(precision):",
                    "    Path(os.environ['MINI_MESH_TORCH_PRECISION_LOG']).write_text(precision)",
                ]
            ),
            encoding="utf-8",
        )

        result = subprocess.run(
            [
                "bash",
                "-c",
                "source scripts/env.sh; python -c 'pass'",
            ],
            cwd=repo_root,
            env={
                **os.environ,
                "MINI_MESH_LOCAL_PREFIX": str(tmp_path / "missing-prefix"),
                "MINI_MESH_VENV_BIN": str(tmp_path / "missing-venv" / "bin"),
                "MINI_MESH_TORCH_PRECISION_LOG": str(precision_log),
                "PYTHONPATH": str(tmp_path / "fake"),
            },
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )

        assert result.returncode == 0, result.stderr
        assert precision_log.read_text(encoding="utf-8") == "high"

    def test_python_startup_can_disable_torch_matmul_precision(self, tmp_path: Path) -> None:
        """Users should be able to opt out of the default matmul precision hook."""
        repo_root = Path(__file__).resolve().parents[1]
        fake_torch_dir = tmp_path / "fake" / "torch"
        fake_torch_dir.mkdir(parents=True)
        precision_log = tmp_path / "precision.log"
        (fake_torch_dir / "__init__.py").write_text(
            "\n".join(
                [
                    "import os",
                    "from pathlib import Path",
                    "",
                    "def set_float32_matmul_precision(precision):",
                    "    Path(os.environ['MINI_MESH_TORCH_PRECISION_LOG']).write_text(precision)",
                ]
            ),
            encoding="utf-8",
        )

        result = subprocess.run(
            [
                "bash",
                "-c",
                "source scripts/env.sh; python -c 'pass'",
            ],
            cwd=repo_root,
            env={
                **os.environ,
                "MINI_MESH_FLOAT32_MATMUL_PRECISION": "default",
                "MINI_MESH_LOCAL_PREFIX": str(tmp_path / "missing-prefix"),
                "MINI_MESH_VENV_BIN": str(tmp_path / "missing-venv" / "bin"),
                "MINI_MESH_TORCH_PRECISION_LOG": str(precision_log),
                "PYTHONPATH": str(tmp_path / "fake"),
            },
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )

        assert result.returncode == 0, result.stderr
        assert not precision_log.exists()


class TestBatchScript:
    """Tests for scripts/batch.sh video batching."""

    @staticmethod
    def _make_batch_repo(tmp_path: Path, source_repo: Path, log_path: Path) -> Path:
        batch_repo = tmp_path / "batch-repo"
        scripts_dir = batch_repo / "scripts"
        docker_dir = batch_repo / "docker"
        scripts_dir.mkdir(parents=True)
        docker_dir.mkdir()
        batch_script = scripts_dir / "batch.sh"
        batch_script.write_text(
            (source_repo / "scripts" / "batch.sh").read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        batch_script.chmod(0o755)
        TestBatchScript._make_runner_stub(scripts_dir / "run.sh", log_path)
        TestBatchScript._make_runner_stub(docker_dir / "run.sh", log_path)
        return batch_repo

    @staticmethod
    def _make_runner_stub(path: Path, log_path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            "\n".join(
                [
                    "#!/usr/bin/env bash",
                    f'echo "$0 $*" >> "{log_path}"',
                ]
            ),
            encoding="utf-8",
        )
        path.chmod(0o755)

    def test_batch_local_stages_each_video_and_forwards_pipeline_args(self, tmp_path: Path) -> None:
        """Local mode should run scripts/run.sh once per top-level video."""
        repo_root = Path(__file__).resolve().parents[1]
        video_dir = tmp_path / "videos"
        video_dir.mkdir()
        first = video_dir / "alpha.mp4"
        second = video_dir / "beta.MOV"
        first.write_bytes(b"alpha")
        second.write_bytes(b"beta")
        (video_dir / "notes.txt").write_text("ignore", encoding="utf-8")

        log_path = tmp_path / "batch_local.log"
        batch_repo = self._make_batch_repo(tmp_path, repo_root, log_path)
        result = _run_script(
            batch_repo,
            "scripts/batch.sh",
            [
                "--runner",
                "local",
                str(video_dir),
                "--",
                "video",
                "--fps",
                "4",
                "train",
                "--model",
                "splatfacto-mcmc",
            ],
        )

        assert result.returncode == 0, result.stderr
        assert (video_dir / "alpha" / "alpha.mp4").is_file()
        assert (video_dir / "beta" / "beta.MOV").is_file()
        assert (video_dir / "alpha" / "alpha.mp4").samefile(first)
        assert (video_dir / "beta" / "beta.MOV").samefile(second)

        log = log_path.read_text(encoding="utf-8")
        assert (
            f"{video_dir / 'alpha' / 'alpha.mp4'} video --fps 4 train --model splatfacto-mcmc"
            in log
        )
        assert (
            f"{video_dir / 'beta' / 'beta.MOV'} video --fps 4 train --model splatfacto-mcmc" in log
        )

    def test_batch_docker_uses_docker_wrapper_by_default(self, tmp_path: Path) -> None:
        """Docker mode should run docker/run.sh unless overridden."""
        repo_root = Path(__file__).resolve().parents[1]
        video_dir = tmp_path / "videos"
        work_root = tmp_path / "work"
        video_dir.mkdir()
        (video_dir / "scene.mp4").write_bytes(b"scene")

        log_path = tmp_path / "batch_docker.log"
        batch_repo = self._make_batch_repo(tmp_path, repo_root, log_path)
        result = _run_script(
            batch_repo,
            "scripts/batch.sh",
            [
                "--work-root",
                str(work_root),
                str(video_dir),
                "--",
                "video",
                "--fps",
                "2",
            ],
        )

        assert result.returncode == 0, result.stderr
        log = log_path.read_text(encoding="utf-8")
        assert f"{work_root / 'scene' / 'scene.mp4'} video --fps 2" in log

    def test_batch_accepts_explicit_video_list(self, tmp_path: Path) -> None:
        """Explicit video inputs should avoid scanning unrelated files."""
        repo_root = Path(__file__).resolve().parents[1]
        video_dir = tmp_path / "videos"
        video_dir.mkdir()
        first = video_dir / "alpha.mp4"
        second = video_dir / "beta.mkv"
        ignored = video_dir / "ignored.mov"
        first.write_bytes(b"alpha")
        second.write_bytes(b"beta")
        ignored.write_bytes(b"ignored")

        log_path = tmp_path / "batch_explicit.log"
        batch_repo = self._make_batch_repo(tmp_path, repo_root, log_path)
        result = _run_script(
            batch_repo,
            "scripts/batch.sh",
            [
                "--runner",
                "local",
                str(first),
                str(second),
                "--",
                "video",
                "--fps",
                "3",
            ],
        )

        assert result.returncode == 0, result.stderr
        assert (video_dir / "alpha" / "alpha.mp4").samefile(first)
        assert (video_dir / "beta" / "beta.mkv").samefile(second)
        assert not (video_dir / "ignored").exists()

        log = log_path.read_text(encoding="utf-8")
        assert f"{video_dir / 'alpha' / 'alpha.mp4'} video --fps 3" in log
        assert f"{video_dir / 'beta' / 'beta.mkv'} video --fps 3" in log
        assert "ignored.mov" not in log

    def test_batch_explicit_video_list_requires_work_root_for_mixed_parents(
        self, tmp_path: Path
    ) -> None:
        """Explicit video lists from different dirs need an unambiguous work root."""
        repo_root = Path(__file__).resolve().parents[1]
        first_dir = tmp_path / "first"
        second_dir = tmp_path / "second"
        first_dir.mkdir()
        second_dir.mkdir()
        first = first_dir / "alpha.mp4"
        second = second_dir / "beta.mp4"
        first.write_bytes(b"alpha")
        second.write_bytes(b"beta")

        batch_repo = self._make_batch_repo(tmp_path, repo_root, tmp_path / "unused.log")
        result = _run_script(
            batch_repo,
            "scripts/batch.sh",
            [
                "--runner",
                "local",
                str(first),
                str(second),
                "--",
                "video",
                "--fps",
                "1",
            ],
        )

        assert result.returncode != 0
        assert (
            "--work-root is required when explicit input paths are from different directories"
            in result.stderr
        )

    def test_batch_explicit_video_list_uses_work_root_for_mixed_parents(
        self, tmp_path: Path
    ) -> None:
        """A work root makes mixed-parent explicit inputs deterministic."""
        repo_root = Path(__file__).resolve().parents[1]
        first_dir = tmp_path / "first"
        second_dir = tmp_path / "second"
        work_root = tmp_path / "work"
        first_dir.mkdir()
        second_dir.mkdir()
        first = first_dir / "alpha.mp4"
        second = second_dir / "beta.mp4"
        first.write_bytes(b"alpha")
        second.write_bytes(b"beta")

        log_path = tmp_path / "batch_mixed_work_root.log"
        batch_repo = self._make_batch_repo(tmp_path, repo_root, log_path)
        result = _run_script(
            batch_repo,
            "scripts/batch.sh",
            [
                "--runner",
                "local",
                "--work-root",
                str(work_root),
                str(first),
                str(second),
                "--",
                "process",
                "--skip",
            ],
        )

        assert result.returncode == 0, result.stderr
        assert (work_root / "alpha" / "alpha.mp4").samefile(first)
        assert (work_root / "beta" / "beta.mp4").samefile(second)

        log = log_path.read_text(encoding="utf-8")
        assert f"{work_root / 'alpha' / 'alpha.mp4'} process --skip" in log
        assert f"{work_root / 'beta' / 'beta.mp4'} process --skip" in log

    def test_batch_copy_mode_is_idempotent_for_existing_copy(self, tmp_path: Path) -> None:
        """Copy mode should allow reruns when the staged copy matches the source."""
        repo_root = Path(__file__).resolve().parents[1]
        video_dir = tmp_path / "videos"
        work_root = tmp_path / "work"
        video_dir.mkdir()
        source = video_dir / "scene.mp4"
        source.write_bytes(b"scene")
        staged = work_root / "scene" / "scene.mp4"
        staged.parent.mkdir(parents=True)
        staged.write_bytes(b"scene")

        log_path = tmp_path / "batch_copy.log"
        batch_repo = self._make_batch_repo(tmp_path, repo_root, log_path)
        result = _run_script(
            batch_repo,
            "scripts/batch.sh",
            [
                "--runner",
                "local",
                "--copy",
                "--work-root",
                str(work_root),
                str(video_dir),
                "--",
                "train",
                "--skip",
            ],
        )

        assert result.returncode == 0, result.stderr
        assert staged.read_bytes() == b"scene"
        assert not staged.samefile(source)

    def test_batch_copy_mode_rejects_different_existing_copy(self, tmp_path: Path) -> None:
        """Copy mode should not silently clobber a different staged file."""
        repo_root = Path(__file__).resolve().parents[1]
        video_dir = tmp_path / "videos"
        work_root = tmp_path / "work"
        video_dir.mkdir()
        source = video_dir / "scene.mp4"
        source.write_bytes(b"new")
        staged = work_root / "scene" / "scene.mp4"
        staged.parent.mkdir(parents=True)
        staged.write_bytes(b"old")

        batch_repo = self._make_batch_repo(tmp_path, repo_root, tmp_path / "unused.log")
        result = _run_script(
            batch_repo,
            "scripts/batch.sh",
            [
                "--runner",
                "local",
                "--copy",
                "--work-root",
                str(work_root),
                str(video_dir),
                "--",
                "train",
                "--skip",
            ],
        )

        assert result.returncode != 0
        assert f"Work video exists with different contents: {staged}" in result.stderr
        assert staged.read_bytes() == b"old"

    def test_batch_rejects_duplicate_video_stems(self, tmp_path: Path) -> None:
        """Duplicate stems would share a work dir, so fail before running anything."""
        repo_root = Path(__file__).resolve().parents[1]
        video_dir = tmp_path / "videos"
        video_dir.mkdir()
        (video_dir / "scene.mp4").write_bytes(b"mp4")
        (video_dir / "scene.mov").write_bytes(b"mov")

        batch_repo = self._make_batch_repo(tmp_path, repo_root, tmp_path / "unused.log")
        result = _run_script(
            batch_repo,
            "scripts/batch.sh",
            [
                "--runner",
                "local",
                str(video_dir),
                "--",
                "video",
                "--fps",
                "1",
            ],
        )

        assert result.returncode != 0
        assert "Multiple inputs share the stem 'scene'" in result.stderr

    def test_batch_runs_photo_folders_and_goes_on_after_a_failure(self, tmp_path: Path) -> None:
        """A folder of photos is its own project, one with images/ runs on those; one failing does
        not stop the next, and the status says so."""
        repo_root = Path(__file__).resolve().parents[1]
        figures = tmp_path / "figures"
        (figures / "alpha").mkdir(parents=True)
        (figures / "alpha" / "01.jpg").write_bytes(b"a")
        (figures / "beta" / "images").mkdir(parents=True)
        (figures / "beta" / "images" / "01.png").write_bytes(b"b")

        log_path = tmp_path / "batch_photos.log"
        batch_repo = self._make_batch_repo(tmp_path, repo_root, log_path)
        runner = batch_repo / "scripts" / "run.sh"
        runner.write_text(runner.read_text() + '\n[[ "$1" != *alpha* ]]\n', encoding="utf-8")
        result = _run_script(
            batch_repo, "scripts/batch.sh", ["--runner", "local", str(figures), "--", "train"]
        )

        assert result.returncode == 1
        assert "1 of 2 failed: alpha" in result.stderr
        log = log_path.read_text(encoding="utf-8")
        assert f"{figures / 'alpha'} train" in log
        assert f"{figures / 'beta' / 'images'} train" in log


class TestSceneScript:
    """Tests for scripts/scene.sh multi-video scene assembly."""

    @staticmethod
    def _make_scene_repo(tmp_path: Path, source_repo: Path, log_path: Path) -> Path:
        scene_repo = tmp_path / "scene-repo"
        scripts_dir = scene_repo / "scripts"
        docker_dir = scene_repo / "docker"
        scripts_dir.mkdir(parents=True)
        docker_dir.mkdir()
        for script_name in ("scene.sh", "ffmpeg.sh", "env.sh", "events.sh"):
            script_path = scripts_dir / script_name
            script_path.write_text(
                (source_repo / "scripts" / script_name).read_text(encoding="utf-8"),
                encoding="utf-8",
            )
            script_path.chmod(0o755)
        TestBatchScript._make_runner_stub(scripts_dir / "run.sh", log_path)
        TestBatchScript._make_runner_stub(docker_dir / "run.sh", log_path)
        return scene_repo

    @staticmethod
    def _make_ffmpeg_stub(bin_dir: Path, log_path: Path) -> None:
        bin_dir.mkdir(parents=True, exist_ok=True)
        ffmpeg = bin_dir / "ffmpeg"
        ffmpeg.write_text(
            "\n".join(
                [
                    "#!/usr/bin/env bash",
                    f'echo "$0 $*" >> "{log_path}"',
                    'template="${@: -1}"',
                    '[[ "$template" == *%04d* ]] || exit 0  # e.g. the -h long option probe',
                    'mkdir -p "$(dirname "$template")"',
                    'printf "frame1" > "${template//%04d/0001}"',
                    'printf "frame2" > "${template//%04d/0002}"',
                ]
            ),
            encoding="utf-8",
        )
        ffmpeg.chmod(0o755)

    def test_scene_assembles_videos_and_runs_pipeline_once(self, tmp_path: Path) -> None:
        """scene.sh should extract all videos into one image scene and run one pipeline."""
        repo_root = Path(__file__).resolve().parents[1]
        videos_dir = tmp_path / "videos"
        work_dir = tmp_path / "scene"
        videos_dir.mkdir()
        first = videos_dir / "alpha.mp4"
        second = videos_dir / "beta.mov"
        first.write_bytes(b"alpha")
        second.write_bytes(b"beta")

        runner_log = tmp_path / "runner.log"
        ffmpeg_log = tmp_path / "ffmpeg.log"
        bin_dir = tmp_path / "bin"
        self._make_ffmpeg_stub(bin_dir, ffmpeg_log)
        scene_repo = self._make_scene_repo(tmp_path, repo_root, runner_log)

        result = _run_script(
            scene_repo,
            "scripts/scene.sh",
            [
                "--runner",
                "local",
                "--work-dir",
                str(work_dir),
                str(first),
                str(second),
                "--",
                "video",
                "--fps",
                "4",
                "--uniform",
                "sfm",
                "--method",
                "glomap",
                "train",
                "--skip",
            ],
            {"PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}"},
        )

        assert result.returncode == 0, result.stderr
        assert (work_dir / "images" / "0001_alpha_0001.jpg").read_text(encoding="utf-8") == "frame1"
        assert (work_dir / "images" / "0001_alpha_0002.jpg").read_text(encoding="utf-8") == "frame2"
        assert (work_dir / "images" / "0002_beta_0001.jpg").read_text(encoding="utf-8") == "frame1"
        assert (work_dir / "images" / "0002_beta_0002.jpg").read_text(encoding="utf-8") == "frame2"

        manifest = (work_dir / ".mini-mesh" / "frame_sources.tsv").read_text(encoding="utf-8")
        assert "image\tsource_video\tsource_frame" in manifest
        assert f"0001_alpha_0001.jpg\t{first}\t0001.jpg" in manifest
        assert f"0002_beta_0002.jpg\t{second}\t0002.jpg" in manifest

        ffmpeg_invocations = ffmpeg_log.read_text(encoding="utf-8")
        assert str(first) in ffmpeg_invocations
        assert str(second) in ffmpeg_invocations
        assert "fps=4" in ffmpeg_invocations

        runner_invocation = runner_log.read_text(encoding="utf-8")
        assert f"{work_dir / 'images'} sfm --method glomap train --skip" in runner_invocation
        assert "video --fps 4" not in runner_invocation

    def test_scene_skips_existing_images_without_overwrite(self, tmp_path: Path) -> None:
        """Existing assembled images should be reused unless --overwrite is set."""
        repo_root = Path(__file__).resolve().parents[1]
        video = tmp_path / "scene.mp4"
        work_dir = tmp_path / "scene"
        images_dir = work_dir / "images"
        images_dir.mkdir(parents=True)
        video.write_bytes(b"scene")
        (images_dir / "existing.jpg").write_text("keep", encoding="utf-8")

        runner_log = tmp_path / "runner.log"
        ffmpeg_log = tmp_path / "ffmpeg.log"
        bin_dir = tmp_path / "bin"
        self._make_ffmpeg_stub(bin_dir, ffmpeg_log)
        scene_repo = self._make_scene_repo(tmp_path, repo_root, runner_log)

        result = _run_script(
            scene_repo,
            "scripts/scene.sh",
            [
                "--runner",
                "local",
                "--work-dir",
                str(work_dir),
                str(video),
                "--",
                "sfm",
                "--skip",
            ],
            {"PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}"},
        )

        assert result.returncode == 0, result.stderr
        assert (images_dir / "existing.jpg").read_text(encoding="utf-8") == "keep"
        assert not ffmpeg_log.exists()
        assert f"{images_dir} sfm --skip" in runner_log.read_text(encoding="utf-8")

    def test_scene_overwrite_rebuilds_images_and_forwards_overwrite(self, tmp_path: Path) -> None:
        """--overwrite should rebuild assembled frames and pass overwrite to the pipeline."""
        repo_root = Path(__file__).resolve().parents[1]
        video = tmp_path / "scene.mp4"
        work_dir = tmp_path / "scene"
        images_dir = work_dir / "images"
        images_dir.mkdir(parents=True)
        video.write_bytes(b"scene")
        (images_dir / "stale.jpg").write_text("stale", encoding="utf-8")
        (work_dir / "sparse").mkdir()
        (work_dir / "database.db").write_text("db", encoding="utf-8")
        (work_dir / "transforms.json").write_text("{}", encoding="utf-8")

        runner_log = tmp_path / "runner.log"
        ffmpeg_log = tmp_path / "ffmpeg.log"
        bin_dir = tmp_path / "bin"
        self._make_ffmpeg_stub(bin_dir, ffmpeg_log)
        scene_repo = self._make_scene_repo(tmp_path, repo_root, runner_log)

        result = _run_script(
            scene_repo,
            "scripts/scene.sh",
            [
                "--runner",
                "local",
                "--overwrite",
                "--work-dir",
                str(work_dir),
                str(video),
                "--",
                "video",
                "--uniform",
                "sfm",
                "--skip",
            ],
            {"PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}"},
        )

        assert result.returncode == 0, result.stderr
        assert not (images_dir / "stale.jpg").exists()
        assert (images_dir / "0001_scene_0001.jpg").is_file()
        assert not (work_dir / "sparse").exists()
        assert not (work_dir / "database.db").exists()
        assert not (work_dir / "transforms.json").exists()
        assert f"{images_dir} --overwrite sfm --skip" in runner_log.read_text(encoding="utf-8")

    def test_scene_rejects_video_output_override(self, tmp_path: Path) -> None:
        """scene.sh owns the shared images directory and should reject ffmpeg output overrides."""
        repo_root = Path(__file__).resolve().parents[1]
        video = tmp_path / "scene.mp4"
        video.write_bytes(b"scene")

        scene_repo = self._make_scene_repo(tmp_path, repo_root, tmp_path / "runner.log")
        result = _run_script(
            scene_repo,
            "scripts/scene.sh",
            [
                "--runner",
                "local",
                "--work-dir",
                str(tmp_path / "scene"),
                str(video),
                "--",
                "video",
                "--images",
                str(tmp_path / "other-images"),
                "sfm",
                "--skip",
            ],
        )

        assert result.returncode != 0
        assert "scene.sh controls the frame output directory" in result.stderr


class TestSfmScript:
    """Tests for scripts/sfm.sh with stubbed COLMAP."""

    @staticmethod
    def _make_colmap_multimodel_stub(
        bin_dir: Path,
        log_path: Path,
        *,
        merge_writes_model: bool,
    ) -> None:
        bin_dir.mkdir(parents=True, exist_ok=True)
        colmap = bin_dir / "colmap"
        merge_block = (
            """
      mkdir -p "$output_path"
      printf "merged-cameras" > "$output_path/cameras.bin"
      printf "merged-images" > "$output_path/images.bin"
      printf "merged-points" > "$output_path/points3D.bin"
      """
            if merge_writes_model
            else """
      input_path2="$(value_for --input_path2 "$@")"
      mkdir -p "$output_path"
      cp -a "$input_path2"/. "$output_path"/
      echo "=> Merge failed" >&2
      """
        )
        colmap.write_text(
            f"""#!/usr/bin/env bash
set -euo pipefail
echo "$0 $*" >> "{log_path}"
cmd="$1"
shift
value_for() {{
  local key="$1"
  shift
  while [[ $# -gt 0 ]]; do
    if [[ "$1" = "$key" ]]; then
      echo "$2"
      return 0
    fi
    shift
  done
  return 1
}}
case "$cmd" in
  mapper)
    output_path="$(value_for --output_path "$@")"
    mkdir -p "$output_path/0" "$output_path/1"
    printf "small-cameras" > "$output_path/0/cameras.bin"
    printf "small-images" > "$output_path/0/images.bin"
    printf "small-points" > "$output_path/0/points3D.bin"
    printf "large-cameras" > "$output_path/1/cameras.bin"
    printf "large-images" > "$output_path/1/images.bin"
    printf "large-points" > "$output_path/1/points3D.bin"
    ;;
  model_analyzer)
    path="$(value_for --path "$@")"
    if [[ -f "$path/images.bin" ]]; then
      case "$(cat "$path/images.bin")" in
        small-images) echo "Registered images: 185" ;;
        large-images) echo "Registered images: 230" ;;
        merged-images) echo "Registered images: 415" ;;
        *) echo "Registered images: 1" ;;
      esac
    else
      case "$path" in
        */0) echo "Registered images: 185" ;;
        */1) echo "Registered images: 230" ;;
        *) echo "Registered images: 415" ;;
      esac
    fi
    ;;
  model_merger)
    output_path="$(value_for --output_path "$@")"
{merge_block}
    ;;
  bundle_adjuster)
    input_path="$(value_for --input_path "$@")"
    if [[ ! -f "$input_path/images.bin" ]]; then
      echo "bundle_adjuster received non-canonical input: $input_path" >&2
      exit 2
    fi
    ;;
esac
""",
            encoding="utf-8",
        )
        colmap.chmod(0o755)

    def test_sfm_calls_colmap_pipeline(self, tmp_path: Path) -> None:
        """sfm.sh should drive the expected COLMAP subcommands."""
        repo_root = Path(__file__).resolve().parents[1]
        images_dir = tmp_path / "images"
        images_dir.mkdir(parents=True, exist_ok=True)

        log_path = tmp_path / "stub_colmap.log"
        bin_dir = tmp_path / "bin"
        self._make_colmap_multimodel_stub(bin_dir, log_path, merge_writes_model=True)

        env_overrides = {
            "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
        }

        result = _run_script(
            repo_root,
            "scripts/sfm.sh",
            [
                str(images_dir),
                "--matcher",
                "exhaustive",
                "--extra",
                "--overwrite",
                "--num_threads",
                "4",
            ],
            env_overrides,
        )
        assert result.returncode == 0, result.stderr

        log = log_path.read_text(encoding="utf-8")
        assert "colmap feature_extractor" in log
        assert "colmap exhaustive_matcher" in log
        assert "colmap mapper" in log
        assert "colmap bundle_adjuster" in log

    def test_sfm_gives_each_shot_a_camera_and_holds_its_distortion(self, tmp_path: Path) -> None:
        """COLMAP adds one camera per feature_extractor call. With the distortion free, its mapper
        placed 10 of 108 real photos; the turntable fallback cannot read several cameras."""
        repo_root = Path(__file__).resolve().parents[1]
        images_dir = tmp_path / "images"
        images_dir.mkdir()
        for name in ("s01_0001.jpg", "s01_0002.jpg", "s02_0001.jpg"):
            (images_dir / name).touch()
        log_path = tmp_path / "stub_colmap.log"
        bin_dir = tmp_path / "bin"
        self._make_colmap_multimodel_stub(bin_dir, log_path, merge_writes_model=True)

        result = _run_script(
            repo_root,
            "scripts/sfm.sh",
            [str(images_dir)],
            {"PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}"},
        )

        assert result.returncode == 0, result.stderr
        calls = log_path.read_text(encoding="utf-8").splitlines()
        lists = [c.split("--image_list_path ")[1] for c in calls if "feature_extractor" in c]
        assert [Path(path).name for path in lists] == ["0001.txt", "0002.txt"]
        (mapping,) = (call for call in calls if "colmap mapper" in call)
        assert "ba_refine_extra_params 0" in mapping
        assert not any("refine_principal_point" in call for call in calls)
        assert not list(tmp_path.glob(".cameras*"))

    def test_sfm_pair_prior_filters_pairs_before_the_final_mapping(self, tmp_path: Path) -> None:
        """--pair-prior maps the gated pairs first, then the pairs that agree with that model."""
        repo_root = Path(__file__).resolve().parents[1]
        images_dir = tmp_path / "images"
        images_dir.mkdir()
        log_path = tmp_path / "stub.log"
        bin_dir = tmp_path / "bin"
        self._make_colmap_multimodel_stub(bin_dir, log_path, merge_writes_model=False)
        (tmp_path / "database.db").write_text("stale", encoding="utf-8")
        colmap = bin_dir / "colmap"
        colmap.write_text(
            colmap.read_text(encoding="utf-8").replace(
                'case "$cmd" in\n',
                'case "$cmd" in\n'
                '  feature_extractor) touch "$(value_for --database_path "$@")" ;;\n',
                1,
            ),
            encoding="utf-8",
        )
        for name in ("python3", "priors-python"):
            stub = bin_dir / name
            stub.write_text(
                f'#!/usr/bin/env bash\necho "{name} $*" >> "{log_path}"\n', encoding="utf-8"
            )
            stub.chmod(0o755)

        result = _run_script(
            repo_root,
            "scripts/sfm.sh",
            [str(images_dir), "--overwrite", "--pair-prior", "mapanything"],
            {
                "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
                "MONO_PRIORS_PYTHON": str(bin_dir / "priors-python"),
            },
        )

        assert result.returncode == 0, result.stderr
        lines = log_path.read_text(encoding="utf-8").splitlines()
        kinds = ("_matcher ", "pair_prior.py ", " mapper ", "bundle_adjuster ")
        steps = [line for line in lines if any(kind in line for kind in kinds)]
        order = (
            "exhaustive_matcher",
            "poses",
            "gate",
            "mapper",
            "consistent",
            "mapper",
            "bundle_adjuster",
            "bundle_adjuster",
        )
        assert len(steps) == len(order), steps
        assert all(f" {word} " in step for word, step in zip(order, steps, strict=True)), steps
        database = str(tmp_path / "database.db")
        assert database not in steps[2] and database not in steps[3], "the gate works on a copy"
        assert f"consistent {database} " in steps[4]
        assert f"--database_path {database} " in steps[5]
        assert not list(tmp_path.glob(".pair-prior*"))

    def test_sfm_pair_prior_refuses_glomap(self, tmp_path: Path) -> None:
        """The pair prior was only measured with COLMAP's mapper on exhaustive matches."""
        repo_root = Path(__file__).resolve().parents[1]
        images_dir = tmp_path / "images"
        images_dir.mkdir()
        bin_dir = tmp_path / "bin"
        self._make_colmap_multimodel_stub(bin_dir, tmp_path / "log", merge_writes_model=False)

        result = _run_script(
            repo_root,
            "scripts/sfm.sh",
            [str(images_dir), "--pair-prior", "mapanything", "--use_glomap"],
            {"PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}"},
        )

        assert result.returncode != 0
        assert "--pair-prior needs the COLMAP mapper" in result.stderr
        assert not (tmp_path / "log").exists()

    def test_sfm_failed_merge_promotes_largest_component(self, tmp_path: Path) -> None:
        """A failed COLMAP model merge should fall back to the largest component."""
        repo_root = Path(__file__).resolve().parents[1]
        images_dir = tmp_path / "images"
        images_dir.mkdir(parents=True, exist_ok=True)

        log_path = tmp_path / "stub_colmap_multimodel.log"
        bin_dir = tmp_path / "bin"
        self._make_colmap_multimodel_stub(bin_dir, log_path, merge_writes_model=False)

        result = _run_script(
            repo_root,
            "scripts/sfm.sh",
            [str(images_dir), "--overwrite"],
            {"PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}"},
        )

        assert result.returncode == 0, result.stderr
        sparse_dir = tmp_path / "sparse"
        assert (sparse_dir / "images.bin").read_text(encoding="utf-8") == "large-images"
        assert not (sparse_dir / "0").exists()
        assert not (sparse_dir / "1").exists()
        assert (
            "Merge failed" in result.stderr
            or "Model merge did not produce a valid model" in result.stdout
        )

    def test_sfm_successful_merge_promotes_merged_model(self, tmp_path: Path) -> None:
        """A successful COLMAP model merge should become the canonical sparse model."""
        repo_root = Path(__file__).resolve().parents[1]
        images_dir = tmp_path / "images"
        images_dir.mkdir(parents=True, exist_ok=True)

        log_path = tmp_path / "stub_colmap_merge.log"
        bin_dir = tmp_path / "bin"
        self._make_colmap_multimodel_stub(bin_dir, log_path, merge_writes_model=True)

        result = _run_script(
            repo_root,
            "scripts/sfm.sh",
            [str(images_dir), "--overwrite"],
            {"PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}"},
        )

        assert result.returncode == 0, result.stderr
        sparse_dir = tmp_path / "sparse"
        assert (sparse_dir / "images.bin").read_text(encoding="utf-8") == "merged-images"
        assert not (sparse_dir / "0").exists()
        assert not (sparse_dir / "1").exists()

    @pytest.mark.parametrize(
        ("registered", "options", "runs_fallback"),
        [
            (5, [], False),
            (4, [], True),
            (0, [], True),  # the mapper found no first image pair
            (10, ["--fallback", "always"], True),
            (4, ["--fallback", "none"], False),
        ],
    )
    def test_sfm_falls_back_only_below_half_of_the_photos(
        self, tmp_path: Path, registered: int, options: list[str], runs_fallback: bool
    ) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        images_dir = tmp_path / "images"
        images_dir.mkdir()
        for i in range(10):
            (images_dir / f"{i:02}.jpg").write_text("dummy", encoding="utf-8")
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir()
        log_path = tmp_path / "python.log"
        (bin_dir / "colmap").write_text(
            "#!/usr/bin/env bash\n"
            'if [ "$1" = mapper ]; then\n'
            f"  [ {registered} -gt 0 ] || exit 1\n"
            '  while [ "$1" != --output_path ]; do shift; done\n'
            '  sparse="$2"\n'
            '  mkdir -p "$sparse/0"\n'
            '  touch "$sparse/0/cameras.bin" "$sparse/0/images.bin" "$sparse/0/points3D.bin"\n'
            'elif [ "$1" = model_analyzer ]; then\n'
            f'  echo "Registered images: {registered}"\n'
            "fi\n",
            encoding="utf-8",
        )
        # The check of a finished model breaks down, which must not cost the model. A second mapping
        # is not taken.
        (bin_dir / "python3").write_text(
            f'#!/usr/bin/env bash\necho "$*" >> "{log_path}"\n'
            '[[ "$*" != *--verify* && "$*" != *--accept* ]]\n',
            encoding="utf-8",
        )
        for stub in bin_dir.iterdir():
            stub.chmod(0o755)

        result = _run_script(
            repo_root,
            "scripts/sfm.sh",
            [str(images_dir), "--overwrite", *options],
            {"PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}"},
        )

        assert result.returncode == 0, result.stderr
        assert runs_fallback or any(tmp_path.rglob("cameras.bin"))
        ran = log_path.read_text().splitlines() if log_path.is_file() else []
        calls = [call for call in ran if "sfm_fallback.py" in call and "--accept" not in call]
        assert any("--verify" not in call for call in calls) is runs_fallback
        # A model that is kept still gets the studio turntable check, unless the fallback is off.
        assert any("--verify" in call for call in calls) is (
            not runs_fallback and "none" not in options
        )

    @pytest.mark.parametrize("accepted", [True, False])
    def test_sfm_maps_again_without_distortion_before_the_fallback(
        self, tmp_path: Path, accepted: bool
    ) -> None:
        """The second model replaces the first only if it is accepted, and then keeps a centred
        principal point; otherwise the fallback runs as before."""
        repo_root = Path(__file__).resolve().parents[1]
        images_dir = tmp_path / "images"
        images_dir.mkdir()
        for i in range(10):
            (images_dir / f"{i:02}.jpg").write_text("dummy", encoding="utf-8")
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir()
        log_path = tmp_path / "stub.log"
        (bin_dir / "colmap").write_text(
            "#!/usr/bin/env bash\n"
            f'echo "colmap $*" >> "{log_path}"\n'
            'if [ "$1" = mapper ]; then\n'
            "  photos=2\n"
            '  [[ "$*" != *"ba_refine_extra_params 0"* ]] || photos=10\n'
            '  while [ "$1" != --output_path ]; do shift; done\n'
            '  mkdir -p "$2/0"\n'
            '  touch "$2/0/cameras.bin" "$2/0/points3D.bin"\n'
            '  echo "$photos" > "$2/0/images.bin"\n'
            'elif [ "$1" = model_analyzer ]; then\n'
            '  echo "Registered images: $(cat "$3/images.bin")"\n'
            "fi\n",
            encoding="utf-8",
        )
        (bin_dir / "python3").write_text(
            "#!/usr/bin/env bash\n"
            f'echo "python3 $*" >> "{log_path}"\n'
            f'[[ "$*" != *--accept* ]] || exit {0 if accepted else 1}\n',
            encoding="utf-8",
        )
        for stub in bin_dir.iterdir():
            stub.chmod(0o755)

        result = _run_script(
            repo_root,
            "scripts/sfm.sh",
            [str(images_dir), "--overwrite"],
            {"PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}"},
        )

        assert result.returncode == 0, result.stderr
        calls = log_path.read_text(encoding="utf-8").splitlines()
        fallback = [
            call
            for call in calls
            if "sfm_fallback.py" in call and "--accept" not in call and "--verify" not in call
        ]
        assert bool(fallback) is not accepted
        if accepted:
            assert (tmp_path / "sparse" / "images.bin").read_text().strip() == "10"
            adjustments = [call for call in calls if "bundle_adjuster" in call]
            assert len(adjustments) == 1 and "principal_point" not in adjustments[0]
        assert not list(tmp_path.glob(".sfm-retry*"))


class TestDlSfmScript:
    """Tests for scripts/dl_sfm.sh with stubbed hloc / vggsfm."""

    def test_hloc_invocation_and_matcher_rewrite(self, tmp_path: Path) -> None:
        """dl_sfm.sh hloc mode should rewrite non-exhaustive matcher to retrieval."""
        repo_root = Path(__file__).resolve().parents[1]
        images_dir = tmp_path / "images"
        images_dir.mkdir(parents=True, exist_ok=True)

        log_path = tmp_path / "stub_hloc.log"
        bin_dir = tmp_path / "bin"
        _make_simple_stub(bin_dir, "hloc", log_path)

        env_overrides = {
            "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
        }

        result = _run_script(
            repo_root,
            "scripts/dl_sfm.sh",
            [
                str(images_dir),
                "--method",
                "hloc",
                "--matcher",
                "sequential",
                "--overwrite",
            ],
            env_overrides,
        )
        assert result.returncode == 0, result.stderr

        log = log_path.read_text(encoding="utf-8")
        assert "hloc" in log
        # Non-exhaustive matcher should be rewritten to retrieval.
        assert "--pairs retrieval" in log

    def test_hloc_keeps_largest_model(self, tmp_path: Path) -> None:
        """A small HLoc model in sparse/ should give way to a larger one left in sparse/models/."""
        repo_root = Path(__file__).resolve().parents[1]
        (tmp_path / "images").mkdir()
        log_path = tmp_path / "stub_colmap.log"
        bin_dir = tmp_path / "bin"
        TestSfmScript._make_colmap_multimodel_stub(bin_dir, log_path, merge_writes_model=False)
        hloc = bin_dir / "hloc"
        # HLoc moves the model it picks into sparse/, leaving that model's own folder empty.
        hloc.write_text(
            f"""#!/usr/bin/env bash
set -e
sparse="{tmp_path}/sparse"
mkdir -p "$sparse/models/0" "$sparse/models/1"
for name in cameras images points3D; do
  printf "small-$name" > "$sparse/$name.bin"
  printf "large-$name" > "$sparse/models/0/$name.bin"
done
touch "$sparse/database.db"
""",
            encoding="utf-8",
        )
        hloc.chmod(0o755)

        result = _run_script(
            repo_root,
            "scripts/dl_sfm.sh",
            [str(tmp_path / "images"), "--method", "hloc", "--overwrite"],
            {"PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}"},
        )

        assert result.returncode == 0, result.stderr
        sparse_dir = tmp_path / "sparse"
        for name in ("cameras", "images", "points3D"):
            assert (sparse_dir / f"{name}.bin").read_text(encoding="utf-8") == f"large-{name}"
        assert (sparse_dir / "database.db").exists()
        # HLoc bundle-adjusted only the model it picked.
        assert "colmap bundle_adjuster" in log_path.read_text(encoding="utf-8")

    def test_vggsfm_uses_correct_binary_per_matcher(self, tmp_path: Path) -> None:
        """dl_sfm.sh vggsfm mode should pick vggsfm-video vs vggsfm-image."""
        repo_root = Path(__file__).resolve().parents[1]
        images_dir = tmp_path / "images"
        images_dir.mkdir(parents=True, exist_ok=True)

        log_path = tmp_path / "stub_vggsfm.log"
        bin_dir = tmp_path / "bin"
        _make_simple_stub(bin_dir, "vggsfm-video", log_path)
        _make_simple_stub(bin_dir, "vggsfm-image", log_path)

        env_overrides = {
            "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
        }

        # Sequential matcher -> vggsfm-video
        result = _run_script(
            repo_root,
            "scripts/dl_sfm.sh",
            [
                str(images_dir),
                "--method",
                "vggsfm",
                "--matcher",
                "sequential",
                "--overwrite",
            ],
            env_overrides,
        )
        assert result.returncode == 0, result.stderr

        log = log_path.read_text(encoding="utf-8")
        assert "vggsfm-video" in log

        # Exhaustive matcher -> vggsfm-image
        log_path.write_text("", encoding="utf-8")
        result = _run_script(
            repo_root,
            "scripts/dl_sfm.sh",
            [
                str(images_dir),
                "--method",
                "vggsfm",
                "--matcher",
                "exhaustive",
                "--overwrite",
            ],
            env_overrides,
        )
        assert result.returncode == 0, result.stderr

        log = log_path.read_text(encoding="utf-8")
        assert "vggsfm-image" in log


class TestTrainScript:
    """Tests for scripts/train.sh with stubbed training binaries."""

    def _make_train_stubs(self, bin_dir: Path, log_path: Path) -> None:
        """Create stubs for nvidia-smi, sdf-train, and ns-train."""
        bin_dir.mkdir(parents=True, exist_ok=True)

        # nvidia-smi: just log and exit, to satisfy the GPU check.
        nvidia_smi = bin_dir / "nvidia-smi"
        nvidia_smi.write_text(
            "\n".join(
                [
                    "#!/usr/bin/env bash",
                    f'echo "$0 $*" >> "{log_path}"',
                    'echo "GPU 0"',
                ]
            ),
            encoding="utf-8",
        )
        nvidia_smi.chmod(0o755)

        _make_simple_stub(bin_dir, "sdf-train", log_path)
        _make_simple_stub(bin_dir, "ns-train", log_path)

    def test_train_sdf_uses_sdf_train_and_defaults(self, tmp_path: Path) -> None:
        """SDF models should use sdf-train with nerfstudio-data."""
        repo_root = Path(__file__).resolve().parents[1]
        data_dir = tmp_path / "data"
        data_dir.mkdir(parents=True, exist_ok=True)

        log_path = tmp_path / "stub_train.log"
        bin_dir = tmp_path / "bin"
        self._make_train_stubs(bin_dir, log_path)

        env_overrides = {
            "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
        }

        result = _run_script(
            repo_root,
            "scripts/train.sh",
            [
                "neus-facto",
                "my_exp",
                str(data_dir),
            ],
            env_overrides,
        )
        assert result.returncode == 0, result.stderr

        log = log_path.read_text(encoding="utf-8")
        assert "sdf-train neus-facto" in log
        assert "--pipeline.model.use-average-appearance-embedding True" in log
        assert "--pipeline.model.auto-near-far-plane True" in log
        assert "--pipeline.model.overwrite-near-far-plane" not in log
        assert "--trainer.max-num-iterations" not in log
        assert "--output-dir" in log
        assert str(data_dir / "train") in log
        assert "nerfstudio-data" in log
        assert f"--data {data_dir}" in log

    def test_train_cli_near_far_enables_explicit_override(self, tmp_path: Path) -> None:
        """User-supplied near/far planes should override automatic defaults."""
        repo_root = Path(__file__).resolve().parents[1]
        data_dir = tmp_path / "data"
        data_dir.mkdir(parents=True, exist_ok=True)

        log_path = tmp_path / "stub_train_near_far.log"
        bin_dir = tmp_path / "bin"
        self._make_train_stubs(bin_dir, log_path)

        env_overrides = {
            "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
        }

        result = _run_script(
            repo_root,
            "scripts/train.sh",
            [
                "neus-facto",
                "my_exp",
                str(data_dir),
                "--pipeline.model.near-plane",
                "0.2",
                "--pipeline.model.far-plane",
                "2.0",
            ],
            env_overrides,
        )
        assert result.returncode == 0, result.stderr

        log = log_path.read_text(encoding="utf-8")
        assert "--pipeline.model.near-plane 0.2" in log
        assert "--pipeline.model.far-plane 2.0" in log
        assert "--pipeline.model.overwrite-near-far-plane True" in log

    def test_train_sdf_exposes_python_startup_hooks(self, tmp_path: Path) -> None:
        """sdf-train should inherit the Python startup hook path from env.sh."""
        repo_root = Path(__file__).resolve().parents[1]
        data_dir = tmp_path / "data"
        data_dir.mkdir(parents=True, exist_ok=True)

        log_path = tmp_path / "stub_train_sdf_pythonpath.log"
        bin_dir = tmp_path / "bin"
        self._make_train_stubs(bin_dir, log_path)
        sdf_train = bin_dir / "sdf-train"
        sdf_train.write_text(
            "\n".join(
                [
                    "#!/usr/bin/env bash",
                    f'echo "$0 $*" >> "{log_path}"',
                    f'echo "PYTHONPATH=${{PYTHONPATH-}}" >> "{log_path}"',
                ]
            ),
            encoding="utf-8",
        )
        sdf_train.chmod(0o755)

        env_overrides = {
            "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
        }

        result = _run_script(
            repo_root,
            "scripts/train.sh",
            [
                "neus-facto",
                "my_exp",
                str(data_dir),
            ],
            env_overrides,
        )
        assert result.returncode == 0, result.stderr

        log = log_path.read_text(encoding="utf-8")
        assert "sdf-train neus-facto" in log
        assert f"PYTHONPATH={repo_root / 'scripts' / 'python'}" in log

    def test_train_nerf_uses_ns_train(self, tmp_path: Path) -> None:
        """NeRF models should use ns-train with NS_DATA_DEFAULTS."""
        repo_root = Path(__file__).resolve().parents[1]
        data_dir = tmp_path / "data"
        data_dir.mkdir(parents=True, exist_ok=True)

        log_path = tmp_path / "stub_train_nerf.log"
        bin_dir = tmp_path / "bin"
        self._make_train_stubs(bin_dir, log_path)

        env_overrides = {
            "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
        }

        result = _run_script(
            repo_root,
            "scripts/train.sh",
            [
                "nerfacto",
                "my_exp",
                str(data_dir),
            ],
            env_overrides,
        )
        assert result.returncode == 0, result.stderr

        log = log_path.read_text(encoding="utf-8")
        assert "ns-train nerfacto" in log
        assert "--output-dir" in log
        assert str(data_dir / "train") in log
        assert "nerfstudio-data" in log
        assert f"--data {data_dir}" in log

    def test_train_routes_downscale_to_dataparser(self, tmp_path: Path) -> None:
        """Data arguments after the preset reach the dataparser, at full resolution by default."""
        from PIL import Image

        repo_root = Path(__file__).resolve().parents[1]
        data_dir = tmp_path / "data"
        images_dir = data_dir / "images"
        images_dir.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (3840, 2160), color="white").save(images_dir / "0001.jpg")

        log_path = tmp_path / "stub_train_4k_explicit.log"
        bin_dir = tmp_path / "bin"
        self._make_train_stubs(bin_dir, log_path)

        env_overrides = {
            "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
        }

        result = _run_script(
            repo_root,
            "scripts/train.sh",
            [
                "splatfacto-mcmc",
                "my_exp",
                str(data_dir),
                "--preset",
                "splat",
                "--downscale-factor",
                "2",
            ],
            env_overrides,
        )
        assert result.returncode == 0, result.stderr

        log = log_path.read_text(encoding="utf-8")
        # The user's value comes after the full-resolution default, so it wins.
        assert log.rindex("--downscale-factor 2") > log.rindex("--downscale-factor 1")
        assert log.index("--downscale-factor 2") > log.index("nerfstudio-data")

    def _train(
        self, tmp_path: Path, args: list[str], cwd: Path | None = None
    ) -> tuple[subprocess.CompletedProcess[str], str]:
        repo_root = Path(__file__).resolve().parents[1]
        data_dir = tmp_path / "data"
        data_dir.mkdir(parents=True, exist_ok=True)
        log_path = tmp_path / "stub_train.log"
        self._make_train_stubs(tmp_path / "bin", log_path)
        result = _run_script(
            repo_root,
            "scripts/train.sh",
            [args[0], "my_exp", str(data_dir), *args[1:]],
            {"PATH": f"{tmp_path / 'bin'}{os.pathsep}{os.environ.get('PATH', '')}"},
            cwd=cwd,
        )
        log = log_path.read_text(encoding="utf-8") if log_path.exists() else ""
        return result, log

    @pytest.mark.parametrize("hook", [True, False])
    @pytest.mark.parametrize(
        ("model", "trainer"), [("neus-facto", "sdfstudio"), ("splatfacto-mcmc", "nerfstudio")]
    )
    def test_train_reports_to_the_viewer_that_started_it(
        self, tmp_path: Path, model: str, trainer: str, hook: bool
    ) -> None:
        """Only a trainer with the live hook gets its options; an older one trains without."""
        bin_dir, log_path, data = tmp_path / "bin", tmp_path / "train.log", tmp_path / "data"
        data.mkdir()
        self._make_train_stubs(bin_dir, log_path)
        package = tmp_path / "site" / trainer / "engine"
        package.mkdir(parents=True)
        (package.parent / "__init__.py").touch()
        (package / "__init__.py").touch()
        if hook:
            (package / "live.py").touch()
        result = _run_script(
            Path(__file__).resolve().parents[1],
            "scripts/train.sh",
            [model, "exp", str(data), "--live-snapshots", "periodic"],
            {
                "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
                "PYTHONPATH": str(tmp_path / "site"),
                "MINI_MESH_ATTEMPT_DIR": str(tmp_path / "attempt"),
                "MINI_MESH_LIVE_DIR": str(tmp_path / "run"),
            },
        )
        assert result.returncode == 0, result.stderr
        log = log_path.read_text(encoding="utf-8")
        reports = f"--live.attempt-dir {tmp_path}/attempt --live.socket {tmp_path}/run/live.sock"
        assert model in log
        assert (reports in log and "--live.snapshots periodic" in log) == hook
        assert ("--live" in log) == hook
        assert ("has no live hook" in result.stderr) != hook

    @pytest.mark.parametrize(
        ("photos", "masked", "fork_has_hull", "extra", "values"),
        [
            (20, True, True, [], ["True"]),
            (21, True, True, [], []),
            (16, False, True, [], []),
            (16, True, True, ["--pipeline.model.hull-init", "False"], ["False"]),
            (16, True, True, ["--pipeline.model.hull-init=False"], ["=False"]),
            (16, True, False, [], []),
        ],
    )
    def test_train_starts_few_masked_photos_from_the_hull(
        self,
        tmp_path: Path,
        photos: int,
        masked: bool,
        fork_has_hull: bool,
        extra: list[str],
        values: list[str],
    ) -> None:
        """An older fork would refuse the option, so the run must go on without it."""
        bin_dir, log_path, data = tmp_path / "bin", tmp_path / "train.log", tmp_path / "data"
        data.mkdir()
        (data / "transforms.json").write_text(
            json.dumps({"fg_mask_from_alpha": masked, "frames": [{}] * photos}), encoding="utf-8"
        )
        self._make_train_stubs(bin_dir, log_path)
        package = tmp_path / "site" / "sdfstudio" / "model_components"
        package.mkdir(parents=True)
        (package.parent / "__init__.py").touch()
        (package / "__init__.py").touch()
        if fork_has_hull:
            (package / "visual_hull.py").touch()
        result = _run_script(
            Path(__file__).resolve().parents[1],
            "scripts/train.sh",
            ["neus-grid", "exp", str(data), "--preset", "preview", *extra],
            {
                "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
                "PYTHONPATH": str(tmp_path / "site"),
            },
        )
        assert result.returncode == 0, result.stderr
        log = log_path.read_text(encoding="utf-8")
        assert re.findall(r"--pipeline\.model\.hull-init ?(\S+)", log) == values
        assert ("the surface starts from" in result.stdout) == (values == ["True"])
        assert ("cannot start from" in result.stderr) != fork_has_hull

    @pytest.mark.parametrize(
        ("rings", "arc", "extra", "starts"),
        [
            # One ring, also one that lost a sixth of its photos.
            ([5], 360, [], ["hull"]),
            ([5], 300, [], ["hull"]),
            ([5, 45], 360, [], ["stop-on-fog"]),
            ([5], 180, [], ["stop-on-fog"]),
            # A level ring high above the object.
            ([22], 360, [], ["stop-on-fog"]),
            ([5], 360, ["--pipeline.model.hull-init", "False"], []),
        ],
    )
    def test_train_starts_one_ring_of_photos_from_the_hull(
        self, tmp_path: Path, rings: list[int], arc: int, extra: list[str], starts: list[str]
    ) -> None:
        """Cameras level around an object in data whose up is y; a sphere start stops on fog."""
        bin_dir, log_path, data = tmp_path / "bin", tmp_path / "train.log", tmp_path / "data"
        data.mkdir()
        centre = (1.0, 2.0, 3.0)
        frames = []
        for elevation in map(math.radians, rings):
            for i in range(24):
                azimuth = math.radians(arc * i / 24)
                position = (
                    centre[0] + 2 * math.cos(elevation) * math.cos(azimuth),
                    centre[1] + 2 * math.sin(elevation),
                    centre[2] + 2 * math.cos(elevation) * math.sin(azimuth),
                )
                # Only the up column and the position matter.
                frames.append(
                    {
                        "transform_matrix": [
                            [1, 0, 0, position[0]],
                            [0, 1, 0, position[1]],
                            [0, 0, 1, position[2]],
                        ]
                    }
                )
        meta = {"fg_mask_from_alpha": True, "object_bound": {"center": centre}, "frames": frames}
        (data / "transforms.json").write_text(json.dumps(meta), encoding="utf-8")
        self._make_train_stubs(bin_dir, log_path)
        package = tmp_path / "site" / "sdfstudio"
        for name in ("model_components", "models"):
            (package / name).mkdir(parents=True)
            (package / name / "__init__.py").touch()
        (package / "__init__.py").touch()
        (package / "model_components" / "visual_hull.py").touch()
        (package / "models" / "neus.py").write_text("stop_on_fog: bool = False\n")
        result = _run_script(
            Path(__file__).resolve().parents[1],
            "scripts/train.sh",
            ["neus-grid", "exp", str(data), "--preset", "object", *extra],
            {
                "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
                "PYTHONPATH": str(tmp_path / "site"),
            },
        )
        assert result.returncode == 0, result.stderr
        log = log_path.read_text(encoding="utf-8")
        assert ("--pipeline.model.hull-init True" in log) == (starts == ["hull"])
        assert ("--pipeline.model.stop-on-fog True" in log) == (starts == ["stop-on-fog"])
        assert ("All photos from one height" in result.stdout) == (starts == ["hull"])

    def test_train_preset_sets_steps_and_schedule_ends(self, tmp_path: Path) -> None:
        result, log = self._train(tmp_path, ["neus-grid", "--preset", "object"])
        assert result.returncode == 0, result.stderr
        assert "--trainer.max-num-iterations 10000" in log
        assert "--pipeline.model.anneal-end 5000" in log
        assert "--optimizers.fields.scheduler.max-steps 10000" in log
        assert "--pipeline.model.background photo" in log
        # The preset comes before the user's arguments, which therefore win.
        assert log.index("--trainer.max-num-iterations") < log.index("nerfstudio-data")

    @pytest.mark.parametrize(
        ("model", "preset", "steps", "expected"),
        [
            ("neus-grid", "object", "3000", ["--pipeline.model.anneal-end 1500"]),
            # The measured 20k runs annealed by step 5000, so longer runs keep that end.
            (
                "neus-grid",
                "object",
                "20000",
                [
                    "--pipeline.model.anneal-end 5000",
                    "--optimizers.fields.scheduler.max-steps 20000",
                ],
            ),
            ("neus-facto", "unmasked", "4000", ["--pipeline.model.anneal-end 3000"]),
            (
                "splatfacto-mcmc",
                "splat",
                "12000",
                ["--max-num-iterations 12000", "--pipeline.model.stop-split-at 10000"],
            ),
        ],
    )
    def test_train_steps_scale_every_schedule_end(
        self, tmp_path: Path, model: str, preset: str, steps: str, expected: list[str]
    ) -> None:
        result, log = self._train(tmp_path, [model, "--preset", preset, "--steps", steps])
        assert result.returncode == 0, result.stderr
        for arg in expected:
            assert arg in log
        assert f"max-steps {steps}" in log
        assert log.count("max-num-iterations") == 1

    @pytest.mark.parametrize(
        ("args", "message"),
        [
            (["neus-grid", "--preset", "does-not-exist"], "Preset 'does-not-exist' not found"),
            (
                ["neus-facto", "--preset", "object"],
                "Preset object trains neus-grid, not neus-facto",
            ),
            (["neus-grid", "--steps", "1000"], "--steps needs a preset"),
            (
                ["neus-grid", "--preset", "object", "--steps", "0"],
                "--steps needs a positive integer",
            ),
        ],
    )
    def test_train_rejects_bad_preset_use(
        self, tmp_path: Path, args: list[str], message: str
    ) -> None:
        result, log = self._train(tmp_path, args)
        assert result.returncode != 0
        assert message in result.stderr
        assert "-train" not in log

    def test_train_bare_preset_name_never_sources_working_dir_file(self, tmp_path: Path) -> None:
        """A bare name must load the bundled preset, not a same-named file in the working dir.

        In Docker the working dir is the user's data mount, and presets are sourced as shell.
        """
        marker = tmp_path / "sourced"
        cwd = tmp_path / "cwd"
        cwd.mkdir()
        for name in ("object", "object.sh"):
            (cwd / name).write_text(f'touch "{marker}"\n', encoding="utf-8")
        result, log = self._train(tmp_path, ["neus-grid", "--preset", "object"], cwd=cwd)
        assert result.returncode == 0, result.stderr
        assert not marker.exists()
        assert "sdf-train neus-grid" in log

    def test_train_preset_path_with_slash_loads_custom_file(self, tmp_path: Path) -> None:
        cwd = tmp_path / "cwd"
        cwd.mkdir()
        (cwd / "custom.sh").write_text(
            "MODEL=neus-grid\nSTEPS=800\nSCHEDULE=(--pipeline.model.anneal-end 1/4)\n"
            "CONFIG=(--pipeline.model.near-plane 0.3)\n",
            encoding="utf-8",
        )
        result, log = self._train(tmp_path, ["neus-grid", "--preset", "./custom.sh"], cwd=cwd)
        assert result.returncode == 0, result.stderr
        assert "--trainer.max-num-iterations 800" in log
        assert "--pipeline.model.anneal-end 200" in log
        assert "--pipeline.model.near-plane 0.3" in log

    def test_train_rejects_full_splatfacto_w(self, tmp_path: Path) -> None:
        """Full splatfacto-w needs a data layout mini-mesh does not produce."""
        repo_root = Path(__file__).resolve().parents[1]
        data_dir = tmp_path / "data"
        data_dir.mkdir(parents=True, exist_ok=True)

        log_path = tmp_path / "stub_train_full_splatfactow.log"
        bin_dir = tmp_path / "bin"
        self._make_train_stubs(bin_dir, log_path)

        env_overrides = {
            "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
        }

        result = _run_script(
            repo_root,
            "scripts/train.sh",
            [
                "splatfacto-w",
                "my_exp",
                str(data_dir),
            ],
            env_overrides,
        )
        assert result.returncode != 0
        assert "splatfacto-w requires the plugin's splatfactow_dataparser" in result.stderr
        assert "use --model splatfacto-w-light instead" in result.stderr

        log = log_path.read_text(encoding="utf-8")
        assert "ns-train" not in log

    def test_train_viewer_disables_torch_compile_for_nerfstudio(self, tmp_path: Path) -> None:
        """Viewer mode should avoid TorchDynamo render-thread failures in Nerfstudio."""
        repo_root = Path(__file__).resolve().parents[1]
        data_dir = tmp_path / "data"
        data_dir.mkdir(parents=True, exist_ok=True)

        log_path = tmp_path / "stub_train_viewer_compile.log"
        bin_dir = tmp_path / "bin"
        self._make_train_stubs(bin_dir, log_path)
        ns_train = bin_dir / "ns-train"
        ns_train.write_text(
            "\n".join(
                [
                    "#!/usr/bin/env bash",
                    f'echo "$0 $*" >> "{log_path}"',
                    f'echo "TORCH_COMPILE_DISABLE=${{TORCH_COMPILE_DISABLE-}}" >> "{log_path}"',
                ]
            ),
            encoding="utf-8",
        )
        ns_train.chmod(0o755)

        env_overrides = {
            "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
        }

        result = _run_script(
            repo_root,
            "scripts/train.sh",
            [
                "splatfacto-mcmc",
                "my_exp",
                str(data_dir),
                "--preset",
                "splat",
                "--vis",
                "viewer",
            ],
            env_overrides,
        )
        assert result.returncode == 0, result.stderr

        log = log_path.read_text(encoding="utf-8")
        assert "ns-train splatfacto-mcmc" in log
        assert "--vis viewer" in log
        assert "--viewer.quit-on-train-completion True" in log
        assert "TORCH_COMPILE_DISABLE=1" in log

    def test_train_viewer_respects_explicit_quit_on_completion(self, tmp_path: Path) -> None:
        """Explicit viewer lifetime settings should not be overwritten."""
        repo_root = Path(__file__).resolve().parents[1]
        data_dir = tmp_path / "data"
        data_dir.mkdir(parents=True, exist_ok=True)

        log_path = tmp_path / "stub_train_viewer_quit_override.log"
        bin_dir = tmp_path / "bin"
        self._make_train_stubs(bin_dir, log_path)

        env_overrides = {
            "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
        }

        result = _run_script(
            repo_root,
            "scripts/train.sh",
            [
                "splatfacto-mcmc",
                "my_exp",
                str(data_dir),
                "--preset",
                "splat",
                "--vis",
                "viewer",
                "--viewer.quit-on-train-completion",
                "False",
            ],
            env_overrides,
        )
        assert result.returncode == 0, result.stderr

        log = log_path.read_text(encoding="utf-8")
        assert "--viewer.quit-on-train-completion False" in log
        assert "--viewer.quit-on-train-completion True" not in log

    def test_train_tensorboard_keeps_torch_compile_default(self, tmp_path: Path) -> None:
        """Non-viewer training should leave torch.compile behavior to upstream defaults."""
        repo_root = Path(__file__).resolve().parents[1]
        data_dir = tmp_path / "data"
        data_dir.mkdir(parents=True, exist_ok=True)

        log_path = tmp_path / "stub_train_tensorboard_compile.log"
        bin_dir = tmp_path / "bin"
        self._make_train_stubs(bin_dir, log_path)
        ns_train = bin_dir / "ns-train"
        ns_train.write_text(
            "\n".join(
                [
                    "#!/usr/bin/env bash",
                    f'echo "$0 $*" >> "{log_path}"',
                    f'echo "TORCH_COMPILE_DISABLE=${{TORCH_COMPILE_DISABLE-}}" >> "{log_path}"',
                ]
            ),
            encoding="utf-8",
        )
        ns_train.chmod(0o755)

        env_overrides = {
            "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
        }

        result = _run_script(
            repo_root,
            "scripts/train.sh",
            [
                "splatfacto-mcmc",
                "my_exp",
                str(data_dir),
                "--preset",
                "splat",
            ],
            env_overrides,
        )
        assert result.returncode == 0, result.stderr

        log = log_path.read_text(encoding="utf-8")
        assert "ns-train splatfacto-mcmc" in log
        assert "TORCH_COMPILE_DISABLE=" in log
        assert "TORCH_COMPILE_DISABLE=1" not in log


@pytest.mark.slow
class TestRunScript:
    """Tests for scripts/run.sh with stubbed pipeline tools."""

    @staticmethod
    def _make_images(images_dir: Path, count: int) -> None:
        images_dir.mkdir(parents=True, exist_ok=True)
        for index in range(1, count + 1):
            (images_dir / f"{index:04d}.jpg").write_text("dummy", encoding="utf-8")

    def _make_pipeline_stubs(self, bin_dir: Path, log_path: Path) -> None:
        """Create stubs for external tools used by run.sh sub-scripts."""
        bin_dir.mkdir(parents=True, exist_ok=True)
        # Shared logging stub for all external tools.
        for name in [
            "nvidia-smi",
            "colmap",
            "glomap",
            "sdf-train",
            "ns-train",
            "sdf-extract-mesh",
            "sdf-texture-mesh",
            "ns-export",
            "sdf-process-data",
        ]:
            script_path = bin_dir / name
            if name == "nvidia-smi":
                body = "\n".join(
                    [
                        "#!/usr/bin/env bash",
                        f'echo "$0 $*" >> "{log_path}"',
                        'echo "GPU 0"',
                    ]
                )
            elif name in ("colmap", "glomap"):
                body = "\n".join(
                    [
                        "#!/usr/bin/env bash",
                        f'echo "$0 $*" >> "{log_path}"',
                        'cmd="$1"',
                        "shift",
                        "value_for() {",
                        '  key="$1"',
                        "  shift",
                        "  while [ $# -gt 0 ]; do",
                        '    if [ "$1" = "$key" ]; then echo "$2"; return 0; fi',
                        "    shift",
                        "  done",
                        "  return 1",
                        "}",
                        'if [ "$cmd" = "mapper" ]; then',
                        '  output_path="$(value_for --output_path "$@")"',
                        '  mkdir -p "$output_path/0"',
                        '  echo "cameras" > "$output_path/0/cameras.bin"',
                        '  echo "images" > "$output_path/0/images.bin"',
                        '  echo "points" > "$output_path/0/points3D.bin"',
                        'elif [ "$cmd" = "model_analyzer" ]; then',
                        '  echo "Registered images: 100000"',
                        'elif [ "$cmd" = "model_converter" ]; then',
                        '  output_path="$(value_for --output_path "$@")"',
                        '  echo "# CAMERA_ID MODEL WIDTH HEIGHT" > "$output_path/cameras.txt"',
                        '  echo "1 ${STUB_CAMERA_MODEL:-OPENCV} 64 48 50 50 32 24"'
                        ' >> "$output_path/cameras.txt"',
                        'elif [ "$cmd" = "image_undistorter" ]; then',
                        '  image_path="$(value_for --image_path "$@")"',
                        '  output_path="$(value_for --output_path "$@")"',
                        '  mkdir -p "$output_path/images" "$output_path/sparse"',
                        '  for f in "$image_path"/*; do',
                        '    echo "colmap" > "$output_path/images/$(basename "$f")"',
                        "  done",
                        '  echo "pinhole" > "$output_path/sparse/cameras.bin"',
                        "fi",
                    ]
                )
            elif name == "sdf-process-data":
                body = "\n".join(
                    [
                        "#!/usr/bin/env bash",
                        f'echo "$0 $*" >> "{log_path}"',
                        "out_dir=''",
                        "while [ $# -gt 0 ]; do",
                        '  if [ "$1" = "--output_dir" ] || [ "$1" = "--output-dir" ]; then',
                        '    out_dir="$2"',
                        "    shift 2",
                        "  else",
                        "    shift",
                        "  fi",
                        "done",
                        'if [ -n "$out_dir" ]; then',
                        '  mkdir -p "$out_dir"',
                        '  echo \'{"frames": []}\' > "$out_dir/transforms.json"',
                        "fi",
                    ]
                )
            elif name in ("sdf-train", "ns-train"):
                body = "\n".join(
                    [
                        "#!/usr/bin/env bash",
                        f'echo "$0 $*" >> "{log_path}"',
                        'model="$1"',
                        "shift",
                        "out_dir=''",
                        "exp_name=''",
                        "while [ $# -gt 0 ]; do",
                        '  case "$1" in',
                        "    --output-dir|--output_dir)",
                        '      out_dir="$2"; shift 2 ;;',
                        "    --experiment-name)",
                        '      exp_name="$2"; shift 2 ;;',
                        "    *)",
                        "      shift ;;",
                        "  esac",
                        "done",
                        'if [ -n "$out_dir" ] && [ -n "$exp_name" ] && [ -n "$model" ]; then',
                        '  if [ "$model" = "splatfacto-mcmc" ]; then model="splatfacto"; fi',
                        '  exp_path="$out_dir/$exp_name/$model/run"',
                        '  mkdir -p "$exp_path"',
                        '  echo "dummy: true" > "$exp_path/config.yml"',
                        "fi",
                    ]
                )
            else:
                body = "\n".join(
                    [
                        "#!/usr/bin/env bash",
                        f'echo "$0 $*" >> "{log_path}"',
                    ]
                )
            script_path.write_text(body, encoding="utf-8")
            script_path.chmod(0o755)
        # undistort.py needs pycolmap and cv2; every other python3 call runs for real.
        python = bin_dir / "python3"
        python.write_text(
            "\n".join(
                [
                    "#!/usr/bin/env bash",
                    'if [[ "$1" == *undistort.py ]]; then',
                    f'  echo "$0 $*" >> "{log_path}"',
                    '  mkdir -p "$5"',
                    '  for f in "$4"/*; do echo "bicubic" > "$5/$(basename "$f")"; done',
                    "  exit 0",
                    "fi",
                    f'exec "{shutil.which("python3")}" "$@"',
                ]
            ),
            encoding="utf-8",
        )
        python.chmod(0o755)

    def _run_sfm_default_selection(
        self,
        tmp_path: Path,
        image_count: int,
        sfm_args: list[str] | None = None,
        input_is_video: bool = False,
    ) -> str:
        repo_root = Path(__file__).resolve().parents[1]
        input_kind = "video" if input_is_video else "images"
        scene_dir = tmp_path / f"scene-{input_kind}-{image_count}"
        images_dir = scene_dir / "images"
        self._make_images(images_dir, image_count)
        input_path = scene_dir / "capture.mp4" if input_is_video else images_dir
        if input_is_video:
            input_path.write_bytes(b"dummy")

        log_path = tmp_path / f"stub_run_sfm_defaults_{input_kind}_{image_count}.log"
        bin_dir = tmp_path / f"bin-{input_kind}-{image_count}"
        self._make_pipeline_stubs(bin_dir, log_path)

        result = _run_script(
            repo_root,
            "scripts/run.sh",
            [
                str(input_path),
                "sfm",
                *(sfm_args or []),
                "process",
                "--skip",
                "train",
                "--skip",
                "export",
                "--skip",
            ],
            {"PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}"},
        )
        assert result.returncode == 0, result.stderr
        return log_path.read_text(encoding="utf-8")

    def test_run_script_defaults_to_colmap_exhaustive_for_150_images(self, tmp_path: Path) -> None:
        """Small image sets should use COLMAP with exhaustive matching by default."""
        log = self._run_sfm_default_selection(tmp_path, 150)

        assert "colmap exhaustive_matcher" in log
        assert "colmap mapper" in log
        assert "glomap mapper" not in log

    def test_run_script_defaults_to_glomap_exhaustive_for_151_to_500_images(
        self, tmp_path: Path
    ) -> None:
        """Medium image sets should use GLOMAP with exhaustive matching by default."""
        log_151 = self._run_sfm_default_selection(tmp_path, 151)
        log_500 = self._run_sfm_default_selection(tmp_path, 500)

        assert "colmap exhaustive_matcher" in log_151
        assert "glomap mapper" in log_151
        assert "colmap exhaustive_matcher" in log_500
        assert "glomap mapper" in log_500

    def test_run_script_defaults_to_glomap_exhaustive_above_500_image_directory_inputs(
        self, tmp_path: Path
    ) -> None:
        """Large unordered image directories should still use exhaustive matching by default."""
        log = self._run_sfm_default_selection(tmp_path, 501)

        assert "colmap exhaustive_matcher" in log
        assert "glomap mapper" in log

    def test_run_script_defaults_to_glomap_sequential_above_500_video_frames(
        self, tmp_path: Path
    ) -> None:
        """Large video-derived image sets should use sequential matching by default."""
        log = self._run_sfm_default_selection(tmp_path, 501, input_is_video=True)

        assert "colmap sequential_matcher" in log
        assert "glomap mapper" in log

    def test_run_script_sfm_defaults_do_not_override_explicit_method_or_matcher(
        self, tmp_path: Path
    ) -> None:
        """Explicit SfM method and matcher arguments should win over size defaults."""
        log = self._run_sfm_default_selection(
            tmp_path,
            501,
            ["--method", "colmap", "--matcher", "exhaustive"],
        )

        assert "colmap exhaustive_matcher" in log
        assert "colmap mapper" in log
        assert "glomap mapper" not in log

    def test_run_script_pair_prior_selects_colmap_for_any_image_count(self, tmp_path: Path) -> None:
        """--pair-prior needs COLMAP's mapper, which large sets would not get by default."""
        log = self._run_sfm_default_selection(tmp_path, 151, ["--pair-prior", "none"])

        assert "colmap mapper" in log
        assert "glomap mapper" not in log

    def test_run_script_unmasked_default_is_the_unmasked_preset(self, tmp_path: Path) -> None:
        result, log = self._run_train(tmp_path, ["process", "--skip", "train"])
        assert result.returncode == 0, result.stderr
        assert "sdf-train neus-facto" in log
        assert "--trainer.max-num-iterations 20000" in log
        assert "--pipeline.model.anneal-end 15000" in log
        assert "--pipeline.model.auto-near-far-plane True" in log
        assert (
            "[INFO]: Preset unmasked (default without masks): neus-facto for 20000 steps"
            in result.stdout
        )

    def _run_fixed_light(
        self, tmp_path: Path, train: list[str]
    ) -> tuple[subprocess.CompletedProcess[str], list[str] | None]:
        """Run the train stage on a processed masked scene; the trainer's arguments, or None."""
        scene = tmp_path / "scene"
        scene.mkdir()
        (scene / "transforms.json").write_text(
            json.dumps({"frames": [], "fg_mask_from_alpha": True}), encoding="utf-8"
        )
        fork = tmp_path / "fork" / "sdfstudio"
        (fork / "model_components").mkdir(parents=True)
        (fork / "__init__.py").write_text("", encoding="utf-8")
        (fork / "model_components" / "lib_ppisp.py").write_text("", encoding="utf-8")
        result, log = self._run_train(
            tmp_path, ["process", "--skip", "train", *train], {"PYTHONPATH": str(fork.parent)}
        )
        trains = [line.split() for line in log.splitlines() if "-train " in line]
        return result, trains[0] if trains else None

    @pytest.mark.parametrize(
        ("train", "steps"),
        [
            (["--fixed-light"], "10000"),
            (["--fixed-light", "--steps", "200"], "200"),
            (["--preset", "unmasked", "--fixed-light"], "20000"),
        ],
    )
    def test_run_script_fixed_light_replaces_the_embedding_with_ppisp(
        self, tmp_path: Path, train: list[str], steps: str
    ) -> None:
        result, flags = self._run_fixed_light(tmp_path, train)
        assert result.returncode == 0, result.stderr
        assert flags is not None

        def values(option: str) -> list[str]:
            return [flags[i + 1] for i, flag in enumerate(flags) if flag == option]

        # The last value of an option is the one the trainer takes.
        assert values("--pipeline.model.use-ppisp")[-1] == "True"
        assert values("--pipeline.model.sdf-field.use-appearance-embedding")[-1] == "False"
        assert values("--optimizers.ppisp.scheduler.max-steps") == [steps]
        assert "--fixed-light" not in flags

    @pytest.mark.parametrize(
        ("train", "error"),
        [
            (["--preset", "splat", "--fixed-light"], "for the surface presets, not splatfacto"),
            (["--model", "nerfacto", "--fixed-light"], "for the surface presets, not nerfacto"),
            (["--model", "neus-grid", "--fixed-light"], "needs a preset"),
            (
                ["--fixed-light", "--pipeline.model.sdf-field.use-appearance-embedding", "True"],
                "but it is also set to 'True'",
            ),
            (["--pipeline.model.use-ppisp=False", "--fixed-light"], "also set to 'False'"),
        ],
    )
    def test_run_script_fixed_light_refuses_runs_it_cannot_train(
        self, tmp_path: Path, train: list[str], error: str
    ) -> None:
        result, flags = self._run_fixed_light(tmp_path, train)
        assert result.returncode != 0
        assert error in result.stdout + result.stderr
        assert flags is None

    def _run_train(
        self, tmp_path: Path, extra: list[str], env: dict[str, str] | None = None
    ) -> tuple[subprocess.CompletedProcess[str], str]:
        """Run the train stage alone on a stub scene; return the run.sh result and the stub log."""
        repo_root = Path(__file__).resolve().parents[1]
        images_dir = tmp_path / "scene" / "images"
        self._make_images(images_dir, 1)
        log_path = tmp_path / "stub.log"
        bin_dir = tmp_path / "bin"
        self._make_pipeline_stubs(bin_dir, log_path)
        result = _run_script(
            repo_root,
            "scripts/run.sh",
            [str(images_dir), "sfm", "--skip", *extra, "export", "--skip"],
            {"PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}", **(env or {})},
        )
        log = log_path.read_text(encoding="utf-8") if log_path.exists() else ""
        return result, log

    def _run_normal_prior(
        self, tmp_path: Path, train: list[str], masked: bool = True
    ) -> tuple[subprocess.CompletedProcess[str], str]:
        """Run train --normal-prior on a processed stub scene with a stub fork and priors venv."""
        scene = tmp_path / "scene"
        scene.mkdir()
        (scene / "transforms.json").write_text(
            json.dumps({"frames": [], **({"fg_mask_from_alpha": True} if masked else {})}),
            encoding="utf-8",
        )
        fork = tmp_path / "fork"
        (fork / "sdfstudio").mkdir(parents=True)
        (fork / "sdfstudio" / "__init__.py").write_text("", encoding="utf-8")
        (fork / "scripts" / "datasets").mkdir(parents=True)
        (fork / "scripts" / "datasets" / "mono_priors.py").write_text("", encoding="utf-8")
        priors_python = tmp_path / "priors-python"
        priors_python.write_text(
            f'#!/usr/bin/env bash\necho "priors-python $*" >> "{tmp_path / "stub.log"}"\n',
            encoding="utf-8",
        )
        priors_python.chmod(0o755)
        return self._run_train(
            tmp_path,
            ["process", "--skip", "train", *train],
            {"PYTHONPATH": str(fork), "MONO_PRIORS_PYTHON": str(priors_python)},
        )

    @pytest.mark.parametrize(
        ("train", "weight", "decay_end"),
        [
            (["--normal-prior", "moge3"], "0.064", "5000"),
            (["--normal-prior", "metric3d"], "0.064", "5000"),
            (["--normal-prior", "marigold"], "0.05", "5000"),
            (
                ["--normal-prior", "moge3", "--pipeline.model.mono-normal-loss-mult", "0.1"],
                "0.1",
                "5000",
            ),
            (
                ["--pipeline.model.mono-normal-decay-end", "8000", "--normal-prior", "marigold"],
                "0.05",
                "8000",
            ),
            (["--preset", "object-best", "--normal-prior", "moge3"], "0.064", "5000"),
            (["--preset", "preview", "--normal-prior", "moge3"], "0.064", "2500"),
        ],
    )
    def test_run_script_normal_prior_computes_priors_then_trains_with_its_weight(
        self, tmp_path: Path, train: list[str], weight: str, decay_end: str
    ) -> None:
        """The prior's measured weight and decay apply unless the train args set their own."""
        result, log = self._run_normal_prior(tmp_path, train)
        assert result.returncode == 0, result.stderr
        prior = train[train.index("--normal-prior") + 1]
        lines = log.splitlines()
        priors = [i for i, line in enumerate(lines) if line.startswith("priors-python ")]
        trains = [i for i, line in enumerate(lines) if "sdf-train " in line]
        assert len(priors) == 1 and len(trains) == 1
        assert priors[0] < trains[0], "the priors exist before training starts"
        script = tmp_path / "fork" / "scripts" / "datasets" / "mono_priors.py"
        expected = f"priors-python {script} normals {tmp_path / 'scene'} --model {prior}"
        assert lines[priors[0]] == expected
        flags = lines[trains[0]].split()

        def values(flag: str) -> list[str]:
            return [flags[i + 1] for i, f in enumerate(flags) if f == flag]

        assert values("--pipeline.model.mono-normal-loss-mult") == [weight]
        assert values("--pipeline.model.mono-normal-decay-end") == [decay_end]
        assert "--normal-prior" not in flags

    def test_run_script_miniature_best_is_the_long_command(self, tmp_path: Path) -> None:
        """The preset trains as the command it stands for, and says what it may not be used for."""
        long = "--preset miniature --steps 30000 --normal-prior moge3"
        logs = []
        for name, args in (("long", long), ("best", "--preset miniature-best")):
            (tmp_path / name).mkdir()
            result, log = self._run_normal_prior(
                tmp_path / name, ["--name", "x", *args.split(), "process", "--enlarge", "off"]
            )
            assert result.returncode == 0, result.stderr
            logs.append(log.replace(str(tmp_path / name), ""))
            assert ("grant no commercial use" in result.stderr) == (name == "best")
        assert "sdf-train" in logs[0] and "--model moge3" in logs[0]
        assert logs[0] == logs[1]

        (tmp_path / "free").mkdir()
        free = "--preset miniature-best --normal-prior marigold process --enlarge off"
        result, log = self._run_normal_prior(tmp_path / "free", free.split())
        assert result.returncode == 0, result.stderr
        assert "--model marigold" in log and "commercial use" not in result.stderr

    def test_run_script_miniature_best_refuses_photos_that_were_not_enlarged(
        self, tmp_path: Path
    ) -> None:
        result, log = self._run_normal_prior(tmp_path, ["--preset", "miniature-best"])
        assert result.returncode != 0
        assert "process --overwrite, with the --mask it had, makes it again" in result.stderr
        assert "-train " not in log

    @pytest.mark.parametrize(
        ("train", "masked", "error"),
        [
            (["--normal-prior", "moge3"], False, "needs masked data"),
            (["--model", "splatfacto", "--normal-prior", "moge3"], True, "requires an SDF model"),
            (["--normal-prior", "dsine"], True, "Unsupported normal prior"),
        ],
    )
    def test_run_script_normal_prior_rejects_unusable_runs(
        self, tmp_path: Path, train: list[str], masked: bool, error: str
    ) -> None:
        result, log = self._run_normal_prior(tmp_path, train, masked)
        assert result.returncode != 0
        assert error in result.stdout + result.stderr
        assert "priors-python" not in log
        assert "-train " not in log

    def _run_dense_points(
        self,
        tmp_path: Path,
        train: list[str],
        masked: bool = True,
        fork_script: bool = True,
        roma: bool = True,
    ) -> tuple[subprocess.CompletedProcess[str], str]:
        """Run train --dense-points on a processed stub scene with a stub fork and RoMa source."""
        scene = tmp_path / "scene"
        scene.mkdir()
        (scene / "transforms.json").write_text(
            json.dumps({"frames": [], **({"fg_mask_from_alpha": True} if masked else {})}),
            encoding="utf-8",
        )
        fork = tmp_path / "fork"
        (fork / "sdfstudio").mkdir(parents=True)
        (fork / "sdfstudio" / "__init__.py").write_text("", encoding="utf-8")
        (fork / "scripts" / "datasets").mkdir(parents=True)
        if fork_script:
            # logs its arguments and which RoMa it would import
            (fork / "scripts" / "datasets" / "dense_points.py").write_text(
                "import sys, romav2\n"
                f"with open({str(tmp_path / 'stub.log')!r}, 'a') as log:\n"
                "    print('dense-points', *sys.argv[1:], romav2.__file__, file=log)\n",
                encoding="utf-8",
            )
        roma_root = tmp_path / "roma"
        if roma:
            (roma_root / "src" / "romav2").mkdir(parents=True)
            (roma_root / "src" / "romav2" / "__init__.py").write_text("", encoding="utf-8")
        return self._run_train(
            tmp_path,
            ["process", "--skip", "train", *train],
            {"PYTHONPATH": str(fork), "ROMAV2_ROOT": str(roma_root)},
        )

    @pytest.mark.parametrize(
        ("train", "weight", "split"),
        [
            (["--dense-points", "roma"], "0.1", "0.95"),
            (["--dense-points", "roma", "--train-split-fraction", "0.8"], "0.1", "0.8"),
            (
                ["--pipeline.model.sparse-points-sdf-loss-mult", "0.3", "--dense-points", "roma"],
                "0.3",
                "0.95",
            ),
        ],
    )
    def test_run_script_dense_points_computes_points_then_trains_on_them(
        self, tmp_path: Path, train: list[str], weight: str, split: str
    ) -> None:
        """The matcher sees the split training uses, and the train args can set the weight."""
        result, log = self._run_dense_points(tmp_path, train)
        assert result.returncode == 0, result.stderr
        lines = log.splitlines()
        points = [i for i, line in enumerate(lines) if line.startswith("dense-points ")]
        trains = [i for i, line in enumerate(lines) if "sdf-train " in line]
        assert len(points) == 1 and len(trains) == 1
        assert points[0] < trains[0], "the points exist before training starts"
        roma = tmp_path / "roma" / "src" / "romav2" / "__init__.py"
        expected = f"dense-points {tmp_path / 'scene'} --train-split-fraction {split} {roma}"
        assert lines[points[0]] == expected
        flags = lines[trains[0]].split()

        def values(flag: str) -> list[str]:
            return [flags[i + 1] for i, f in enumerate(flags) if f == flag]

        assert values("--pipeline.model.sparse-points-sdf-loss-mult") == [weight]
        assert values("--train-split-fraction")[-1] == split
        assert "--dense-points" not in flags

    @pytest.mark.parametrize(
        ("train", "setup", "error"),
        [
            (["--dense-points", "roma"], {"masked": False}, "needs masked data"),
            (["--dense-points", "roma"], {"fork_script": False}, "v0.13.0 or later"),
            (["--dense-points", "roma"], {"roma": False}, "only the full image has"),
            (["--model", "splatfacto", "--dense-points", "roma"], {}, "requires an SDF model"),
            (["--dense-points", "mast3r"], {}, "Unsupported dense points"),
        ],
    )
    def test_run_script_dense_points_rejects_unusable_runs_before_the_first_stage(
        self, tmp_path: Path, train: list[str], setup: dict[str, bool], error: str
    ) -> None:
        result, log = self._run_dense_points(tmp_path, train, **setup)
        assert result.returncode != 0
        assert error in result.stdout + result.stderr
        assert "1. VIDEO" not in result.stdout
        assert "dense-points" not in log
        assert "-train " not in log

    def test_run_script_masked_sdf_keeps_background_model_and_mixed_precision(
        self, tmp_path: Path
    ) -> None:
        """Masked SDF runs train with the configured background model and mixed precision."""
        result, log = self._run_train(tmp_path, ["process", "--skip", "--mask", "true", "train"])
        assert result.returncode == 0, result.stderr
        train = [line for line in log.splitlines() if "sdf-train neus-grid" in line]
        assert len(train) == 1
        assert "--pipeline.model.background-model none" not in train[0]
        assert "--trainer.mixed-precision False" not in train[0]

    @pytest.mark.parametrize(
        ("masked", "train_flags", "model", "source", "steps", "args"),
        [
            (
                True,
                [],
                "neus-grid",
                "Preset object (default on masked data)",
                "10000",
                ["--pipeline.model.background photo"],
            ),
            (False, [], "neus-facto", "Preset unmasked (default without masks)", "20000", []),
            (
                True,
                ["--preset", "preview"],
                "neus-grid",
                "Preset preview (train --preset)",
                "5000",
                [],
            ),
            (
                True,
                ["--preset", "object", "--steps", "4000"],
                "neus-grid",
                "Preset object (train --preset)",
                "4000",
                ["--pipeline.model.anneal-end 2000"],
            ),
            (
                True,
                ["--preset", "asset-pbr"],
                "neus-grid",
                "Preset asset-pbr (train --preset)",
                "10000",
                ["--pipeline.model.pbr-occlusion True"],
            ),
            (
                False,
                ["--preset", "splat"],
                "splatfacto-mcmc",
                "Preset splat (train --preset)",
                "30000",
                ["--pipeline.model.use-calibration-warp True"],
            ),
            (
                False,
                ["--preset", "splat-web", "--steps", "10000"],
                "splatfacto-mcmc",
                "Preset splat-web (train --preset)",
                "10000",
                [
                    "--pipeline.model.use-calibration-warp True",
                    "--optimizers.calibration_warp.scheduler.max-steps 10000",
                ],
            ),
            (True, ["--model", "neus"], "neus", "Model neus with its own settings", None, []),
            (
                False,
                ["--model", "neus-grid"],
                "neus-grid",
                "Model neus-grid with its own settings",
                None,
                [],
            ),
        ],
    )
    def test_run_script_resolves_the_preset(
        self,
        tmp_path: Path,
        masked: bool,
        train_flags: list[str],
        model: str,
        source: str,
        steps: str | None,
        args: list[str],
    ) -> None:
        """Without --preset or --model the mask state picks the preset; --model trains bare."""
        mask = ["--mask", "true"] if masked else []
        result, log = self._run_train(tmp_path, ["process", "--skip", *mask, "train", *train_flags])
        assert result.returncode == 0, result.stderr
        train = [line for line in log.splitlines() if "-train " in line]
        assert len(train) == 1
        assert f"-train {model} " in train[0]
        assert source in result.stdout
        if steps is None:
            assert "max-num-iterations" not in train[0]
        else:
            assert f"max-num-iterations {steps} " in train[0]
        for arg in args:
            assert arg in train[0]
        assert "--preset" not in train[0] and "--steps" not in train[0]

    @pytest.mark.parametrize(
        ("masked", "train_flags", "error"),
        [
            (
                True,
                ["--preset", "object", "--model", "neus-grid"],
                "--preset and --model exclude each other",
            ),
            (False, ["--preset", "object"], "Preset object needs masked data"),
            (True, ["--model", "neus-grid", "--steps", "1000"], "--steps needs a preset"),
            (True, ["--steps", "ten"], "--steps requires a positive integer"),
            (True, ["--preset", "neus-facto-short"], "Preset 'neus-facto-short' not found"),
        ],
    )
    def test_run_script_rejects_bad_preset_use(
        self, tmp_path: Path, masked: bool, train_flags: list[str], error: str
    ) -> None:
        mask = ["--mask", "true"] if masked else []
        result, log = self._run_train(tmp_path, ["process", "--skip", *mask, "train", *train_flags])
        assert result.returncode != 0
        assert error in result.stdout + result.stderr
        assert "-train " not in log

    @pytest.mark.parametrize(("extra", "refused"), [([], True), (["--overwrite"], False)])
    def test_run_script_does_not_take_an_old_dataset_for_masked(
        self, tmp_path: Path, extra: list[str], refused: bool
    ) -> None:
        """--mask does nothing to a dataset that process leaves as it is."""
        (tmp_path / "scene").mkdir()
        (tmp_path / "scene" / "transforms.json").write_text('{"frames": []}', encoding="utf-8")
        result, _ = self._run_train(
            tmp_path, ["process", "--mask", "true", *extra, "train", "--preset", "object"]
        )
        assert ("add process --overwrite" in result.stderr) == refused, result.stderr

    @pytest.mark.parametrize("own_masks", [False, True])
    def test_run_script_miniature_makes_masks_but_spares_the_users_own(
        self, tmp_path: Path, own_masks: bool
    ) -> None:
        if own_masks:
            (tmp_path / "scene" / "masks").mkdir(parents=True)
            (tmp_path / "scene" / "masks" / "0001.png").write_text("mine", encoding="utf-8")
        (tmp_path / "bin").mkdir()
        (tmp_path / "bin" / "rembg").write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
        (tmp_path / "bin" / "rembg").chmod(0o755)

        result, _ = self._run_train(tmp_path, ["train", "--preset", "miniature"])

        assert ("Masking images using rembg" in result.stdout) != own_masks, result.stderr
        assert ("process --mask true uses them" in result.stderr) == own_masks

    def test_run_script_lists_the_presets_as_json(self, tmp_path: Path) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        result = _run_script(repo_root, "scripts/run.sh", ["--list-presets", "--json"], {})
        assert result.returncode == 0, result.stderr
        presets = {p["name"]: p for p in json.loads(result.stdout)}
        assert sorted(presets) == sorted(
            [
                "object",
                "object-best",
                "miniature",
                "miniature-best",
                "preview",
                "asset-pbr",
                "glossy",
                "unmasked",
                "splat",
                "splat-web",
                "nerf",
            ]
        )
        assert all(p["purpose"] and p["evidence"] and p["model"] for p in presets.values())
        assert presets["nerf"]["trainer"] == "nerf"
        assert presets["object"]["default_for"] == "masked"
        assert presets["unmasked"]["default_for"] == "unmasked"
        object_overrides = {
            f"{o['context']}.{o['name']}": o for o in presets["object"]["overrides"]
        }
        assert "none" not in object_overrides["process.mask"]["choices"]
        assert "train.normal_prior" in object_overrides
        assert "train.dense_points" in object_overrides
        assert "train.fixed_light" in object_overrides
        splat_overrides = {f"{o['context']}.{o['name']}" for o in presets["splat"]["overrides"]}
        assert "export.sog" in splat_overrides and "export.resolution" not in splat_overrides
        assert "train.normal_prior" not in splat_overrides
        assert "train.dense_points" not in splat_overrides
        assert "train.fixed_light" not in splat_overrides

    def test_every_option_the_app_offers_has_a_tooltip(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        result = _run_script(repo_root, "scripts/run.sh", ["--list-presets", "--json"], {})
        presets = json.loads(result.stdout)
        offered = [
            (preset["name"], option["name"], option["help"])
            for preset in presets
            for option in [preset, *preset["overrides"], *preset["fields"]]
        ]
        assert offered
        assert not [(preset, name) for preset, name, text in offered if not text.strip()]

    def test_run_script_sdf_pipeline_from_images(self, tmp_path: Path) -> None:
        """run.sh should orchestrate process/train/export for SDF models."""
        repo_root = Path(__file__).resolve().parents[1]
        scene_dir = tmp_path / "scene"
        images_dir = scene_dir / "images"
        images_dir.mkdir(parents=True, exist_ok=True)
        (images_dir / "0001.jpg").write_text("dummy", encoding="utf-8")

        log_path = tmp_path / "stub_run.log"
        bin_dir = tmp_path / "bin"
        self._make_pipeline_stubs(bin_dir, log_path)

        env_overrides = {
            "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
        }

        # Input path is the images dir; run.sh will treat its parent as input_dir.
        result = _run_script(
            repo_root,
            "scripts/run.sh",
            [
                str(images_dir),
                "process",
                "train",
                "--model",
                "neus-facto",
                "export",
                "--mesh-only",
            ],
            env_overrides,
        )
        assert result.returncode == 0, result.stderr

        log = log_path.read_text(encoding="utf-8")
        # Process stage should call sdf-process-data and create transforms.json.
        assert "sdf-process-data images" in log
        assert (scene_dir / "transforms.json").is_file()
        # Unmasked images have no alpha label, so the fg-mask flag must stay unset.
        transforms = json.loads((scene_dir / "transforms.json").read_text(encoding="utf-8"))
        assert "fg_mask_from_alpha" not in transforms

        # Train stage should call sdf-train with the model name.
        assert "sdf-train neus-facto" in log
        assert f"--data {scene_dir}" in log

        # Export stage with --mesh-only should call sdf-extract-mesh but not sdf-texture-mesh.
        assert "sdf-extract-mesh" in log
        assert "sdf-texture-mesh" not in log

        assert "[INFO]: Video stage skipped: input is not a video file" in result.stdout
        assert "Command: " in result.stdout
        assert "scripts/run.sh" in result.stdout
        assert "process train --model neus-facto" in result.stdout
        assert "[INFO]: Running SfM stage" in result.stdout
        assert "[INFO]: Running data processing stage" in result.stdout
        assert "[INFO]: Running train stage" in result.stdout
        assert "[INFO]: Running export stage" in result.stdout

    def _run_sfm_and_process(
        self, tmp_path: Path, sfm_args: list[str], camera_model: str
    ) -> tuple[Path, str]:
        repo_root = Path(__file__).resolve().parents[1]
        scene_dir = tmp_path / "scene"
        self._make_images(scene_dir / "images", 2)
        self._make_images(scene_dir / "masks", 2)  # the user's masked frames
        log_path = tmp_path / "stub_run_undistort.log"
        bin_dir = tmp_path / "bin"
        self._make_pipeline_stubs(bin_dir, log_path)

        result = _run_script(
            repo_root,
            "scripts/run.sh",
            [str(scene_dir / "images"), "sfm", *sfm_args, "process", "--mask", "true"]
            + ["train", "--skip", "export", "--skip"],
            {
                "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
                "STUB_CAMERA_MODEL": camera_model,
            },
        )
        assert result.returncode == 0, result.stderr
        return scene_dir, log_path.read_text(encoding="utf-8")

    def test_run_script_undistorts_sfm_frames_before_processing(self, tmp_path: Path) -> None:
        """After SfM with a distorted camera model, processing reads the frames and masks
        resampled into the PINHOLE model; the originals stay beside them."""
        scene_dir, log = self._run_sfm_and_process(tmp_path, ["--undistort"], "OPENCV")

        assert "colmap image_undistorter" in log
        assert f"sdf-process-data images --data {scene_dir / 'masks'}" in log
        assert f"--colmap-model-path {scene_dir / 'sparse'}" in log
        assert (scene_dir / "sparse" / "cameras.bin").read_text(encoding="utf-8") == "pinhole\n"
        for resampled in ("images_orig", "masks"):
            frames = sorted((scene_dir / resampled).iterdir())
            assert [p.name for p in frames] == ["0001.jpg", "0002.jpg"]
            assert all(p.read_text(encoding="utf-8") == "bicubic\n" for p in frames)
        for kept in ("images_distorted", "masks_distorted"):
            assert (scene_dir / kept / "0001.jpg").read_text(encoding="utf-8") == "dummy"
        assert (scene_dir / "sparse_distorted").is_dir()

    @pytest.mark.parametrize(
        ("sfm_args", "camera_model"),
        [([], "OPENCV"), (["--undistort"], "PINHOLE")],
        ids=["default", "pinhole-already"],
    )
    def test_run_script_keeps_frames_without_undistortion(
        self, tmp_path: Path, sfm_args: list[str], camera_model: str
    ) -> None:
        """Without sfm --undistort, or with pinhole SfM cameras, the frames stay as they are."""
        scene_dir, log = self._run_sfm_and_process(tmp_path, sfm_args, camera_model)

        assert "image_undistorter" not in log
        assert (scene_dir / "images_orig" / "0001.jpg").read_text(encoding="utf-8") == "dummy"
        assert (scene_dir / "masks" / "0001.jpg").read_text(encoding="utf-8") == "dummy"
        assert not (scene_dir / "images_distorted").exists()

    def test_run_script_sam3_mask_passes_prompt_and_feeds_masks(self, tmp_path: Path) -> None:
        """--mask sam3 writes masks/ from images_orig and hands masks/ to sdf-process-data."""
        repo_root = Path(__file__).resolve().parents[1]
        scene_dir = tmp_path / "scene"
        images_dir = scene_dir / "images"
        self._make_images(images_dir, 1)

        log_path = tmp_path / "stub_run_sam3.log"
        bin_dir = tmp_path / "bin"
        self._make_pipeline_stubs(bin_dir, log_path)
        python_args = tmp_path / "python_args.txt"
        python_stub = bin_dir / "python"
        python_stub.write_text(
            f'#!/usr/bin/env bash\nprintf \'%s\\n\' "$@" > "{python_args}"\n',
            encoding="utf-8",
        )
        python_stub.chmod(0o755)

        result = _run_script(
            repo_root,
            "scripts/run.sh",
            [
                str(images_dir),
                "sfm",
                "--skip",
                "process",
                "--mask",
                "sam3",
                "--mask-prompt",
                "coffee pot",
                "--mask-prompt",
                "handle",
                "train",
                "--skip",
                "export",
                "--skip",
            ],
            {"PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}"},
        )
        assert result.returncode == 0, result.stderr

        assert python_args.read_text(encoding="utf-8").splitlines() == [
            str(repo_root / "scripts" / "sam3_masks.py"),
            str(scene_dir / "images_orig"),
            str(scene_dir / "masks"),
            "--prompt",
            "coffee pot",
            "handle",
        ]
        assert f"sdf-process-data images --data {scene_dir}/masks" in log_path.read_text(
            encoding="utf-8"
        )
        transforms = json.loads((scene_dir / "transforms.json").read_text(encoding="utf-8"))
        assert transforms["fg_mask_from_alpha"] is True

    @pytest.mark.parametrize(
        ("free", "ram", "run"),
        [
            (6999, 16000, "u2net "),
            (7000, 16000, "birefnet-general-lite gpu"),
            (8000, 16000, "birefnet-general gpu"),
            (6999, 1999, None),
        ],
    )
    def test_run_script_rembg_picks_the_model_that_fits_and_refuses_a_missing_mask(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, free: int, ram: int, run: str | None
    ) -> None:
        """rembg only prints a failed allocation and exits 0, so a card with too little free memory
        gets the smaller model or u2net on the CPU, too little RAM for that stops the run before it
        starts, and so does a photo without a mask."""
        repo_root = Path(__file__).resolve().parents[1]
        scene_dir = tmp_path / "scene"
        self._make_images(scene_dir / "images", 2)

        log_path = tmp_path / "stub_run_rembg.log"
        bin_dir = tmp_path / "bin"
        self._make_pipeline_stubs(bin_dir, log_path)
        (bin_dir / "nvidia-smi").write_text(f"#!/usr/bin/env bash\necho {free}\n", encoding="utf-8")
        awk = bin_dir / "awk"
        real_awk = shutil.which("awk")
        awk.write_text(
            "#!/usr/bin/env bash\n"
            f'if [[ "$*" == */proc/meminfo ]]; then echo {ram}; else exec {real_awk} "$@"; fi\n',
            encoding="utf-8",
        )
        awk.chmod(0o755)
        rembg = bin_dir / "rembg"
        rembg.write_text(
            "#!/usr/bin/env bash\n"
            f'echo "rembg $1 $2 $3 ${{CUDA_VISIBLE_DEVICES-gpu}}" >> "{log_path}"\n',
            encoding="utf-8",
        )
        rembg.chmod(0o755)
        env = {"PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}"}
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)

        result = _run_script(
            repo_root,
            "scripts/run.sh",
            [str(scene_dir / "images"), "sfm", "--skip", "process", "--mask", "rembg"]
            + ["train", "--skip", "export", "--skip"],
            env,
        )

        log = log_path.read_text(encoding="utf-8") if log_path.exists() else ""
        assert result.returncode != 0
        assert "sdf-process-data images" not in log
        if run is None:
            assert "rembg p" not in log
            assert f"6999 MiB and {ram} MiB are free" in result.stderr
        else:
            assert f"rembg p -m {run}\n" in log
            assert "rembg made no mask for 2 photos (0001.jpg first)" in result.stderr

    def test_run_script_process_overwrite_keeps_user_masks(self, tmp_path: Path) -> None:
        """--mask true reads the user's masks/, so a process --overwrite must not delete them."""
        repo_root = Path(__file__).resolve().parents[1]
        scene_dir = tmp_path / "scene"
        images_dir = scene_dir / "images"
        self._make_images(images_dir, 1)
        self._make_images(scene_dir / "masks", 1)
        (scene_dir / "transforms.json").write_text("{}", encoding="utf-8")
        (scene_dir / "mini_mesh_process.json").write_text("{}", encoding="utf-8")

        log_path = tmp_path / "stub_run_user_masks.log"
        bin_dir = tmp_path / "bin"
        self._make_pipeline_stubs(bin_dir, log_path)

        result = _run_script(
            repo_root,
            "scripts/run.sh",
            [
                str(images_dir),
                "sfm",
                "--skip",
                "process",
                "--mask",
                "true",
                "--overwrite",
                "train",
                "--skip",
                "export",
                "--skip",
            ],
            {"PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}"},
        )
        assert result.returncode == 0, result.stderr
        assert (scene_dir / "masks" / "0001.jpg").is_file()
        assert f"sdf-process-data images --data {scene_dir}/masks" in log_path.read_text(
            encoding="utf-8"
        )

    def test_run_script_mask_true_without_masks_fails_before_cleanup(self, tmp_path: Path) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        scene_dir = tmp_path / "scene"
        images_dir = scene_dir / "images"
        self._make_images(images_dir, 1)
        (scene_dir / "transforms.json").write_text("{}", encoding="utf-8")

        result = _run_script(
            repo_root,
            "scripts/run.sh",
            [str(images_dir), "sfm", "--skip", "process", "--mask", "true", "--overwrite"],
        )
        assert result.returncode != 0
        assert "--mask true needs your masked images" in result.stderr
        assert (scene_dir / "transforms.json").is_file()

    def test_run_script_rejects_mask_prompt_without_sam3(self, tmp_path: Path) -> None:
        """A prompt has no effect on other mask methods, so run.sh refuses it."""
        repo_root = Path(__file__).resolve().parents[1]
        images_dir = tmp_path / "scene" / "images"
        self._make_images(images_dir, 1)

        result = _run_script(
            repo_root,
            "scripts/run.sh",
            [str(images_dir), "process", "--mask", "rembg", "--mask-prompt", "figurine"],
        )

        assert result.returncode != 0
        assert "--mask-prompt requires --mask sam3" in result.stderr

    def test_run_script_reports_stage_skip_reasons(self, tmp_path: Path) -> None:
        """run.sh should make stage decisions visible in stdout."""
        repo_root = Path(__file__).resolve().parents[1]
        scene_dir = tmp_path / "scene"
        images_dir = scene_dir / "images"
        sparse_dir = scene_dir / "sparse"
        exp_path = scene_dir / "train" / "be_prepared" / "neus-facto" / "run"
        images_dir.mkdir(parents=True, exist_ok=True)
        sparse_dir.mkdir()
        exp_path.mkdir(parents=True)
        (images_dir / "0001.jpg").write_text("dummy", encoding="utf-8")
        (scene_dir / "transforms.json").write_text("{}", encoding="utf-8")
        (exp_path / "config.yml").write_text("dummy: true\n", encoding="utf-8")
        (exp_path / "sdfstudio_models").mkdir()
        _save_checkpoint(exp_path / "sdfstudio_models" / "step-000001000.ckpt")

        log_path = tmp_path / "stub_run_stage_info.log"
        bin_dir = tmp_path / "bin"
        self._make_pipeline_stubs(bin_dir, log_path)

        env_overrides = {
            "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
        }

        result = _run_script(
            repo_root,
            "scripts/run.sh",
            [
                str(images_dir),
                "sfm",
                "--skip",
                "process",
                "train",
                "--model",
                "neus-facto",
                "--name",
                "be_prepared",
                "export",
                "--skip",
            ],
            env_overrides,
        )
        assert result.returncode == 0, result.stderr

        assert "[INFO]: Video stage skipped: input is not a video file" in result.stdout
        assert "[INFO]: SfM stage skipped by --skip" in result.stdout
        process_skip = (
            f"[INFO]: Data processing output {scene_dir / 'transforms.json'} "
            "already exists; skipping"
        )
        assert process_skip in result.stdout
        assert (
            f"[INFO]: Train output {exp_path / 'config.yml'} already exists; skipping"
            in result.stdout
        )
        assert "[INFO]: Export stage skipped by --skip" in result.stdout

    def test_run_script_retrains_existing_experiment_dir_without_config(
        self, tmp_path: Path
    ) -> None:
        """A partial experiment directory without config.yml should not skip train."""
        repo_root = Path(__file__).resolve().parents[1]
        scene_dir = tmp_path / "scene"
        images_dir = scene_dir / "images"
        images_dir.mkdir(parents=True, exist_ok=True)
        (images_dir / "0001.jpg").write_text("dummy", encoding="utf-8")
        exp_path = scene_dir / "train" / "be_prepared" / "neus-facto" / "run"
        exp_path.mkdir(parents=True, exist_ok=True)

        log_path = tmp_path / "stub_run.log"
        bin_dir = tmp_path / "bin"
        self._make_pipeline_stubs(bin_dir, log_path)

        env_overrides = {
            "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
        }

        result = _run_script(
            repo_root,
            "scripts/run.sh",
            [
                str(images_dir),
                "sfm",
                "--skip",
                "process",
                "--skip",
                "train",
                "--model",
                "neus-facto",
                "--name",
                "be_prepared",
                "export",
                "--mesh-only",
            ],
            env_overrides,
        )
        assert result.returncode == 0, result.stderr

        log = log_path.read_text(encoding="utf-8")
        assert "sdf-train neus-facto" in log
        assert (exp_path / "config.yml").is_file()

    @pytest.mark.parametrize(
        ("files", "trains"),
        [
            pytest.param(
                ["sdfstudio_models/step-000001000.ckpt"], False, id="last-step-checkpoint"
            ),
            pytest.param(["mesh.glb"], False, id="exported-checkpoints-deleted"),
            pytest.param(
                ["sdfstudio_models/step-000000500.ckpt"], True, id="cut-off-after-checkpoint"
            ),
            pytest.param([], True, id="cut-off-before-checkpoint"),
        ],
    )
    def test_run_script_retrains_only_cut_off_runs(
        self, tmp_path: Path, files: list[str], trains: bool
    ) -> None:
        """config.yml skips train once the run reached its last step; a cut-off run trains again."""
        repo_root = Path(__file__).resolve().parents[1]
        scene_dir = tmp_path / "scene"
        images_dir = scene_dir / "images"
        images_dir.mkdir(parents=True, exist_ok=True)
        (images_dir / "0001.jpg").write_text("dummy", encoding="utf-8")
        exp_path = scene_dir / "train" / "be_prepared" / "neus-facto" / "run"
        exp_path.mkdir(parents=True, exist_ok=True)
        (exp_path / "config.yml").write_text(
            "trainer:\n  max_num_iterations: 1001\n", encoding="utf-8"
        )
        for name in files:
            (exp_path / name).parent.mkdir(parents=True, exist_ok=True)
            if name.endswith(".ckpt"):
                _save_checkpoint(exp_path / name)
            else:
                (exp_path / name).write_text("x\n", encoding="utf-8")

        log_path = tmp_path / "stub_run_skip_train.log"
        bin_dir = tmp_path / "bin"
        self._make_pipeline_stubs(bin_dir, log_path)

        env_overrides = {
            "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
        }

        result = _run_script(
            repo_root,
            "scripts/run.sh",
            [
                str(images_dir),
                "sfm",
                "--skip",
                "process",
                "--skip",
                "train",
                "--model",
                "neus-facto",
                "--name",
                "be_prepared",
                "export",
                "--skip",
            ],
            env_overrides,
        )
        assert result.returncode == 0, result.stderr

        log = log_path.read_text(encoding="utf-8") if log_path.exists() else ""
        assert ("sdf-train neus-facto" in log) == trains
        assert ("stopped before its last step" in result.stdout) == trains

    def test_run_script_resumes_sdf_training_from_existing_checkpoint(self, tmp_path: Path) -> None:
        """train --resume should run sdf-train without deleting the existing run dir."""
        repo_root = Path(__file__).resolve().parents[1]
        scene_dir = tmp_path / "scene"
        images_dir = scene_dir / "images"
        exp_path = scene_dir / "train" / "be_prepared" / "neus-facto" / "run"
        checkpoint_dir = exp_path / "sdfstudio_models"
        images_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_dir.mkdir(parents=True)
        (images_dir / "0001.jpg").write_text("dummy", encoding="utf-8")
        (scene_dir / "transforms.json").write_text("{}", encoding="utf-8")
        (exp_path / "config.yml").write_text("dummy: true\n", encoding="utf-8")
        _save_checkpoint(checkpoint_dir / "step-000001000.ckpt")
        sentinel = exp_path / "keep.txt"
        sentinel.write_text("keep\n", encoding="utf-8")

        log_path = tmp_path / "stub_run_resume_sdf.log"
        bin_dir = tmp_path / "bin"
        self._make_pipeline_stubs(bin_dir, log_path)

        env_overrides = {
            "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
        }

        result = _run_script(
            repo_root,
            "scripts/run.sh",
            [
                str(images_dir),
                "sfm",
                "--skip",
                "process",
                "train",
                "--model",
                "neus-facto",
                "--name",
                "be_prepared",
                "--resume",
                "export",
                "--skip",
            ],
            env_overrides,
        )
        assert result.returncode == 0, result.stderr

        log = log_path.read_text(encoding="utf-8")
        assert "sdf-train neus-facto" in log
        assert f"--trainer.load-dir {checkpoint_dir}" in log
        assert "--trainer.load-step" not in log
        assert sentinel.read_text(encoding="utf-8") == "keep\n"
        assert f"[INFO]: Resuming train stage from {checkpoint_dir}" in result.stdout

    def test_run_script_resumes_nerfstudio_training_from_requested_step(
        self, tmp_path: Path
    ) -> None:
        """train --resume-step should pass Nerfstudio's load-dir/load-step flags."""
        repo_root = Path(__file__).resolve().parents[1]
        scene_dir = tmp_path / "scene"
        images_dir = scene_dir / "images"
        exp_path = scene_dir / "train" / "sf" / "nerfacto" / "run"
        checkpoint_dir = exp_path / "nerfstudio_models"
        images_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_dir.mkdir(parents=True)
        (images_dir / "0001.jpg").write_text("dummy", encoding="utf-8")
        (scene_dir / "transforms.json").write_text("{}", encoding="utf-8")
        (exp_path / "config.yml").write_text("dummy: true\n", encoding="utf-8")
        _save_checkpoint(checkpoint_dir / "step-000003000.ckpt")

        log_path = tmp_path / "stub_run_resume_ns.log"
        bin_dir = tmp_path / "bin"
        self._make_pipeline_stubs(bin_dir, log_path)

        env_overrides = {
            "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
        }

        result = _run_script(
            repo_root,
            "scripts/run.sh",
            [
                str(images_dir),
                "sfm",
                "--skip",
                "process",
                "train",
                "--model",
                "nerfacto",
                "--name",
                "sf",
                "--resume-step",
                "3000",
                "export",
                "--skip",
            ],
            env_overrides,
        )
        assert result.returncode == 0, result.stderr

        log = log_path.read_text(encoding="utf-8")
        assert "ns-train nerfacto" in log
        assert f"--load-dir {checkpoint_dir}" in log
        assert "--load-step 3000" in log
        assert f"[INFO]: Resuming train stage from {checkpoint_dir}" in result.stdout

    def test_run_script_resume_keeps_the_warp_the_run_was_trained_with(
        self, tmp_path: Path
    ) -> None:
        """A splat started before its preset had the calibration warp resumes without it: the
        checkpoint holds none."""
        repo_root = Path(__file__).resolve().parents[1]
        scene_dir = tmp_path / "scene"
        exp_path = scene_dir / "train" / "sf" / "splatfacto" / "run"
        self._make_images(scene_dir / "images", 1)
        (exp_path / "nerfstudio_models").mkdir(parents=True)
        (scene_dir / "transforms.json").write_text("{}", encoding="utf-8")
        (exp_path / "config.yml").write_text("  model:\n    use_ppisp: false\n", encoding="utf-8")
        _save_checkpoint(exp_path / "nerfstudio_models" / "step-000003000.ckpt")
        log_path = tmp_path / "stub_run_resume_splat.log"
        bin_dir = tmp_path / "bin"
        self._make_pipeline_stubs(bin_dir, log_path)

        result = _run_script(
            repo_root,
            "scripts/run.sh",
            [str(scene_dir / "images"), "sfm", "--skip", "process"]
            + ["train", "--preset", "splat", "--name", "sf", "--resume", "export", "--skip"],
            {"PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}"},
        )

        assert result.returncode == 0, result.stderr
        log = log_path.read_text(encoding="utf-8")
        warp = re.findall(r"--pipeline\.model\.use-calibration-warp (\w+)", log)
        assert warp[-1] == "False"

    def test_run_script_refuses_an_unknown_option_before_removing_anything(
        self, tmp_path: Path
    ) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        scene_dir = tmp_path / "scene"
        self._make_images(scene_dir / "images", 1)
        video = scene_dir / "capture.mp4"
        video.write_bytes(b"dummy")
        env = {"PATH": f"{tmp_path / 'bin'}{os.pathsep}{os.environ.get('PATH', '')}"}
        self._make_pipeline_stubs(tmp_path / "bin", tmp_path / "stub.log")

        for args in (
            ["video", "--overwrite", "--sharpest"],
            ["--overwrite", "sfm", "--bogus"],
            ["--overwrite", "--bogus"],
        ):
            result = _run_script(repo_root, "scripts/run.sh", [str(video), *args], env)
            assert result.returncode != 0, args
            assert "Unknown option" in result.stderr, args
            assert (scene_dir / "images" / "0001.jpg").exists(), args

    def test_run_script_overwrite_drops_the_generated_masks(self, tmp_path: Path) -> None:
        """A mask of a frame that is no longer there must not outlive a global --overwrite."""
        repo_root = Path(__file__).resolve().parents[1]
        scene_dir = tmp_path / "scene"
        self._make_images(scene_dir / "images", 1)
        self._make_images(scene_dir / "masks", 2)
        stale = scene_dir / "masks" / "0002.png"
        stale.write_bytes(b"stale")
        (scene_dir / "transforms.json").write_text("{}", encoding="utf-8")
        (scene_dir / "mini_mesh_process.json").write_text("{}", encoding="utf-8")
        log_path = tmp_path / "stub.log"
        bin_dir = tmp_path / "bin"
        self._make_pipeline_stubs(bin_dir, log_path)
        _make_simple_stub(bin_dir, "rembg", log_path)

        _run_script(
            repo_root,
            "scripts/run.sh",
            [str(scene_dir / "images"), "--overwrite", "sfm", "--skip", "process"]
            + ["--mask", "rembg", "train", "--skip", "export", "--skip"],
            {"PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}"},
        )

        assert "rembg p" in log_path.read_text(encoding="utf-8")
        assert not stale.exists()

    def test_run_script_resume_fails_without_checkpoint(self, tmp_path: Path) -> None:
        """train --resume should fail before invoking the trainer when checkpoints are absent."""
        repo_root = Path(__file__).resolve().parents[1]
        scene_dir = tmp_path / "scene"
        images_dir = scene_dir / "images"
        exp_path = scene_dir / "train" / "be_prepared" / "neus-facto" / "run"
        images_dir.mkdir(parents=True, exist_ok=True)
        exp_path.mkdir(parents=True)
        (exp_path / "sdfstudio_models").mkdir()
        (images_dir / "0001.jpg").write_text("dummy", encoding="utf-8")
        (scene_dir / "transforms.json").write_text("{}", encoding="utf-8")
        (exp_path / "config.yml").write_text("dummy: true\n", encoding="utf-8")

        log_path = tmp_path / "stub_run_resume_missing.log"
        bin_dir = tmp_path / "bin"
        self._make_pipeline_stubs(bin_dir, log_path)

        env_overrides = {
            "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
        }

        result = _run_script(
            repo_root,
            "scripts/run.sh",
            [
                str(images_dir),
                "sfm",
                "--skip",
                "process",
                "train",
                "--model",
                "neus-facto",
                "--name",
                "be_prepared",
                "--resume",
                "export",
                "--skip",
            ],
            env_overrides,
        )
        assert result.returncode != 0
        assert "No checkpoint files found for --resume" in result.stderr

        log = log_path.read_text(encoding="utf-8") if log_path.exists() else ""
        assert "sdf-train neus-facto" not in log

    def test_run_script_resume_rejects_overwrite(self, tmp_path: Path) -> None:
        """Resume must not be combined with overwrite, which deletes the run directory."""
        repo_root = Path(__file__).resolve().parents[1]
        scene_dir = tmp_path / "scene"
        images_dir = scene_dir / "images"
        checkpoint_dir = (
            scene_dir / "train" / "be_prepared" / "neus-facto" / "run" / "sdfstudio_models"
        )
        images_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_dir.mkdir(parents=True)
        (images_dir / "0001.jpg").write_text("dummy", encoding="utf-8")
        _save_checkpoint(checkpoint_dir / "step-000001000.ckpt")

        log_path = tmp_path / "stub_run_resume_overwrite.log"
        bin_dir = tmp_path / "bin"
        self._make_pipeline_stubs(bin_dir, log_path)

        env_overrides = {
            "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
        }

        result = _run_script(
            repo_root,
            "scripts/run.sh",
            [
                str(images_dir),
                "train",
                "--model",
                "neus-facto",
                "--name",
                "be_prepared",
                "--resume",
                "--overwrite",
            ],
            env_overrides,
        )
        assert result.returncode != 0
        assert "train --resume cannot be combined with --overwrite" in result.stderr

        log = log_path.read_text(encoding="utf-8") if log_path.exists() else ""
        assert "sdf-train neus-facto" not in log

    def test_run_script_exports_splatfacto_mcmc_from_nerfstudio_method_dir(
        self, tmp_path: Path
    ) -> None:
        """splatfacto-mcmc trains with that CLI name but writes under splatfacto/run."""
        repo_root = Path(__file__).resolve().parents[1]
        scene_dir = tmp_path / "scene"
        images_dir = scene_dir / "images"
        images_dir.mkdir(parents=True, exist_ok=True)
        (images_dir / "0001.jpg").write_text("dummy", encoding="utf-8")

        log_path = tmp_path / "stub_run_splatfacto_mcmc.log"
        bin_dir = tmp_path / "bin"
        self._make_pipeline_stubs(bin_dir, log_path)

        env_overrides = {
            "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
        }

        result = _run_script(
            repo_root,
            "scripts/run.sh",
            [
                str(images_dir),
                "sfm",
                "--skip",
                "process",
                "--skip",
                "train",
                "--model",
                "splatfacto-mcmc",
                "--name",
                "firebrigade",
                "export",
            ],
            env_overrides,
        )
        assert result.returncode == 0, result.stderr

        exp_path = scene_dir / "train" / "firebrigade" / "splatfacto" / "run"
        assert (exp_path / "config.yml").is_file()

        log = log_path.read_text(encoding="utf-8")
        assert "ns-train splatfacto-mcmc" in log
        assert f"--load-config {exp_path / 'config.yml'}" in log
        assert "ns-export gaussian-splat" in log

    def test_run_script_skips_splatfacto_mcmc_when_method_dir_config_exists(
        self, tmp_path: Path
    ) -> None:
        """Existing splatfacto/run config should satisfy a splatfacto-mcmc run."""
        repo_root = Path(__file__).resolve().parents[1]
        scene_dir = tmp_path / "scene"
        images_dir = scene_dir / "images"
        images_dir.mkdir(parents=True, exist_ok=True)
        (images_dir / "0001.jpg").write_text("dummy", encoding="utf-8")
        exp_path = scene_dir / "train" / "firebrigade" / "splatfacto" / "run"
        (exp_path / "nerfstudio_models").mkdir(parents=True)
        (exp_path / "config.yml").write_text("dummy: true\n", encoding="utf-8")
        _save_checkpoint(exp_path / "nerfstudio_models" / "step-000029999.ckpt")

        log_path = tmp_path / "stub_run_splatfacto_mcmc_skip.log"
        bin_dir = tmp_path / "bin"
        self._make_pipeline_stubs(bin_dir, log_path)

        env_overrides = {
            "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
        }

        result = _run_script(
            repo_root,
            "scripts/run.sh",
            [
                str(images_dir),
                "sfm",
                "--skip",
                "process",
                "--skip",
                "train",
                "--model",
                "splatfacto-mcmc",
                "--name",
                "firebrigade",
                "export",
            ],
            env_overrides,
        )
        assert result.returncode == 0, result.stderr

        log = log_path.read_text(encoding="utf-8")
        assert "ns-train splatfacto-mcmc" not in log
        assert f"--load-config {exp_path / 'config.yml'}" in log

    def test_run_script_rejects_full_splatfacto_w_before_pipeline_stages(
        self, tmp_path: Path
    ) -> None:
        """The unsupported W variant should fail before video/SfM/process work starts."""
        repo_root = Path(__file__).resolve().parents[1]
        scene_dir = tmp_path / "scene"
        images_dir = scene_dir / "images"
        images_dir.mkdir(parents=True, exist_ok=True)
        (images_dir / "0001.jpg").write_text("dummy", encoding="utf-8")

        log_path = tmp_path / "stub_run_full_splatfactow.log"
        bin_dir = tmp_path / "bin"
        self._make_pipeline_stubs(bin_dir, log_path)

        env_overrides = {
            "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
        }

        result = _run_script(
            repo_root,
            "scripts/run.sh",
            [
                str(images_dir),
                "process",
                "train",
                "--model",
                "splatfacto-w",
                "export",
            ],
            env_overrides,
        )
        assert result.returncode != 0
        assert "splatfacto-w requires the plugin's splatfactow_dataparser" in result.stderr

        log = log_path.read_text(encoding="utf-8") if log_path.exists() else ""
        assert "sdf-process-data" not in log
        assert "ns-train" not in log


# A trainer that does what run.sh and train.sh rely on: it refuses --bogus before writing anything,
# then writes config.yml and, unless it fails, a checkpoint. Its first STUB_FOG calls stay fog: with
# stop-on-fog they exit 86, after an early checkpoint as a short steps-per-save leaves one.
_STUB_TRAINER = """#!{python}
import json, os, sys, time, zipfile
from pathlib import Path

args = sys.argv[1:]
calls = Path({calls!r})
with calls.open("a") as file:
    file.write(json.dumps(args) + "\\n")
call = len(calls.read_text().splitlines())


def value(option):
    return args[args.index(option) + 1]


def pause(at):
    if os.environ.get("STUB_PAUSE") == at:
        calls.with_name("paused").touch()
        time.sleep(60)


if "--bogus" in args:
    sys.exit(2)
pause("parsing")
run = Path(value("--output-dir"), value("--experiment-name"), args[0], value("--timestamp"))
(run / "sdfstudio_models").mkdir(parents=True, exist_ok=True)
(run / "config.yml").write_text(f"call: {{call}}\\nmax_num_iterations: 10000\\n")
checkpoint = run / "sdfstudio_models" / f"step-{{9999 + call:09d}}.ckpt"
try:
    pause("training")
except KeyboardInterrupt:
    sys.exit(0)  # as sdf-train does
if call <= int(os.environ.get("STUB_FOG", "0")) and "--pipeline.model.stop-on-fog" in args:
    zipfile.ZipFile(checkpoint, "w").close()
    sys.exit(86)
if call > 1 and os.environ.get("STUB_EXIT", "0") != "0":
    sys.exit(int(os.environ["STUB_EXIT"]))
zipfile.ZipFile(checkpoint, "w").close()
"""


class _StubRun:
    """run.sh's train stage on a processed dataset, with the stub trainer."""

    def __init__(
        self, tmp_path: Path, masked: bool = True, model: str = "neus-grid", fork_stops: bool = True
    ) -> None:
        self.data = tmp_path / "scene"
        (self.data / "images").mkdir(parents=True)
        (self.data / "images" / "0001.jpg").touch()
        (self.data / "transforms.json").write_text(
            json.dumps({"fg_mask_from_alpha": masked, "frames": []})
        )
        self.run_dir = self.data / "train" / "scene" / model / "run"
        self.calls_path = tmp_path / "calls.jsonl"
        bin_dir = tmp_path / "bin"
        _make_simple_stub(bin_dir, "nvidia-smi", tmp_path / "nvidia-smi.log")
        trainer = bin_dir / "sdf-train"
        trainer.write_text(_STUB_TRAINER.format(python=sys.executable, calls=str(self.calls_path)))
        trainer.chmod(0o755)
        models = tmp_path / "site" / "sdfstudio" / "models"
        models.mkdir(parents=True)
        (models.parent / "__init__.py").touch()
        (models / "__init__.py").touch()
        (models / "neus.py").write_text("stop_on_fog: bool = False\n" if fork_stops else "")
        self.env = {
            "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
            "PYTHONPATH": str(tmp_path / "site"),
        }
        self.script = Path(__file__).resolve().parents[1] / "scripts" / "run.sh"
        self.model = model

    def args(self, *train: str) -> list[str]:
        stages = ["sfm", "--skip", "process", "--skip", "train", "--model", self.model]
        return [str(self.data / "images"), *stages, *train, "export", "--skip"]

    def run(self, *train: str, **env: str) -> subprocess.CompletedProcess[str]:
        return _run_script(
            self.script.parents[1], "scripts/run.sh", self.args(*train), {**self.env, **env}
        )

    def interrupt(self, at: str, number: int, *train: str) -> int:
        """Signal the run's process group once the trainer is AT that point; the exit code."""
        paused = self.calls_path.with_name("paused")
        process = subprocess.Popen(
            ["bash", str(self.script), *self.args(*train)],
            env={**os.environ, **self.env, "STUB_PAUSE": at, "STUB_FOG": "1"},
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        deadline = time.monotonic() + 20
        while not paused.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert paused.exists()
        os.killpg(process.pid, number)
        paused.unlink()
        return process.wait(timeout=20)

    def hull_starts(self) -> list[bool]:
        """One entry per trainer call: whether it was told to start from the visual hull."""
        calls = [json.loads(line) for line in self.calls_path.read_text().splitlines()]
        return ["--pipeline.model.hull-init True" in " ".join(args) for args in calls]


@pytest.mark.slow
class TestFogRestart:
    """A neus-grid run from a sphere that stays fog trains once more, from the visual hull."""

    @pytest.mark.parametrize(("fogs", "status"), [("1", 0), ("2", 0), ("1", 3)])
    def test_fog_restarts_once_and_the_second_run_counts(
        self, tmp_path: Path, fogs: str, status: int
    ) -> None:
        stub = _StubRun(tmp_path)
        result = stub.run(STUB_FOG=fogs, STUB_EXIT=str(status))
        assert result.returncode == status, result.stderr
        assert stub.hull_starts() == [False, True]
        assert "training starts once again" in result.stdout
        assert (stub.run_dir / "config.yml").read_text().startswith("call: 2\n")
        saved = [p.name for p in (stub.run_dir / "sdfstudio_models").iterdir()]
        assert saved == ([] if status else ["step-000010001.ckpt"])

    @pytest.mark.parametrize(
        ("status", "config", "checkpoint"),
        [(0, "call: 2\n", "step-000010001.ckpt"), (3, "old\n", "step-000001000.ckpt")],
    )
    def test_restart_keeps_a_cut_off_training_until_it_saved_anew(
        self, tmp_path: Path, status: int, config: str, checkpoint: str
    ) -> None:
        stub = _StubRun(tmp_path)
        (stub.run_dir / "sdfstudio_models").mkdir(parents=True)
        _save_checkpoint(stub.run_dir / "sdfstudio_models" / "step-000001000.ckpt")
        (stub.run_dir / "config.yml").write_text("old\nmax_num_iterations: 10000\n")
        result = stub.run(STUB_FOG="1", STUB_EXIT=str(status))
        assert result.returncode == status, result.stderr
        assert stub.hull_starts() == [False, True]
        assert (stub.run_dir / "config.yml").read_text().startswith(config)
        assert [p.name for p in (stub.run_dir / "sdfstudio_models").iterdir()] == [checkpoint]
        assert not (stub.run_dir / "previous_training").exists()

    @pytest.mark.parametrize(
        ("fogs", "masked", "model", "train", "fork_stops"),
        [
            ("0", True, "neus-grid", [], True),
            ("1", True, "neus-grid", ["--pipeline.model.hull-init", "False"], True),
            ("1", False, "neus-grid", [], True),
            ("1", True, "neus-facto", [], True),
            ("1", True, "neus-grid", ["--resume"], True),
            ("1", True, "neus-grid", [], False),
        ],
    )
    def test_trains_once(
        self,
        tmp_path: Path,
        fogs: str,
        masked: bool,
        model: str,
        train: list[str],
        fork_stops: bool,
    ) -> None:
        stub = _StubRun(tmp_path, masked, model, fork_stops)
        if "--resume" in train:
            (stub.run_dir / "sdfstudio_models").mkdir(parents=True)
            _save_checkpoint(stub.run_dir / "sdfstudio_models" / "step-000001000.ckpt")
        result = stub.run(*train, STUB_FOG=fogs)
        assert result.returncode == 0, result.stderr
        assert len(stub.hull_starts()) == 1
        assert "once again" not in result.stdout

    def test_ctrl_c_during_the_first_run_starts_nothing_else(self, tmp_path: Path) -> None:
        stub = _StubRun(tmp_path)
        stub.interrupt("training", signal.SIGINT)
        assert stub.hull_starts() == [False]


@pytest.mark.slow
@pytest.mark.parametrize(
    ("masked", "model", "options", "added"),
    [
        (False, "neus-grid", [], True),
        (False, "neus-grid", ["--pipeline.datamanager.train_fg_sample_fraction", "0.5"], False),
        (True, "neus-grid", [], False),
        (False, "neus-facto", [], False),
    ],
)
def test_neus_grid_without_masks_draws_no_foreground_rays(
    tmp_path: Path, masked: bool, model: str, options: list[str], added: bool
) -> None:
    stub = _StubRun(tmp_path, masked, model)
    result = stub.run(*options)
    assert result.returncode == 0, result.stderr
    assert ("train-fg-sample-fraction" in stub.calls_path.read_text()) == added


@pytest.mark.slow
class TestTrainOverwrite:
    """train --overwrite replaces the old run only once the trainer has accepted its options."""

    @staticmethod
    def _old_run(tmp_path: Path) -> _StubRun:
        stub = _StubRun(tmp_path)
        stub.run_dir.mkdir(parents=True)
        (stub.run_dir / "config.yml").write_text("old\n")
        (stub.run_dir / "mesh.glb").write_text("old mesh")
        return stub

    def test_refused_option_keeps_the_old_run(self, tmp_path: Path) -> None:
        stub = self._old_run(tmp_path)
        result = stub.run("--overwrite", "--bogus")
        assert result.returncode == 2
        assert (stub.run_dir / "config.yml").read_text() == "old\n"
        assert (stub.run_dir / "mesh.glb").read_text() == "old mesh"
        assert [p.name for p in stub.run_dir.parent.iterdir()] == ["run"]

    def test_accepted_options_replace_the_old_run(self, tmp_path: Path) -> None:
        stub = self._old_run(tmp_path)
        result = stub.run("--overwrite")
        assert result.returncode == 0, result.stderr
        assert (stub.run_dir / "config.yml").read_text().startswith("call: 1\n")
        assert not (stub.run_dir / "mesh.glb").exists()
        assert [p.name for p in stub.run_dir.parent.iterdir()] == ["run"]

    @pytest.mark.parametrize("number", [signal.SIGINT, signal.SIGKILL])
    def test_interrupted_before_the_new_run_starts_loses_nothing(
        self, tmp_path: Path, number: int
    ) -> None:
        """Ctrl-C puts the old run back at once; after a kill the next run does."""
        stub = self._old_run(tmp_path)
        assert stub.interrupt("parsing", number, "--overwrite") != 0
        if number == signal.SIGKILL:
            stub.run("--overwrite", "--bogus")
        assert (stub.run_dir / "mesh.glb").read_text() == "old mesh"
        assert [p.name for p in stub.run_dir.parent.iterdir()] == ["run"]
