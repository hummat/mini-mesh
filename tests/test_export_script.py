"""Behavioural tests for scripts/export.sh using lightweight stubs.

These tests focus on the SDF-specific mesh/texturing workflow and the new
flags:
  - --mesh-only
  - --texture-only
  - --input-mesh-filename
"""

from __future__ import annotations

import os
import subprocess
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace

import pytest


def _make_stub_binaries(bin_dir: Path, log_path: Path) -> None:
    """Create stub binaries that log their invocations."""
    bin_dir.mkdir(parents=True, exist_ok=True)
    script_body = "\n".join(
        [
            "#!/usr/bin/env bash",
            'echo "$0 $@" >> "$MINI_MESH_STUB_LOG"',
        ]
    )
    # "python" is stubbed too: the splat cleanup step runs the real clean_splat.py
    # otherwise, and these tests write placeholder PLY files it rightly rejects.
    names = (
        "sdf-extract-mesh",
        "sdf-texture-mesh",
        "sdf-render",
        "ns-export",
        "ns-render",
        "python",
        "instant-meshes",
    )
    for name in names:
        script_path = bin_dir / name
        script_path.write_text(script_body, encoding="utf-8")
        script_path.chmod(0o755)


def _run_export_script(
    repo_root: Path,
    exp_path: Path,
    extra_args: list[str],
    env_overrides: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    """Invoke scripts/export.sh with a minimal environment."""
    cmd = [
        "bash",
        str(repo_root / "scripts" / "export.sh"),
        str(exp_path),
        *extra_args,
    ]
    env = os.environ.copy()
    env.setdefault("MINI_MESH_LOCAL_PREFIX", str(repo_root / ".local-does-not-exist-for-tests"))
    env.setdefault("MINI_MESH_VENV_BIN", str(repo_root / ".venv-does-not-exist-for-tests" / "bin"))
    if env_overrides:
        env.update(env_overrides)
    return subprocess.run(
        cmd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )


def test_render_nerfstudio_orbit_rewrites_data_and_checkpoint_roots(tmp_path: Path) -> None:
    """The Nerfstudio render wrapper should make Docker-written paths portable."""
    repo_root = Path(__file__).resolve().parents[1]
    spec = spec_from_file_location(
        "render_nerfstudio_orbit", repo_root / "scripts" / "render_nerfstudio_orbit.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = module_from_spec(spec)
    spec.loader.exec_module(module)

    scene_dir = tmp_path / "scene"
    load_config = scene_dir / "train" / "sfmcmc" / "splatfacto" / "run" / "config.yml"
    load_config.parent.mkdir(parents=True)
    config = SimpleNamespace(
        data=Path("/data"),
        output_dir=Path("/data/train"),
        pipeline=SimpleNamespace(
            datamanager=SimpleNamespace(
                data=None,
                dataparser=SimpleNamespace(data=Path("/data")),
            )
        ),
    )

    patched = module._override_portable_paths(config, load_config, scene_dir)

    assert patched.data == scene_dir
    assert patched.output_dir == scene_dir / "train"
    assert patched.pipeline.datamanager.data == scene_dir
    assert patched.pipeline.datamanager.dataparser.data == scene_dir


def test_render_nerfstudio_orbit_uses_full_image_datamanager_camera(tmp_path: Path) -> None:
    """The Nerfstudio render wrapper should support splatfacto's FullImageDatamanager."""
    repo_root = Path(__file__).resolve().parents[1]
    spec = spec_from_file_location(
        "render_nerfstudio_orbit", repo_root / "scripts" / "render_nerfstudio_orbit.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = module_from_spec(spec)
    spec.loader.exec_module(module)

    class FakeCameras:
        def __init__(self) -> None:
            self.selected = False
            self.device = None

        def __getitem__(self, key: slice) -> "FakeCameras":
            assert key == slice(0, 1)
            self.selected = True
            return self

        def to(self, device: str) -> "FakeCameras":
            self.device = device
            return self

    cameras = FakeCameras()
    pipeline = SimpleNamespace(
        device="cuda",
        datamanager=SimpleNamespace(eval_dataset=SimpleNamespace(cameras=cameras)),
    )

    camera = module._get_spiral_seed_camera(pipeline)

    assert camera is cameras
    assert cameras.selected
    assert cameras.device == "cuda"

    training = FakeCameras()
    pipeline.datamanager = SimpleNamespace(
        eval_dataset=[], train_dataset=SimpleNamespace(cameras=training)
    )
    assert module._get_spiral_seed_camera(pipeline) is training, "no photo held out"


class TestExportScriptSdfWorkflow:
    """Tests for SDF export behaviour (mesh-only / texture-only flags)."""

    def test_mesh_only_calls_extract_but_not_texture(self, tmp_path: Path) -> None:
        """`--mesh-only` should only call sdf-extract-mesh for SDF models."""
        repo_root = Path(__file__).resolve().parents[1]
        exp_path = tmp_path / "train" / "scene" / "neus-facto"
        exp_path.mkdir(parents=True, exist_ok=True)
        (exp_path / "config.yml").write_text("dummy: true\n", encoding="utf-8")

        log_path = tmp_path / "stub.log"
        bin_dir = tmp_path / "bin"
        _make_stub_binaries(bin_dir, log_path)

        env_overrides = {
            "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
            "MINI_MESH_STUB_LOG": str(log_path),
        }

        result = _run_export_script(repo_root, exp_path, ["--mesh-only"], env_overrides)
        assert result.returncode == 0, result.stderr

        log = log_path.read_text(encoding="utf-8")
        assert "sdf-extract-mesh" in log
        assert "sdf-texture-mesh" not in log

    def test_texture_only_uses_existing_mesh_default_path(self, tmp_path: Path) -> None:
        """`--texture-only` should texture the default mesh.ply if present, passing the texture
        flags sdf-texture-mesh takes and not ns-export's --px-per-uv-triangle, which it rejects."""
        repo_root = Path(__file__).resolve().parents[1]
        exp_path = tmp_path / "train" / "scene" / "neus-facto"
        exp_path.mkdir(parents=True, exist_ok=True)
        (exp_path / "config.yml").write_text("dummy: true\n", encoding="utf-8")
        # Default mesh path that export.sh expects.
        (exp_path / "mesh.ply").write_text("ply\n", encoding="utf-8")

        log_path = tmp_path / "stub.log"
        bin_dir = tmp_path / "bin"
        _make_stub_binaries(bin_dir, log_path)

        env_overrides = {
            "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
            "MINI_MESH_STUB_LOG": str(log_path),
        }

        result = _run_export_script(
            repo_root,
            exp_path,
            ["--texture-only", "--num-pixels-per-side", "4096", "--px-per-uv-triangle", "8"],
            env_overrides,
        )
        assert result.returncode == 0, result.stderr

        log = log_path.read_text(encoding="utf-8")
        texture_call = next(line for line in log.splitlines() if "sdf-texture-mesh" in line)
        assert "--num-pixels-per-side 4096" in texture_call
        assert "--px-per-uv-triangle" not in texture_call
        assert "sdf-extract-mesh" not in log

    def test_texture_only_with_custom_input_mesh(self, tmp_path: Path) -> None:
        """Custom mesh via --input-mesh-filename should be passed through."""
        repo_root = Path(__file__).resolve().parents[1]
        exp_path = tmp_path / "train" / "scene" / "neus-facto"
        exp_path.mkdir(parents=True, exist_ok=True)
        (exp_path / "config.yml").write_text("dummy: true\n", encoding="utf-8")

        custom_mesh = exp_path / "mesh_edited.ply"
        custom_mesh.write_text("ply\n", encoding="utf-8")

        log_path = tmp_path / "stub.log"
        bin_dir = tmp_path / "bin"
        _make_stub_binaries(bin_dir, log_path)

        env_overrides = {
            "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
            "MINI_MESH_STUB_LOG": str(log_path),
        }

        result = _run_export_script(
            repo_root,
            exp_path,
            ["--texture-only", "--input-mesh-filename", str(custom_mesh)],
            env_overrides,
        )
        assert result.returncode == 0, result.stderr

        log = log_path.read_text(encoding="utf-8")
        assert "sdf-texture-mesh" in log
        assert str(custom_mesh) in log

    def test_invalid_flag_combinations_fail_for_sdf(self, tmp_path: Path) -> None:
        """Invalid SDF flag combinations should exit non-zero with an error."""
        repo_root = Path(__file__).resolve().parents[1]
        exp_path = tmp_path / "train" / "scene" / "neus-facto"
        exp_path.mkdir(parents=True, exist_ok=True)
        (exp_path / "config.yml").write_text("dummy: true\n", encoding="utf-8")

        log_path = tmp_path / "stub.log"
        bin_dir = tmp_path / "bin"
        _make_stub_binaries(bin_dir, log_path)

        env_overrides = {
            "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
            "MINI_MESH_STUB_LOG": str(log_path),
        }

        # --mesh-only and --texture-only together should fail.
        result = _run_export_script(
            repo_root,
            exp_path,
            ["--mesh-only", "--texture-only"],
            env_overrides,
        )
        assert result.returncode != 0
        assert "--mesh-only and --texture-only" in result.stdout

        # --input-mesh-filename without --texture-only should fail.
        custom_mesh = exp_path / "mesh_edited.ply"
        custom_mesh.write_text("ply\n", encoding="utf-8")
        result = _run_export_script(
            repo_root,
            exp_path,
            ["--input-mesh-filename", str(custom_mesh)],
            env_overrides,
        )
        assert result.returncode != 0
        assert "requires --texture-only" in result.stdout


def test_a_kept_export_names_the_options_it_was_not_rewritten_for(tmp_path: Path) -> None:
    """A second export with other options keeps the files and says which options differ."""
    repo_root = Path(__file__).resolve().parents[1]
    exp_path = tmp_path / "train" / "scene" / "neus-facto"
    exp_path.mkdir(parents=True)
    (exp_path / "config.yml").write_text("dummy: true\n", encoding="utf-8")

    log_path = tmp_path / "stub.log"
    bin_dir = tmp_path / "bin"
    _make_stub_binaries(bin_dir, log_path)
    # The texture bake writes its mesh, with the arguments as content.
    (bin_dir / "sdf-extract-mesh").write_text(
        f'#!/usr/bin/env bash\necho ply >"{exp_path}/mesh.ply"\n', encoding="utf-8"
    )
    (bin_dir / "sdf-texture-mesh").write_text(
        f'#!/usr/bin/env bash\necho "$@" | tee "{exp_path}/mesh.obj" >"{exp_path}/mesh.glb"\n',
        encoding="utf-8",
    )
    env = {
        "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
        "MINI_MESH_STUB_LOG": str(log_path),
    }

    def export(faces: str) -> str:
        args = ["--no-clean", "--no-web-copy", "--target-num-faces", faces]
        result = _run_export_script(repo_root, exp_path, args, env)
        assert result.returncode == 0, result.stderr
        return result.stdout

    export("12000")
    made = (exp_path / "mesh.glb").read_text(encoding="utf-8")

    assert "[WARN]" not in export("12000")
    last = export("40000").strip().splitlines()[-1]
    assert last.startswith("[WARN]: Kept the existing export")
    assert "--target-num-faces 12000 -> 40000" in last
    assert "--overwrite" in last
    assert (exp_path / "mesh.glb").read_text(encoding="utf-8") == made


class TestExportScriptNerfGuards:
    """Tests that NeRF experiments reject SDF-only flags."""

    def test_nerf_experiment_rejects_sdf_only_flags(self, tmp_path: Path) -> None:
        """NeRF/splat/ngp experiments must error on SDF-only flags."""
        repo_root = Path(__file__).resolve().parents[1]
        exp_path = tmp_path / "train" / "scene" / "nerfacto"
        exp_path.mkdir(parents=True, exist_ok=True)
        (exp_path / "config.yml").write_text("dummy: true\n", encoding="utf-8")

        log_path = tmp_path / "stub.log"
        bin_dir = tmp_path / "bin"
        _make_stub_binaries(bin_dir, log_path)

        env_overrides = {
            "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
            "MINI_MESH_STUB_LOG": str(log_path),
        }

        result = _run_export_script(
            repo_root,
            exp_path,
            ["--mesh-only"],
            env_overrides,
        )
        assert result.returncode != 0
        assert "only supported for SDF experiments" in result.stdout


class TestExportScriptNerfWorkflow:
    """Tests for NeRF export argument routing."""

    def test_splat_export_skips_existing_output_without_overwrite(self, tmp_path: Path) -> None:
        """Gaussian splat export should be idempotent when splat.ply already exists."""
        repo_root = Path(__file__).resolve().parents[1]
        exp_path = tmp_path / "train" / "scene" / "splatfacto" / "run"
        exp_path.mkdir(parents=True, exist_ok=True)
        (exp_path / "config.yml").write_text("dummy: true\n", encoding="utf-8")
        (exp_path / "splat.ply").write_text("ply\n", encoding="utf-8")

        log_path = tmp_path / "stub.log"
        bin_dir = tmp_path / "bin"
        _make_stub_binaries(bin_dir, log_path)

        env_overrides = {
            "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
            "MINI_MESH_STUB_LOG": str(log_path),
        }

        result = _run_export_script(repo_root, exp_path, [], env_overrides)
        assert result.returncode == 0, result.stderr
        assert not log_path.exists()

    def test_splat_export_overwrites_existing_output_when_requested(self, tmp_path: Path) -> None:
        """--overwrite should rerun Gaussian splat export even when splat.ply exists."""
        repo_root = Path(__file__).resolve().parents[1]
        exp_path = tmp_path / "train" / "scene" / "splatfacto" / "run"
        exp_path.mkdir(parents=True, exist_ok=True)
        (exp_path / "config.yml").write_text("dummy: true\n", encoding="utf-8")
        (exp_path / "splat.ply").write_text("ply\n", encoding="utf-8")

        log_path = tmp_path / "stub.log"
        bin_dir = tmp_path / "bin"
        _make_stub_binaries(bin_dir, log_path)

        env_overrides = {
            "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
            "MINI_MESH_STUB_LOG": str(log_path),
        }

        result = _run_export_script(repo_root, exp_path, ["--overwrite"], env_overrides)
        assert result.returncode == 0, result.stderr

        log = log_path.read_text(encoding="utf-8")
        assert "ns-export gaussian-splat" in log

    def test_splatfacto_w_light_export_skips_existing_output_without_overwrite(
        self, tmp_path: Path
    ) -> None:
        """The local splatfacto-w exporter should use the same output skip rule."""
        repo_root = Path(__file__).resolve().parents[1]
        exp_path = tmp_path / "train" / "scene" / "splatfacto-w-light" / "run"
        exp_path.mkdir(parents=True, exist_ok=True)
        (exp_path / "config.yml").write_text("dummy: true\n", encoding="utf-8")
        (exp_path / "splat.ply").write_text("ply\n", encoding="utf-8")

        log_path = tmp_path / "stub.log"
        bin_dir = tmp_path / "bin"
        _make_stub_binaries(bin_dir, log_path)
        python_stub = bin_dir / "python"
        python_stub.write_text(
            "\n".join(
                [
                    "#!/usr/bin/env bash",
                    'echo "$0 $@" >> "$MINI_MESH_STUB_LOG"',
                ]
            ),
            encoding="utf-8",
        )
        python_stub.chmod(0o755)

        env_overrides = {
            "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
            "MINI_MESH_STUB_LOG": str(log_path),
        }

        result = _run_export_script(repo_root, exp_path, [], env_overrides)
        assert result.returncode == 0, result.stderr
        assert not log_path.exists()

    def test_pointcloud_export_skips_existing_output_without_overwrite(
        self, tmp_path: Path
    ) -> None:
        """Point cloud export should be idempotent when point_cloud.ply already exists."""
        repo_root = Path(__file__).resolve().parents[1]
        exp_path = tmp_path / "train" / "scene" / "nerfacto"
        exp_path.mkdir(parents=True, exist_ok=True)
        (exp_path / "config.yml").write_text("dummy: true\n", encoding="utf-8")
        (exp_path / "point_cloud.ply").write_text("ply\n", encoding="utf-8")

        log_path = tmp_path / "stub.log"
        bin_dir = tmp_path / "bin"
        _make_stub_binaries(bin_dir, log_path)

        env_overrides = {
            "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
            "MINI_MESH_STUB_LOG": str(log_path),
        }

        result = _run_export_script(repo_root, exp_path, ["--method", "pointcloud"], env_overrides)
        assert result.returncode == 0, result.stderr
        assert not log_path.exists()

    def test_tsdf_export_skips_existing_output_without_overwrite(self, tmp_path: Path) -> None:
        """TSDF export should be idempotent when tsdf_mesh.ply already exists."""
        repo_root = Path(__file__).resolve().parents[1]
        exp_path = tmp_path / "train" / "scene" / "nerfacto"
        exp_path.mkdir(parents=True, exist_ok=True)
        (exp_path / "config.yml").write_text("dummy: true\n", encoding="utf-8")
        (exp_path / "tsdf_mesh.ply").write_text("ply\n", encoding="utf-8")

        log_path = tmp_path / "stub.log"
        bin_dir = tmp_path / "bin"
        _make_stub_binaries(bin_dir, log_path)

        env_overrides = {
            "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
            "MINI_MESH_STUB_LOG": str(log_path),
        }

        result = _run_export_script(repo_root, exp_path, ["--method", "tsdf"], env_overrides)
        assert result.returncode == 0, result.stderr
        assert not log_path.exists()

    def test_poisson_export_skips_existing_output_without_overwrite(self, tmp_path: Path) -> None:
        """Poisson export should be idempotent when poisson_mesh.ply already exists."""
        repo_root = Path(__file__).resolve().parents[1]
        exp_path = tmp_path / "train" / "scene" / "nerfacto"
        exp_path.mkdir(parents=True, exist_ok=True)
        (exp_path / "config.yml").write_text("dummy: true\n", encoding="utf-8")
        (exp_path / "poisson_mesh.ply").write_text("ply\n", encoding="utf-8")

        log_path = tmp_path / "stub.log"
        bin_dir = tmp_path / "bin"
        _make_stub_binaries(bin_dir, log_path)

        env_overrides = {
            "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
            "MINI_MESH_STUB_LOG": str(log_path),
        }

        result = _run_export_script(repo_root, exp_path, [], env_overrides)
        assert result.returncode == 0, result.stderr
        assert not log_path.exists()

    def test_nerf_export_runs_repeated_methods_in_order(self, tmp_path: Path) -> None:
        """Repeated --method flags should run each requested NeRF exporter."""
        repo_root = Path(__file__).resolve().parents[1]
        exp_path = tmp_path / "train" / "scene" / "nerfacto"
        exp_path.mkdir(parents=True, exist_ok=True)
        (exp_path / "config.yml").write_text("dummy: true\n", encoding="utf-8")

        log_path = tmp_path / "stub.log"
        bin_dir = tmp_path / "bin"
        _make_stub_binaries(bin_dir, log_path)

        env_overrides = {
            "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
            "MINI_MESH_STUB_LOG": str(log_path),
        }

        result = _run_export_script(
            repo_root,
            exp_path,
            ["--method", "pointcloud", "--method", "poisson"],
            env_overrides,
        )
        assert result.returncode == 0, result.stderr

        log = log_path.read_text(encoding="utf-8")
        assert "ns-export pointcloud" in log
        assert "ns-export poisson" in log
        assert log.index("ns-export pointcloud") < log.index("ns-export poisson")
        assert "ns-export tsdf" not in log

    def test_texture_bake_flags_reach_only_sdf_texturing(self, tmp_path: Path) -> None:
        """Regression: --num-cameras and --pad-px went to ns-export too, which rejects them."""
        repo_root = Path(__file__).resolve().parents[1]
        log_path = tmp_path / "stub.log"
        bin_dir = tmp_path / "bin"
        _make_stub_binaries(bin_dir, log_path)
        env_overrides = {
            "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
            "MINI_MESH_STUB_LOG": str(log_path),
        }
        flags = ["--num-cameras", "2", "--pad-px", "8"]
        for model in ("nerfacto", "neus-facto"):
            exp_path = tmp_path / "train" / "scene" / model
            exp_path.mkdir(parents=True)
            (exp_path / "config.yml").write_text("dummy: true\n", encoding="utf-8")
            (exp_path / "mesh.ply").write_text("ply\n", encoding="utf-8")
            result = _run_export_script(repo_root, exp_path, flags, env_overrides)
            assert result.returncode == 0, result.stderr

        lines = log_path.read_text(encoding="utf-8").splitlines()
        nerf = [line for line in lines if "ns-export" in line]
        texture = [line for line in lines if "sdf-texture-mesh" in line]
        assert nerf and not any("--pad-px" in line or "--num-cameras" in line for line in nerf)
        assert texture
        assert all("--num-cameras 2" in line and "--pad-px 8" in line for line in texture)

    def test_nerf_export_runs_comma_separated_methods(self, tmp_path: Path) -> None:
        """A single --method value may request multiple NeRF exporters."""
        repo_root = Path(__file__).resolve().parents[1]
        exp_path = tmp_path / "train" / "scene" / "nerfacto"
        exp_path.mkdir(parents=True, exist_ok=True)
        (exp_path / "config.yml").write_text("dummy: true\n", encoding="utf-8")

        log_path = tmp_path / "stub.log"
        bin_dir = tmp_path / "bin"
        _make_stub_binaries(bin_dir, log_path)

        env_overrides = {
            "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
            "MINI_MESH_STUB_LOG": str(log_path),
        }

        result = _run_export_script(
            repo_root,
            exp_path,
            ["--method", "poisson,pointcloud"],
            env_overrides,
        )
        assert result.returncode == 0, result.stderr

        log = log_path.read_text(encoding="utf-8")
        assert "ns-export poisson" in log
        assert "ns-export pointcloud" in log

    def test_nerf_multi_export_skips_existing_outputs_independently(self, tmp_path: Path) -> None:
        """Existing output for one requested method should not skip the other methods."""
        repo_root = Path(__file__).resolve().parents[1]
        exp_path = tmp_path / "train" / "scene" / "nerfacto"
        exp_path.mkdir(parents=True, exist_ok=True)
        (exp_path / "config.yml").write_text("dummy: true\n", encoding="utf-8")
        (exp_path / "poisson_mesh.ply").write_text("ply\n", encoding="utf-8")

        log_path = tmp_path / "stub.log"
        bin_dir = tmp_path / "bin"
        _make_stub_binaries(bin_dir, log_path)

        env_overrides = {
            "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
            "MINI_MESH_STUB_LOG": str(log_path),
        }

        result = _run_export_script(
            repo_root,
            exp_path,
            ["--method", "poisson,pointcloud"],
            env_overrides,
        )
        assert result.returncode == 0, result.stderr
        assert "poisson_mesh.ply already exists" in result.stdout

        log = log_path.read_text(encoding="utf-8")
        assert "ns-export pointcloud" in log
        assert "ns-export poisson" not in log

    def test_nerf_export_renders_orbit_frames_without_default_poisson(self, tmp_path: Path) -> None:
        """`orbit-frames` should render frames without also running the default Poisson export."""
        repo_root = Path(__file__).resolve().parents[1]
        exp_path = tmp_path / "train" / "scene" / "nerfacto"
        exp_path.mkdir(parents=True, exist_ok=True)
        (exp_path / "config.yml").write_text("dummy: true\n", encoding="utf-8")

        log_path = tmp_path / "stub.log"
        bin_dir = tmp_path / "bin"
        _make_stub_binaries(bin_dir, log_path)

        env_overrides = {
            "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
            "MINI_MESH_STUB_LOG": str(log_path),
        }

        result = _run_export_script(
            repo_root, exp_path, ["--method", "orbit-frames"], env_overrides
        )
        assert result.returncode == 0, result.stderr

        log = log_path.read_text(encoding="utf-8")
        assert "ns-render spiral" in log
        assert f"--output-path {exp_path / 'orbit_frames'}" in log
        assert "--output-format images" in log
        assert "--seconds 30" in log
        assert "--frame-rate 1" in log
        assert "ns-export poisson" not in log

    def test_orbit_frames_default_to_jpeg(self, tmp_path: Path) -> None:
        """Delivery frames stay JPEG unless the caller asks otherwise."""
        repo_root = Path(__file__).resolve().parents[1]
        exp_path = tmp_path / "train" / "scene" / "nerfacto"
        exp_path.mkdir(parents=True, exist_ok=True)
        (exp_path / "config.yml").write_text("dummy: true\n", encoding="utf-8")

        log_path = tmp_path / "stub.log"
        bin_dir = tmp_path / "bin"
        _make_stub_binaries(bin_dir, log_path)

        env_overrides = {
            "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
            "MINI_MESH_STUB_LOG": str(log_path),
        }

        result = _run_export_script(
            repo_root, exp_path, ["--method", "orbit-frames"], env_overrides
        )
        assert result.returncode == 0, result.stderr
        assert "--image-format jpeg" in log_path.read_text(encoding="utf-8")

    def test_orbit_frames_accept_png_for_measurement(self, tmp_path: Path) -> None:
        """Frames scored against other renders need the lossless format to reach ns-render."""
        repo_root = Path(__file__).resolve().parents[1]
        exp_path = tmp_path / "train" / "scene" / "nerfacto"
        exp_path.mkdir(parents=True, exist_ok=True)
        (exp_path / "config.yml").write_text("dummy: true\n", encoding="utf-8")

        log_path = tmp_path / "stub.log"
        bin_dir = tmp_path / "bin"
        _make_stub_binaries(bin_dir, log_path)

        env_overrides = {
            "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
            "MINI_MESH_STUB_LOG": str(log_path),
        }

        result = _run_export_script(
            repo_root,
            exp_path,
            ["--method", "orbit-frames", "--orbit-image-format", "png"],
            env_overrides,
        )
        assert result.returncode == 0, result.stderr
        assert "--image-format png" in log_path.read_text(encoding="utf-8")

    def test_orbit_format_change_does_not_render_into_a_stale_directory(
        self, tmp_path: Path
    ) -> None:
        """Frames left from another format are not the output that was asked for."""
        repo_root = Path(__file__).resolve().parents[1]
        exp_path = tmp_path / "train" / "scene" / "nerfacto"
        exp_path.mkdir(parents=True, exist_ok=True)
        (exp_path / "config.yml").write_text("dummy: true\n", encoding="utf-8")
        frames = exp_path / "orbit_frames"
        frames.mkdir()
        (frames / "00000.jpg").write_text("old", encoding="utf-8")

        log_path = tmp_path / "stub.log"
        bin_dir = tmp_path / "bin"
        _make_stub_binaries(bin_dir, log_path)

        env_overrides = {
            "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
            "MINI_MESH_STUB_LOG": str(log_path),
        }

        result = _run_export_script(
            repo_root,
            exp_path,
            ["--method", "orbit-frames", "--orbit-image-format", "png"],
            env_overrides,
        )
        assert result.returncode == 0, result.stderr
        assert "those frames are not png" in result.stdout
        assert not log_path.exists() or "ns-render spiral" not in log_path.read_text(
            encoding="utf-8"
        )
        assert (frames / "00000.jpg").exists()

    def test_orbit_overwrite_clears_frames_of_the_previous_format(self, tmp_path: Path) -> None:
        """--overwrite re-renders, so the old frames go rather than mixing with the new."""
        repo_root = Path(__file__).resolve().parents[1]
        exp_path = tmp_path / "train" / "scene" / "nerfacto"
        exp_path.mkdir(parents=True, exist_ok=True)
        (exp_path / "config.yml").write_text("dummy: true\n", encoding="utf-8")
        frames = exp_path / "orbit_frames"
        frames.mkdir()
        (frames / "00000.jpg").write_text("old", encoding="utf-8")

        log_path = tmp_path / "stub.log"
        bin_dir = tmp_path / "bin"
        _make_stub_binaries(bin_dir, log_path)
        # A renderer that writes nothing leaves the earlier frames in place.
        for name in ("ns-render", "python"):
            with (bin_dir / name).open("a", encoding="utf-8") as stub:
                stub.write(f"\nmkdir -p {frames} && echo new >{frames}/00000.png\n")

        env_overrides = {
            "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
            "MINI_MESH_STUB_LOG": str(log_path),
        }

        result = _run_export_script(
            repo_root,
            exp_path,
            ["--method", "orbit-frames", "--orbit-image-format", "png", "--overwrite"],
            env_overrides,
        )
        assert result.returncode == 0, result.stderr
        assert "--image-format png" in log_path.read_text(encoding="utf-8")
        assert not (frames / "00000.jpg").exists()

    def test_orbit_image_format_rejects_unknown_value(self, tmp_path: Path) -> None:
        """An unsupported format fails loudly rather than reaching the renderer."""
        repo_root = Path(__file__).resolve().parents[1]
        exp_path = tmp_path / "train" / "scene" / "nerfacto"
        exp_path.mkdir(parents=True, exist_ok=True)
        (exp_path / "config.yml").write_text("dummy: true\n", encoding="utf-8")

        result = _run_export_script(
            repo_root,
            exp_path,
            ["--method", "orbit-frames", "--orbit-image-format", "webp"],
        )
        assert result.returncode != 0
        assert "--orbit-image-format must be one of" in result.stdout + result.stderr

    def test_nerf_export_combines_mesh_and_orbit_frames(self, tmp_path: Path) -> None:
        """`orbit-frames` should compose with other requested NeRF export methods."""
        repo_root = Path(__file__).resolve().parents[1]
        exp_path = tmp_path / "train" / "scene" / "nerfacto"
        exp_path.mkdir(parents=True, exist_ok=True)
        (exp_path / "config.yml").write_text("dummy: true\n", encoding="utf-8")

        log_path = tmp_path / "stub.log"
        bin_dir = tmp_path / "bin"
        _make_stub_binaries(bin_dir, log_path)

        env_overrides = {
            "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
            "MINI_MESH_STUB_LOG": str(log_path),
        }

        result = _run_export_script(
            repo_root, exp_path, ["--method", "poisson,orbit-frames"], env_overrides
        )
        assert result.returncode == 0, result.stderr

        log = log_path.read_text(encoding="utf-8")
        assert "ns-export poisson" in log
        assert "ns-render spiral" in log

    def test_orbit_frames_skip_existing_frame_dir_without_overwrite(self, tmp_path: Path) -> None:
        """Existing orbit frame output should be idempotent like mesh and splat outputs."""
        repo_root = Path(__file__).resolve().parents[1]
        exp_path = tmp_path / "train" / "scene" / "nerfacto"
        exp_path.mkdir(parents=True, exist_ok=True)
        (exp_path / "config.yml").write_text("dummy: true\n", encoding="utf-8")
        orbit_frames = exp_path / "orbit_frames"
        orbit_frames.mkdir()
        (orbit_frames / "00000.png").write_text("png\n", encoding="utf-8")

        log_path = tmp_path / "stub.log"
        bin_dir = tmp_path / "bin"
        _make_stub_binaries(bin_dir, log_path)

        env_overrides = {
            "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
            "MINI_MESH_STUB_LOG": str(log_path),
        }

        result = _run_export_script(
            repo_root, exp_path, ["--method", "orbit-frames"], env_overrides
        )
        assert result.returncode == 0, result.stderr
        assert "orbit_frames already exists" in result.stdout
        assert not log_path.exists()

    def test_orbit_frames_infers_data_path_for_run_directory(self, tmp_path: Path) -> None:
        """Orbit rendering should recover from Docker-style /data paths in saved configs."""
        repo_root = Path(__file__).resolve().parents[1]
        scene_dir = tmp_path / "scene"
        exp_path = scene_dir / "train" / "sfmcmc" / "splatfacto" / "run"
        exp_path.mkdir(parents=True, exist_ok=True)
        (scene_dir / "transforms.json").write_text("{}", encoding="utf-8")
        (exp_path / "config.yml").write_text("dummy: true\n", encoding="utf-8")
        (exp_path / "splat.ply").write_text("ply\n", encoding="utf-8")

        log_path = tmp_path / "stub.log"
        bin_dir = tmp_path / "bin"
        _make_stub_binaries(bin_dir, log_path)
        python_stub = bin_dir / "python"
        python_stub.write_text(
            "\n".join(
                [
                    "#!/usr/bin/env bash",
                    'echo "$0 $@" >> "$MINI_MESH_STUB_LOG"',
                ]
            ),
            encoding="utf-8",
        )
        python_stub.chmod(0o755)

        env_overrides = {
            "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
            "MINI_MESH_STUB_LOG": str(log_path),
        }

        result = _run_export_script(
            repo_root, exp_path, ["--method", "orbit-frames"], env_overrides
        )
        assert result.returncode == 0, result.stderr

        log = log_path.read_text(encoding="utf-8")
        assert f"python {repo_root / 'scripts' / 'render_nerfstudio_orbit.py'}" in log
        assert f"--data {scene_dir}" in log
        assert "ns-render spiral" not in log

    def test_splat_export_uses_parent_model_name_for_run_timestamp(self, tmp_path: Path) -> None:
        """Pipeline paths end in /run, but the model name is the parent directory."""
        repo_root = Path(__file__).resolve().parents[1]
        exp_path = tmp_path / "train" / "scene" / "splatfacto" / "run"
        exp_path.mkdir(parents=True, exist_ok=True)
        (exp_path / "config.yml").write_text("dummy: true\n", encoding="utf-8")

        log_path = tmp_path / "stub.log"
        bin_dir = tmp_path / "bin"
        _make_stub_binaries(bin_dir, log_path)

        env_overrides = {
            "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
            "MINI_MESH_STUB_LOG": str(log_path),
        }

        result = _run_export_script(repo_root, exp_path, [], env_overrides)
        assert result.returncode == 0, result.stderr

        log = log_path.read_text(encoding="utf-8")
        assert "ns-export gaussian-splat" in log
        assert "sdf-extract-mesh" not in log

    def test_splat_export_can_add_orbit_frames(self, tmp_path: Path) -> None:
        """Splat exports should be able to add the same orbit frame sequence."""
        repo_root = Path(__file__).resolve().parents[1]
        exp_path = tmp_path / "train" / "scene" / "splatfacto" / "run"
        exp_path.mkdir(parents=True, exist_ok=True)
        (exp_path / "config.yml").write_text("dummy: true\n", encoding="utf-8")

        log_path = tmp_path / "stub.log"
        bin_dir = tmp_path / "bin"
        _make_stub_binaries(bin_dir, log_path)

        env_overrides = {
            "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
            "MINI_MESH_STUB_LOG": str(log_path),
        }

        result = _run_export_script(
            repo_root, exp_path, ["--method", "orbit-frames"], env_overrides
        )
        assert result.returncode == 0, result.stderr

        log = log_path.read_text(encoding="utf-8")
        assert "ns-export gaussian-splat" in log
        assert "ns-render spiral" in log

    def test_splat_mcmc_export_uses_parent_model_name_for_run_timestamp(
        self, tmp_path: Path
    ) -> None:
        """splatfacto-mcmc should route through the Nerfstudio splat exporter."""
        repo_root = Path(__file__).resolve().parents[1]
        exp_path = tmp_path / "train" / "scene" / "splatfacto-mcmc" / "run"
        exp_path.mkdir(parents=True, exist_ok=True)
        (exp_path / "config.yml").write_text("dummy: true\n", encoding="utf-8")

        log_path = tmp_path / "stub.log"
        bin_dir = tmp_path / "bin"
        _make_stub_binaries(bin_dir, log_path)

        env_overrides = {
            "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
            "MINI_MESH_STUB_LOG": str(log_path),
        }

        result = _run_export_script(repo_root, exp_path, [], env_overrides)
        assert result.returncode == 0, result.stderr

        log = log_path.read_text(encoding="utf-8")
        assert "ns-export gaussian-splat" in log
        assert "sdf-extract-mesh" not in log

    def test_splatfacto_w_light_uses_local_exporter(self, tmp_path: Path) -> None:
        """splatfacto-w-light needs the local duck-typed Gaussian exporter."""
        repo_root = Path(__file__).resolve().parents[1]
        exp_path = tmp_path / "train" / "scene" / "splatfacto-w-light" / "run"
        exp_path.mkdir(parents=True, exist_ok=True)
        (exp_path / "config.yml").write_text("dummy: true\n", encoding="utf-8")

        log_path = tmp_path / "stub.log"
        bin_dir = tmp_path / "bin"
        _make_stub_binaries(bin_dir, log_path)
        python_stub = bin_dir / "python"
        python_stub.write_text(
            "\n".join(
                [
                    "#!/usr/bin/env bash",
                    'echo "$0 $@" >> "$MINI_MESH_STUB_LOG"',
                ]
            ),
            encoding="utf-8",
        )
        python_stub.chmod(0o755)

        env_overrides = {
            "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
            "MINI_MESH_STUB_LOG": str(log_path),
        }

        result = _run_export_script(repo_root, exp_path, [], env_overrides)
        assert result.returncode == 0, result.stderr

        log = log_path.read_text(encoding="utf-8")
        assert f"python {repo_root / 'scripts' / 'export_splatfactow.py'}" in log
        assert "ns-export gaussian-splat" not in log
        assert "sdf-extract-mesh" not in log

    def test_splatfacto_w_light_forwards_appearance_bake_selection(self, tmp_path: Path) -> None:
        """The W-light exporter should let users choose which appearance to bake."""
        repo_root = Path(__file__).resolve().parents[1]
        exp_path = tmp_path / "train" / "scene" / "splatfacto-w-light" / "run"
        exp_path.mkdir(parents=True, exist_ok=True)
        (exp_path / "config.yml").write_text("dummy: true\n", encoding="utf-8")

        log_path = tmp_path / "stub.log"
        bin_dir = tmp_path / "bin"
        _make_stub_binaries(bin_dir, log_path)
        python_stub = bin_dir / "python"
        python_stub.write_text(
            "\n".join(
                [
                    "#!/usr/bin/env bash",
                    'echo "$0 $@" >> "$MINI_MESH_STUB_LOG"',
                ]
            ),
            encoding="utf-8",
        )
        python_stub.chmod(0o755)

        env_overrides = {
            "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
            "MINI_MESH_STUB_LOG": str(log_path),
        }

        result = _run_export_script(
            repo_root,
            exp_path,
            ["--appearance-mode", "index", "--appearance-idx", "2"],
            env_overrides,
        )
        assert result.returncode == 0, result.stderr

        log = log_path.read_text(encoding="utf-8")
        assert "--appearance-mode index --appearance-idx 2" in log

    def test_nerf_export_rejects_splatfactow_appearance_selection(self, tmp_path: Path) -> None:
        """Appearance bake selection is only defined for the W-light exporter."""
        repo_root = Path(__file__).resolve().parents[1]
        exp_path = tmp_path / "train" / "scene" / "nerfacto"
        exp_path.mkdir(parents=True, exist_ok=True)
        (exp_path / "config.yml").write_text("dummy: true\n", encoding="utf-8")

        log_path = tmp_path / "stub.log"
        bin_dir = tmp_path / "bin"
        _make_stub_binaries(bin_dir, log_path)

        env_overrides = {
            "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
            "MINI_MESH_STUB_LOG": str(log_path),
        }

        result = _run_export_script(
            repo_root, exp_path, ["--appearance-mode", "mean"], env_overrides
        )

        assert result.returncode != 0
        assert "only supported for splatfacto-w-light exports" in result.stdout

    def test_poisson_export_does_not_forward_bounding_box_args(self, tmp_path: Path) -> None:
        """Poisson export does not accept bounding-box min/max arguments."""
        repo_root = Path(__file__).resolve().parents[1]
        exp_path = tmp_path / "train" / "scene" / "nerfacto"
        exp_path.mkdir(parents=True, exist_ok=True)
        (exp_path / "config.yml").write_text("dummy: true\n", encoding="utf-8")

        log_path = tmp_path / "stub.log"
        bin_dir = tmp_path / "bin"
        _make_stub_binaries(bin_dir, log_path)

        env_overrides = {
            "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
            "MINI_MESH_STUB_LOG": str(log_path),
        }

        result = _run_export_script(
            repo_root,
            exp_path,
            [
                "--bounding-box-min",
                "-0.5",
                "-0.5",
                "-0.5",
                "--bounding-box-max",
                "0.5",
                "0.5",
                "0.5",
                "--obb-center",
                "0",
                "0",
                "0",
                "--obb-scale",
                "0",
                "0",
                "0",
            ],
            env_overrides,
        )
        assert result.returncode == 0, result.stderr

        log = log_path.read_text(encoding="utf-8")
        assert "ns-export poisson" in log
        assert "--obb-center 0 0 0" in log
        assert "--obb-scale 0 0 0" in log
        assert "--bounding-box-min" not in log
        assert "--bounding-box-max" not in log

    def test_pointcloud_export_does_not_forward_bounding_box_args(self, tmp_path: Path) -> None:
        """Pointcloud export uses OBB cropping, not TSDF bounding-box flags."""
        repo_root = Path(__file__).resolve().parents[1]
        exp_path = tmp_path / "train" / "scene" / "nerfacto"
        exp_path.mkdir(parents=True, exist_ok=True)
        (exp_path / "config.yml").write_text("dummy: true\n", encoding="utf-8")

        log_path = tmp_path / "stub.log"
        bin_dir = tmp_path / "bin"
        _make_stub_binaries(bin_dir, log_path)

        env_overrides = {
            "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
            "MINI_MESH_STUB_LOG": str(log_path),
        }

        result = _run_export_script(
            repo_root,
            exp_path,
            [
                "--method",
                "pointcloud",
                "--bounding-box-min",
                "-0.5",
                "-0.5",
                "-0.5",
                "--bounding-box-max",
                "0.5",
                "0.5",
                "0.5",
            ],
            env_overrides,
        )
        assert result.returncode == 0, result.stderr

        log = log_path.read_text(encoding="utf-8")
        assert "ns-export pointcloud" in log
        assert "--bounding-box-min" not in log
        assert "--bounding-box-max" not in log

    def test_gaussian_splat_export_does_not_forward_bounding_box_args(self, tmp_path: Path) -> None:
        """Gaussian splat export uses OBB cropping, not TSDF bounding-box flags."""
        repo_root = Path(__file__).resolve().parents[1]
        exp_path = tmp_path / "train" / "scene" / "splatfacto" / "run"
        exp_path.mkdir(parents=True, exist_ok=True)
        (exp_path / "config.yml").write_text("dummy: true\n", encoding="utf-8")

        log_path = tmp_path / "stub.log"
        bin_dir = tmp_path / "bin"
        _make_stub_binaries(bin_dir, log_path)

        env_overrides = {
            "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
            "MINI_MESH_STUB_LOG": str(log_path),
        }

        result = _run_export_script(
            repo_root,
            exp_path,
            [
                "--bounding-box-min",
                "-0.5",
                "-0.5",
                "-0.5",
                "--bounding-box-max",
                "0.5",
                "0.5",
                "0.5",
            ],
            env_overrides,
        )
        assert result.returncode == 0, result.stderr

        log = log_path.read_text(encoding="utf-8")
        assert "ns-export gaussian-splat" in log
        assert "--bounding-box-min" not in log
        assert "--bounding-box-max" not in log

    def test_tsdf_export_forwards_bounding_box_args(self, tmp_path: Path) -> None:
        """TSDF export accepts bounding-box min/max arguments."""
        repo_root = Path(__file__).resolve().parents[1]
        exp_path = tmp_path / "train" / "scene" / "nerfacto"
        exp_path.mkdir(parents=True, exist_ok=True)
        (exp_path / "config.yml").write_text("dummy: true\n", encoding="utf-8")

        log_path = tmp_path / "stub.log"
        bin_dir = tmp_path / "bin"
        _make_stub_binaries(bin_dir, log_path)

        env_overrides = {
            "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
            "MINI_MESH_STUB_LOG": str(log_path),
        }

        result = _run_export_script(
            repo_root,
            exp_path,
            [
                "--method",
                "tsdf",
                "--bounding-box-min",
                "-0.5",
                "-0.5",
                "-0.5",
                "--bounding-box-max",
                "0.5",
                "0.5",
                "0.5",
            ],
            env_overrides,
        )
        assert result.returncode == 0, result.stderr

        log = log_path.read_text(encoding="utf-8")
        assert "ns-export tsdf" in log
        assert "--bounding-box-min -0.5 -0.5 -0.5" in log
        assert "--bounding-box-max 0.5 0.5 0.5" in log

    def test_tsdf_export_forwards_downscale_factor(self, tmp_path: Path) -> None:
        """The documented TSDF downscale flag should reach ns-export."""
        repo_root = Path(__file__).resolve().parents[1]
        exp_path = tmp_path / "train" / "scene" / "nerfacto"
        exp_path.mkdir(parents=True, exist_ok=True)
        (exp_path / "config.yml").write_text("dummy: true\n", encoding="utf-8")

        log_path = tmp_path / "stub.log"
        bin_dir = tmp_path / "bin"
        _make_stub_binaries(bin_dir, log_path)

        env_overrides = {
            "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
            "MINI_MESH_STUB_LOG": str(log_path),
        }

        result = _run_export_script(
            repo_root,
            exp_path,
            ["--method", "tsdf", "--downscale-factor", "2"],
            env_overrides,
        )
        assert result.returncode == 0, result.stderr

        log = log_path.read_text(encoding="utf-8")
        assert "ns-export tsdf" in log
        assert "--downscale-factor 2" in log

    def test_tsdf_export_does_not_forward_single_resolution(self, tmp_path: Path) -> None:
        """SDF --resolution is a single int and must not collide with TSDF's 3-D resolution."""
        repo_root = Path(__file__).resolve().parents[1]
        exp_path = tmp_path / "train" / "scene" / "nerfacto"
        exp_path.mkdir(parents=True, exist_ok=True)
        (exp_path / "config.yml").write_text("dummy: true\n", encoding="utf-8")

        log_path = tmp_path / "stub.log"
        bin_dir = tmp_path / "bin"
        _make_stub_binaries(bin_dir, log_path)

        env_overrides = {
            "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
            "MINI_MESH_STUB_LOG": str(log_path),
        }

        result = _run_export_script(
            repo_root,
            exp_path,
            ["--method", "tsdf", "--resolution", "512"],
            env_overrides,
        )
        assert result.returncode == 0, result.stderr

        log = log_path.read_text(encoding="utf-8")
        assert "ns-export tsdf" in log
        assert "--resolution 256 256 256" in log
        assert "--resolution 512" not in log

    def test_nerf_export_forwards_single_obb_triplet(self, tmp_path: Path) -> None:
        """User OBB values should replace defaults instead of relying on last-wins parsing."""
        repo_root = Path(__file__).resolve().parents[1]
        exp_path = tmp_path / "train" / "scene" / "nerfacto"
        exp_path.mkdir(parents=True, exist_ok=True)
        (exp_path / "config.yml").write_text("dummy: true\n", encoding="utf-8")

        log_path = tmp_path / "stub.log"
        bin_dir = tmp_path / "bin"
        _make_stub_binaries(bin_dir, log_path)

        env_overrides = {
            "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
            "MINI_MESH_STUB_LOG": str(log_path),
        }

        result = _run_export_script(
            repo_root,
            exp_path,
            [
                "--obb-center",
                "1",
                "2",
                "3",
                "--obb-rotation",
                "4",
                "5",
                "6",
                "--obb-scale",
                "7",
                "8",
                "9",
            ],
            env_overrides,
        )
        assert result.returncode == 0, result.stderr

        log = log_path.read_text(encoding="utf-8")
        assert log.count("--obb-center") == 1
        assert log.count("--obb-rotation") == 1
        assert log.count("--obb-scale") == 1
        assert "--obb-center 1 2 3" in log
        assert "--obb-rotation 4 5 6" in log
        assert "--obb-scale 7 8 9" in log

    def _run_splat_export_with_cleanup(
        self, tmp_path: Path, extra_args: list[str], *, photos: bool = False
    ) -> tuple[subprocess.CompletedProcess[str], str]:
        """Export a splat again, over the one that is there."""
        repo_root = Path(__file__).resolve().parents[1]
        exp_path = tmp_path / "train" / "scene" / "splatfacto" / "run"
        exp_path.mkdir(parents=True, exist_ok=True)
        (exp_path / "config.yml").write_text("dummy: true\n", encoding="utf-8")
        (exp_path / "splat.ply").write_text("ply\n", encoding="utf-8")
        if photos:
            (tmp_path / "train" / "scene" / "transforms.json").write_text("{}", encoding="utf-8")

        log_path = tmp_path / "stub.log"
        bin_dir = tmp_path / "bin"
        _make_stub_binaries(bin_dir, log_path)
        # An exporter that writes nothing leaves the earlier export in place.
        with (bin_dir / "ns-export").open("a", encoding="utf-8") as stub:
            stub.write(f"\necho ply >{exp_path}/splat.ply\n")

        env_overrides = {
            "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
            "MINI_MESH_STUB_LOG": str(log_path),
        }

        result = _run_export_script(
            repo_root, exp_path, ["--overwrite", *extra_args], env_overrides
        )
        log = log_path.read_text(encoding="utf-8") if log_path.exists() else ""
        return result, log

    def test_splat_export_removes_floaters_by_default(self, tmp_path: Path) -> None:
        """With the training photos there, the export cleans without being asked."""
        result, log = self._run_splat_export_with_cleanup(tmp_path, [], photos=True)
        assert result.returncode == 0, result.stderr
        cleanup = [line for line in log.splitlines() if "clean_splat.py" in line]
        assert len(cleanup) == 1
        assert f"--floaters {tmp_path / 'train' / 'scene'}" in cleanup[0]
        assert "--opacity" not in cleanup[0]

    def test_splat_export_without_photos_keeps_every_gaussian(self, tmp_path: Path) -> None:
        """Nothing to judge floaters by, and an old filtered copy must not pass as this export."""
        stale = tmp_path / "train" / "scene" / "splatfacto" / "run" / "splat.clean.ply"
        stale.parent.mkdir(parents=True)
        stale.write_text("old", encoding="utf-8")
        result, log = self._run_splat_export_with_cleanup(tmp_path, [])
        assert result.returncode == 0, result.stderr
        assert "clean_splat.py" not in log
        assert not stale.exists()

    def test_a_failed_web_copy_leaves_the_splat(self, tmp_path: Path) -> None:
        """The converter once crashed after writing, and the finished splat went with its copy."""
        converter = tmp_path / "bin" / "splat-transform"
        converter.parent.mkdir()
        converter.write_text(
            '#!/usr/bin/env bash\necho half >"${@: -1}"\nexit 139\n', encoding="utf-8"
        )
        converter.chmod(0o755)
        result, _ = self._run_splat_export_with_cleanup(tmp_path, ["--sog"])
        run = tmp_path / "train" / "scene" / "splatfacto" / "run"
        assert result.returncode == 0, result.stderr
        assert (run / "splat.ply").read_text(encoding="utf-8") == "ply\n"
        assert not (run / "splat.sog").exists(), "half a file must not pass as the web copy"
        assert "web copy (.sog) failed" in result.stdout

    def test_no_clean_skips_the_cleanup_step(self, tmp_path: Path) -> None:
        """--no-clean should leave the exported splat exactly as nerfstudio wrote it."""
        result, log = self._run_splat_export_with_cleanup(tmp_path, ["--no-clean"], photos=True)
        assert result.returncode == 0, result.stderr
        assert "ns-export gaussian-splat" in log
        assert "clean_splat.py" not in log

    def test_clean_flags_are_forwarded_without_their_prefix(self, tmp_path: Path) -> None:
        """--clean-opacity is the export-level spelling of clean_splat.py's --opacity."""
        result, log = self._run_splat_export_with_cleanup(
            tmp_path, ["--clean-opacity", "0.1", "--clean-crop-quantile", "0.9"]
        )
        assert result.returncode == 0, result.stderr
        cleanup = [line for line in log.splitlines() if "clean_splat.py" in line]
        assert len(cleanup) == 1
        assert "--opacity 0.1" in cleanup[0]
        assert "--crop-quantile 0.9" in cleanup[0]
        assert "--clean-" not in cleanup[0]

    def test_mesh_export_does_not_run_the_splat_cleanup(self, tmp_path: Path) -> None:
        """Cleanup is splat-specific; a Poisson mesh must not be routed through it."""
        repo_root = Path(__file__).resolve().parents[1]
        exp_path = tmp_path / "train" / "scene" / "nerfacto"
        exp_path.mkdir(parents=True, exist_ok=True)
        (exp_path / "config.yml").write_text("dummy: true\n", encoding="utf-8")

        log_path = tmp_path / "stub.log"
        bin_dir = tmp_path / "bin"
        _make_stub_binaries(bin_dir, log_path)

        env_overrides = {
            "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
            "MINI_MESH_STUB_LOG": str(log_path),
        }

        result = _run_export_script(repo_root, exp_path, [], env_overrides)
        assert result.returncode == 0, result.stderr
        assert "clean_splat.py" not in log_path.read_text(encoding="utf-8")

    def _run_and_log(
        self, tmp_path: Path, model: str, extra_args: list[str]
    ) -> tuple[subprocess.CompletedProcess[str], str]:
        """Export one experiment of the given model and return the stub log."""
        repo_root = Path(__file__).resolve().parents[1]
        exp_path = tmp_path / "train" / "scene" / model
        exp_path.mkdir(parents=True, exist_ok=True)
        (exp_path / "config.yml").write_text("dummy: true\n", encoding="utf-8")

        log_path = tmp_path / "stub.log"
        bin_dir = tmp_path / "bin"
        _make_stub_binaries(bin_dir, log_path)

        env_overrides = {
            "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
            "MINI_MESH_STUB_LOG": str(log_path),
        }

        result = _run_export_script(repo_root, exp_path, extra_args, env_overrides)
        log = log_path.read_text(encoding="utf-8") if log_path.exists() else ""
        return result, log

    def test_nerf_video_export_renders_the_camera_path_and_no_mesh(self, tmp_path: Path) -> None:
        """The nerf preset exports a video; a mesh only when asked for."""
        (tmp_path / "transforms.json").write_text("{}", encoding="utf-8")
        result, log = self._run_and_log(tmp_path, "nerfacto", ["--method", "video"])
        assert result.returncode == 0, result.stderr
        assert "camera_path.py" in log
        assert "--camera-path " in log
        assert "ns-export" not in log

    @pytest.mark.parametrize(
        ("predicts", "estimated"), [("false", True), ("true", False)], ids=["no", "yes"]
    )
    def test_poisson_estimates_the_normals_a_model_does_not_predict(
        self, tmp_path: Path, predicts: str, estimated: bool
    ) -> None:
        """ns-export poisson fails on a nerfacto without predicted normals unless told so."""
        exp_path = tmp_path / "train" / "scene" / "nerfacto"
        exp_path.mkdir(parents=True)
        config = exp_path / "config.yml"
        config.write_text(f"model:\n  predict_normals: {predicts}\n", encoding="utf-8")
        log_path = tmp_path / "stub.log"
        bin_dir = tmp_path / "bin"
        _make_stub_binaries(bin_dir, log_path)
        env_overrides = {
            "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
            "MINI_MESH_STUB_LOG": str(log_path),
        }
        result = _run_export_script(
            Path(__file__).resolve().parents[1], exp_path, [], env_overrides
        )
        assert result.returncode == 0, result.stderr
        assert ("--normal-method open3d" in log_path.read_text(encoding="utf-8")) is estimated

    def test_splat_export_crops_nothing_by_default(self, tmp_path: Path) -> None:
        """nerfstudio's default is no crop box; export.sh must not invent one."""
        result, log = self._run_and_log(tmp_path, "splatfacto", [])
        assert result.returncode == 0, result.stderr
        assert "ns-export gaussian-splat" in log
        assert "--obb-" not in log

    def test_poisson_export_crops_nothing_by_default(self, tmp_path: Path) -> None:
        """The same default applies to the mesh exporters, which share the flags."""
        result, log = self._run_and_log(tmp_path, "nerfacto", [])
        assert result.returncode == 0, result.stderr
        assert "ns-export poisson" in log
        assert "--obb-" not in log

    def test_one_obb_flag_turns_cropping_on_with_defaults_for_the_rest(
        self, tmp_path: Path
    ) -> None:
        """nerfstudio ignores a partial triplet, so one flag has to supply all three."""
        result, log = self._run_and_log(tmp_path, "splatfacto", ["--obb-scale", "2", "2", "2"])
        assert result.returncode == 0, result.stderr
        assert "--obb-scale 2 2 2" in log
        assert "--obb-center 0 0 0" in log
        assert "--obb-rotation 0 0 0" in log


class TestExportScriptOrbitFramesSdfWorkflow:
    """Tests for image-sequence render export on SDF-style methods."""

    def test_sdf_export_can_add_orbit_frames(self, tmp_path: Path) -> None:
        """SDF exports should add an orbit frame sequence after the normal mesh workflow."""
        repo_root = Path(__file__).resolve().parents[1]
        exp_path = tmp_path / "train" / "scene" / "neus-facto"
        exp_path.mkdir(parents=True, exist_ok=True)
        (exp_path / "config.yml").write_text("dummy: true\n", encoding="utf-8")
        (exp_path / "mesh.ply").write_text("ply\n", encoding="utf-8")
        (exp_path / "mesh.obj").write_text("obj\n", encoding="utf-8")

        log_path = tmp_path / "stub.log"
        bin_dir = tmp_path / "bin"
        _make_stub_binaries(bin_dir, log_path)

        env_overrides = {
            "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
            "MINI_MESH_STUB_LOG": str(log_path),
        }

        result = _run_export_script(
            repo_root, exp_path, ["--method", "orbit-frames"], env_overrides
        )
        assert result.returncode == 0, result.stderr

        log = log_path.read_text(encoding="utf-8")
        assert "sdf-render" in log
        assert "--traj spiral" in log
        assert f"--output-path {exp_path / 'orbit_frames'}" in log
        assert "--output-format images" in log
        assert "sdf-extract-mesh" not in log
        assert "sdf-texture-mesh" not in log


class TestExportScriptSdfPostprocessing:
    """Mesh cleanup, --delight and the normal-map default after an SDF texture bake."""

    @staticmethod
    def _run(
        tmp_path: Path, extra_args: list[str], model: str = "neus-facto", glb: bool = True
    ) -> tuple[subprocess.CompletedProcess[str], list[str], Path]:
        repo_root = Path(__file__).resolve().parents[1]
        tmp_path.mkdir(parents=True, exist_ok=True)
        (tmp_path / "transforms.json").write_text("{}", encoding="utf-8")
        exp_path = tmp_path / "train" / "scene" / model
        exp_path.mkdir(parents=True, exist_ok=True)
        (exp_path / "config.yml").write_text("dummy: true\n", encoding="utf-8")
        (exp_path / "mesh.ply").write_text("ply\n", encoding="utf-8")
        if glb:
            (exp_path / "mesh.glb").write_text("glb\n", encoding="utf-8")
            # the texturing is stubbed: whatever a test put beside the mesh was made from it
            os.utime(exp_path / "mesh.glb", (1, 1))
        log_path = tmp_path / "stub.log"
        bin_dir = tmp_path / "bin"
        _make_stub_binaries(bin_dir, log_path)
        env_overrides = {
            "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
            "MINI_MESH_STUB_LOG": str(log_path),
        }
        result = _run_export_script(repo_root, exp_path, extra_args, env_overrides)
        lines = log_path.read_text(encoding="utf-8").splitlines() if log_path.exists() else []
        return result, lines, exp_path

    @staticmethod
    def _as_exported(mesh: Path) -> None:
        """Write MESH, which the stubs do not, as one that the export made."""
        mesh.write_text("glb\n", encoding="utf-8")
        with (mesh.parent / "mini_mesh_made.txt").open("a", encoding="utf-8") as record:
            record.write(f"{mesh.name}\n")

    def test_sdf_export_cleans_the_mesh_by_default(self, tmp_path: Path) -> None:
        result, lines, exp_path = self._run(tmp_path, [])
        assert result.returncode == 0, result.stderr
        frame = [line for line in lines if "mesh_frame.py" in line]
        clean = [line for line in lines if "clean_mesh.py" in line]
        assert len(frame) == 1 and f"--data {tmp_path}" in frame[0]
        assert len(clean) == 1
        assert f"{exp_path / 'mesh.glb'} " in clean[0]
        assert f"--sparse {tmp_path / 'sparse'}" in clean[0]
        assert f"--output {exp_path / 'mesh.clean.glb'}" in clean[0]
        assert lines.index(frame[0]) < lines.index(clean[0])
        assert not any("idarb_delight.py" in line for line in lines)

    def test_no_clean_skips_the_mesh_cleanup(self, tmp_path: Path) -> None:
        result, lines, _ = self._run(tmp_path, ["--no-clean"])
        assert result.returncode == 0, result.stderr
        assert any("sdf-texture-mesh" in line for line in lines)
        assert not any("clean_mesh.py" in line or "mesh_frame.py" in line for line in lines)

    def test_cleanup_is_skipped_without_a_glb(self, tmp_path: Path) -> None:
        """A texturing run that wrote no GLB leaves nothing to clean."""
        result, lines, _ = self._run(tmp_path, [], glb=False)
        assert result.returncode == 0, result.stderr
        assert "skipping mesh cleanup" in result.stdout
        assert not any("clean_mesh.py" in line for line in lines)

    def test_current_cleanup_is_not_rerun(self, tmp_path: Path) -> None:
        exp_path = tmp_path / "train" / "scene" / "neus-facto"
        exp_path.mkdir(parents=True)
        (exp_path / "mesh.obj").write_text("obj\n", encoding="utf-8")
        (exp_path / "mesh.glb").write_text("glb\n", encoding="utf-8")
        clean = exp_path / "mesh.clean.glb"
        clean.write_text("glb\n", encoding="utf-8")
        os.utime(exp_path / "mesh.glb", (1, 1))
        result, lines, _ = self._run(tmp_path, [], glb=False)
        assert result.returncode == 0, result.stderr
        assert not any("clean_mesh.py" in line for line in lines)

    def test_delight_idarb_bakes_onto_the_cleaned_mesh(self, tmp_path: Path) -> None:
        result, lines, exp_path = self._run(tmp_path, ["--delight", "idarb"])
        assert result.returncode == 0, result.stderr
        steps = [line for line in lines if "idarb_delight.py" in line]
        assert len(steps) == 2
        assert "idarb_delight.py predict" in steps[0]
        assert f"--maps {exp_path / 'idarb'}" in steps[0]
        assert f"idarb_delight.py bake {exp_path / 'mesh.clean.glb'}" in steps[1]
        assert f"--output {exp_path / 'mesh.clean.idarb.glb'}" in steps[1]
        clean = next(i for i, line in enumerate(lines) if "clean_mesh.py" in line)
        assert clean < lines.index(steps[0])

    def test_delight_without_cleanup_bakes_onto_the_raw_mesh(self, tmp_path: Path) -> None:
        result, lines, exp_path = self._run(tmp_path, ["--delight", "idarb", "--no-clean"])
        assert result.returncode == 0, result.stderr
        bake = [line for line in lines if "idarb_delight.py bake" in line]
        assert len(bake) == 1
        assert f"bake {exp_path / 'mesh.glb'}" in bake[0]
        assert f"--output {exp_path / 'mesh.idarb.glb'}" in bake[0]

    def test_delight_rejects_unknown_method_and_non_sdf_and_mesh_only(self, tmp_path: Path) -> None:
        cases = [
            (["--delight", "marigold"], "neus-facto", "--delight must be one of"),
            (["--delight", "idarb"], "nerfacto", "--delight is only supported for SDF"),
            (["--delight", "idarb", "--mesh-only"], "neus-facto", "drop --mesh-only"),
        ]
        for i, (args, model, message) in enumerate(cases):
            result, lines, _ = self._run(tmp_path / str(i), args, model=model)
            assert result.returncode != 0
            assert message in result.stdout + result.stderr
            assert not any("idarb_delight.py" in line for line in lines)

    def test_retopo_replaces_the_simplification(self, tmp_path: Path) -> None:
        flags = ["--target-num-faces", "9000", "--retopo", "instant", "--retopo-target", "700"]
        result, lines, exp_path = self._run(tmp_path, flags)
        assert result.returncode == 0, result.stderr
        retopo = [line for line in lines if "instant-meshes" in line]
        texture = [line for line in lines if "sdf-texture-mesh" in line]
        quads = exp_path / "mesh_retopo.ply"
        assert len(retopo) == 1 and f"{exp_path / 'mesh.ply'} -o {quads} -f 700" in retopo[0]
        assert len(texture) == 1 and f"--input-mesh-filename {quads}" in texture[0]
        assert "--target-num-faces None" in texture[0] and "9000" not in texture[0]

    @pytest.mark.slow
    def test_every_triangle_is_kept_unless_a_number_is_given(self, tmp_path: Path) -> None:
        header = "ply\nformat binary_little_endian 1.0\nelement face 1658674\nend_header\n"
        for flags, passed, said in (
            ([], "None", "Keeping all 1658674 triangles"),
            (["--target-num-faces", "0"], "None", "Keeping all 1658674 triangles"),
            (["--target-num-faces", "9000"], "9000", "Reducing the 1658674 triangles"),
        ):
            case = tmp_path / ("-".join(flags) or "default")
            exp_path = case / "train" / "scene" / "neus-facto"
            exp_path.mkdir(parents=True)
            (exp_path / "dense.ply").write_text(header, encoding="utf-8")
            texture_only = ["--texture-only", "--input-mesh-filename", str(exp_path / "dense.ply")]
            result, lines, _ = self._run(case, [*texture_only, *flags])
            assert result.returncode == 0, result.stderr
            texture = next(line for line in lines if "sdf-texture-mesh" in line)
            assert f"--target-num-faces {passed} " in f"{texture} "
            assert said in result.stdout

    def test_the_web_copy_is_made_from_the_final_mesh(self, tmp_path: Path) -> None:
        exp_path = tmp_path / "train" / "scene" / "neus-facto"
        exp_path.mkdir(parents=True)
        for name in ("mesh.clean.glb", "mesh.clean.idarb.glb"):
            (exp_path / name).write_text("glb\n", encoding="utf-8")
        for flags, final in (
            ([], "mesh.clean"),
            (["--no-clean"], "mesh"),
            (["--delight", "idarb"], "mesh.clean.idarb"),
            (["--no-web-copy"], None),
        ):
            (tmp_path / "stub.log").unlink(missing_ok=True)
            result, lines, _ = self._run(tmp_path, [*flags, "--overwrite"])
            assert result.returncode == 0, result.stderr
            calls = [line.split("web_copy.py ")[1] for line in lines if "web_copy.py" in line]
            source, out = f"{exp_path}/{final}.glb", f"{exp_path}/{final}.web.glb"
            assert calls == ([f"{source} --output {out}"] if final else [])

    @pytest.mark.slow
    def test_round_base_runs_on_the_final_mesh_and_feeds_the_web_copy(self, tmp_path: Path) -> None:
        exp_path = tmp_path / "train" / "scene" / "neus-facto"
        exp_path.mkdir(parents=True)
        clean, rounded = exp_path / "mesh.clean.glb", exp_path / "mesh.clean.round.glb"
        clean.write_text("glb\n", encoding="utf-8")

        result, lines, _ = self._run(tmp_path, ["--round-base"])
        assert result.returncode == 0, result.stderr
        step = next(line for line in lines if "round_base.py" in line)
        assert f"round_base.py {clean} --output {rounded}" in step

        self._as_exported(rounded)
        os.utime(rounded, (2**31, 2**31))
        for flags, source in ((["--round-base"], rounded), ([], clean)):
            (tmp_path / "stub.log").unlink()
            result, lines, _ = self._run(tmp_path, flags)
            assert result.returncode == 0, result.stderr
            web = next(line for line in lines if "web_copy.py" in line)
            assert f"web_copy.py {source} " in web

    @pytest.mark.slow
    def test_round_base_is_made_again_for_another_diameter_and_removed_on_request(
        self, tmp_path: Path
    ) -> None:
        exp_path = tmp_path / "train" / "scene" / "neus-facto"
        exp_path.mkdir(parents=True)
        rounded = exp_path / "mesh.clean.round.glb"
        for name in ("mesh.clean.glb", rounded.name):
            (exp_path / name).write_text("glb\n", encoding="utf-8")
        os.utime(rounded, (2**31, 2**31))
        (exp_path / "export_options.txt").write_text(
            f"{rounded.name}\n{rounded.name} --diameter 25\n", encoding="utf-8"
        )

        for diameter, made in (("25", False), ("40", True)):
            (tmp_path / "stub.log").unlink(missing_ok=True)
            result, lines, _ = self._run(tmp_path, ["--base-diameter", diameter])
            assert result.returncode == 0, result.stderr
            calls = [line for line in lines if "round_base.py" in line]
            assert bool(calls) == made, lines
        assert calls[0].endswith("--diameter 40")

        self._as_exported(rounded)
        result, lines, _ = self._run(tmp_path, ["--round-base", "--no-round-base"])
        assert result.returncode == 0, result.stderr
        assert not rounded.exists()

    @pytest.mark.slow
    def test_the_picture_sheet_is_drawn_of_the_final_mesh(self, tmp_path: Path) -> None:
        exp_path = tmp_path / "train" / "scene" / "neus-facto"
        exp_path.mkdir(parents=True)
        rounded = exp_path / "mesh.clean.round.glb"
        for name in ("mesh.clean.glb", rounded.name, "mesh_frame.json"):
            (exp_path / name).write_text("glb\n", encoding="utf-8")
        os.utime(rounded, (2**31, 2**31))
        for flags, mesh in (([], "mesh.clean"), (["--round-base"], "mesh.clean.round")):
            (tmp_path / "stub.log").unlink(missing_ok=True)
            result, lines, _ = self._run(tmp_path, flags)
            assert result.returncode == 0, result.stderr
            call = next(line for line in lines if "sheet.py" in line)
            assert f"sheet.py {exp_path / mesh}.glb " in call
            assert call.endswith(f"--output {exp_path / mesh}.sheet.jpg")

        (tmp_path / "stub.log").unlink()
        result, lines, _ = self._run(tmp_path, ["--no-sheet"])
        assert result.returncode == 0, result.stderr
        assert not any("sheet.py" in line for line in lines)

    def test_round_base_gets_the_camera_frame_without_the_cleanup(self, tmp_path: Path) -> None:
        result, lines, exp_path = self._run(tmp_path, ["--no-clean", "--round-base"])
        assert result.returncode == 0, result.stderr
        steps = [line for line in lines if "mesh_frame.py" in line or "round_base.py" in line]
        assert len(steps) == 2
        assert f"--output {exp_path / 'mesh_frame.json'}" in steps[0]
        assert not any("clean_mesh.py" in line for line in lines)

    def test_meshes_made_from_a_replaced_mesh_are_removed(self, tmp_path: Path) -> None:
        exp_path = tmp_path / "train" / "scene" / "neus-facto"
        exp_path.mkdir(parents=True)
        old = [
            exp_path / f"mesh.clean{suffix}"
            for suffix in (".idarb.glb", ".idarb.round.glb", ".idarb.round.web.glb")
        ]
        for path in old:
            path.write_text("glb\n", encoding="utf-8")
        (exp_path / "mesh.clean.glb").write_text("glb\n", encoding="utf-8")
        # a plain export again, after the mesh was textured anew
        (exp_path / "mesh.glb").write_text("glb\n", encoding="utf-8")
        os.utime(exp_path / "mesh.clean.glb", (2**31, 2**31))

        result, _, _ = self._run(tmp_path, [], glb=False)

        assert result.returncode == 0, result.stderr
        assert not any(path.exists() for path in old)
        assert (exp_path / "mesh.clean.glb").exists()

    @pytest.mark.slow
    def test_the_final_mesh_is_named_for_the_scorer(self, tmp_path: Path) -> None:
        exp_path = tmp_path / "train" / "scene" / "neus-facto"
        exp_path.mkdir(parents=True)
        for name in ("mesh.clean.glb", "mesh.clean.round.glb"):
            (exp_path / name).write_text("glb\n", encoding="utf-8")
        for flags, final in (
            (["--round-base"], "mesh.clean.round.glb"),
            ([], "mesh.clean.glb"),
        ):
            result, _, _ = self._run(tmp_path, flags)
            assert result.returncode == 0, result.stderr
            assert (exp_path / "final_mesh.txt").read_text(encoding="utf-8") == f"{final}\n"

    @pytest.mark.slow
    def test_retopo_retextures_an_already_exported_run_once(self, tmp_path: Path) -> None:
        """mesh.obj from a plain export is not the retopologised one; a second run reuses both."""
        exp_path = tmp_path / "train" / "scene" / "neus-facto"
        exp_path.mkdir(parents=True)
        (exp_path / "mesh.obj").write_text("obj\n", encoding="utf-8")
        os.utime(exp_path / "mesh.obj", (1, 1))
        quads = exp_path / "mesh_retopo.ply"
        quads.write_text("ply\n", encoding="utf-8")
        os.utime(quads, (2**31, 2**31))
        result, lines, _ = self._run(tmp_path, ["--retopo", "instant"])
        assert result.returncode == 0, result.stderr
        assert not any("instant-meshes" in line for line in lines)
        assert sum("sdf-texture-mesh" in line for line in lines) == 1

        (tmp_path / "stub.log").unlink()
        os.utime(exp_path / "mesh.obj", (2**31, 2**31))
        result, lines, _ = self._run(tmp_path, ["--retopo", "instant"])
        assert result.returncode == 0, result.stderr
        assert not any("sdf-texture-mesh" in line for line in lines)

    def test_retopo_rejects_what_it_cannot_do(self, tmp_path: Path) -> None:
        cases = [
            (["--retopo", "quadriflow"], "neus-facto", "--retopo must be one of"),
            (["--retopo", "instant", "--retopo-target", "5e4"], "neus-facto", "positive integer"),
            (["--retopo", "instant"], "nerfacto", "--retopo is only supported for SDF"),
            (["--retopo", "instant", "--texture-only"], "neus-facto", "drop --texture-only"),
        ]
        for i, (args, model, message) in enumerate(cases):
            result, lines, _ = self._run(tmp_path / str(i), args, model=model)
            assert result.returncode != 0
            assert message in result.stdout + result.stderr
            assert not lines

    def test_texture_bake_uses_finite_difference_normals_unless_overridden(
        self, tmp_path: Path
    ) -> None:
        result, lines, _ = self._run(tmp_path / "default", ["--no-clean"])
        assert result.returncode == 0, result.stderr
        texture = [line for line in lines if "sdf-texture-mesh" in line]
        assert len(texture) == 1 and "--normal-fd-step 0.001" in texture[0]

        result, lines, _ = self._run(tmp_path / "off", ["--no-clean", "--normal-fd-step", "None"])
        assert result.returncode == 0, result.stderr
        texture = [line for line in lines if "sdf-texture-mesh" in line]
        assert len(texture) == 1
        assert texture[0].rindex("--normal-fd-step None") > texture[0].index("--normal-fd-step")
