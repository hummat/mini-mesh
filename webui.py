"""Web UI for mini-mesh video to 3D mesh pipeline."""

from __future__ import annotations

import os
import re
import shlex
import signal
import shutil
import subprocess
import threading
from collections import deque
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import gradio as gr  # type: ignore[import-not-found]

REPO_ROOT = Path(__file__).resolve().parent
STAGE_NAMES = ["VIDEO", "SfM", "DATA PROCESSING", "TRAIN", "EXPORT"]
MESH_EXTENSIONS = {".ply", ".obj", ".glb", ".gltf"}
APP_CSS = """
:root {
  --mini-bg: #f6f3ee;
  --mini-panel: #fffdf8;
  --mini-ink: #1f2933;
  --mini-muted: #68737d;
  --mini-line: #d6d1c8;
  --mini-accent: #256f73;
  --mini-warn: #b7791f;
  --mini-bad: #b42318;
}
.gradio-container {
  background: var(--mini-bg);
  color: var(--mini-ink);
}
.mini-shell {
  max-width: 1480px;
  margin: 0 auto;
}
.mini-title h1 {
  font-size: 1.45rem;
  line-height: 1.2;
  margin-bottom: 0.25rem;
}
.mini-title p {
  color: var(--mini-muted);
  margin-top: 0;
}
.mini-log textarea {
  font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", monospace;
  min-height: 420px;
  background: #111827 !important;
  color: #e5e7eb !important;
}
.mini-status textarea,
.mini-stages textarea {
  font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", monospace;
}
.mini-command textarea {
  font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", monospace;
}
"""


def quote_display_arg(arg: str) -> str:
    """Format one argv item for display while preserving existing double-quote style."""
    if not arg:
        return '""'
    if not re.search(r"\s", arg):
        return arg
    return '"' + arg.replace("\\", "\\\\").replace('"', '\\"') + '"'


def format_command(argv: list[str]) -> str:
    """Format an argv list for copy/paste display."""
    return " ".join(arg if index == 0 else quote_display_arg(arg) for index, arg in enumerate(argv))


def test_cmd(cmd: str, run_cmd: str) -> Optional[str]:
    """
    Validate command syntax and arguments.

    Args:
        cmd: Full command string to validate
        run_cmd: Expected command prefix (e.g., "scripts/run.sh")

    Returns:
        None if valid, error message string if invalid
    """
    # Validate global arguments
    allowed_global_args = ["--show", "--verbose", "--overwrite", "--shared", "--mail"]
    pattern = rf"{run_cmd}\s+(.*?)(?=\s+(video|sfm|process|train|export)\b|$)"
    match = re.search(pattern, cmd)
    if match:
        global_args = [arg for arg in match.group(1).strip().split() if arg.startswith("--")]
        for arg in global_args:
            if not any(arg.startswith(allowed) for allowed in allowed_global_args):
                return f"Invalid global argument: {arg}"

    # Validate video context arguments
    allowed_video_args = [
        "--fps",
        "--frames",
        "--max-frames",
        "--time_slice",
        "--hdr",
        "--sharpest",
        "--skip",
        "--overwrite",
    ]
    video_pattern = r"video\s+(.*?)(?=\s+(sfm|process|train|export)\b|$)"
    video_match = re.search(video_pattern, cmd)
    if video_match:
        video_args = [arg for arg in video_match.group(1).strip().split() if arg.startswith("--")]
        for arg in video_args:
            if not any(arg.startswith(allowed) for allowed in allowed_video_args):
                return f"Invalid video argument: {arg}"

    # Validate sfm context arguments
    allowed_sfm_args = [
        "--method",
        "--matcher",
        "--camera_model",
        "--undistort",
        "--extra",
        "--num_threads",
        "--refine_principal_point",
        "--vggsfm_max_points",
        "--vggsfm_max_tri_points",
        "--hloc_camera",
        "--hloc_feature",
        "--hloc_matcher",
        "--hloc_weights",
        "--skip",
        "--overwrite",
    ]
    sfm_pattern = r"sfm\s+(.*?)(?=\s+(process|train|export)\b|$)"
    sfm_match = re.search(sfm_pattern, cmd)
    if sfm_match:
        sfm_args = [arg for arg in sfm_match.group(1).strip().split() if arg.startswith("--")]
        for arg in sfm_args:
            if not any(arg.startswith(allowed) for allowed in allowed_sfm_args):
                return f"Invalid sfm argument: {arg}"

    # Validate process context arguments
    allowed_process_args = [
        "--min-match-ratio",
        "--crop-factor",
        "--mask",
        "--mask-prompt",
        "--skip",
        "--overwrite",
    ]
    process_pattern = r"process\s+(.*?)(?=\s+(train|export)\b|$)"
    process_match = re.search(process_pattern, cmd)
    if process_match:
        process_args = [
            arg for arg in process_match.group(1).strip().split() if arg.startswith("--")
        ]
        for arg in process_args:
            if not any(arg.startswith(allowed) for allowed in allowed_process_args):
                return f"Invalid process argument: {arg}"

    # Validate train context arguments
    allowed_train_args = [
        "--model",
        "--config",
        "--name",
        "--vis",
        "--downscale-factor",
        "--scale-factor",
        "--object-radius",
        "--center-method",
        "--orientation-method",
        "--auto-scale-poses",
        "--train-split-fraction",
        "--pipeline.model.eval-num-rays-per-chunk",
        "--pipeline.datamanager.train-num-rays-per-batch",
        "--pipeline.datamanager.eval-num-rays-per-batch",
        "--pipeline.datamanager.camera-optimizer.mode",
        "--pipeline.model.sdf-field.use-reflections",
        "--pipeline.model.sdf-field.use-n-dot-v",
        "--pipeline.model.sdf-field.use-diffuse-color",
        "--pipeline.model.sdf-field.use-specular-tint",
        "--pipeline.model.sdf-field.use-appearance-embedding",
        "--pipeline.model.sdf-field.enable-pred-roughness",
        "--pbr",
        "--no-pbr",
        "--normal-prior",
        "--pipeline.model.orientation-loss-mult",
        "--pipeline.model.distortion-loss-mult",
        "--logging.local-writer.enable",
        "--viewer.quit-on-train-completion",
        "--resume",
        "--resume-step",
        "--skip",
        "--overwrite",
    ]
    train_pattern = r"train\s+(.*?)(?=\s+(export)\b|$)"
    train_match = re.search(train_pattern, cmd)
    if train_match:
        train_args = [arg for arg in train_match.group(1).strip().split() if arg.startswith("--")]
        for arg in train_args:
            if not any(arg.startswith(allowed) for allowed in allowed_train_args):
                return f"Invalid train argument: {arg}"

    # Validate export context arguments
    allowed_export_args = [
        "--resolution",
        "--marching-cube-threshold",
        "--num-pixels-per-side",
        "--px-per-uv-triangle",
        "--downscale-factor",
        "--method",
        "--orbit-image-format",
        "--target-num-faces",
        "--bounding-box-min",
        "--bounding-box-max",
        "--obb-center",
        "--obb-rotation",
        "--obb-scale",
        "--mesh-only",
        "--texture-only",
        "--input-mesh-filename",
        "--skip",
        "--overwrite",
        "--no-clean",
        "--clean-",
        "--delight",
        "--normal-fd-step",
    ]
    export_pattern = r"export\s+(.*?)$"
    export_match = re.search(export_pattern, cmd)
    if export_match:
        export_args = [arg for arg in export_match.group(1).strip().split() if arg.startswith("--")]
        for arg in export_args:
            if not any(arg.startswith(allowed) for allowed in allowed_export_args):
                return f"Invalid export argument: {arg}"

    return None


def build_pipeline_argv(
    input_path: Optional[str] = None,
    mode: str = "local",
    # Global args
    global_show: bool = False,
    global_verbose: bool = False,
    global_overwrite: bool = False,
    # Video context
    video_enable: bool = False,
    video_fps: Optional[int] = None,
    video_frames: Optional[int] = None,
    video_max_frames: Optional[int] = None,
    video_time_slice: Optional[str] = None,
    video_hdr: bool = False,
    video_sharpest: bool = False,
    video_skip: bool = False,
    video_overwrite: bool = False,
    # SfM context
    sfm_enable: bool = False,
    sfm_method: Optional[str] = None,
    sfm_matcher: Optional[str] = None,
    sfm_camera_model: Optional[str] = None,
    sfm_undistort: bool = False,
    sfm_extra: bool = False,
    sfm_refine_principal_point: Optional[bool] = None,
    sfm_num_threads: Optional[int] = None,
    sfm_hloc_feature: Optional[str] = None,
    sfm_hloc_matcher: Optional[str] = None,
    sfm_hloc_weights: Optional[str] = None,
    sfm_hloc_camera: Optional[str] = None,
    sfm_vggsfm_max_points: Optional[int] = None,
    sfm_vggsfm_max_tri_points: Optional[int] = None,
    sfm_skip: bool = False,
    sfm_overwrite: bool = False,
    # Process context
    process_enable: bool = False,
    process_mask: Optional[str] = None,
    process_mask_prompt: Optional[str] = None,
    process_crop_factor: Optional[float] = None,
    process_min_match_ratio: Optional[float] = None,
    process_skip: bool = False,
    process_overwrite: bool = False,
    # Train context
    train_enable: bool = False,
    train_model: Optional[str] = None,
    train_config: Optional[str] = None,
    train_name: Optional[str] = None,
    train_vis: Optional[str] = None,
    train_downscale_factor: Optional[int] = None,
    train_scale_factor: Optional[float] = None,
    train_center_method: Optional[str] = None,
    train_orientation_method: Optional[str] = None,
    train_auto_scale_poses: Optional[str] = None,
    train_split_fraction: Optional[float] = None,
    train_eval_num_rays_per_chunk: Optional[int] = None,
    train_train_num_rays_per_batch: Optional[int] = None,
    train_eval_num_rays_per_batch: Optional[int] = None,
    train_camera_optimizer_mode: Optional[str] = None,
    train_use_reflections: bool = False,
    train_use_diffuse_specular: bool = False,
    train_use_specular_tint: bool = False,
    train_enable_pred_roughness: bool = False,
    train_pbr: Optional[str] = None,
    train_normal_prior: Optional[str] = None,
    train_orientation_loss_mult: Optional[float] = None,
    train_distortion_loss_mult: Optional[float] = None,
    train_disable_appearance_embedding: bool = False,
    train_viewer_quit_on_completion: bool = False,
    train_resume: bool = False,
    train_resume_step: Optional[int] = None,
    train_skip: bool = False,
    train_overwrite: bool = False,
    # Export context
    export_enable: bool = False,
    export_resolution: Optional[int] = None,
    export_method: Optional[str] = None,
    export_orbit_image_format: Optional[str] = None,
    export_marching_cube_threshold: Optional[float] = None,
    export_num_pixels_per_side: Optional[int] = None,
    export_target_num_faces: Optional[int] = None,
    export_px_per_uv_triangle: Optional[int] = None,
    export_obb_center_x: Optional[float] = None,
    export_obb_center_y: Optional[float] = None,
    export_obb_center_z: Optional[float] = None,
    export_obb_scale_x: Optional[float] = None,
    export_obb_scale_y: Optional[float] = None,
    export_obb_scale_z: Optional[float] = None,
    export_downscale_factor: Optional[int] = None,
    export_mesh_only: bool = False,
    export_texture_only: bool = False,
    export_no_clean: bool = False,
    export_delight: Optional[str] = None,
    export_input_mesh_filename: Optional[str] = None,
    export_skip: bool = False,
    export_overwrite: bool = False,
    # Extra args (verbatim, expert use)
    sfm_extra_args: Optional[str] = None,
    process_extra_args: Optional[str] = None,
    train_extra_args: Optional[str] = None,
    export_extra_args: Optional[str] = None,
) -> list[str]:
    """
    Build argv for running the pipeline.

    Args:
        input_path: Path to video file or image directory
        mode: Execution mode ("local" or "docker")
        global_show: Show intermediate results
        global_verbose: Verbose output
        global_overwrite: Overwrite existing outputs
        video_enable: Enable video context
        video_fps: Frames per second for video extraction
        video_frames: Target number of frames to extract
        video_max_frames: Maximum number of frames to extract
        video_time_slice: Time slice for video (e.g., "0:10")
        video_hdr: Enable HDR processing
        video_sharpest: Keep the sharpest frame per time step instead of the one on it
        video_skip: Skip video processing
        video_overwrite: Overwrite video outputs
        sfm_enable: Enable SfM context
        sfm_method: SfM method (colmap, glomap, etc.)
        sfm_matcher: Feature matcher
        sfm_camera_model: Camera model for SfM
        sfm_undistort: Undistort the frames to pinhole cameras after SfM
        sfm_extra: Enable extra SfM options (heavier, CPU-heavy)
        sfm_refine_principal_point: Whether to refine principal point
        sfm_num_threads: Number of threads for SfM
        sfm_hloc_feature: HLoc feature extractor name
        sfm_hloc_matcher: HLoc matcher name
        sfm_hloc_weights: HLoc matcher weights (indoor/outdoor)
        sfm_hloc_camera: HLoc camera model
        sfm_vggsfm_max_points: VGGSfM max points
        sfm_vggsfm_max_tri_points: VGGSfM max triangle points
        sfm_skip: Skip SfM processing
        sfm_overwrite: Overwrite SfM outputs
        process_enable: Enable process context
        process_mask: Background masking method (rembg, sam3, true)
        process_mask_prompt: Text prompt naming the object for sam3 masking
        process_crop_factor: Crop factor for processing
        process_min_match_ratio: Minimum match ratio
        process_skip: Skip processing
        process_overwrite: Overwrite process outputs
        train_enable: Enable train context
        train_model: Model to train (neus-facto, etc.)
        train_config: Training config
        train_name: Experiment name
        train_vis: Visualization method (viewer, tensorboard, wandb)
        train_downscale_factor: Image downscale factor for training data
        train_scale_factor: Scene scale factor
        train_center_method: Pose centering method
        train_orientation_method: Pose orientation method
        train_auto_scale_poses: Auto scale poses mode
        train_split_fraction: Train/validation split fraction
        train_eval_num_rays_per_chunk: Rays per eval chunk
        train_train_num_rays_per_batch: Rays per training batch
        train_eval_num_rays_per_batch: Rays per eval batch
        train_camera_optimizer_mode: Camera optimizer mode (e.g. SO3xR3)
        train_use_reflections: Enable SDF reflection model
        train_use_diffuse_specular: Enable diffuse/specular SDF color split
        train_use_specular_tint: Enable colored specular tint for metals
        train_enable_pred_roughness: Enable PBR roughness prediction
        train_pbr: PBR colour model with ray-traced occlusion (neus-facto models): "on" adds
            --pbr, "off" adds --no-pbr, anything else leaves run.sh's default
        train_normal_prior: Monocular normal prior for SDF models on masked data (moge3,
            metric3d or marigold); None trains without one
        train_orientation_loss_mult: Ref-NeRF orientation loss multiplier
        train_distortion_loss_mult: Mip-NeRF 360 distortion loss multiplier
        train_disable_appearance_embedding: Disable appearance embedding
        train_viewer_quit_on_completion: Close viewer when training ends
        train_resume: Resume training from existing checkpoint
        train_resume_step: Specific checkpoint step to resume from
        train_skip: Skip training
        train_overwrite: Overwrite training outputs
        export_enable: Enable export context
        export_resolution: Export resolution
        export_method: Export method (poisson, tsdf, pointcloud, orbit-frames)
        export_orbit_image_format: Orbit frame format (jpeg, png)
        export_marching_cube_threshold: Marching cubes isosurface threshold
        export_num_pixels_per_side: Texture resolution in pixels per side
        export_target_num_faces: Target number of faces for simplification
        export_px_per_uv_triangle: Pixels per UV triangle for UV baking
        export_obb_center_x/y/z: Oriented bounding-box center components
        export_obb_scale_x/y/z: Oriented bounding-box scale components
        export_downscale_factor: Downscale factor for TSDF export
        export_mesh_only: SDF only: extract mesh but skip texturing
        export_texture_only: SDF only: texture an existing mesh, skip extraction
        export_no_clean: Keep exports uncleaned (splat filter and SDF mesh cleanup)
        export_delight: SDF only: material source baked onto the mesh (idarb)
        export_input_mesh_filename: SDF only: custom mesh file for texturing
        export_skip: Skip export
        export_overwrite: Overwrite export outputs
        sfm_extra_args: Additional SfM args (verbatim, expert use)
        process_extra_args: Additional process args (verbatim, expert use)
        train_extra_args: Additional train args (verbatim, expert use)
        export_extra_args: Additional export args (verbatim, expert use)

    Returns:
        Command argv to execute, or an empty list if invalid.
    """
    if not input_path:
        return []

    # Select run script based on mode
    run_script = "docker/run.sh" if mode == "docker" else "scripts/run.sh"

    cmd_parts = [run_script, input_path]

    # Add global args
    if global_show:
        cmd_parts.append("--show")
    if global_verbose:
        cmd_parts.append("--verbose")
    if global_overwrite:
        cmd_parts.append("--overwrite")

    # Add video context
    if video_enable:
        cmd_parts.append("video")
        if video_fps is not None:
            cmd_parts.extend(["--fps", str(video_fps)])
        if video_frames is not None:
            cmd_parts.extend(["--frames", str(video_frames)])
        if video_max_frames is not None:
            cmd_parts.extend(["--max-frames", str(video_max_frames)])
        if video_time_slice:
            cmd_parts.extend(["--time_slice", video_time_slice])
        if video_hdr:
            cmd_parts.append("--hdr")
        if video_sharpest:
            cmd_parts.append("--sharpest")
        if video_skip:
            cmd_parts.append("--skip")
        if video_overwrite:
            cmd_parts.append("--overwrite")

    # Add sfm context
    if sfm_enable:
        cmd_parts.append("sfm")
        if sfm_method and sfm_method != "auto":
            cmd_parts.extend(["--method", sfm_method])
        if sfm_matcher and sfm_matcher != "auto":
            cmd_parts.extend(["--matcher", sfm_matcher])
        if sfm_camera_model and sfm_camera_model != "OPENCV":
            cmd_parts.extend(["--camera_model", sfm_camera_model])
        if sfm_undistort:
            cmd_parts.append("--undistort")
        if sfm_extra:
            cmd_parts.append("--extra")
        if sfm_refine_principal_point is not None and sfm_refine_principal_point is not True:
            cmd_parts.extend(
                ["--refine_principal_point", "True" if sfm_refine_principal_point else "False"]
            )
        if sfm_num_threads is not None and sfm_num_threads > 0:
            cmd_parts.extend(["--num_threads", str(sfm_num_threads)])
        if sfm_hloc_camera:
            cmd_parts.extend(["--hloc_camera", sfm_hloc_camera])
        if sfm_hloc_feature:
            cmd_parts.extend(["--hloc_feature", sfm_hloc_feature])
        if sfm_hloc_matcher:
            cmd_parts.extend(["--hloc_matcher", sfm_hloc_matcher])
        if sfm_hloc_weights:
            cmd_parts.extend(["--hloc_weights", sfm_hloc_weights])
        if sfm_vggsfm_max_points is not None:
            cmd_parts.extend(["--vggsfm_max_points", str(sfm_vggsfm_max_points)])
        if sfm_vggsfm_max_tri_points is not None:
            cmd_parts.extend(["--vggsfm_max_tri_points", str(sfm_vggsfm_max_tri_points)])
        if sfm_extra_args:
            cmd_parts.extend(shlex.split(sfm_extra_args))
        if sfm_skip:
            cmd_parts.append("--skip")
        if sfm_overwrite:
            cmd_parts.append("--overwrite")

    # Add process context
    if process_enable:
        cmd_parts.append("process")
        if process_mask:
            cmd_parts.extend(["--mask", process_mask])
        if process_mask_prompt:
            cmd_parts.extend(["--mask-prompt", process_mask_prompt])
        if process_crop_factor is not None:
            cmd_parts.extend(["--crop-factor", str(process_crop_factor)])
        if process_min_match_ratio is not None:
            cmd_parts.extend(["--min-match-ratio", str(process_min_match_ratio)])
        if process_extra_args:
            cmd_parts.extend(shlex.split(process_extra_args))
        if process_skip:
            cmd_parts.append("--skip")
        if process_overwrite:
            cmd_parts.append("--overwrite")

    # Add train context
    if train_enable:
        cmd_parts.append("train")
        if train_model:
            cmd_parts.extend(["--model", train_model])
        if train_config and train_config != "auto":
            cmd_parts.extend(["--config", train_config])
        if train_name:
            cmd_parts.extend(["--name", train_name])
        if train_vis:
            cmd_parts.extend(["--vis", train_vis])
        if train_downscale_factor is not None:
            cmd_parts.extend(["--downscale-factor", str(train_downscale_factor)])
        if train_scale_factor is not None:
            cmd_parts.extend(["--scale-factor", str(train_scale_factor)])
        if train_center_method:
            cmd_parts.extend(["--center-method", train_center_method])
        if train_orientation_method:
            cmd_parts.extend(["--orientation-method", train_orientation_method])
        if train_auto_scale_poses:
            cmd_parts.extend(["--auto-scale-poses", train_auto_scale_poses])
        if train_split_fraction is not None:
            cmd_parts.extend(["--train-split-fraction", str(train_split_fraction)])
        if train_eval_num_rays_per_chunk is not None:
            cmd_parts.extend(
                [
                    "--pipeline.model.eval-num-rays-per-chunk",
                    str(train_eval_num_rays_per_chunk),
                ]
            )
        if train_train_num_rays_per_batch is not None:
            cmd_parts.extend(
                [
                    "--pipeline.datamanager.train-num-rays-per-batch",
                    str(train_train_num_rays_per_batch),
                ]
            )
        if train_eval_num_rays_per_batch is not None:
            cmd_parts.extend(
                [
                    "--pipeline.datamanager.eval-num-rays-per-batch",
                    str(train_eval_num_rays_per_batch),
                ]
            )
        if train_camera_optimizer_mode:
            cmd_parts.extend(
                ["--pipeline.datamanager.camera-optimizer.mode", train_camera_optimizer_mode]
            )
        if train_use_reflections:
            cmd_parts.extend(
                [
                    "--pipeline.model.sdf-field.use-reflections",
                    "True",
                    "--pipeline.model.sdf-field.use-n-dot-v",
                    "True",
                ]
            )
        if train_use_diffuse_specular:
            cmd_parts.extend(
                [
                    "--pipeline.model.sdf-field.use-diffuse-color",
                    "True",
                ]
            )
        if train_use_specular_tint:
            cmd_parts.extend(
                [
                    "--pipeline.model.sdf-field.use-specular-tint",
                    "True",
                ]
            )
        if train_enable_pred_roughness:
            cmd_parts.extend(
                [
                    "--pipeline.model.sdf-field.enable-pred-roughness",
                    "True",
                ]
            )
        if train_pbr == "on":
            cmd_parts.append("--pbr")
        elif train_pbr == "off":
            cmd_parts.append("--no-pbr")
        if train_normal_prior:
            cmd_parts.extend(["--normal-prior", train_normal_prior])
        if train_orientation_loss_mult is not None:
            cmd_parts.extend(
                [
                    "--pipeline.model.orientation-loss-mult",
                    str(train_orientation_loss_mult),
                ]
            )
        if train_distortion_loss_mult is not None:
            cmd_parts.extend(
                [
                    "--pipeline.model.distortion-loss-mult",
                    str(train_distortion_loss_mult),
                ]
            )
        if train_disable_appearance_embedding:
            cmd_parts.extend(
                [
                    "--pipeline.model.sdf-field.use-appearance-embedding",
                    "False",
                ]
            )
        if train_viewer_quit_on_completion:
            cmd_parts.extend(
                [
                    "--viewer.quit-on-train-completion",
                    "True",
                ]
            )
        if train_resume:
            cmd_parts.append("--resume")
        if train_resume_step is not None:
            cmd_parts.extend(["--resume-step", str(train_resume_step)])
        if train_extra_args:
            cmd_parts.extend(shlex.split(train_extra_args))
        if train_skip:
            cmd_parts.append("--skip")
        if train_overwrite:
            cmd_parts.append("--overwrite")

    # Add export context
    if export_enable:
        cmd_parts.append("export")
        if export_resolution is not None:
            cmd_parts.extend(["--resolution", str(export_resolution)])
        if export_method:
            cmd_parts.extend(["--method", export_method])
        if export_orbit_image_format:
            cmd_parts.extend(["--orbit-image-format", export_orbit_image_format])
        if export_marching_cube_threshold is not None:
            cmd_parts.extend(["--marching-cube-threshold", str(export_marching_cube_threshold)])
        if export_num_pixels_per_side is not None:
            cmd_parts.extend(["--num-pixels-per-side", str(export_num_pixels_per_side)])
        if export_target_num_faces is not None:
            cmd_parts.extend(["--target-num-faces", str(export_target_num_faces)])
        if export_px_per_uv_triangle is not None:
            cmd_parts.extend(["--px-per-uv-triangle", str(export_px_per_uv_triangle)])
        if (
            export_obb_center_x is not None
            and export_obb_center_y is not None
            and export_obb_center_z is not None
        ):
            cmd_parts.extend(
                [
                    "--obb-center",
                    str(export_obb_center_x),
                    str(export_obb_center_y),
                    str(export_obb_center_z),
                ]
            )
        if export_downscale_factor is not None:
            cmd_parts.extend(["--downscale-factor", str(export_downscale_factor)])
        if (
            export_obb_scale_x is not None
            and export_obb_scale_y is not None
            and export_obb_scale_z is not None
        ):
            cmd_parts.extend(
                [
                    "--obb-scale",
                    str(export_obb_scale_x),
                    str(export_obb_scale_y),
                    str(export_obb_scale_z),
                ]
            )
        if export_mesh_only:
            cmd_parts.append("--mesh-only")
        if export_texture_only:
            cmd_parts.append("--texture-only")
        if export_no_clean:
            cmd_parts.append("--no-clean")
        if export_delight and export_delight != "none":
            cmd_parts.extend(["--delight", export_delight])
        if export_input_mesh_filename:
            cmd_parts.extend(["--input-mesh-filename", export_input_mesh_filename])
        if export_extra_args:
            cmd_parts.extend(shlex.split(export_extra_args))
        if export_skip:
            cmd_parts.append("--skip")
        if export_overwrite:
            cmd_parts.append("--overwrite")

    return cmd_parts


def run_pipeline(*args: Any, **kwargs: Any) -> str:
    """Build command string for display/copy-paste compatibility."""
    return format_command(build_pipeline_argv(*args, **kwargs))


def validate_run_argv(argv: list[str]) -> Optional[str]:
    """Validate launcher-only conflicts before spawning the shell script."""
    if not argv:
        return "No command to run"

    current_context = "global"
    global_overwrite = False
    train_overwrite = False
    train_resume = False
    train_skip = False

    for arg in argv[2:]:
        if arg in {"video", "sfm", "process", "train", "export"}:
            current_context = arg
        elif arg == "--overwrite":
            if current_context == "train":
                train_overwrite = True
            elif current_context == "global":
                global_overwrite = True
        elif arg == "--resume" or arg == "--resume-step":
            if current_context == "train":
                train_resume = True
        elif arg == "--skip" and current_context == "train":
            train_skip = True

    if train_resume and train_skip:
        return "train --resume cannot be combined with train --skip"
    if train_resume and (global_overwrite or train_overwrite):
        return "train --resume cannot be combined with --overwrite"
    return None


@dataclass
class RunUpdate:
    """State emitted while a pipeline subprocess runs."""

    status: str
    log: str
    stages: str
    exit_code: Optional[int] = None
    mesh_path: Optional[str] = None


class StageTracker:
    """Track stage state from scripts/run.sh log banners."""

    def __init__(self) -> None:
        self._states = {name: "pending" for name in STAGE_NAMES}
        self._current_stage: Optional[str] = None

    def consume(self, line: str) -> None:
        """Consume one log line and update known stage states."""
        stripped = line.strip()
        stage = self._parse_stage_header(stripped)
        if stage == "FINISHED":
            self._finish_running()
            return
        if stage:
            self._finish_running()
            self._current_stage = stage
            if self._states[stage] == "pending":
                self._states[stage] = "running"
            return

        stage_from_line = self._stage_from_status_line(stripped)
        if stage_from_line:
            lower = stripped.lower()
            if "stage skipped" in lower or "already exists; skipping" in lower:
                self._states[stage_from_line] = "skipped"
                if self._current_stage == stage_from_line:
                    self._current_stage = None
        elif stripped.startswith("Job ") and stripped.endswith(": SUCCESS"):
            self._finish_running()
        elif stripped.startswith("Job ") and stripped.endswith(": FAILED"):
            if stage_from_line:
                self._states[stage_from_line] = "failed"
            elif self._current_stage:
                self._states[self._current_stage] = "failed"

    def fail_current(self) -> None:
        """Mark the active stage failed after a nonzero process exit."""
        if self._current_stage:
            self._states[self._current_stage] = "failed"

    def summary(self) -> str:
        """Return a compact stage status string for display."""
        return "  |  ".join(f"{name}: {self._states[name]}" for name in STAGE_NAMES)

    def _finish_running(self) -> None:
        if self._current_stage and self._states[self._current_stage] == "running":
            self._states[self._current_stage] = "done"
        self._current_stage = None

    @staticmethod
    def _parse_stage_header(stripped: str) -> Optional[str]:
        match = re.match(r"^(?:[1-5]\.\s+)?(.+?)\s*$", stripped)
        if not match:
            return None
        label = match.group(1).strip()
        label_map = {
            "VIDEO": "VIDEO",
            "SfM": "SfM",
            "DATA PROCESSING": "DATA PROCESSING",
            "TRAIN": "TRAIN",
            "EXPORT": "EXPORT",
            "FINISHED": "FINISHED",
        }
        return label_map.get(label)

    @staticmethod
    def _stage_from_status_line(stripped: str) -> Optional[str]:
        match = re.match(
            r"^\[INFO\]:\s+"
            r"(Video|SfM|Data processing|Train|Export)\s+"
            r"(?:stage skipped|output\b|stage\b)",
            stripped,
        )
        if not match:
            return None
        return {
            "Video": "VIDEO",
            "SfM": "SfM",
            "Data processing": "DATA PROCESSING",
            "Train": "TRAIN",
            "Export": "EXPORT",
        }[match.group(1)]


ProcessFactory = Callable[..., subprocess.Popen[str]]


class PipelineRunner:
    """Single-run subprocess manager for the local Web UI."""

    def __init__(
        self,
        repo_root: Path = REPO_ROOT,
        process_factory: ProcessFactory = subprocess.Popen,
        max_log_lines: int = 20_000,
    ) -> None:
        self.repo_root = repo_root
        self._process_factory = process_factory
        self._process: Optional[subprocess.Popen[str]] = None
        self._lock = threading.Lock()
        self._stop_requested = False
        self._max_log_lines = max_log_lines

    def run(self, argv: list[str], input_path: Optional[str] = None) -> Iterator[RunUpdate]:
        """Run argv and stream merged stdout/stderr updates."""
        validation = validate_run_argv(argv)
        if validation:
            yield RunUpdate("failed", validation, StageTracker().summary(), exit_code=None)
            return

        with self._lock:
            if self._process is not None and self._process.poll() is None:
                yield RunUpdate(
                    "failed",
                    "A mini-mesh run is already running.",
                    StageTracker().summary(),
                    exit_code=None,
                )
                return
            self._stop_requested = False
            try:
                process = self._process_factory(
                    self._line_buffered_argv(argv),
                    cwd=self.repo_root,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    shell=False,
                    start_new_session=True,
                    bufsize=1,
                )
            except OSError as exc:
                yield RunUpdate("failed", str(exc), StageTracker().summary(), exit_code=None)
                return
            self._process = process

        log_lines: deque[str] = deque(maxlen=self._max_log_lines)
        tracker = StageTracker()
        yield RunUpdate("running", "", tracker.summary(), exit_code=None)

        stdout = process.stdout
        if stdout is not None:
            while True:
                line = stdout.readline()
                if line == "":
                    break
                clean_line = _strip_ansi(line.rstrip("\n"))
                tracker.consume(clean_line)
                log_lines.append(clean_line)
                yield RunUpdate(
                    "running",
                    "\n".join(log_lines),
                    tracker.summary(),
                    exit_code=None,
                )

        exit_code = process.wait()
        with self._lock:
            self._process = None

        if self._stop_requested or (exit_code is not None and exit_code < 0):
            status = "stopped"
        elif exit_code == 0:
            status = "succeeded"
        else:
            tracker.fail_current()
            status = "failed"

        mesh_path = None
        if status == "succeeded" and input_path:
            mesh_artifacts = find_mesh_artifacts(_input_root(input_path))
            mesh_path = mesh_artifacts[0] if mesh_artifacts else None

        yield RunUpdate(
            status,
            "\n".join(log_lines),
            tracker.summary(),
            exit_code=exit_code,
            mesh_path=mesh_path,
        )

    @staticmethod
    def _line_buffered_argv(argv: list[str]) -> list[str]:
        if shutil.which("stdbuf"):
            return ["stdbuf", "-oL", "-eL", *argv]
        return argv

    def stop(self) -> str:
        """Stop the active subprocess if one exists."""
        with self._lock:
            process = self._process
            self._stop_requested = True
        if process is None or process.poll() is not None:
            return "idle"

        try:
            pid = getattr(process, "pid", None)
            if pid is not None:
                os.killpg(os.getpgid(pid), signal.SIGTERM)
            else:
                process.terminate()
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pid = getattr(process, "pid", None)
            if pid is not None:
                os.killpg(os.getpgid(pid), signal.SIGKILL)
            else:
                process.kill()
            process.wait()
        except ProcessLookupError:
            pass
        return "stopped"


def _strip_ansi(text: str) -> str:
    return re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", text)


def _input_root(input_path: str | Path) -> Path:
    path = Path(input_path)
    return path.parent if path.is_file() else path


def find_mesh_artifacts(root: str | Path) -> list[str]:
    """Find common mesh artifacts under a completed input directory."""
    root_path = Path(root)
    if not root_path.exists():
        return []
    artifacts = [
        path
        for path in root_path.rglob("*")
        if path.is_file() and path.suffix.lower() in MESH_EXTENSIONS
    ]
    priority = {
        "mesh.clean.idarb.glb": -4,
        "mesh.idarb.glb": -3,
        "mesh.clean.glb": -2,
        "mesh.glb": -1,
        "mesh.obj": 0,
        "mesh.ply": 1,
        "poisson_mesh.ply": 2,
        "tsdf_mesh.ply": 3,
        "splat.ply": 4,
    }
    artifacts.sort(key=lambda path: (priority.get(path.name, 50), len(path.parts), str(path)))
    return [str(path) for path in artifacts]


def create_ui() -> gr.Blocks:  # pragma: no cover
    """Create and return the Gradio UI."""
    runner = PipelineRunner()
    with gr.Blocks(title="Mini-Mesh: Video to 3D Pipeline") as demo:
        gr.Markdown("# Mini-Mesh", elem_classes=["mini-title"])
        gr.Markdown(
            "Configure one reconstruction run, launch it locally or through Docker, "
            "watch the log, and inspect the resulting mesh."
        )

        with gr.Row():
            with gr.Column(scale=2):
                # Input section
                gr.Markdown("## Input")
                with gr.Tab("Path"):
                    input_path = gr.Textbox(
                        label="Video/Image Path",
                        placeholder="/path/to/video.mp4 or /path/to/images/",
                        info="Absolute path to an existing video file or image directory.",
                    )
                with gr.Tab("Video file"):
                    input_video_file = gr.File(
                        label="Video File (drag & drop)",
                        file_types=["video"],
                        type="filepath",
                    )
                with gr.Tab("Images directory"):
                    input_images_path = gr.Textbox(
                        label="Images Directory Path",
                        placeholder="/path/to/images/",
                        info="Absolute path to an existing directory containing images.",
                    )

                mode = gr.Radio(
                    label="Execution Mode",
                    choices=["local", "docker"],
                    value="docker",
                    info="Use local installation or Docker container",
                )

                # Global args
                with gr.Accordion("Global Settings", open=False):
                    with gr.Row():
                        global_show = gr.Checkbox(label="Show", info="Display intermediate results")
                        global_verbose = gr.Checkbox(label="Verbose", info="Enable verbose output")
                        global_overwrite = gr.Checkbox(
                            label="Overwrite", info="Overwrite existing outputs"
                        )

                # Video context
                with gr.Accordion("1. Video", open=False):
                    video_fps = gr.Number(
                        label="FPS", value=None, precision=0, info="Frames per second to extract"
                    )
                    video_frames = gr.Number(
                        label="Frames",
                        value=None,
                        precision=0,
                        info="Target number of frames to extract",
                    )
                    video_max_frames = gr.Number(
                        label="Max frames",
                        value=None,
                        precision=0,
                        info="Maximum number of frames to extract",
                    )
                    video_time_slice = gr.Textbox(
                        label="Time Slice", placeholder="0:10", info="Time range (e.g., 0:10)"
                    )
                    video_hdr = gr.Checkbox(label="HDR", info="Enable HDR processing")
                    video_sharpest = gr.Checkbox(
                        label="Sharpest frames",
                        info="Keep the sharpest frame near each time step instead of the one on it",
                    )
                    with gr.Row():
                        video_skip = gr.Checkbox(label="Skip")
                        video_overwrite = gr.Checkbox(label="Overwrite")

                # SfM context
                with gr.Accordion("2. SfM", open=False):
                    sfm_method = gr.Dropdown(
                        label="Method",
                        choices=["auto", "colmap", "glomap", "hloc", "vggsfm"],
                        value="auto",
                        info="SfM reconstruction method",
                    )
                    sfm_matcher = gr.Dropdown(
                        label="Matcher",
                        choices=["auto", "exhaustive", "sequential", "vocab_tree", "superglue"],
                        value="auto",
                        info="Feature matching method",
                    )
                    with gr.Accordion("Advanced SfM options", open=False):
                        sfm_camera_model = gr.Dropdown(
                            label="Camera Model",
                            choices=[
                                "SIMPLE_PINHOLE",
                                "PINHOLE",
                                "SIMPLE_RADIAL",
                                "RADIAL",
                                "OPENCV",
                                "FISHEYE",
                            ],
                            value="OPENCV",
                            info="Camera model to use in COLMAP/GLOMAP/HLoc.",
                        )
                        sfm_undistort = gr.Checkbox(
                            label="Undistort",
                            info=(
                                "Undistort the frames and masks to pinhole cameras after SfM; "
                                "otherwise training rays carry the distortion"
                            ),
                        )
                        sfm_extra = gr.Checkbox(
                            label="Extra COLMAP options",
                            info=(
                                "Enable extra feature/matching options in COLMAP "
                                "(slower, sometimes more robust)."
                            ),
                        )
                        sfm_refine_principal_point = gr.Checkbox(
                            label="Refine principal point",
                            value=True,
                            info="Bundle adjust with principal point refinement.",
                        )
                        sfm_num_threads = gr.Number(
                            label="Num threads",
                            value=None,
                            precision=0,
                            info="Override automatic thread selection for SfM.",
                        )
                        with gr.Accordion("Deep SfM (HLoc / VGGSfM)", open=False):
                            sfm_hloc_feature = gr.Dropdown(
                                label="HLoc feature",
                                choices=[
                                    "superpoint_aachen",
                                    "superpoint_inloc",
                                    "superpoint_max",
                                ],
                                value=None,
                                info="Feature extractor for HLoc.",
                            )
                            sfm_hloc_matcher = gr.Dropdown(
                                label="HLoc matcher",
                                choices=[
                                    "superglue",
                                    "superpoint+lightglue",
                                    "superglue-fast",
                                    "NN-superpoint",
                                    "NN-ratio",
                                    "NN-mutual",
                                ],
                                value=None,
                                info="Matcher for HLoc.",
                            )
                            sfm_hloc_weights = gr.Dropdown(
                                label="HLoc weights",
                                choices=["indoor", "outdoor"],
                                value=None,
                                info="HLoc matcher weights.",
                            )
                            sfm_hloc_camera = gr.Dropdown(
                                label="HLoc camera model",
                                choices=[
                                    "SIMPLE_PINHOLE",
                                    "PINHOLE",
                                    "SIMPLE_RADIAL",
                                    "RADIAL",
                                    "OPENCV",
                                    "FISHEYE",
                                ],
                                value=None,
                                info="Camera model for HLoc.",
                            )
                            sfm_vggsfm_max_points = gr.Number(
                                label="VGGSfM max points",
                                value=None,
                                precision=0,
                                info="Maximum number of points used by VGGSfM.",
                            )
                            sfm_vggsfm_max_tri_points = gr.Number(
                                label="VGGSfM max triangle points",
                                value=None,
                                precision=0,
                                info="Maximum number of triangle points used by VGGSfM.",
                            )
                            sfm_extra_args = gr.Textbox(
                                label="Extra SfM arguments",
                                placeholder="Advanced: additional COLMAP / GLOMAP flags",
                                info="Verbatim extra args appended to the SfM context.",
                            )
                    with gr.Row():
                        sfm_skip = gr.Checkbox(label="Skip")
                        sfm_overwrite = gr.Checkbox(label="Overwrite")

                # Process context
                with gr.Accordion("3. Process", open=False):
                    process_mask = gr.Dropdown(
                        label="Background Mask",
                        choices=["none", "rembg", "sam3", "true"],
                        value="none",
                        info="Background masking method (true: use existing masks/)",
                    )
                    process_mask_prompt = gr.Textbox(
                        label="Mask Prompt",
                        placeholder="figurine with base",
                        info=(
                            "Object SAM 3 keeps (sam3 only), e.g. 'coffee pot'. "
                            "Leave empty for 'figurine with base'."
                        ),
                    )
                    process_crop_factor = gr.Textbox(
                        label="Crop Factor",
                        placeholder="auto or '0.1 0.1 0.1 0.1'",
                        info=(
                            "Advanced crop factor passed to sdf-process-data "
                            "(e.g., auto or four floats). Leave empty for default."
                        ),
                    )
                    process_min_match_ratio = gr.Number(
                        label="Min Match Ratio",
                        value=None,
                        info="Minimum match ratio for filtering",
                    )
                    process_extra_args = gr.Textbox(
                        label="Extra process arguments",
                        placeholder="Advanced: additional sdf-process-data flags",
                        info="Verbatim extra args appended to the process context.",
                    )
                    with gr.Row():
                        process_skip = gr.Checkbox(label="Skip")
                        process_overwrite = gr.Checkbox(label="Overwrite")

                # Train context
                with gr.Accordion("4. Train", open=False):
                    train_model = gr.Dropdown(
                        label="Model",
                        choices=[
                            "neus",
                            "neus-facto",
                            "nerfacto",
                            "splatfacto",
                            "splatfacto-w-light",
                        ],
                        value="neus-facto",
                        info="Training model type",
                    )
                    train_config = gr.Dropdown(
                        label="Config",
                        choices=[
                            ("auto (neus-facto-fast with PBR, else neus-facto-short)", "auto"),
                            "neus-facto-short",
                            "neus-facto-fast",
                            "neus-facto",
                            "neus-grid-short",
                            "nerfacto-short",
                            "nerfacto",
                            "nerfacto-big",
                            "nerfacto-huge",
                            "splatfacto-w-light",
                        ],
                        value="auto",
                        info="Training configuration",
                    )
                    train_name = gr.Textbox(
                        label="Experiment Name",
                        placeholder="my-experiment",
                        info="Optional experiment name",
                    )
                    train_vis = gr.Dropdown(
                        label="Visualization",
                        choices=["viewer", "tensorboard", "wandb"],
                        value="tensorboard",
                        info="Visualization method",
                    )
                    with gr.Accordion("Advanced data options", open=False):
                        train_downscale_factor = gr.Number(
                            label="Downscale Factor",
                            value=None,
                            precision=0,
                            info="Image downscale factor for training data",
                        )
                        train_scale_factor = gr.Number(
                            label="Scale Factor",
                            value=None,
                            info="Scene scale factor",
                        )
                        train_center_method = gr.Textbox(
                            label="Center Method",
                            placeholder="focus",
                            info="Pose centering method (e.g., focus)",
                        )
                        train_orientation_method = gr.Textbox(
                            label="Orientation Method",
                            placeholder="vertical",
                            info="Pose orientation method (e.g., vertical)",
                        )
                        train_auto_scale_poses = gr.Textbox(
                            label="Auto Scale Poses",
                            placeholder="median / True / False",
                            info="Auto pose scaling mode, leave empty for default.",
                        )
                        train_split_fraction = gr.Number(
                            label="Train Split Fraction",
                            value=None,
                            info="Train/validation split fraction (e.g., 0.95).",
                        )
                        train_eval_num_rays_per_chunk = gr.Number(
                            label="Eval rays per chunk",
                            value=None,
                            precision=0,
                            info="Override --pipeline.model.eval-num-rays-per-chunk.",
                        )
                        train_train_num_rays_per_batch = gr.Number(
                            label="Train rays per batch",
                            value=None,
                            precision=0,
                            info="Override --pipeline.datamanager.train-num-rays-per-batch.",
                        )
                        train_eval_num_rays_per_batch = gr.Number(
                            label="Eval rays per batch",
                            value=None,
                            precision=0,
                            info="Override --pipeline.datamanager.eval-num-rays-per-batch.",
                        )
                    with gr.Accordion("Advanced model options", open=False):
                        train_camera_optimizer_mode = gr.Textbox(
                            label="Camera optimizer mode",
                            placeholder="SO3xR3",
                            info="Sets --pipeline.datamanager.camera-optimizer.mode.",
                        )
                        train_use_reflections = gr.Checkbox(
                            label="Enable reflections (SDF)",
                            info="Sets Ref-NeRF-style reflection flags for SDF models.",
                        )
                        train_use_diffuse_specular = gr.Checkbox(
                            label="Enable diffuse/specular split (SDF)",
                            info=(
                                "Separates diffuse color from view-dependent effects for SDF "
                                "models."
                            ),
                        )
                        train_use_specular_tint = gr.Checkbox(
                            label="Enable colored specular tint (metals)",
                            info=(
                                "Metallic/colored specular only; leave off for plastic, ceramics, "
                                "and matte objects."
                            ),
                        )
                        train_enable_pred_roughness = gr.Checkbox(
                            label="Enable predicted roughness (PBR)",
                            info=(
                                "Predict roughness [0,1]; export needs diffuse/specular split "
                                "enabled."
                            ),
                        )
                        train_pbr = gr.Dropdown(
                            label="PBR colour model (neus-facto)",
                            choices=[
                                ("auto (on for neus-facto with a background mask)", "auto"),
                                ("on (--pbr)", "on"),
                                ("off (--no-pbr)", "off"),
                            ],
                            value="auto",
                            info=(
                                "Base colour, roughness and metallic with ray-traced occlusion; "
                                "the export writes PBR textures."
                            ),
                        )
                        train_normal_prior = gr.Dropdown(
                            label="Normal prior (SDF models, masked data)",
                            choices=[
                                ("none", "none"),
                                ("MoGe-3, non-commercial weights (--normal-prior moge3)", "moge3"),
                                ("Metric3D v2 (--normal-prior metric3d)", "metric3d"),
                                ("Marigold (--normal-prior marigold)", "marigold"),
                            ],
                            value="none",
                            info=(
                                "Predicts a normal map per frame and pulls the surface towards it "
                                "early in training; MoGe-3 raised F@0.1 mm by 0.003 to 0.015."
                            ),
                        )
                        train_orientation_loss_mult = gr.Number(
                            label="Orientation loss multiplier",
                            value=None,
                            info="Ref-NeRF orientation loss (normals face camera). Default: 0.0.",
                        )
                        train_distortion_loss_mult = gr.Number(
                            label="Distortion loss multiplier",
                            value=None,
                            info="Mip-NeRF 360 distortion loss (reduce double walls). Default 0.0.",
                        )
                        train_disable_appearance_embedding = gr.Checkbox(
                            label="Disable appearance embedding",
                            info="Disables --pipeline.model.sdf-field.use-appearance-embedding.",
                        )
                        train_viewer_quit_on_completion = gr.Checkbox(
                            label="Close viewer when training ends",
                            info="Sets --viewer.quit-on-train-completion True.",
                        )
                        with gr.Row():
                            train_resume = gr.Checkbox(
                                label="Resume from checkpoint",
                                info="Sets train --resume; incompatible with overwrite.",
                            )
                            train_resume_step = gr.Number(
                                label="Resume step",
                                value=None,
                                precision=0,
                                info="Optional checkpoint step for --resume-step.",
                            )
                        train_extra_args = gr.Textbox(
                            label="Extra train arguments",
                            placeholder="Advanced: additional ns-train / sdf-train flags",
                            info="Verbatim extra args appended to the train context.",
                        )
                    with gr.Row():
                        train_skip = gr.Checkbox(label="Skip")
                        train_overwrite = gr.Checkbox(label="Overwrite")

                # Export context
                with gr.Accordion("5. Export", open=False):
                    export_resolution = gr.Number(
                        label="Resolution",
                        value=None,
                        precision=0,
                        info="Mesh resolution",
                    )
                    export_method = gr.Dropdown(
                        label="Export Method",
                        choices=["poisson", "tsdf", "pointcloud", "orbit-frames"],
                        value="poisson",
                        info="NeRF mesh/point export, or orbit image frames for any model.",
                    )
                    export_orbit_image_format = gr.Dropdown(
                        label="Orbit Frame Format",
                        choices=["jpeg", "png"],
                        value="jpeg",
                        info="PNG for frames scored against other renders; JPEG error grows "
                        "with the effect being measured (docs/evaluation.md).",
                    )
                    export_marching_cube_threshold = gr.Number(
                        label="Marching Cube Threshold",
                        value=None,
                        info="Isosurface value for marching cubes (SDF models).",
                    )
                    export_num_pixels_per_side = gr.Number(
                        label="Texture Resolution (pixels per side)",
                        value=None,
                        precision=0,
                        info="Texture resolution for UV baking.",
                    )
                    export_target_num_faces = gr.Number(
                        label="Target Number of Faces",
                        value=None,
                        precision=0,
                        info="Target number of faces for mesh simplification.",
                    )
                    export_px_per_uv_triangle = gr.Number(
                        label="Pixels per UV Triangle",
                        value=None,
                        precision=0,
                        info="Pixels per UV triangle for UV baking (NeRF exports only).",
                    )
                    with gr.Row():
                        export_mesh_only = gr.Checkbox(
                            label="Mesh only (SDF)",
                            info="SDF only: extract mesh but skip texturing.",
                        )
                        export_texture_only = gr.Checkbox(
                            label="Texture only (SDF)",
                            info="SDF only: texture an existing mesh, skip extraction.",
                        )
                        export_no_clean = gr.Checkbox(
                            label="No cleanup",
                            info="Skip the splat filter and the SDF mesh cleanup (mesh.clean.glb).",
                        )
                    export_delight = gr.Dropdown(
                        label="Delight (SDF)",
                        choices=["none", "idarb"],
                        value="none",
                        info=(
                            "idarb: bake IDArb albedo, roughness and metallic onto the mesh. "
                            "Needs masked data and a GPU; skip it for dark metal or glossy objects."
                        ),
                    )
                    export_input_mesh_filename = gr.Textbox(
                        label="Input mesh filename (SDF, optional)",
                        placeholder="Defaults to mesh.ply in the experiment directory",
                        info="Custom mesh file for texturing. Requires 'Texture only (SDF)'.",
                    )
                    with gr.Accordion("Advanced OBB (NeRF only)", open=False):
                        export_obb_center_x = gr.Number(
                            label="OBB Center X",
                            value=None,
                            info="OBB center X coordinate.",
                        )
                        export_obb_center_y = gr.Number(
                            label="OBB Center Y",
                            value=None,
                            info="OBB center Y coordinate.",
                        )
                        export_obb_center_z = gr.Number(
                            label="OBB Center Z",
                            value=None,
                            info="OBB center Z coordinate.",
                        )
                        export_obb_scale_x = gr.Number(
                            label="OBB Scale X",
                            value=None,
                            info="OBB scale X component.",
                        )
                        export_obb_scale_y = gr.Number(
                            label="OBB Scale Y",
                            value=None,
                            info="OBB scale Y component.",
                        )
                        export_obb_scale_z = gr.Number(
                            label="OBB Scale Z",
                            value=None,
                            info="OBB scale Z component.",
                        )
                    with gr.Accordion("Advanced SDF/volume options", open=False):
                        export_downscale_factor = gr.Number(
                            label="TSDF downscale factor",
                            value=None,
                            precision=0,
                            info="Sets --downscale-factor for TSDF exports.",
                        )
                        export_extra_args = gr.Textbox(
                            label="Extra export arguments",
                            placeholder=("Advanced: additional ns-export / sdf-extract-mesh flags"),
                            info="Verbatim extra args appended to the export context.",
                        )
                    with gr.Row():
                        export_skip = gr.Checkbox(label="Skip")
                        export_overwrite = gr.Checkbox(label="Overwrite")

                with gr.Row():
                    submit_btn = gr.Button("Preview Command", variant="secondary", size="lg")
                    start_btn = gr.Button("Start Run", variant="primary", size="lg")
                    stop_btn = gr.Button("Stop Run", variant="secondary", size="lg")

            # Output column
            with gr.Column(scale=1):
                gr.Markdown("## Run")
                status_output = gr.Textbox(
                    label="Status",
                    value="idle",
                    lines=2,
                    interactive=False,
                    elem_classes=["mini-status"],
                )
                stage_output = gr.Textbox(
                    label="Stages",
                    value=StageTracker().summary(),
                    lines=3,
                    interactive=False,
                    elem_classes=["mini-stages"],
                )
                command_output = gr.Textbox(
                    label="Generated Command",
                    lines=4,
                    max_lines=8,
                    interactive=False,
                    info="Command that will be executed",
                    elem_classes=["mini-command"],
                )
                validation_output = gr.Textbox(
                    label="Validation",
                    lines=2,
                    interactive=False,
                    info="Command validation result",
                )
                log_output = gr.Textbox(
                    label="Live Log",
                    lines=18,
                    max_lines=30,
                    interactive=False,
                    elem_classes=["mini-log"],
                )
                mesh_output = gr.Model3D(
                    label="Mesh Preview",
                    clear_color=(0.97, 0.96, 0.93, 1.0),
                )

        # Build command function
        def build_command(
            input_path_val,
            input_video_file_val,
            input_images_path_val,
            mode_val,
            global_show_val,
            global_verbose_val,
            global_overwrite_val,
            video_fps_val,
            video_frames_val,
            video_max_frames_val,
            video_time_slice_val,
            video_hdr_val,
            video_sharpest_val,
            video_skip_val,
            video_overwrite_val,
            sfm_method_val,
            sfm_matcher_val,
            sfm_camera_model_val,
            sfm_undistort_val,
            sfm_extra_val,
            sfm_refine_principal_point_val,
            sfm_num_threads_val,
            sfm_hloc_feature_val,
            sfm_hloc_matcher_val,
            sfm_hloc_weights_val,
            sfm_hloc_camera_val,
            sfm_vggsfm_max_points_val,
            sfm_vggsfm_max_tri_points_val,
            sfm_skip_val,
            sfm_overwrite_val,
            process_mask_val,
            process_mask_prompt_val,
            process_crop_factor_val,
            process_min_match_ratio_val,
            process_skip_val,
            process_overwrite_val,
            train_model_val,
            train_config_val,
            train_name_val,
            train_vis_val,
            train_downscale_factor_val,
            train_scale_factor_val,
            train_center_method_val,
            train_orientation_method_val,
            train_auto_scale_poses_val,
            train_split_fraction_val,
            train_eval_num_rays_per_chunk_val,
            train_train_num_rays_per_batch_val,
            train_eval_num_rays_per_batch_val,
            train_camera_optimizer_mode_val,
            train_use_reflections_val,
            train_use_diffuse_specular_val,
            train_use_specular_tint_val,
            train_enable_pred_roughness_val,
            train_pbr_val,
            train_normal_prior_val,
            train_orientation_loss_mult_val,
            train_distortion_loss_mult_val,
            train_disable_appearance_embedding_val,
            train_viewer_quit_on_completion_val,
            train_resume_val,
            train_resume_step_val,
            train_extra_args_val,
            train_skip_val,
            train_overwrite_val,
            export_resolution_val,
            export_method_val,
            export_orbit_image_format_val,
            export_marching_cube_threshold_val,
            export_num_pixels_per_side_val,
            export_target_num_faces_val,
            export_px_per_uv_triangle_val,
            export_mesh_only_val,
            export_texture_only_val,
            export_no_clean_val,
            export_delight_val,
            export_input_mesh_filename_val,
            export_obb_center_x_val,
            export_obb_center_y_val,
            export_obb_center_z_val,
            export_obb_scale_x_val,
            export_obb_scale_y_val,
            export_obb_scale_z_val,
            export_downscale_factor_val,
            sfm_extra_args_val,
            process_extra_args_val,
            export_extra_args_val,
            export_skip_val,
            export_overwrite_val,
        ):
            """Build command and validate it."""

            def _norm_num(val):
                if val is None:
                    return None
                if isinstance(val, str) and not val.strip():
                    return None
                try:
                    fval = float(val)
                except (TypeError, ValueError):
                    return None
                if fval == 0:
                    return None
                return val

            # Resolve input path priority: explicit path > images dir path > uploaded video
            resolved_input_path = None
            if input_path_val and str(input_path_val).strip():
                resolved_input_path = str(input_path_val).strip()
            elif input_images_path_val and str(input_images_path_val).strip():
                resolved_input_path = str(input_images_path_val).strip()
            elif input_video_file_val:
                # File component with type="filepath" returns a filesystem path string
                resolved_input_path = str(input_video_file_val)

            # Convert "none" mask to None; the prompt only applies to sam3
            if process_mask_val == "none":
                process_mask_val = None
            mask_prompt = str(process_mask_prompt_val or "").strip()
            use_prompt = process_mask_val == "sam3" and mask_prompt
            process_mask_prompt_val = mask_prompt if use_prompt else None

            # Normalize numeric inputs: drop zero/empty to avoid overriding defaults
            video_fps_val = _norm_num(video_fps_val)
            video_frames_val = _norm_num(video_frames_val)
            video_max_frames_val = _norm_num(video_max_frames_val)
            sfm_num_threads_val = _norm_num(sfm_num_threads_val)
            sfm_vggsfm_max_points_val = _norm_num(sfm_vggsfm_max_points_val)
            sfm_vggsfm_max_tri_points_val = _norm_num(sfm_vggsfm_max_tri_points_val)
            process_min_match_ratio_val = _norm_num(process_min_match_ratio_val)
            train_downscale_factor_val = _norm_num(train_downscale_factor_val)
            train_scale_factor_val = _norm_num(train_scale_factor_val)
            train_split_fraction_val = _norm_num(train_split_fraction_val)
            train_eval_num_rays_per_chunk_val = _norm_num(train_eval_num_rays_per_chunk_val)
            train_train_num_rays_per_batch_val = _norm_num(train_train_num_rays_per_batch_val)
            train_eval_num_rays_per_batch_val = _norm_num(train_eval_num_rays_per_batch_val)
            train_orientation_loss_mult_val = _norm_num(train_orientation_loss_mult_val)
            train_distortion_loss_mult_val = _norm_num(train_distortion_loss_mult_val)
            train_resume_step_val = _norm_num(train_resume_step_val)
            export_resolution_val = _norm_num(export_resolution_val)
            export_marching_cube_threshold_val = _norm_num(export_marching_cube_threshold_val)
            export_num_pixels_per_side_val = _norm_num(export_num_pixels_per_side_val)
            export_target_num_faces_val = _norm_num(export_target_num_faces_val)
            export_px_per_uv_triangle_val = _norm_num(export_px_per_uv_triangle_val)
            export_obb_center_x_val = _norm_num(export_obb_center_x_val)
            export_obb_center_y_val = _norm_num(export_obb_center_y_val)
            export_obb_center_z_val = _norm_num(export_obb_center_z_val)
            export_obb_scale_x_val = _norm_num(export_obb_scale_x_val)
            export_obb_scale_y_val = _norm_num(export_obb_scale_y_val)
            export_obb_scale_z_val = _norm_num(export_obb_scale_z_val)
            export_downscale_factor_val = _norm_num(export_downscale_factor_val)

            # Drop values that match script defaults to keep command short
            if sfm_method_val == "auto":
                sfm_method_val = None
            if sfm_matcher_val == "auto":
                sfm_matcher_val = None
            if sfm_camera_model_val == "OPENCV":
                sfm_camera_model_val = None
            if train_model_val == "neus-facto":
                train_model_val = None
            if train_config_val == "auto":
                train_config_val = None
            if train_pbr_val == "auto":
                train_pbr_val = None
            if train_normal_prior_val == "none":
                train_normal_prior_val = None
            if train_vis_val == "tensorboard":
                train_vis_val = None
            if export_method_val == "poisson":
                export_method_val = None
            if export_orbit_image_format_val == "jpeg":
                export_orbit_image_format_val = None

            # Build command
            has_extra_args = any(
                bool(x and str(x).strip())
                for x in [
                    process_extra_args_val,
                    sfm_extra_args_val,
                    train_extra_args_val,
                    export_extra_args_val,
                ]
            )

            video_enable = any(
                [
                    video_fps_val,
                    video_time_slice_val,
                    video_hdr_val,
                    video_sharpest_val,
                    video_skip_val,
                    video_overwrite_val,
                ]
            )
            sfm_enable = any(
                [
                    sfm_method_val,
                    sfm_matcher_val,
                    sfm_camera_model_val,
                    sfm_undistort_val,
                    sfm_extra_val,
                    sfm_refine_principal_point_val is False,
                    sfm_num_threads_val,
                    sfm_hloc_feature_val,
                    sfm_hloc_matcher_val,
                    sfm_hloc_weights_val,
                    sfm_hloc_camera_val,
                    sfm_vggsfm_max_points_val,
                    sfm_vggsfm_max_tri_points_val,
                    sfm_skip_val,
                    sfm_overwrite_val,
                    sfm_extra_args_val,
                ]
            )
            process_enable = any(
                [
                    process_mask_val,
                    process_crop_factor_val,
                    process_min_match_ratio_val,
                    process_skip_val,
                    process_overwrite_val,
                    process_extra_args_val,
                ]
            )
            train_enable = any(
                [
                    train_model_val,
                    train_config_val,
                    train_name_val,
                    train_vis_val,
                    train_downscale_factor_val,
                    train_scale_factor_val,
                    train_center_method_val,
                    train_orientation_method_val,
                    train_auto_scale_poses_val,
                    train_split_fraction_val,
                    train_eval_num_rays_per_chunk_val,
                    train_train_num_rays_per_batch_val,
                    train_eval_num_rays_per_batch_val,
                    train_camera_optimizer_mode_val,
                    train_use_reflections_val,
                    train_use_diffuse_specular_val,
                    train_use_specular_tint_val,
                    train_enable_pred_roughness_val,
                    train_pbr_val,
                    train_normal_prior_val,
                    train_orientation_loss_mult_val,
                    train_distortion_loss_mult_val,
                    train_disable_appearance_embedding_val,
                    train_viewer_quit_on_completion_val,
                    train_resume_val,
                    train_resume_step_val,
                    train_skip_val,
                    train_overwrite_val,
                    train_extra_args_val,
                ]
            )
            export_enable = any(
                [
                    export_resolution_val,
                    export_method_val,
                    export_orbit_image_format_val,
                    export_marching_cube_threshold_val,
                    export_num_pixels_per_side_val,
                    export_target_num_faces_val,
                    export_px_per_uv_triangle_val,
                    export_mesh_only_val,
                    export_texture_only_val,
                    export_no_clean_val,
                    export_delight_val not in (None, "", "none"),
                    export_obb_center_x_val,
                    export_obb_center_y_val,
                    export_obb_center_z_val,
                    export_obb_scale_x_val,
                    export_obb_scale_y_val,
                    export_obb_scale_z_val,
                    export_downscale_factor_val,
                    export_skip_val,
                    export_overwrite_val,
                    export_extra_args_val,
                ]
            )
            cmd = run_pipeline(
                input_path=resolved_input_path,
                mode=mode_val,
                global_show=global_show_val,
                global_verbose=global_verbose_val,
                global_overwrite=global_overwrite_val,
                video_enable=video_enable,
                video_fps=int(video_fps_val) if video_fps_val else None,
                video_frames=int(video_frames_val) if video_frames_val else None,
                video_max_frames=int(video_max_frames_val) if video_max_frames_val else None,
                video_time_slice=video_time_slice_val if video_time_slice_val else None,
                video_hdr=video_hdr_val,
                video_sharpest=video_sharpest_val,
                video_skip=video_skip_val,
                video_overwrite=video_overwrite_val,
                sfm_enable=sfm_enable,
                sfm_method=sfm_method_val or None,
                sfm_matcher=sfm_matcher_val or None,
                sfm_camera_model=sfm_camera_model_val or None,
                sfm_undistort=sfm_undistort_val,
                sfm_extra=sfm_extra_val,
                sfm_refine_principal_point=sfm_refine_principal_point_val,
                sfm_num_threads=int(sfm_num_threads_val)
                if sfm_num_threads_val is not None and float(sfm_num_threads_val) > 0
                else None,
                sfm_hloc_feature=sfm_hloc_feature_val or None,
                sfm_hloc_matcher=sfm_hloc_matcher_val or None,
                sfm_hloc_weights=sfm_hloc_weights_val or None,
                sfm_hloc_camera=sfm_hloc_camera_val or None,
                sfm_vggsfm_max_points=int(sfm_vggsfm_max_points_val)
                if sfm_vggsfm_max_points_val is not None
                else None,
                sfm_vggsfm_max_tri_points=int(sfm_vggsfm_max_tri_points_val)
                if sfm_vggsfm_max_tri_points_val is not None
                else None,
                sfm_skip=sfm_skip_val,
                sfm_overwrite=sfm_overwrite_val,
                process_enable=process_enable,
                process_mask=process_mask_val,
                process_mask_prompt=process_mask_prompt_val,
                process_crop_factor=process_crop_factor_val if process_crop_factor_val else None,
                process_min_match_ratio=float(process_min_match_ratio_val)
                if process_min_match_ratio_val is not None
                else None,
                process_skip=process_skip_val,
                process_overwrite=process_overwrite_val,
                train_enable=train_enable,
                train_model=train_model_val or None,
                train_config=train_config_val or None,
                train_name=train_name_val if train_name_val else None,
                train_vis=train_vis_val or None,
                train_downscale_factor=int(train_downscale_factor_val)
                if train_downscale_factor_val is not None
                else None,
                train_scale_factor=float(train_scale_factor_val)
                if train_scale_factor_val is not None
                else None,
                train_center_method=train_center_method_val or None,
                train_orientation_method=train_orientation_method_val or None,
                train_auto_scale_poses=train_auto_scale_poses_val or None,
                train_split_fraction=float(train_split_fraction_val)
                if train_split_fraction_val is not None
                else None,
                train_eval_num_rays_per_chunk=int(train_eval_num_rays_per_chunk_val)
                if train_eval_num_rays_per_chunk_val is not None
                else None,
                train_train_num_rays_per_batch=int(train_train_num_rays_per_batch_val)
                if train_train_num_rays_per_batch_val is not None
                else None,
                train_eval_num_rays_per_batch=int(train_eval_num_rays_per_batch_val)
                if train_eval_num_rays_per_batch_val is not None
                else None,
                train_camera_optimizer_mode=train_camera_optimizer_mode_val or None,
                train_use_reflections=bool(train_use_reflections_val),
                train_use_diffuse_specular=bool(train_use_diffuse_specular_val),
                train_use_specular_tint=bool(train_use_specular_tint_val),
                train_enable_pred_roughness=bool(train_enable_pred_roughness_val),
                train_pbr=train_pbr_val,
                train_normal_prior=train_normal_prior_val,
                train_orientation_loss_mult=float(train_orientation_loss_mult_val)
                if train_orientation_loss_mult_val is not None
                else None,
                train_distortion_loss_mult=float(train_distortion_loss_mult_val)
                if train_distortion_loss_mult_val is not None
                else None,
                train_disable_appearance_embedding=bool(train_disable_appearance_embedding_val),
                train_viewer_quit_on_completion=bool(train_viewer_quit_on_completion_val),
                train_resume=bool(train_resume_val),
                train_resume_step=int(train_resume_step_val)
                if train_resume_step_val is not None
                else None,
                train_extra_args=train_extra_args_val or None,
                train_skip=train_skip_val,
                train_overwrite=train_overwrite_val,
                export_enable=export_enable,
                export_resolution=int(export_resolution_val) if export_resolution_val else None,
                export_method=export_method_val or None,
                export_orbit_image_format=export_orbit_image_format_val or None,
                export_marching_cube_threshold=float(export_marching_cube_threshold_val)
                if export_marching_cube_threshold_val is not None
                else None,
                export_num_pixels_per_side=int(export_num_pixels_per_side_val)
                if export_num_pixels_per_side_val is not None
                else None,
                export_target_num_faces=int(export_target_num_faces_val)
                if export_target_num_faces_val is not None
                else None,
                export_px_per_uv_triangle=int(export_px_per_uv_triangle_val)
                if export_px_per_uv_triangle_val is not None
                else None,
                export_mesh_only=bool(export_mesh_only_val),
                export_texture_only=bool(export_texture_only_val),
                export_no_clean=bool(export_no_clean_val),
                export_delight=export_delight_val or None,
                export_input_mesh_filename=(
                    str(export_input_mesh_filename_val).strip()
                    if export_input_mesh_filename_val
                    and str(export_input_mesh_filename_val).strip()
                    else None
                ),
                export_obb_center_x=float(export_obb_center_x_val)
                if export_obb_center_x_val is not None
                else None,
                export_obb_center_y=float(export_obb_center_y_val)
                if export_obb_center_y_val is not None
                else None,
                export_obb_center_z=float(export_obb_center_z_val)
                if export_obb_center_z_val is not None
                else None,
                export_obb_scale_x=float(export_obb_scale_x_val)
                if export_obb_scale_x_val is not None
                else None,
                export_obb_scale_y=float(export_obb_scale_y_val)
                if export_obb_scale_y_val is not None
                else None,
                export_obb_scale_z=float(export_obb_scale_z_val)
                if export_obb_scale_z_val is not None
                else None,
                export_downscale_factor=int(export_downscale_factor_val)
                if export_downscale_factor_val is not None
                else None,
                sfm_extra_args=sfm_extra_args_val or None,
                process_extra_args=process_extra_args_val or None,
                export_extra_args=export_extra_args_val or None,
                export_skip=export_skip_val,
                export_overwrite=export_overwrite_val,
            )

            # Validate command
            if cmd:
                if has_extra_args:
                    validation_msg = (
                        "⚠ Skipped strict validation due to extra args. "
                        "Review the command manually before executing."
                    )
                else:
                    run_script = "docker/run.sh" if mode_val == "docker" else "scripts/run.sh"
                    validation = test_cmd(cmd, run_script)
                    if validation is None:
                        validation_msg = "✓ Command is valid"
                    else:
                        validation_msg = f"✗ {validation}"
            else:
                validation_msg = "✗ No input path provided"

            return cmd, validation_msg

        def start_run(*values):
            """Build command, launch it, and stream runner updates."""
            cmd, validation_msg = build_command(*values)
            if not cmd:
                yield (
                    cmd,
                    validation_msg,
                    "failed: no input path",
                    StageTracker().summary(),
                    "",
                    None,
                )
                return
            if validation_msg.startswith("✗"):
                yield (
                    cmd,
                    validation_msg,
                    "failed: command validation error",
                    StageTracker().summary(),
                    validation_msg,
                    None,
                )
                return

            argv = shlex.split(cmd)
            launcher_validation = validate_run_argv(argv)
            if launcher_validation:
                yield (
                    cmd,
                    f"✗ {launcher_validation}",
                    "failed: command validation error",
                    StageTracker().summary(),
                    launcher_validation,
                    None,
                )
                return

            input_arg = argv[1] if len(argv) > 1 else None
            for update in runner.run(argv, input_arg):
                status = update.status
                if update.exit_code is not None:
                    status = f"{status} (exit {update.exit_code})"
                yield (
                    cmd,
                    validation_msg,
                    status,
                    update.stages,
                    update.log,
                    update.mesh_path,
                )

        def stop_run():
            """Stop the active run."""
            status = runner.stop()
            return f"{status}"

        build_inputs = [
            input_path,
            input_video_file,
            input_images_path,
            mode,
            global_show,
            global_verbose,
            global_overwrite,
            video_fps,
            video_frames,
            video_max_frames,
            video_time_slice,
            video_hdr,
            video_sharpest,
            video_skip,
            video_overwrite,
            sfm_method,
            sfm_matcher,
            sfm_camera_model,
            sfm_undistort,
            sfm_extra,
            sfm_refine_principal_point,
            sfm_num_threads,
            sfm_hloc_feature,
            sfm_hloc_matcher,
            sfm_hloc_weights,
            sfm_hloc_camera,
            sfm_vggsfm_max_points,
            sfm_vggsfm_max_tri_points,
            sfm_skip,
            sfm_overwrite,
            process_mask,
            process_mask_prompt,
            process_crop_factor,
            process_min_match_ratio,
            process_skip,
            process_overwrite,
            train_model,
            train_config,
            train_name,
            train_vis,
            train_downscale_factor,
            train_scale_factor,
            train_center_method,
            train_orientation_method,
            train_auto_scale_poses,
            train_split_fraction,
            train_eval_num_rays_per_chunk,
            train_train_num_rays_per_batch,
            train_eval_num_rays_per_batch,
            train_camera_optimizer_mode,
            train_use_reflections,
            train_use_diffuse_specular,
            train_use_specular_tint,
            train_enable_pred_roughness,
            train_pbr,
            train_normal_prior,
            train_orientation_loss_mult,
            train_distortion_loss_mult,
            train_disable_appearance_embedding,
            train_viewer_quit_on_completion,
            train_resume,
            train_resume_step,
            train_extra_args,
            train_skip,
            train_overwrite,
            export_resolution,
            export_method,
            export_orbit_image_format,
            export_marching_cube_threshold,
            export_num_pixels_per_side,
            export_target_num_faces,
            export_px_per_uv_triangle,
            export_mesh_only,
            export_texture_only,
            export_no_clean,
            export_delight,
            export_input_mesh_filename,
            export_obb_center_x,
            export_obb_center_y,
            export_obb_center_z,
            export_obb_scale_x,
            export_obb_scale_y,
            export_obb_scale_z,
            export_downscale_factor,
            sfm_extra_args,
            process_extra_args,
            export_extra_args,
            export_skip,
            export_overwrite,
        ]

        # Wire controls
        submit_btn.click(
            build_command,
            inputs=build_inputs,
            outputs=[command_output, validation_output],
        )
        start_btn.click(
            start_run,
            inputs=build_inputs,
            outputs=[
                command_output,
                validation_output,
                status_output,
                stage_output,
                log_output,
                mesh_output,
            ],
        )
        stop_btn.click(
            stop_run,
            inputs=None,
            outputs=status_output,
        )

    return demo


if __name__ == "__main__":
    demo = create_ui()
    demo.launch(css=APP_CSS)
