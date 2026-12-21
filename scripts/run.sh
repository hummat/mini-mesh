#!/usr/bin/env bash
set -e

NUM_THREADS=$(nproc --all)
export NUM_THREADS OPENBLAS_NUM_THREADS="$NUM_THREADS" MKL_NUM_THREADS="$NUM_THREADS" \
       OMP_NUM_THREADS="$NUM_THREADS" TBB_NUM_THREADS="$NUM_THREADS"

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=scripts/env.sh
source "$script_dir/env.sh"
input_dir=""
name="unknown"
mail_addr=""
logfile=""
original_command=("$0" "$@")

finish_script() {
  local exit_code=$?
  local status; status=$([ "$exit_code" -eq 0 ] && echo "SUCCESS" || echo "FAILED")
  # webui.py's StageTracker keys on the FINISHED line and on "Job '<name>': <status>"
  echo "============================="
  echo "          FINISHED           "
  echo "          $status (exit $exit_code)"
  echo "============================="
  echo "Job '$name': $status"
  if [ -n "$mail_addr" ] && [ -n "$logfile" ]; then
    if command -v mail >/dev/null; then
      mail -s "[mini-mesh] Job '$name': $status" "$mail_addr" < "$logfile"
    else
      echo "Warning: 'mail' command not found, cannot send notification"
    fi
  fi
  exit "$exit_code"
}

trap finish_script EXIT

verbose_echo() {
  if [ "$verbose" = true ]; then
    echo "[VERBOSE]:" "$@"
  fi
}

shell_join() {
  local quoted_args=()
  local quoted_arg
  local arg
  for arg in "$@"; do
    printf -v quoted_arg "%q" "$arg"
    quoted_args+=("$quoted_arg")
  done
  local IFS=" "
  printf "%s" "${quoted_args[*]}"
}

stage_run() {
  echo "[INFO]: Running $1 stage"
}

stage_skip() {
  if [[ "$2" == by\ * ]]; then
    echo "[INFO]: $1 stage skipped $2"
  else
    echo "[INFO]: $1 stage skipped: $2"
  fi
}

output_skip() {
  echo "[INFO]: $1 output $2 already exists; skipping (use --overwrite to rerun)"
}

count_sfm_images() {
  local images_dir="$1"
  if [ ! -d "$images_dir" ]; then
    echo 0
    return
  fi

  find "$images_dir" -maxdepth 1 -type f \
    \( -iname "*.jpg" -o -iname "*.jpeg" -o -iname "*.png" -o -iname "*.tif" \
       -o -iname "*.tiff" -o -iname "*.bmp" -o -iname "*.webp" \) \
    | wc -l | tr -d " "
}

sfm_args_have_option() {
  local option="$1"
  local arg
  for arg in "${sfm_args[@]}"; do
    if [[ "$arg" == "$option" || "$arg" == "$option="* ]]; then
      return 0
    fi
  done
  return 1
}

apply_sfm_auto_defaults() {
  local image_count
  image_count=$(count_sfm_images "$input_dir/images")

  if [ -z "$sfm_method" ]; then
    if (( image_count <= 150 )); then
      sfm_method=colmap
    else
      sfm_method=glomap
    fi
  fi

  if ! sfm_args_have_option "--matcher"; then
    if (( image_count > 500 )) && [ -f "$input_path" ]; then
      sfm_args+=("--matcher" "sequential")
    else
      sfm_args+=("--matcher" "exhaustive")
    fi
  fi
}

# Run a command, logging it first if verbose mode is enabled
run_cmd() {
  if [ "$verbose" = true ]; then
    echo "[CMD]: $*"
  fi
  "$@"
}

experiment_model_dir_name() {
  case "$1" in
    splatfacto-mcmc)
      echo "splatfacto"
      ;;
    *)
      echo "$1"
      ;;
  esac
}

uses_nerfstudio_trainer() {
  [[ "$1" == *nerf* ]] || [[ "$1" == *splat* ]] || [[ "$1" == *ngp* ]]
}

training_checkpoint_dir() {
  local model_name="$1"
  local experiment_path="$2"
  if uses_nerfstudio_trainer "$model_name"; then
    echo "$experiment_path/nerfstudio_models"
  else
    echo "$experiment_path/sdfstudio_models"
  fi
}

# Training ran to its end: the trainers save the checkpoint of step max_num_iterations - 1 last.
# Without any checkpoint (deleted after the export), an exported mesh or splat counts instead.
# A run cut off earlier leaves config.yml and older checkpoints behind.
train_finished() {
  local exp="$1" checkpoint_dir="$2" steps last
  steps=$(awk '$1 == "max_num_iterations:" {print $2; exit}' "$exp/config.yml")
  last=$(compgen -G "$checkpoint_dir/step-*.ckpt" | sed -E 's/.*step-0*([0-9]+)\.ckpt$/\1/' | sort -n | tail -n 1)
  if [ -n "$last" ]; then
    [ -z "$steps" ] || [ "$last" -ge $((steps - 1)) ]
  else
    compgen -G "$exp/*.glb" >/dev/null || compgen -G "$exp/*.ply" >/dev/null || compgen -G "$exp/*.obj" >/dev/null
  fi
}

require_resume_checkpoints() {
  local checkpoint_dir="$1"
  local checkpoint_step="$2"
  if [ ! -d "$checkpoint_dir" ]; then
    echo "[ERROR]: Checkpoint directory $checkpoint_dir not found for --resume" >&2
    exit 1
  fi
  if [ -n "$checkpoint_step" ]; then
    local checkpoint_path
    checkpoint_path="$checkpoint_dir/step-$(printf '%09d' "$checkpoint_step").ckpt"
    if [ ! -f "$checkpoint_path" ]; then
      echo "[ERROR]: Checkpoint $checkpoint_path not found for --resume-step $checkpoint_step" >&2
      exit 1
    fi
    return
  fi
  if ! compgen -G "$checkpoint_dir/step-*.ckpt" >/dev/null; then
    echo "[ERROR]: No checkpoint files found for --resume in $checkpoint_dir" >&2
    exit 1
  fi
}

append_resume_args() {
  local -n target_args="$1"
  local model_name="$2"
  local checkpoint_dir="$3"
  local checkpoint_step="$4"

  if uses_nerfstudio_trainer "$model_name"; then
    target_args+=("--load-dir" "$checkpoint_dir")
    if [ -n "$checkpoint_step" ]; then
      target_args+=("--load-step" "$checkpoint_step")
    fi
  else
    target_args+=("--trainer.load-dir" "$checkpoint_dir")
    if [ -n "$checkpoint_step" ]; then
      target_args+=("--trainer.load-step" "$checkpoint_step")
    fi
  fi
}

# train --normal-prior: each model's weight, measured with the decay to 0 by step 5000
# (docs/recon_and_generation.md, item 5). MoGe-3 and Metric3D confidences average 0.78 of Marigold's.
normal_prior_weight() {
  case "$1" in
    marigold) echo 0.05 ;;
    *) echo 0.064 ;;
  esac
}

# Normal priors for the processed frames from the sdfstudio fork's scripts/datasets/mono_priors.py,
# which skips frames that have one and sets normal_path in transforms.json. The full image runs it
# in its priors venv (MONO_PRIORS_PYTHON); a local install lets uv build the script's environment.
compute_normal_priors() {
  local data="$1" prior="$2" prior_script=""
  if ! grep -Eq '"fg_mask_from_alpha": *true' "$data/transforms.json"; then
    echo "[ERROR]: train --normal-prior needs masked data (process --mask rembg, sam3 or true)" >&2
    exit 1
  fi
  # The fork installs scripts/ next to sdfstudio/, in site-packages as in a checkout.
  prior_script=$(python3 -c 'import pathlib, sdfstudio
print(pathlib.Path(sdfstudio.__file__).parents[1] / "scripts/datasets/mono_priors.py")') || exit 1
  if [ ! -f "$prior_script" ]; then
    echo "[ERROR]: train --normal-prior needs the sdfstudio fork from commit 37c4b20 on, with" \
      "scripts/datasets/mono_priors.py; in Docker, MINI_MESH_SDFSTUDIO_SRC can mount such a checkout" >&2
    exit 1
  fi
  if [ -n "${MONO_PRIORS_PYTHON:-}" ]; then
    if [ ! -x "$MONO_PRIORS_PYTHON" ]; then
      echo "[ERROR]: train --normal-prior needs the priors venv, which only the full image has" >&2
      exit 1
    fi
    run_cmd "$MONO_PRIORS_PYTHON" "$prior_script" normals "$data" --model "$prior"
  else
    run_cmd uv run --script "$prior_script" normals "$data" --model "$prior"
  fi
}

function show_help {
  echo "Usage: $0 <input_path> [options] [contexts] [args...]"
  echo
  echo "This script automates a multi-step 3D reconstruction workflow:"
  echo "1. Optional video extraction using ffmpeg (video context)"
  echo "2. Structure-from-Motion (SfM) using sfm.sh (sfm context)"
  echo "3. Data processing using sdf-process-data (process context)"
  echo "4. Training using train.sh (train context)"
  echo "5. Mesh export using export.sh (export context)"
  echo
  echo "Options:"
  echo "  --show          Show COLMAP GUI after SfM completes"
  echo "  --verbose       Enable verbose output"
  echo "  --mail <addr>   Send notification email on completion"
  echo "  --help          Show this help message and exit"
  echo
  echo "Contexts:"
  echo "  video [...args]    Additional arguments for ffmpeg.sh. Call ffmpeg.sh --help for details."
  echo "  sfm [...args]      Additional arguments for sfm.sh. Call sfm.sh --help for details."
  echo "                       --method <str>                         SfM method: colmap, glomap, hloc, vggsfm"
  echo "                     default auto: <=150 colmap exhaustive, >150 glomap exhaustive"
  echo "                                   video inputs with >500 frames use glomap sequential"
  echo "                       --undistort                            Turn the frames, your masks/ and the model into"
  echo "                                                              PINHOLE ones after SfM (undistort.sh); by default"
  echo "                                                              training rays carry the lens distortion"
  echo "  process [...args]  Additional arguments for sdf-process-data:"
  echo "                       --mask <str>                           Mask background: rembg, sam3, true, none (default: none)"
  echo "                       --mask-prompt <str>                    Object for --mask sam3 to keep; repeat to add parts it holds (default: 'figurine with base', then 'weapon')"
  echo "                       --min-match-ratio <float>              Acceptable percentage of estimated camera poses"
  echo "                       --crop-factor <top bot left rgt>       Crop ratio for images, or auto: cut each frame to a window"
  echo "                                                              around its mask, all the size of the largest mask"
  echo "                                                              box plus 10% a side (RGBA images)"
  echo "  train [...args]    Additional arguments for train.sh:"
  echo "                       --model <str>                          Model name (default: neus-facto)"
  echo "                       --name <str>                           Experiment name (default: input directory name)"
  echo "                       --config <str>                         Bundled config name, or a file path containing '/'"
  echo "                                                              (default: the --model name if given, else neus-facto-fast"
  echo "                                                              with PBR and neus-facto-short without)"
  echo "                       --pbr                                  PBR colour model with ray-traced occlusion; the export"
  echo "                                                              writes base colour plus metallic, roughness and occlusion"
  echo "                                                              (neus-facto models only; default on for neus-facto models"
  echo "                                                              on masked data, i.e. process --mask other than none)"
  echo "                       --no-pbr                               Radiance colour model even where PBR is the default"
  echo "                       --normal-prior <str>                   Monocular normal prior: moge3, metric3d, marigold"
  echo "                                                              (SDF models on masked data; computes the priors for"
  echo "                                                              the processed frames and trains with the measured"
  echo "                                                              weight, decayed to 0 by step 5000)"
  echo "                       --resume                               Resume from existing checkpoint directory"
  echo "                       --resume-step <int>                    Resume from a specific checkpoint step"
  echo "                     Data processing flags (passed to nerfstudio-data):"
  echo "                       --downscale-factor <int>               Downscale factor for images"
  echo "                       --scale-factor <float>                 Scale factor for scene"
  echo "                       --object-radius <float>                Masked data: object radius in the SDF's unit"
  echo "                                                              sphere (sdfstudio default 0.8; 0 restores the"
  echo "                                                              camera-based --scale-factor)"
  echo "                       --center-method <str>                  Method to center poses"
  echo "                       --orientation-method <str>             Method to orient poses"
  echo "                       --auto-scale-poses <bool>              Auto-scale poses"
  echo "                       --train-split-fraction <float>         Train/val split fraction"
  echo "  export [...args]   Additional arguments for export.sh. Call export.sh --help for details."
  echo "                       --resolution <int>                         Marching cubes resolution (default: 1024)"
  echo "                       --bounding-box-min <float float float>     Minimum bounding box (default: -1 -1 -1)"
  echo "                       --bounding-box-max <float float float>     Maximum bounding box (default: 1 1 1)"
  echo "                       --marching-cube-threshold <float>          Isosurface threshold (default: 0.0)"
  echo "                       --px-per-uv-triangle <int>                 Pixels per UV triangle, NeRF exports only (default: 4)"
  echo "                       --num-pixels-per-side <int>                Pixels per side (default: 2048)"
  echo "                       --target-num-faces <int>                   Target number of faces (default: 50000)"
  echo "                       --use-average-appearance-embedding <bool>  Use average appearance embedding (default: True)"
  echo "                       --num-cameras <int>                        Training cameras averaged per texel for texturing (default: 3)"
  echo "                       --texture-method <str>                     Texturing method: legacy, cpu, gpu, open3d (default: gpu)"
  echo "                       --pad-px <int>                             Chart edge dilation pixels (default: 32)"
  echo "                       --normal-map-convention <str>              Normal map convention: opengl, directx (default: opengl)"
  echo "                       --appearance-idx <int>                     Camera index for appearance embedding"
  echo "                       --method <str[,str...]>                    Export: poisson, tsdf, pointcloud, orbit-frames (repeatable)"
  echo "                       --obb-rotation <float float float>          Rotation of oriented bounding-box (default: 0 0 0)"
  echo "                       --mesh-only                                Extract mesh but skip texturing (SDF only)"
  echo "                       --texture-only                             Texture existing mesh, skip extraction (SDF only)"
  echo "                       --input-mesh-filename <path>               Custom mesh file for texturing (requires --texture-only)"
  echo "                       --normal-fd-step <float|None>              SDF normal map from finite differences (default: 0.004 of the diagonal)"
  echo "                       --delight <none|idarb>                     SDF only: bake IDArb albedo and material (masked data, GPU)"
  echo "                       --no-clean                                 Skip splat cleanup and SDF mesh cleanup after export"
  echo "                       --clean-opacity <float>                    Drop Gaussians below this opacity (default: 0.05)"
  echo "                       --clean-sor                                Statistical outlier removal on splat centres"
  echo "                       --data <path>                              Override data path (for Docker/local portability)"
  echo
  echo "Examples:"
  echo "  $0 /path/to/images --show sfm --camera_model SIMPLE_RADIAL --matcher exhaustive"
  echo "  $0 /path/to/video.mp4 video --fps 1 sfm --method glomap train --model neus-facto --config neus-facto-fast"
  echo "  $0 /path/to/images sfm --method hloc process --mask rembg train --config neus-grid-short export --resolution 2048"
  exit 0
}

# Check if no arguments are provided
if [ $# -eq 0 ]; then
  show_help
fi

# Check if user wants help early
for arg in "$@"; do
  if [ "$arg" == "--help" ]; then
    show_help
  fi
done

input_path="$1"
if [ -f "$input_path" ] || [ -d "$input_path" ]; then
  input_dir=$(dirname "$input_path")
else
  echo "Input path does not exist: $input_path"
  exit 1
fi
shift

global_args=()
video_args=()
sfm_args=()
process_args=()
train_args=()
export_args=()

show=false
verbose=false
overwrite=false
current_context=global
sfm_method=""
sfm_undistort=false
mask=none
mask_prompts=()
model=neus-facto
pbr=auto
normal_prior=""
name=$(basename "$input_dir")
config=""
config_source=""

video_skip=false
sfm_skip=false
process_skip=false
train_skip=false
export_skip=false
video_overwrite=false
sfm_overwrite=false
process_overwrite=false
train_overwrite=false
export_overwrite=false
train_resume=false
train_resume_step=""

while [ $# -gt 0 ]; do
  case "$1" in
    --show)
      show=true
      shift
      ;;
    --verbose)
      verbose=true
      export VERBOSE=true
      shift
      ;;
    --mail)
      mail_addr="$2"
      shift 2
      ;;
    --help)
      show_help
      ;;
    video)
      current_context="video"
      shift
      ;;
    sfm)
      current_context="sfm"
      shift
      ;;
    process)
      current_context="process"
      shift
      ;;
    train)
      current_context="train"
      shift
      ;;
    export)
      current_context="export"
      shift
      ;;
    --method)
      if [ "$current_context" = "sfm" ]; then
        sfm_method="$2"
        shift 2
      elif [ "$current_context" = "export" ]; then
        export_args+=("$1" "$2")
        shift 2
      else
        echo "Error: --method can only be used with the sfm or export context"
        exit 1
      fi
      ;;
    --undistort)
      if [ "$current_context" = "sfm" ]; then
        sfm_undistort=true
        shift
      else
        echo "Error: --undistort can only be used with the sfm context"
        exit 1
      fi
      ;;
    --mask)
      if [ "$current_context" = "process" ]; then
        if [ "$2" = rembg ] || [ "$2" = sam3 ] || [ "$2" = true ] || [ "$2" = none ]; then
          mask="$2"
          shift 2
        else
          echo "Error: Unsupported mask method '$2'. Supported: rembg, sam3, true, none"
          exit 1
        fi
      else
        echo "Error: --mask can only be used with the process context"
        exit 1
      fi
      ;;
    --mask-prompt)
      if [ "$current_context" = "process" ]; then
        mask_prompts+=("$2")
        shift 2
      else
        echo "Error: --mask-prompt can only be used with the process context"
        exit 1
      fi
      ;;
    --model)
      if [ "$current_context" = "train" ]; then
        model="$2"
        config="$2"
        config_source="train --model"
        shift 2
      else
        echo "Error: --model can only be used with the train context"
        exit 1
      fi
      ;;
    --name)
      if [ "$current_context" = "train" ]; then
        name="$2"
        shift 2
      else
        echo "Error: --name can only be used with the train context"
        exit 1
      fi
      ;;
    --config)
      if [ "$current_context" = "train" ]; then
        config="$2"
        config_source="train --config"
        shift 2
      else
        echo "Error: --config can only be used with the train context"
        exit 1
      fi
      ;;
    --pbr)
      if [ "$current_context" = "train" ]; then
        pbr=true
        shift
      else
        echo "Error: --pbr can only be used with the train context"
        exit 1
      fi
      ;;
    --no-pbr)
      if [ "$current_context" = "train" ]; then
        pbr=false
        shift
      else
        echo "Error: --no-pbr can only be used with the train context"
        exit 1
      fi
      ;;
    --normal-prior)
      if [ "$current_context" = "train" ]; then
        if [ "$2" = moge3 ] || [ "$2" = metric3d ] || [ "$2" = marigold ]; then
          normal_prior="$2"
          shift 2
        else
          echo "Error: Unsupported normal prior '$2'. Supported: moge3, metric3d, marigold"
          exit 1
        fi
      else
        echo "Error: --normal-prior can only be used with the train context"
        exit 1
      fi
      ;;
    --resume)
      if [ "$current_context" = "train" ]; then
        train_resume=true
        shift
      else
        echo "Error: --resume can only be used with the train context"
        exit 1
      fi
      ;;
    --resume-step)
      if [ "$current_context" = "train" ]; then
        if [[ $# -lt 2 || ! "$2" =~ ^[0-9]+$ ]]; then
          echo "Error: --resume-step requires a non-negative integer"
          exit 1
        fi
        train_resume=true
        train_resume_step="$2"
        shift 2
      else
        echo "Error: --resume-step can only be used with the train context"
        exit 1
      fi
      ;;
     --skip)
      case "$current_context" in
        video) video_skip=true ;;
        sfm) sfm_skip=true ;;
        process) process_skip=true ;;
        train) train_skip=true ;;
        export) export_skip=true ;;
      esac
      shift
      ;;
    --overwrite)
      case "$current_context" in
        video) video_overwrite=true ;;
        sfm) sfm_overwrite=true ;;
        process) process_overwrite=true ;;
        train) train_overwrite=true ;;
        export) export_overwrite=true ;;
        global) overwrite=true ;;
      esac
      shift
      ;;
    *)
      case "$current_context" in
        global) global_args+=("$1");;
        video) video_args+=("$1");;
        sfm) sfm_args+=("$1");;
        process) process_args+=("$1");;
        train) train_args+=("$1");;
        export) export_args+=("$1");;
      esac
      shift
      ;;
  esac
done

if [ "$train_resume" = true ]; then
  if [ "$train_skip" = true ]; then
    echo "[ERROR]: train --resume cannot be combined with train --skip" >&2
    exit 1
  fi
  if [ "$overwrite" = true ] || [ "$train_overwrite" = true ]; then
    echo "[ERROR]: train --resume cannot be combined with --overwrite" >&2
    exit 1
  fi
fi

if [ ${#mask_prompts[@]} -gt 0 ] && [ "$mask" != sam3 ]; then
  echo "[ERROR]: process --mask-prompt requires --mask sam3" >&2
  exit 1
fi

# --mask true feeds the user's own masked images in masks/ to data processing. Check for them
# before any stage deletes outputs, so a missing masks/ fails without side effects.
if [ "$mask" = true ] && [ "$process_skip" != true ] \
  && { ! [ -f "$input_dir/transforms.json" ] || [ "$overwrite" = true ] || [ "$process_overwrite" = true ]; } \
  && ! compgen -G "$input_dir/masks/*" >/dev/null; then
  echo "[ERROR]: process --mask true needs your masked images in $input_dir/masks" >&2
  exit 1
fi

# The PBR colour model is an SDFField option and its ray-traced occlusion a
# NeuS-facto one, so only the neus-facto family takes both.
if [ "$pbr" = true ] && [[ "$model" != neus-facto* ]]; then
  echo "[ERROR]: train --pbr requires a neus-facto model (neus-facto, neus-facto-angelo, neus-facto-bigmlp), not $model" >&2
  exit 1
fi

# The normal loss lives in the fork's surface models.
if [ -n "$normal_prior" ] && uses_nerfstudio_trainer "$model"; then
  echo "[ERROR]: train --normal-prior requires an SDF model, not $model" >&2
  exit 1
fi

# PBR is the default where it was tested: neus-facto models on masked data. There the 10k-step
# neus-facto-fast matched the 20k-step neus-facto-short in mesh accuracy at half the training
# time, so PBR runs default to neus-facto-fast.
case "$pbr" in
  true) pbr_source="train --pbr" ;;
  false) pbr_source="train --no-pbr" ;;
  auto)
    if [[ "$model" == neus-facto* ]] && [ "$mask" != none ]; then
      pbr=true
      pbr_source="default for neus-facto on masked data"
    else
      pbr=false
      pbr_source="default without a neus-facto model on masked data"
    fi
    ;;
esac
if [ -z "$config" ]; then
  if [ "$pbr" = true ]; then
    config=neus-facto-fast
    config_source="default with PBR"
  else
    config=neus-facto-short
    config_source="default without PBR"
  fi
fi

# Set up logging if --mail is specified
if [ -n "$mail_addr" ]; then
  logfile="$input_dir/run.log"
  exec > >(tee -a "$logfile") 2>&1
  verbose_echo "Logging to $logfile, will email $mail_addr on completion"
fi

if [ "$model" = splatfacto-w ]; then
  echo "[ERROR] splatfacto-w requires the plugin's splatfactow_dataparser and Phototourism/Nerf-W data layout." >&2
  echo "        mini-mesh produces Nerfstudio data; use --model splatfacto-w-light instead." >&2
  exit 1
fi

if [ -n "${MINI_MESH_COMMAND_DISPLAY:-}" ]; then
  echo "Command: $MINI_MESH_COMMAND_DISPLAY"
else
  echo "Command: $(shell_join "${original_command[@]}")"
fi
echo "Global args: ${global_args[*]}"
echo "============================="
echo "          1. VIDEO           "
echo "============================="

# Warn if video-related flags are set but input is not a video file
if ! [ -f "$input_path" ]; then
  stage_skip "Video" "input is not a video file"
  if [ "$video_overwrite" = true ]; then
    echo "[WARN]: --overwrite in video context ignored: input is not a video file"
  fi
  if [ ${#video_args[@]} -gt 0 ]; then
    echo "[WARN]: video arguments ignored: input is not a video file"
  fi
fi

if [ "$video_skip" = true ]; then
  stage_skip "Video" "by --skip"
elif [ -f "$input_path" ]; then
  if ! [ -d "$input_dir/images" ] || [ "$overwrite" = true ] || [ "$video_overwrite" = true ]; then
    stage_run "video"
    echo "Video args: ${video_args[*]}"
    if [ -d "$input_dir/images" ]; then
      verbose_echo "Removing: $input_dir/images $input_dir/images_orig $input_dir/images_distorted $input_dir/sparse_distorted $input_dir/masks_distorted"
      rm -rf "$input_dir/images" "$input_dir/images_orig" "$input_dir/images_distorted" "$input_dir/sparse_distorted" "$input_dir/masks_distorted"
    fi
    run_cmd "$script_dir"/ffmpeg.sh "$input_path" "${video_args[@]}"
  else
    output_skip "Video" "$input_dir/images"
  fi
fi

echo "============================="
echo "          2. SfM             "
echo "============================="

if [ "$sfm_skip" = true ]; then
  stage_skip "SfM" "by --skip"
else
  if ! [ -d "$input_dir/sparse" ] || [ "$overwrite" = true ] || [ "$sfm_overwrite" = true ]; then
    stage_run "SfM"
    if [ -d "$input_dir/images_distorted" ] && { [ "$overwrite" = true ] || [ "$sfm_overwrite" = true ]; }; then
      # The frames an earlier SfM undistorted, and everything made from them, go with its model.
      verbose_echo "Restoring: $input_dir/images from $input_dir/images_distorted"
      rm -rf "$input_dir/images" "$input_dir/images_orig" "$input_dir/sparse_distorted"
      mv "$input_dir/images_distorted" "$input_dir/images"
      if [ -d "$input_dir/masks_distorted" ]; then
        rm -rf "$input_dir/masks"
        mv "$input_dir/masks_distorted" "$input_dir/masks"
      fi
    fi
    apply_sfm_auto_defaults
    echo "SFM args: ${sfm_args[*]}"
    if [ -d "$input_dir/sparse" ] && { [ "$overwrite" = true ] || [ "$sfm_overwrite" = true ]; }; then
      verbose_echo "Removing: $input_dir/sparse $input_dir/database.db $input_dir/colmap $input_dir/hloc"
      rm -rf "$input_dir/sparse" "$input_dir/database.db" "$input_dir/colmap" "$input_dir/hloc"
    fi
    case "$sfm_method" in
      colmap|glomap)
        if [ "$sfm_method" = glomap ]; then
          sfm_args+=("--use_glomap")
        fi
        run_cmd "$script_dir"/sfm.sh "$input_dir/images" "${sfm_args[@]}"
        ;;
      hloc|vggsfm)
        run_cmd "$script_dir"/dl_sfm.sh "$input_dir/images" --method "$sfm_method" "${sfm_args[@]}"
        ;;
      *)
        echo "Unsupported SfM method: $sfm_method. Supported methods: colmap, glomap, hloc, vggsfm"
        exit 1
        ;;
    esac
    # Pinhole frames give every later step one camera model: masks, the object bound, crops,
    # transforms.json, training rays and the texture bake.
    if [ "$sfm_undistort" = true ]; then
      run_cmd "$script_dir"/undistort.sh "$input_dir"
    fi
  else
    output_skip "SfM" "$input_dir/sparse"
  fi
fi

if [ "$show" = true ]; then
  colmap gui --import_path "$input_dir/sparse" \
             --database_path "$input_dir/database.db" \
             --image_path "$input_dir/images"
fi

echo "============================="
echo "     3. DATA PROCESSING      "
echo "============================="

if [ "$process_skip" = true ]; then
  stage_skip "Data processing" "by --skip"
else
  if ! [ -f "$input_dir/transforms.json" ] || [ "$overwrite" = true ] || [ "$process_overwrite" = true ]; then
    stage_run "data processing"
    if [[ ${#process_args[@]} -gt 0 ]]; then
      echo "Process args: ${process_args[*]}"
    fi
    if [ "$process_overwrite" = true ]; then
      # train --normal-prior's maps belong to the frames processing replaces.
      stale_dirs=("$input_dir/images_2" "$input_dir/images_4" "$input_dir/images_8" "$input_dir"/normals-*)
      # Only masks the pipeline regenerates are stale; masks/ may hold the user's own masks.
      if [ "$mask" = rembg ] || [ "$mask" = sam3 ]; then
        stale_dirs+=("$input_dir/masks")
      fi
      verbose_echo "Removing: ${stale_dirs[*]}"
      rm -rf "${stale_dirs[@]}"
      verbose_echo "Removing: $input_dir/transforms.json $input_dir/sparse_pc.ply"
      rm -f "$input_dir/transforms.json" "$input_dir/sparse_pc.ply"
      if [ -d "$input_dir/images_orig" ]; then
        verbose_echo "Removing: $input_dir/images (will be restored from images_orig)"
        rm -rf "$input_dir/images"
      fi
    fi
    if [ -d "$input_dir/images" ] && ! [ -d "$input_dir/images_orig" ]; then
      mv "$input_dir/images" "$input_dir/images_orig"
    fi

    process_data="$input_dir/images_orig"
    if [ "$mask" != none ]; then
      echo "Masking images using $mask"
      if [ "$mask" = rembg ]; then
        run_cmd rembg p "$input_dir/images_orig" "$input_dir/masks"
      elif [ "$mask" = sam3 ]; then
        sam3_args=()
        if [ ${#mask_prompts[@]} -gt 0 ]; then
          sam3_args+=(--prompt "${mask_prompts[@]}")
        fi
        run_cmd python "$script_dir/sam3_masks.py" "$input_dir/images_orig" "$input_dir/masks" \
          "${sam3_args[@]}"
      elif [ "$mask" != true ]; then
        echo "[ERROR]: Unsupported mask method '$mask'"
        exit 1
      fi
      process_data="$input_dir/masks"
    fi

    run_cmd sdf-process-data images \
      --data "$process_data" \
      --output_dir "$input_dir" \
      --skip-colmap \
      --colmap-model-path "$input_dir/sparse" \
      "${process_args[@]}"

    if ! [ -f "$input_dir/transforms.json" ]; then
      echo "[ERROR]: transforms.json not generated"
      exit 1
    fi
    if [ "$mask" != none ]; then
      # Masked images carry the object in alpha; the sdfstudio fork's dataparser reads this key
      # to load alpha as the foreground-mask label (older fork versions ignore it).
      run_cmd python3 - "$input_dir/transforms.json" <<'EOF'
import json
import sys

path = sys.argv[1]
with open(path, encoding="utf-8") as f:
    meta = json.load(f)
meta["fg_mask_from_alpha"] = True
with open(path, "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=4)
EOF
      # The object's bound from its mask hull; the fork's dataparser centres and scales the object by it.
      run_cmd python3 "$script_dir/object_bound.py" "$input_dir/transforms.json"
    fi
    # One HTML file with the poses, SfM points, masks and their hull, to check before training.
    if ! run_cmd python3 "$script_dir/prep_viewer.py" "$input_dir/transforms.json"; then
      echo "[WARN]: data preview failed; processing goes on without it"
    fi
  else
    output_skip "Data processing" "$input_dir/transforms.json"
  fi
fi

echo "============================="
echo "          4. TRAIN           "
echo "============================="

exp_model=$(experiment_model_dir_name "$model")
exp_path="$input_dir/train/$name/$exp_model/run"
if [ "$train_skip" = true ]; then
  stage_skip "Train" "by --skip"
else
  train_cut_off=false
  if [ -f "$exp_path/config.yml" ] && ! train_finished "$exp_path" "$(training_checkpoint_dir "$model" "$exp_path")"; then
    train_cut_off=true
  fi
  if ! [ -f "$exp_path/config.yml" ] || [ "$train_cut_off" = true ] || [ "$overwrite" = true ] || [ "$train_overwrite" = true ] || [ "$train_resume" = true ]; then
    stage_run "train"
    if [ "$train_cut_off" = true ] && [ "$train_resume" != true ]; then
      echo "[WARN]: Training in $exp_path stopped before its last step; training again (train --resume continues from its last checkpoint instead)"
    fi
    if [ "$train_resume" = true ]; then
      resume_checkpoint_dir="$(training_checkpoint_dir "$model" "$exp_path")"
      require_resume_checkpoints "$resume_checkpoint_dir" "$train_resume_step"
      echo "[INFO]: Resuming train stage from $resume_checkpoint_dir"
      append_resume_args train_args "$model" "$resume_checkpoint_dir" "$train_resume_step"
    fi
    if [[ ${#train_args[@]} -gt 0 ]]; then
      echo "Train args: ${train_args[*]}"
    fi
    if [ -d "$exp_path" ] && { [ "$overwrite" = true ] || [ "$train_overwrite" = true ]; }; then
      verbose_echo "Removing: $exp_path"
      rm -rf "$exp_path"
    fi
    # SDF models keep their background model and mixed precision on masked data:
    # the mask loss acts on the object's opacity alone (sdfstudio v0.11.0).
    if [ "$mask" != none ] && [[ "$model" == *nerf* || "$model" == *splat* || "$model" == *ngp* ]]; then
      train_args+=("--pipeline.model.background-color" "random")
    fi
    if [ "$pbr" = true ]; then
      colour_model=PBR
      train_args+=("--pipeline.model.sdf-field.color-model" "pbr")
      # Occlusion comes with PBR unless the train args set it: a flag appended here would override theirs.
      [[ " ${train_args[*]}" == *" --pipeline.model.pbr-occlusion"[\ =]* ]] ||
        train_args+=("--pipeline.model.pbr-occlusion" "True")
    else
      colour_model=radiance
    fi
    if [ -n "$normal_prior" ]; then
      compute_normal_priors "$input_dir" "$normal_prior"
      # Flags appended here would override the train args' own, so theirs stay.
      [[ " ${train_args[*]}" == *" --pipeline.model.mono-normal-loss-mult"[\ =]* ]] ||
        train_args+=("--pipeline.model.mono-normal-loss-mult" "$(normal_prior_weight "$normal_prior")")
      [[ " ${train_args[*]}" == *" --pipeline.model.mono-normal-decay-end"[\ =]* ]] ||
        train_args+=("--pipeline.model.mono-normal-decay-end" "5000")
      echo "[INFO]: Normal prior $normal_prior; train args set its weight and decay with --pipeline.model.mono-normal-loss-mult and --pipeline.model.mono-normal-decay-end"
    fi
    echo "[INFO]: Colour model $colour_model ($pbr_source), config $config ($config_source); train --pbr/--no-pbr and --config override these"
    run_cmd "$script_dir"/train.sh "$model" "$name" "$input_dir" "$config" \
      "${train_args[@]}" --timestamp run
  else
    output_skip "Train" "$exp_path/config.yml"
  fi
fi

echo "============================="
echo "         5. EXPORT           "
echo "============================="

if [ "$export_skip" = true ]; then
  stage_skip "Export" "by --skip"
else
  stage_run "export"
  export_cmd_args=("${export_args[@]}")
  has_export_data=false
  for export_arg in "${export_cmd_args[@]}"; do
    if [ "$export_arg" = "--data" ]; then
      has_export_data=true
      break
    fi
  done
  if [ "$has_export_data" != true ]; then
    export_cmd_args+=("--data" "$input_dir")
  fi
  if [ "$overwrite" = true ] || [ "$export_overwrite" = true ]; then
    export_cmd_args+=("--overwrite")
  fi
  run_cmd "$script_dir"/export.sh "$exp_path" "${export_cmd_args[@]}"
fi
