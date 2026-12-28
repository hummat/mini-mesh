#!/usr/bin/env bash
set -e

NUM_THREADS=$(nproc --all)
export NUM_THREADS OPENBLAS_NUM_THREADS="$NUM_THREADS" MKL_NUM_THREADS="$NUM_THREADS" \
       OMP_NUM_THREADS="$NUM_THREADS" TBB_NUM_THREADS="$NUM_THREADS"

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=scripts/env.sh
source "$script_dir/env.sh"
# shellcheck source=scripts/preset.sh
source "$script_dir/preset.sh"
# shellcheck source=scripts/events.sh
source "$script_dir/events.sh"
# shellcheck source=scripts/colmap_model.sh
source "$script_dir/colmap_model.sh"

if [ "${1:-}" = --list-presets ]; then
  shift
  exec python3 "$script_dir/presets.py" "$@"
fi

input_dir=""
name="unknown"
mail_addr=""
logfile=""
original_command=("$0" "$@")
pipeline_stage=""  # the stage whose banner came last: video, sfm, process, train, export
stage_state=""     # its last reported state
exp_path=""        # the training's run directory, once the train stage has it
trained=false      # whether this run trained it to the end
exported=false     # whether its export went through

# Where the model of the export is.
print_result() {
  local file
  # Exports from before the training went on are not its result.
  if [ -f "$exp_path/export_step" ] && [ "$(<"$exp_path/export_step")" != "$(run_record made-from "$exp_path")" ]; then
    echo "[INFO]: $exp_path holds no export of the latest training; run.sh with the export stage makes it"
    return
  fi
  [ ! -f "$exp_path/final_mesh.txt" ] || file="$exp_path/$(<"$exp_path/final_mesh.txt")"
  for file in "${file:-}" "$exp_path"/{splat.clean.ply,splat.ply,poisson_mesh.ply,tsdf_mesh.ply,mesh.ply,point_cloud.ply,camera_path.mp4}; do
    # A cleaned splat from before the last export is not this one's.
    if [ -f "$file" ] && ! { [[ "$file" == *.clean.ply ]] && [ "$file" -ot "$exp_path/splat.ply" ]; }; then
      echo "Model: $file"
      return
    fi
  done
}

finish_script() {
  local exit_code=$?
  local status; status=$([ "$exit_code" -eq 0 ] && echo "SUCCESS" || echo "FAILED")
  settle_previous_run
  # Names taken for this run that nothing was made under are the user's again.
  [ ! -f "${input_dir:-}/mini_mesh_made.txt" ] || run_record prune "$input_dir"
  local soft="" warning
  # Warnings that the log would bury go to the app as notices, which it shows on the finished result.
  # Also for a run that only exports again: the result still comes from that training.
  if [ "${model:-}" = neus-grid ] && [ -f "$exp_path/config.yml" ] \
    && { [ "$trained" = true ] || [ "$exit_code" -eq 0 ]; }; then
    soft=$(python3 "$script_dir/soft_surface.py" "$exp_path" "$input_dir/transforms.json") || true
  fi
  # The camera check's warnings stay with the dataset until it is processed again.
  if [ "$exit_code" -eq 0 ] && [ -f "${input_dir:-}/camera_check.json" ]; then
    while IFS= read -r warning; do
      [ -z "$warning" ] || emit notice "text=$warning"
    done < <(python3 -c 'import json, sys
print(*json.load(open(sys.argv[1])).get("notices", []), sep="\n")' "$input_dir/camera_check.json")
  fi
  if [ "$exit_code" -ne 0 ] && ! [ -e "${MINI_MESH_ATTEMPT_DIR:-}/stop" ]; then
    local reason="Ended with exit code $exit_code. The log shows why."
    if [ "$stage_state" = running ]; then
      stage_event failed "$reason"
    else
      emit stage stage:=null state=failed "reason=$reason"
    fi
  fi
  emit exit "code:=$exit_code"
  echo "============================="
  echo "          FINISHED           "
  echo "          $status (exit $exit_code)"
  echo "============================="
  echo "Job '$name': $status"
  if [ "$exit_code" -eq 0 ] && [ "$exported" = true ]; then
    print_result
  fi
  # Last, so it is the line a reader ends on.
  [ -z "$soft" ] || echo "$soft"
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
if [ -n "${MINI_MESH_ATTEMPT_DIR:-}" ]; then
  # Without this the EXIT trap of a terminated shell sees the last command's status, often 0.
  trap 'exit 143' TERM
fi

# train --overwrite keeps the old run aside as <run>.previous until the new one has written its config.yml, which
# both trainers do once they have accepted their options. Until then the old run goes back to its place, also on
# the next run after one that was killed.
settle_previous_run() {
  [ -n "$exp_path" ] || return 0
  if [ -f "$exp_path.previous/config.yml" ]; then
    # Replaced once the new training ran to its end or has a checkpoint of its own.
    if [ "$trained" = true ] || { [ -f "$exp_path/config.yml" ] \
      && [ -n "$(last_checkpoint_step "$(training_checkpoint_dir "$model" "$exp_path")")" ]; }; then
      rm -rf "$exp_path.previous"
    else
      rm -rf "$exp_path"
      mv "$exp_path.previous" "$exp_path"
      echo "[INFO]: No new training started; the earlier one stays in $exp_path"
    fi
  fi
  settle_previous_checkpoints
}

# A training that starts over in the folder of a cut-off one would replace its checkpoints, so they wait in
# previous_training, with the config they belong to, until the new one has saved a checkpoint of its own.
set_aside_checkpoints() {
  local checkpoint_dir="$1" kept="$exp_path/previous_training" file
  [ -n "$(last_checkpoint_step "$checkpoint_dir")" ] || return 0
  mkdir "$kept"
  for file in config.yml dataparser_transforms.json mini_mesh_run.json; do
    [ ! -f "$exp_path/$file" ] || cp -p "$exp_path/$file" "$kept/"
  done
  # Last: the checkpoints in previous_training are what marks it as complete.
  mv "$checkpoint_dir" "$kept/"
}

settle_previous_checkpoints() {
  local kept="$exp_path/previous_training" checkpoint_dir file
  [ -d "$kept" ] || return 0
  checkpoint_dir=$(training_checkpoint_dir "$model" "$exp_path")
  if [ -d "$kept/${checkpoint_dir##*/}" ] && [ "$trained" != true ] \
    && [ -z "$(last_checkpoint_step "$checkpoint_dir")" ]; then
    for file in config.yml dataparser_transforms.json mini_mesh_run.json; do
      [ ! -f "$kept/$file" ] || mv "$kept/$file" "$exp_path/"
    done
    rm -rf "$checkpoint_dir"
    mv "$kept/${checkpoint_dir##*/}" "$exp_path/"
    echo "[INFO]: No new checkpoint was saved; the earlier ones stay in $checkpoint_dir"
  fi
  rm -rf "$kept"
}

run_record() {
  python3 "$script_dir/run_record.py" "$@"
}

# SfM ran to its end: it writes these last. A folder without them is what an interrupted run left.
sfm_finished() {
  local model_dir="$input_dir/sparse"
  valid_colmap_model "$model_dir" \
    || { [ -f "$model_dir/cameras.txt" ] && [ -f "$model_dir/images.txt" ] && [ -f "$model_dir/points3D.txt" ]; }
}

# masks/.mini-mesh marks masks the pipeline made: the method, then "done" once they are all there.
# A mask changed after that is the user's.
pipeline_masks() {
  local marker="$input_dir/masks/.mini-mesh"
  [ -f "$marker" ] || return 1
  ! grep -qx "done" "$marker" || [ -z "$(find "$input_dir/masks" -type f -newer "$marker")" ]
}

# The last step with a complete checkpoint: a stop during a save leaves one that cannot be read.
last_checkpoint_step() {
  run_record steps "$1" | tail -n 1
}

# folder_photos DIR: the photos at the top of DIR, NUL separated; camera_check.jpg is the pipeline's.
folder_photos() {
  find "$1" -maxdepth 1 -type f \
    \( -iname "*.jpg" -o -iname "*.jpeg" -o -iname "*.png" -o -iname "*.tif" -o -iname "*.tiff" \
    -o -iname "*.bmp" -o -iname "*.webp" \) ! -name camera_check.jpg -print0
}

# A folder of photos under any other name than images is a project of its own: its photos are
# linked (or copied, across file systems) into images/, and the user's files stay as they are.
# .mini-mesh-photos marks such a project.
link_photos() {
  local photo target
  rm -rf "$input_dir/images" "$input_dir/images_orig" "$input_dir/images_distorted"
  mkdir "$input_dir/images"
  while IFS= read -r -d '' photo; do
    target="$input_dir/images/${photo##*/}"
    ln "$photo" "$target" 2>/dev/null || cp -p "$photo" "$target"
  done < <(folder_photos "$input_dir")
  touch "$input_dir/.mini-mesh-photos"
}

# stage_event STATE [REASON]: tell the app about the current stage, once per state.
stage_event() {
  if [ "$stage_state" != "$1" ]; then
    stage_state="$1"
    emit stage "stage=$pipeline_stage" "state=$1" ${2:+"reason=$2"}
  fi
}

enter_stage() {
  pipeline_stage="$1"
  stage_state=""
}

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
  stage_event running
}

stage_skip() {
  if [[ "$2" == by\ * ]]; then
    echo "[INFO]: $1 stage skipped $2"
    stage_event skipped
  else
    echo "[INFO]: $1 stage skipped: $2"
    stage_event skipped "$2"
  fi
}

output_skip() {
  echo "[INFO]: $1 output $2 already exists; skipping (use --overwrite to rerun)"
  stage_event skipped "$(basename "$2") already exists"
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
    if (( image_count <= 150 )) || sfm_args_have_option "--pair-prior"; then
      sfm_method=colmap
    else
      sfm_method=glomap
    fi
  fi

  if ! sfm_args_have_option "--matcher"; then
    if (( image_count > 500 )) && [ -f "$input_path" ] && ! sfm_args_have_option "--pair-prior"; then
      sfm_args+=("--matcher" "sequential")
    else
      sfm_args+=("--matcher" "exhaustive")
    fi
  fi
}

show_cmd() {
  if [ "$verbose" = true ]; then
    echo "[CMD]: $*"
  fi
}

# Run a command, logging it first if verbose mode is enabled
run_cmd() {
  show_cmd "$@"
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
  last=$(last_checkpoint_step "$checkpoint_dir")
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
  if [ -z "$(last_checkpoint_step "$checkpoint_dir")" ]; then
    echo "[ERROR]: No checkpoint files found for --resume in $checkpoint_dir" >&2
    exit 1
  fi
}

# keep_checkpoint_options CONFIG_YML: a resumed run keeps the options that decide what its checkpoint
# holds as the run was started with them, whatever the preset (CONFIG) says now; the user's own train
# args win. Read before the trainer starts: it writes the new config.yml over this one, then loads.
keep_checkpoint_options() {
  local option kept=()
  if uses_nerfstudio_trainer "$model"; then
    for option in use-calibration-warp use-ppisp; do
      if grep -Eq "^ *${option//-/_}: true$" "$1"; then
        kept+=("--pipeline.model.$option" True)
      elif [[ " ${CONFIG[*]} " == *" --pipeline.model.$option True "* ]]; then
        kept+=("--pipeline.model.$option" False)
      fi
    done
    train_args=("${kept[@]}" "${train_args[@]}")
  elif grep -Eq '^ *use_ppisp: true$' "$1" && [ "$fixed_light" != true ] \
    && [[ " ${train_args[*]}" != *" --pipeline.model.use-ppisp"[\ =]* ]]; then
    echo "[INFO]: This run was started with train --fixed-light; resuming with it"
    train_args+=("--fixed-light")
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

# Whether this run trains on the transforms.json of an earlier one.
reuses_dataset() {
  [ -f "$input_dir/transforms.json" ] && [ "$process_runs" != true ]
}

# Masked data: the masks of the transforms.json this run reuses, else those its process stage makes
# (process --mask).
data_is_masked() {
  if reuses_dataset; then
    grep -Eq '"fg_mask_from_alpha": *true' "$input_dir/transforms.json"
  else
    [ "$mask_given" = true ] && [ "$mask" != none ]
  fi
}

# The RAM a new process can still take, in MiB: what the machine has available, or less under the
# memory limit of a container.
free_ram_mib() {
  local available limit used
  available=$(awk '/^MemAvailable:/ { print int($2 / 1024) }' /proc/meminfo)
  if limit=$(cat /sys/fs/cgroup/memory.max 2>/dev/null) && [[ "$limit" =~ ^[0-9]+$ ]]; then
    used=$(awk '/^anon / { print $2 }' /sys/fs/cgroup/memory.stat)
    limit=$(((limit - used) / 1048576))
    ((limit < available)) && available=$limit
  fi
  echo "$available"
}

# The command behind process --mask rembg. BiRefNet's general model takes about 7.6 GB of GPU memory and
# the lite one 6.6 GB, and rembg only prints a failed allocation and goes on. On the CPU they take 11 to
# 14 GB of RAM, which gets a 16 GB machine's session killed, so without room on the card the older u2net
# runs there instead.
rembg_command() {
  local free="" gpu=() ram
  # An empty CUDA_VISIBLE_DEVICES hides every card.
  if [ "${CUDA_VISIBLE_DEVICES-unset}" != "" ]; then
    [ -n "${CUDA_VISIBLE_DEVICES:-}" ] && gpu=(-i "${CUDA_VISIBLE_DEVICES%%,*}")
    free=$(nvidia-smi "${gpu[@]}" --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null) || free=""
    free=${free%%$'\n'*}
  fi
  [[ "$free" =~ ^[0-9]+$ ]] || free=0
  if ((free >= 8000)); then
    rembg_cmd=(rembg p -m birefnet-general "$1" "$2")
  elif ((free >= 7000)); then
    echo "[WARN]: $free MiB of GPU memory free: masking with the smaller birefnet-general-lite; free" \
      "8000 MiB for the better birefnet-general" >&2
    rembg_cmd=(rembg p -m birefnet-general-lite "$1" "$2")
  else
    ram=$(free_ram_mib)
    if ((ram < 2000)); then
      echo "[ERROR]: Masking needs 7000 MiB of free GPU memory, or 2000 MiB of free RAM on the CPU:" \
        "$free MiB and $ram MiB are free" >&2
      exit 1
    fi
    echo "[WARN]: $free MiB of GPU memory free, BiRefNet needs 7000: masking with u2net on the CPU instead." \
      "Its masks are clearly worse (it often drops a figure's base); check them, or free the card" >&2
    rembg_cmd=(env CUDA_VISIBLE_DEVICES= rembg p -m u2net "$1" "$2")
  fi
}

# rembg's masked photos are black off the object. Put the photo back under their alpha, as SAM 3 writes
# them: presets that train on the photo's background need its colours there. On a clipped white
# backdrop, the mask is also put right (white_backdrop.py).
restore_photo_under_masks() {
  run_cmd python3 - "$1" "$2" "$script_dir" <<'EOF'
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, sys.argv[3])
from white_backdrop import repaired

frames, masks = Path(sys.argv[1]), Path(sys.argv[2])
photos = {p.stem: p for p in frames.iterdir() if p.is_file()}
images = {".bmp", ".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"}
missing = sorted(
    p.name for stem, p in photos.items()
    if p.suffix.lower() in images and not (masks / f"{stem}.png").is_file()
)
if missing:
    sys.exit(f"[ERROR]: rembg made no mask for {len(missing)} photos ({missing[0]} first); see its messages above")
changed = []
for mask_path in sorted(masks.glob("*.png")):
    with Image.open(mask_path) as masked, Image.open(photos[mask_path.stem]) as photo:
        image = photo.convert("RGB")
        alpha = masked.getchannel("A")
    mask = repaired(image, alpha)
    if mask is not None:
        alpha = Image.fromarray(mask.astype("uint8") * 255)
        changed.append(mask_path.name)
    image.putalpha(alpha)
    image.save(mask_path)
if changed:
    print(f"[INFO]: White backdrop: put {len(changed)} masks right at the object's edge or base")
EOF
}

# train --normal-prior: each model's weight, measured with the decay to 0 by step 5000 of 10k- and
# 20k-step runs (docs/recon_and_generation.md, item 5). MoGe-3 and Metric3D confidences average
# 0.78 of Marigold's.
normal_prior_weight() {
  case "$1" in
    marigold) echo 0.05 ;;
    *) echo 0.064 ;;
  esac
}

# Path of a script in the installed sdfstudio fork, which has scripts/ next to sdfstudio/, in
# site-packages as in a checkout.
fork_script() {
  python3 -c 'import pathlib, sys, sdfstudio
print(pathlib.Path(sdfstudio.__file__).parents[1] / "scripts" / sys.argv[1])' "$1"
}

# Normal priors for the processed frames from the sdfstudio fork's scripts/datasets/mono_priors.py,
# which skips frames that have one and sets normal_path in transforms.json. The full image runs it
# in its priors venv (MONO_PRIORS_PYTHON); a local install lets uv build the script's environment.
compute_normal_priors() {
  local data="$1" prior="$2" prior_script
  if ! grep -Eq '"fg_mask_from_alpha": *true' "$data/transforms.json"; then
    echo "[ERROR]: train --normal-prior needs masked data (process --mask rembg, sam3 or true)" >&2
    exit 1
  fi
  python3 "$script_dir/licences.py" "$prior"
  prior_script=$(fork_script datasets/mono_priors.py) || exit 1
  if [ ! -f "$prior_script" ]; then
    echo "[ERROR]: train --normal-prior needs the sdfstudio fork at v0.12.0 or later, with" \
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

# train --dense-points: stop before the first stage if the run cannot compute or use the points.
require_dense_points() {
  local points_script
  if uses_nerfstudio_trainer "$model"; then
    echo "[ERROR]: train --dense-points requires an SDF model, not $model" >&2
    exit 1
  fi
  if ! data_is_masked; then
    echo "[ERROR]: train --dense-points needs masked data (process --mask rembg, sam3 or true)" >&2
    exit 1
  fi
  points_script=$(fork_script datasets/dense_points.py) || exit 1
  if [ ! -f "$points_script" ]; then
    echo "[ERROR]: train --dense-points needs the sdfstudio fork at v0.13.0 or later, with" \
      "scripts/datasets/dense_points.py; in Docker, MINI_MESH_SDFSTUDIO_SRC can mount such a checkout" >&2
    exit 1
  fi
  if [ -n "${ROMAV2_ROOT:-}" ] && [ ! -d "$ROMAV2_ROOT/src/romav2" ]; then
    echo "[ERROR]: train --dense-points needs RoMa v2 in $ROMAV2_ROOT, which only the full image has" >&2
    exit 1
  fi
}

# The train split fraction train.sh passes to the dataparser: the last of its defaults, the
# preset's and the train args'. Held-out frames must not contribute points.
train_split_fraction() {
  local DATA_DEFAULTS=() fraction="" previous="" arg
  # shellcheck source=config/defaults.sh
  source "$preset_dir/defaults.sh"
  for arg in "${DATA_DEFAULTS[@]}" "${CONFIG[@]}" "${train_args[@]}"; do
    [ "$previous" != --train-split-fraction ] || fraction="$arg"
    previous="$arg"
  done
  echo "$fraction"
}

# 3D points on the object from dense matches between the training frames, by the sdfstudio fork's
# scripts/datasets/dense_points.py, which sets sfm_sparse_points_view in transforms.json and keeps
# points whose inputs are unchanged. The full image has RoMa's source in ROMAV2_ROOT; a local
# install lets uv build the script's environment.
compute_dense_points() {
  local data="$1" points_script split
  points_script=$(fork_script datasets/dense_points.py) || exit 1
  split=$(train_split_fraction)
  if [ -n "${ROMAV2_ROOT:-}" ]; then
    PYTHONPATH="$ROMAV2_ROOT/src${PYTHONPATH:+:$PYTHONPATH}" \
      run_cmd python3 "$points_script" "$data" --train-split-fraction "$split"
  else
    run_cmd uv run --script "$points_script" "$data" --train-split-fraction "$split"
  fi
}

# show_help [STEP]: all of the help, or the part of one of the five steps. Help is no job: no banner.
function show_help {
  trap - EXIT
  if [ -n "${1:-}" ]; then
    echo "Usage: $0 <input_path> $1 [args...]"
    echo "--overwrite redoes this step although its result is there; --skip leaves it out."
    echo
    help_text | awk -v step="$1" '/^$/ || /^  [a-z]+ \[/ || /^Examples:/ { on = ($1 == step) } on'
  else
    help_text
  fi
  exit 0
}

function help_text {
  echo "Usage: $0 <input_path> [options] [contexts] [args...]"
  echo
  echo "<input_path> is a video file, whose results go next to it, or a folder of photos, which holds"
  echo "the results itself (a folder named images: the folder around it does)."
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
  echo "  --overwrite     Make everything again that this run makes"
  echo "  --mail <addr>   Send notification email on completion"
  echo "  --help          Show this help message and exit"
  echo "  --list-presets [--json]"
  echo "                  List the presets with their evidence (as JSON: with the overrides each allows)"
  echo
  echo "Contexts (each takes --overwrite, to make its result again, and --skip, to leave it out):"
  echo "  video [...args]    Additional arguments for ffmpeg.sh. Call ffmpeg.sh --help for details."
  echo "                       --fps <float>                          Frames per second of video"
  echo "                       --frames <int>                         About this many frames over the whole video"
  echo "                       --max-frames <int>                     Keep --fps unless it gives more frames"
  echo "                       --uniform                              One frame per fixed time step. Default: the"
  echo "                                                              sharpest frame of each 1/fps window, clearly"
  echo "                                                              blurred ones dropped while 32 remain"
  echo "  sfm [...args]      Additional arguments for sfm.sh. Call sfm.sh --help for details."
  echo "                       --method <str>                         SfM method: colmap, glomap, hloc, vggsfm"
  echo "                                                              (vggsfm, and hloc as configured: non-commercial)"
  echo "                     default auto: <=150 colmap exhaustive, >150 glomap exhaustive"
  echo "                                   video inputs with >500 frames use glomap sequential"
  echo "                       --fallback <str>                       Long focal lengths and a turntable fit: auto (when"
  echo "                                                              under half of the photos get a pose, or a studio"
  echo "                                                              turntable set gets wrong ones; default), always,"
  echo "                                                              none (colmap and glomap; see sfm.sh --help)"
  echo "                       --pair-prior mapanything               Repair a folded orbit around an object that repeats"
  echo "                                                              around its axis (colmap only, extra GPU memory; see"
  echo "                                                              sfm.sh --help)"
  echo "                       --undistort                            Turn the frames, your masks/ and the model into"
  echo "                                                              PINHOLE ones after SfM (undistort.sh); by default"
  echo "                                                              training rays carry the lens distortion."
  echo "                                                              Recommended for phone video"
  echo "  process [...args]  Additional arguments for sdf-process-data:"
  echo "                       --mask <str>                           Mask background: rembg (no login), sam3 (by name,"
  echo "                                                              gated weights), true (your own in masks/), none"
  echo "                                                              (default: none; miniature: rembg)"
  echo "                       --mask-prompt <str>                    Object for --mask sam3 to keep; repeat to add parts it"
  echo "                                                              holds. Needed, except with the miniature preset"
  echo "                                                              (default there: 'figurine with base', 'weapon')"
  echo "                       --mask-repair <auto|off>               With --mask rembg: give masks back a thin part that"
  echo "                                                              a few photos lost (default: auto)"
  echo "                       --camera-repair <auto|off>             With masks: leave out photos whose outlines do not fit the"
  echo "                                                              others, at most a third (default: auto)"
  echo "                       --min-match-ratio <float>              Fraction of photos that must get a camera pose,"
  echo "                                                              0 to 1 (default: 0.5)"
  echo "                       --crop-factor <top bot left rgt>       Crop ratio for images, or auto: cut each frame to a window"
  echo "                                                              around its mask, all the size of the largest mask"
  echo "                                                              box plus 10% a side (RGBA images)"
  echo "  train [...args]    Additional arguments for train.sh:"
  echo "                       --preset <name|path>                   Preset by use case, or a preset file path containing"
  echo "                                                              '/' (default: $default_masked_preset on masked data,"
  echo "                                                              $default_unmasked_preset without masks):"
  local preset_name
  for preset_name in $(preset_names); do
    (load_preset "$preset_dir/$preset_name.sh" &&
      printf '                                                                %-12s %s\n' "$preset_name" "$PURPOSE")
  done
  echo "                       --steps <int>                          Training steps; the preset's schedule ends scale with them"
  echo "                       --model <str>                          Train this method with its own settings instead of a preset"
  echo "                       --name <str>                           Experiment name (default: input directory name)"
  echo "                       --live-train-share <float>             Runs started from the app: share of GPU time kept for training"
  echo "                       --live-snapshots <str>                 Runs started from the app: coarse meshes (off, on-demand, periodic)"
  echo "                       --live-snapshot-every <int>            Steps between periodic snapshots"
  echo "                       --fixed-light                          Surface presets: learn each photo's exposure and white"
  echo "                                                              balance instead of a light per photo; for photos from a"
  echo "                                                              camera walked round the object in room light or daylight,"
  echo "                                                              not for a turntable, flash, torch or a light that moved"
  echo "                       --normal-prior <str>                   Monocular normal prior: moge3, metric3d, marigold"
  echo "                                                              (moge3: non-commercial; metric3d: weights without a"
  echo "                                                              licence)"
  echo "                                                              (SDF models on masked data; computes the priors for"
  echo "                                                              the processed frames and trains with the measured"
  echo "                                                              weight, decayed to 0 by step 5000 or halfway)"
  echo "                       --dense-points <str>                   3D points from dense image matches: roma"
  echo "                                                              (SDF models on masked data; matches the training"
  echo "                                                              frames and pulls the surface to the points with"
  echo "                                                              weight 0.1; needs the sdfstudio fork at v0.13.0"
  echo "                                                              or later)"
  echo "                       --pipeline.model.hull-init <bool>      Start the surface from the masks' visual hull instead"
  echo "                                                              of a sphere (object presets: on for at most 20"
  echo "                                                              photos, or all photos one low ring;"
  echo "                                                              needs the sdfstudio fork at v0.13.0 or later)."
  echo "                                                              Unset, a neus-grid run still fog at step 2000"
  echo "                                                              starts once again from the hull (needs a fork"
  echo "                                                              with stop-on-fog)"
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
  echo "                       --target-num-faces <int>                   Reduce the mesh to this many triangles (default for SDF models:"
  echo "                                                                  0, keep all; for NeRF exports: 50000)"
  echo "                       --retopo <off|instant>                     SDF only: rebuild the mesh from quads (Instant Meshes; default: off)"
  echo "                       --retopo-target <int>                      Quads for --retopo, about twice as many triangles (default: 50000)"
  echo "                       --use-average-appearance-embedding <bool>  Use average appearance embedding (default: True)"
  echo "                       --num-cameras <int>                        Training cameras averaged per texel for texturing (default: 3)"
  echo "                       --pad-px <int>                             Chart edge dilation pixels (default: 32)"
  echo "                       --normal-map-convention <str>              Normal map convention: opengl, directx (default: opengl)"
  echo "                       --appearance-idx <int>                     Camera index for appearance embedding"
  echo "                       --method <str[,str...]>                    Export: poisson, tsdf, pointcloud, video, orbit-frames (repeatable)"
  echo "                       --obb-center <float float float>           NeRF and splats: centre of a crop box (default: 0 0 0)"
  echo "                       --obb-rotation <float float float>         Rotation of the crop box (default: 0 0 0)"
  echo "                       --obb-scale <float float float>            Size of the crop box (default: 1 1 1)"
  echo "                       --lod <int>                                SDF only: a coarser copy with this many triangles; repeatable"
  echo "                       --photo-detail                             SDF only: fine detail of the photos on the base colour"
  echo "                       --mesh-only                                Extract mesh but skip texturing (SDF only)"
  echo "                       --texture-only                             Texture existing mesh, skip extraction (SDF only)"
  echo "                       --input-mesh-filename <path>               Custom mesh file for texturing (requires --texture-only)"
  echo "                       --normal-fd-step <float|None>              SDF normal map from finite differences (default: 0.001 of the diagonal)"
  echo "                       --delight <none|idarb>                     SDF only: bake IDArb albedo and material (masked data, GPU)"
  echo "                                                                  (idarb: weights without a licence)"
  echo "                       --no-web-copy                              Skip the compressed copy of an SDF mesh for web pages"
  echo "                       --no-sheet                                 SDF only: skip the picture of photos beside the model"
  echo "                       --round-base, --no-round-base              SDF only: exact rim and underside for a miniature's round base"
  echo "                       --base-diameter <mm>                       SDF only: real size of the round base; implies --round-base"
  echo "                       --matte, --no-matte                        SDF only: plain matt paint instead of the trained metalness"
  echo "                       --no-clean                                 Skip splat cleanup and SDF mesh cleanup after export"
  echo "                       --no-mask-trim                             SDF only: keep solid pieces the masks rule out"
  echo "                       --clean-opacity <float>                    Drop Gaussians below this opacity, e.g. 0.05 (default: off)"
  echo "                       --clean-sor                                Statistical outlier removal on splat centres"
  echo "                       --data <path>                              Override data path (for Docker/local portability)"
  echo
  echo "Examples:"
  echo "  $0 /path/to/video.mp4 sfm --undistort process --mask rembg"
  echo "  $0 /path/to/video.mp4 sfm --undistort process --mask rembg train --preset object-best"
  echo "  $0 /path/to/photos --show sfm --camera_model SIMPLE_RADIAL --matcher exhaustive train --preset splat"
}

# Check if no arguments are provided
if [ $# -eq 0 ]; then
  show_help
fi

# Check if user wants help early; after the name of a step, only that step's.
help_step=""
for arg in "$@"; do
  case "$arg" in
    video|sfm|process|train|export) help_step="$arg" ;;
    --help) show_help "$help_step" ;;
  esac
done

input_path="$1"
linked_photos=false
if [ -f "$input_path" ]; then
  input_dir=$(dirname "$input_path")
elif [ -d "$input_path" ]; then
  input_dir=$(cd "$input_path" && pwd)
  if [ "${input_dir##*/}" = images ]; then
    input_dir=$(dirname "$input_dir")
  elif [ -n "$(folder_photos "$input_dir" | tr '\0' '\n')" ]; then
    linked_photos=true
    if [ ! -f "$input_dir/.mini-mesh-photos" ] \
      && { [ -d "$input_dir/images" ] || [ -d "$input_dir/images_orig" ]; }; then
      echo "[ERROR]: $input_dir holds photos and an images folder. For the images folder pass" \
        "$input_dir/images; for the photos move them to a folder of their own." >&2
      exit 1
    fi
  fi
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
mask_given=false
mask_prompts=()
camera_repair=auto
camera_repair_given=false
mask_repair=auto
mask_repair_given=false
model=""
preset=""
steps=""
run_steps=""
normal_prior=""
dense_points=""
fixed_light=false
name=$(basename "$input_dir")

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
      show_help "$help_step"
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
          mask_given=true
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
    --mask-repair)
      if [ "$current_context" != "process" ]; then
        echo "Error: --mask-repair can only be used with the process context"
        exit 1
      fi
      if [ "$2" != auto ] && [ "$2" != off ]; then
        echo "Error: --mask-repair needs auto or off, got '$2'"
        exit 1
      fi
      mask_repair="$2"
      mask_repair_given=true
      shift 2
      ;;
    --camera-repair)
      camera_repair_given=true
      if [ "$current_context" != "process" ]; then
        echo "Error: --camera-repair can only be used with the process context"
        exit 1
      fi
      if [ "$2" != auto ] && [ "$2" != off ]; then
        echo "Error: --camera-repair needs auto or off, got '$2'"
        exit 1
      fi
      camera_repair="$2"
      shift 2
      ;;
    --model)
      if [ "$current_context" = "train" ]; then
        model="$2"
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
    --preset)
      if [ "$current_context" = "train" ]; then
        preset="$2"
        shift 2
      else
        echo "Error: --preset can only be used with the train context"
        exit 1
      fi
      ;;
    --steps)
      if [ "$current_context" = "train" ]; then
        if [[ $# -lt 2 || ! "$2" =~ ^[1-9][0-9]*$ ]]; then
          echo "Error: --steps requires a positive integer"
          exit 1
        fi
        steps="$2"
        shift 2
      else
        echo "Error: --steps can only be used with the train context"
        exit 1
      fi
      ;;
    --fixed-light)
      if [ "$current_context" = "train" ]; then
        fixed_light=true
        train_args+=("$1")
        shift
      else
        echo "Error: --fixed-light can only be used with the train context"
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
    --dense-points)
      if [ "$current_context" = "train" ]; then
        if [ "$2" = roma ]; then
          dense_points="$2"
          shift 2
        else
          echo "Error: Unsupported dense points '$2'. Supported: roma"
          exit 1
        fi
      else
        echo "Error: --dense-points can only be used with the train context"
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

if [ ${#global_args[@]} -gt 0 ]; then
  echo "[ERROR]: Unknown option: ${global_args[0]} (see --help)" >&2
  exit 1
fi
# A rerun removes a stage's old outputs before its script reads the options, so both check theirs here.
if [ -f "$input_path" ] && [ "$video_skip" != true ]; then
  "$script_dir"/ffmpeg.sh "$input_path" "${video_args[@]}" --check-options
fi
if [ "$sfm_skip" != true ]; then
  case "$sfm_method" in
    ""|colmap|glomap) "$script_dir"/sfm.sh "$input_dir/images" "${sfm_args[@]}" --check-options ;;
    hloc|vggsfm) "$script_dir"/dl_sfm.sh "$input_dir/images" "${sfm_args[@]}" --check-options ;;
    *)
      echo "Unsupported SfM method: $sfm_method. Supported methods: colmap, glomap, hloc, vggsfm"
      exit 1
      ;;
  esac
fi

if [ ${#mask_prompts[@]} -gt 0 ] && [ "$mask" != sam3 ]; then
  echo "[ERROR]: process --mask-prompt requires --mask sam3" >&2
  exit 1
fi

# Which stages run. A video extracted again or a new SfM model leaves the processed data behind, as
# does processing that was cut off: it is made again, with the settings it was made with.
process_record="$input_dir/mini_mesh_process.json"
video_redo=false
if [ "$video_skip" != true ] && [ -f "$input_path" ] && { [ -d "$input_dir/images" ] || [ -d "$input_dir/images_orig" ]; } \
  && { [ "$overwrite" = true ] || [ "$video_overwrite" = true ]; }; then
  video_redo=true
fi
sfm_runs=false
if [ "$sfm_skip" != true ] && { [ "$video_redo" = true ] || [ "$overwrite" = true ] || [ "$sfm_overwrite" = true ] \
  || ! sfm_finished; }; then
  sfm_runs=true
fi
data_stale=false
if [ "$video_redo" = true ] \
  || { [ "$sfm_runs" = true ] && { [ -d "$input_dir/sparse" ] || [ "$overwrite" = true ] || [ "$sfm_overwrite" = true ]; }; } \
  || { [ -f "$process_record" ] && [ "$(run_record show "$process_record" "done")" = false ]; }; then
  data_stale=true
fi
mask_restored=false
process_args_restored=false
recorded_user_args=()
if [ "$data_stale" = true ] && [ "$process_skip" != true ]; then
  if [ "$mask_given" != true ]; then
    recorded_mask=""
    [ ! -f "$process_record" ] || recorded_mask=$(run_record show "$process_record" mask)
    if [ -n "$recorded_mask" ] && [ "$recorded_mask" != none ]; then
      mask="$recorded_mask"
      mask_given=true
      mask_restored=true
      if [ ${#mask_prompts[@]} -eq 0 ]; then
        mapfile -t mask_prompts < <(run_record show "$process_record" mask_prompts)
      fi
    elif [ -z "$recorded_mask" ] && grep -Eqs '"fg_mask_from_alpha": *true' "$input_dir/transforms.json"; then
      echo "[ERROR]: The data in $input_dir has to be processed again and was made with masks:" \
        "add process --mask rembg, sam3 or true" >&2
      exit 1
    fi
  fi
  if [ -f "$process_record" ]; then
    recorded=$(run_record show "$process_record" camera_repair)
    [ "$camera_repair_given" = true ] || camera_repair=${recorded:-$camera_repair}
    recorded=$(run_record show "$process_record" mask_repair)
    [ "$mask_repair_given" = true ] || mask_repair=${recorded:-$mask_repair}
    if [ ${#process_args[@]} -eq 0 ]; then
      mapfile -t recorded_user_args < <(run_record show "$process_record" user_process_args)
      # With no preset or model asked, processing gets exactly what it got, the preset's included.
      if [ -z "$preset$model" ]; then
        mapfile -t process_args < <(run_record show "$process_record" process_args)
        process_args_restored=true
      else
        process_args=("${recorded_user_args[@]}")
      fi
    fi
  fi
  if [ -f "$input_dir/transforms.json" ] || [ -f "$process_record" ]; then
    process_overwrite=true
  fi
fi
# A model that is solved again for the same data is solved as before.
if [ "$data_stale" = true ] && [ "$sfm_runs" = true ] && [ "$sfm_overwrite" != true ] && [ -f "$process_record" ] \
  && [ -z "$sfm_method" ] && [ ${#sfm_args[@]} -eq 0 ] && [ "$sfm_undistort" != true ]; then
  mapfile -t recorded < <(run_record show "$process_record" sfm)
  for ((i = 0; i < ${#recorded[@]}; i++)); do
    case "${recorded[$i]}" in
      --undistort) sfm_undistort=true ;;
      --method) i=$((i + 1)) && sfm_method=${recorded[$i]} ;;
      *) sfm_args+=("${recorded[$i]}") ;;
    esac
  done
fi
sfm_record=()
if [ "$sfm_runs" = true ]; then
  sfm_record=(--sfm-ran)
  [ "$sfm_undistort" != true ] || sfm_record+=(--sfm=--undistort)
  [ -z "$sfm_method" ] || sfm_record+=(--sfm=--method "--sfm=$sfm_method")
  for arg in "${sfm_args[@]}"; do
    sfm_record+=("--sfm=$arg")
  done
fi
process_runs=false
if [ "$process_skip" != true ] && { ! [ -f "$input_dir/transforms.json" ] || [ "$overwrite" = true ] \
  || [ "$process_overwrite" = true ]; }; then
  process_runs=true
fi
if [ "$mask_restored" = true ] && [ "$mask" != true ] && compgen -G "$input_dir/masks/*" >/dev/null && ! pipeline_masks; then
  echo "[ERROR]: $input_dir/masks holds files you made or changed: process --mask true uses them," \
    "process --mask $mask replaces them" >&2
  exit 1
fi

# --mask true feeds the user's own masked images in masks/ to data processing. Check for them
# before any stage deletes outputs, so a missing masks/ fails without side effects.
if [ "$mask" = true ] && [ "$process_runs" = true ] && ! compgen -G "$input_dir/masks/*" >/dev/null; then
  echo "[ERROR]: process --mask true needs your masked images in $input_dir/masks" >&2
  exit 1
fi

# A preset declares its model, steps, schedule and the arguments of the process, train and export
# stages; train --model alone trains that method with its own settings.
if [ -n "$preset" ] && [ -n "$model" ]; then
  echo "[ERROR]: train --preset and --model exclude each other: a preset declares its model" >&2
  exit 1
fi
asked_preset="$preset"
asked_model="$model"
user_process_args=("${process_args[@]}")
[ "$process_args_restored" != true ] || user_process_args=("${recorded_user_args[@]}")
if [ -z "$preset" ] && [ -z "$model" ]; then
  if data_is_masked; then
    preset=$default_masked_preset
    preset_source="default on masked data"
  else
    preset=$default_unmasked_preset
    preset_source="default without masks"
  fi
else
  preset_source="train --preset"
fi
if [ -n "$preset" ]; then
  preset_file=$(preset_path "$preset") || exit 1
  load_preset "$preset_file" || exit 1
  # A preset with a masker of its own makes the masks, unless process --mask says otherwise.
  if [ -n "$MASK" ] && [ "$mask_given" != true ] && [ "$process_runs" = true ]; then
    if compgen -G "$input_dir/masks/*" >/dev/null && ! pipeline_masks; then
      echo "[ERROR]: $input_dir/masks already holds files: process --mask true uses them," \
        "process --mask $MASK replaces them" >&2
      exit 1
    fi
    mask="$MASK"
    mask_given=true
  fi
  if [ "$MASKS" = required ] && ! data_is_masked; then
    if [ "$mask_given" = true ] && reuses_dataset; then
      echo "[ERROR]: Preset $preset needs masked data, and the transforms.json in $input_dir was made" \
        "without masks: add process --overwrite" >&2
    else
      echo "[ERROR]: Preset $preset needs masked data: process --mask sam3, rembg or true" >&2
    fi
    exit 1
  fi
  model="$MODEL"
  run_steps="${steps:-$STEPS}"
  [ "$process_args_restored" = true ] || process_args=("${PROCESS[@]}" "${process_args[@]}")
  export_args=("${EXPORT[@]}" "${export_args[@]}")
elif [ -n "$steps" ]; then
  echo "[ERROR]: train --steps needs a preset: it scales the preset's schedule ends" >&2
  exit 1
fi

# The normal loss lives in the fork's surface models.
if [ -n "$normal_prior" ] && uses_nerfstudio_trainer "$model"; then
  echo "[ERROR]: train --normal-prior requires an SDF model, not $model" >&2
  exit 1
fi
if [ -n "$dense_points" ] && [ "$train_skip" != true ]; then
  require_dense_points
fi
if [ "$fixed_light" = true ] && [ "$train_skip" != true ]; then
  check_fixed_light "$model" "$preset" "${CONFIG[@]}" "${train_args[@]}" || exit 1
fi

# SAM 3 needs to be told the object, and a login: say so before SfM, not after it. Only the miniature
# preset knows what it is looking at.
if [ "$mask" = sam3 ] && [ "$process_runs" = true ]; then
  preset_stem=${preset##*/}
  if [ ${#mask_prompts[@]} -eq 0 ] && [ "${preset_stem%.sh}" != miniature ]; then
    echo "[ERROR]: process --mask sam3 needs the object to keep: add --mask-prompt \"coffee pot\" (a miniature:" \
      "--mask-prompt \"figurine with base\" --mask-prompt weapon), or use --mask rembg, which needs none." >&2
    exit 1
  fi
  python "$script_dir/sam3_masks.py" --check-access || exit 1
fi

# Every export option is read before the first stage, not after hours of training.
if [ "$export_skip" != true ]; then
  "$script_dir"/export.sh "$input_dir" "${export_args[@]}" --check-options
fi

# A finished training is never taken for a result it is not, and never deleted unasked.
exp_path="$input_dir/train/$name/$(experiment_model_dir_name "$model")/run"
# What this command asks of the training; --live-* only say what the app reports meanwhile.
asked_train_args=()
for ((i = 0; i < ${#train_args[@]}; i++)); do
  case "${train_args[$i]}" in
    --live-*) i=$((i + 1)) ;;
    *) asked_train_args+=("${train_args[$i]}") ;;
  esac
done
[ -z "$normal_prior" ] || asked_train_args+=(--normal-prior "$normal_prior")
[ -z "$dense_points" ] || asked_train_args+=(--dense-points "$dense_points")
if [ -e "$exp_path.previous" ] && [ ! -f "$exp_path.previous/config.yml" ]; then
  echo "[ERROR]: $exp_path.previous holds no training of mini-mesh; move it away" >&2
  exit 1
fi
settle_previous_run
if [ "$overwrite" != true ] && [ "$train_overwrite" != true ] && [ -f "$exp_path/config.yml" ] \
  && { [ "$train_resume" = true ] || train_finished "$exp_path" "$(training_checkpoint_dir "$model" "$exp_path")"; }; then
  if [ "$train_skip" != true ] && { [ "$process_runs" = true ] || [ "$data_stale" = true ]; }; then
    echo "[ERROR]: $exp_path was trained on data that this command makes again. Add train --overwrite to replace" \
      "it (without --resume), or train --name <new name> to train next to it." >&2
    exit 1
  fi
  # A training belongs to the data it was trained on: neither a resume nor an export reads it with other.
  trained_on=$(run_record show "$exp_path/mini_mesh_run.json" data)
  if [ -n "$trained_on" ] && [ -f "$process_record" ] \
    && [ "$trained_on" != "$(run_record show "$process_record" id)" ] \
    && { [ "$train_resume" = true ] || [ "$export_skip" != true ]; }; then
    echo "[ERROR]: The data in $input_dir was processed again since $exp_path was trained. Add train --overwrite" \
      "to train it anew, or train --name <new name> to train next to it." >&2
    exit 1
  fi
  if [ "$train_skip" != true ] && [ "$train_resume" != true ] && ! differences=$(run_record compare "$exp_path" \
    --preset "$asked_preset" --model "$asked_model" --steps "$steps" -- "${asked_train_args[@]}"); then
    echo "[ERROR]: $exp_path holds a finished training with other settings ($differences)." \
      "train --name <new name> trains next to it, train --overwrite replaces it." >&2
    exit 1
  fi
fi

# mini-mesh removes or moves only what it made: every such name this run is about to touch has to be
# in the record, before anything changes.
link=false
if [ "$linked_photos" = true ] && { { [ ! -d "$input_dir/images" ] && [ ! -d "$input_dir/images_orig" ]; } \
  || { [ "$sfm_runs" = true ] && { [ "$data_stale" = true ] || [ ! -f "$input_dir/transforms.json" ]; }; }; }; then
  link=true
fi
touched=()
makes=()
[ "$link" != true ] || touched+=(images images_orig images_distorted)
[ "$link" != true ] || makes+=(images)
[ "$video_redo" != true ] || touched+=(images images_orig images_distorted sparse_distorted masks_distorted)
if [ -f "$input_path" ] && [ "$video_skip" != true ]; then
  makes+=(images)
fi
if [ "$sfm_runs" = true ]; then
  if [ "$data_stale" = true ] || [ ! -f "$input_dir/transforms.json" ]; then
    if [ -d "$input_dir/images_distorted" ]; then
      touched+=(images images_orig images_distorted sparse_distorted masks_distorted)
    elif [ -d "$input_dir/images_orig" ]; then
      touched+=(images images_orig)
    fi
  fi
  touched+=(images_exif sparse sparse.unfinished)
  if [ "$overwrite" = true ] || [ "$sfm_overwrite" = true ] || [ "$video_redo" = true ]; then
    touched+=(database.db colmap hloc)
  fi
  makes+=(images_exif sparse sparse.unfinished database.db colmap hloc)
  [ "$sfm_undistort" != true ] || makes+=(images_distorted sparse_distorted masks_distorted)
fi
if [ "$process_runs" = true ]; then
  processed=(images_exif images_unrepaired transforms.json transforms.all.json sparse_pc.ply camera_check.json
    camera_check.jpg)
  [ -n "${MINI_MESH_ATTEMPT_DIR:-}" ] || processed+=(prep.html)
  touched+=(images_orig "${processed[@]}")
  makes+=(images_orig "${processed[@]}")
  [ ! -d "$input_dir/images_orig" ] || touched+=(images)
  if [ "$overwrite" = true ] || [ "$process_overwrite" = true ]; then
    touched+=(images_2 images_4 images_8 "normals-*" "dense-points-*")
  fi
  makes+=(images_2 images_4 images_8)
fi
if [ "$train_skip" != true ]; then
  [ -z "$normal_prior" ] || makes+=("normals-*")
  [ -z "$dense_points" ] || makes+=("dense-points-*")
fi
run_record guard "$input_dir" "${touched[@]/#/--touch=}" "${makes[@]/#/--make=}" || exit 1
[ "$link" != true ] || link_photos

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
mini_mesh_event versions
enter_stage video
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

# From here on the processed data is out of date, however this run ends.
if [ "$data_stale" = true ] && { [ -f "$process_record" ] || [ -f "$input_dir/transforms.json" ]; }; then
  run_record stale "$process_record"
fi

if [ "$video_skip" = true ]; then
  stage_skip "Video" "by --skip"
elif [ -f "$input_path" ]; then
  if { ! [ -d "$input_dir/images" ] && ! [ -d "$input_dir/images_orig" ]; } \
    || [ "$overwrite" = true ] || [ "$video_overwrite" = true ]; then
    stage_run "video"
    echo "Video args: ${video_args[*]}"
    if [ -d "$input_dir/images" ]; then
      verbose_echo "Removing: $input_dir/images $input_dir/images_orig $input_dir/images_distorted $input_dir/sparse_distorted $input_dir/masks_distorted"
      rm -rf "$input_dir/images" "$input_dir/images_orig" "$input_dir/images_distorted" "$input_dir/sparse_distorted" "$input_dir/masks_distorted"
    fi
    run_cmd "$script_dir"/ffmpeg.sh "$input_path" "${video_args[@]}"
    stage_event "done"
  else
    output_skip "Video" "$input_dir/images"
  fi
fi

enter_stage sfm
echo "============================="
echo "          2. SfM             "
echo "============================="

if [ "$sfm_skip" = true ]; then
  stage_skip "SfM" "by --skip"
else
  if [ "$sfm_runs" = true ]; then
    stage_run "SfM"
    # SfM reads the photos as they came: not the frames an earlier SfM undistorted or processing
    # copied, which go with their model.
    if [ "$data_stale" = true ] || ! [ -f "$input_dir/transforms.json" ]; then
      if [ -d "$input_dir/images_distorted" ]; then
        verbose_echo "Restoring: $input_dir/images from $input_dir/images_distorted"
        rm -rf "$input_dir/images" "$input_dir/images_orig" "$input_dir/sparse_distorted"
        mv "$input_dir/images_distorted" "$input_dir/images"
        if [ -d "$input_dir/masks_distorted" ]; then
          rm -rf "$input_dir/masks"
          mv "$input_dir/masks_distorted" "$input_dir/masks"
        fi
      elif [ -d "$input_dir/images_orig" ]; then
        verbose_echo "Restoring: $input_dir/images from $input_dir/images_orig"
        rm -rf "$input_dir/images"
        mv "$input_dir/images_orig" "$input_dir/images"
      fi
    fi
    # The folder's own photos, also the ones added since the last time.
    [ "$link" != true ] || link_photos
    run_cmd python3 "$script_dir/upright.py" "$input_dir/images"
    apply_sfm_auto_defaults
    echo "SFM args: ${sfm_args[*]}"
    if [ "$overwrite" = true ] || [ "$sfm_overwrite" = true ] || [ "$video_redo" = true ]; then
      verbose_echo "Removing: $input_dir/sparse $input_dir/database.db $input_dir/colmap $input_dir/hloc"
      rm -rf "$input_dir/sparse" "$input_dir/database.db" "$input_dir/colmap" "$input_dir/hloc"
    elif [ -d "$input_dir/sparse" ]; then
      echo "[WARN]: $input_dir/sparse holds no finished model; it is now $input_dir/sparse.unfinished"
      rm -rf "$input_dir/sparse.unfinished"
      mv "$input_dir/sparse" "$input_dir/sparse.unfinished"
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
    esac
    mini_mesh_event offer-model "$input_dir/sparse" --total "$(count_sfm_images "$input_dir/images")"
    # Pinhole frames give every later step one camera model: masks, the object bound, crops,
    # transforms.json, training rays and the texture bake.
    if [ "$sfm_undistort" = true ]; then
      sfm_total=$(count_sfm_images "$input_dir/images")
      run_cmd "$script_dir"/undistort.sh "$input_dir"
      mini_mesh_event offer-model "$input_dir/sparse" --total "$sfm_total"
    fi
    stage_event "done"
  else
    output_skip "SfM" "$input_dir/sparse"
  fi
fi

if [ "$show" = true ]; then
  colmap gui --import_path "$input_dir/sparse" \
             --database_path "$input_dir/database.db" \
             --image_path "$input_dir/images"
fi

enter_stage process
echo "============================="
echo "     3. DATA PROCESSING      "
echo "============================="

if [ "$process_skip" = true ]; then
  stage_skip "Data processing" "by --skip"
else
  if [ "$process_runs" = true ]; then
    stage_run "data processing"
    if [[ ${#process_args[@]} -gt 0 ]]; then
      echo "Process args: ${process_args[*]}"
    fi
    run_record process "$process_record" "$mask" "${mask_prompts[@]}" --camera-repair="$camera_repair" \
      --mask-repair="$mask_repair" --preset="$preset" "${user_process_args[@]/#/--user=}" "${sfm_record[@]}" \
      -- "${process_args[@]}"
    # Only masks the pipeline regenerates are stale; masks/ may hold the user's own masks. A mask
    # left from a dropped frame has no photo, and an old one would hide a missing new one.
    if { [ "$overwrite" = true ] || [ "$process_overwrite" = true ] || pipeline_masks; } \
      && { [ "$mask" = rembg ] || [ "$mask" = sam3 ]; }; then
      verbose_echo "Removing: $input_dir/masks"
      rm -rf "$input_dir/masks"
    fi
    if [ "$overwrite" = true ] || [ "$process_overwrite" = true ]; then
      # The maps of train --normal-prior and the points of --dense-points belong to the frames
      # processing replaces.
      stale_dirs=("$input_dir/images_2" "$input_dir/images_4" "$input_dir/images_8" "$input_dir"/normals-*
        "$input_dir"/dense-points-*)
      verbose_echo "Removing: ${stale_dirs[*]}"
      rm -rf "${stale_dirs[@]}"
      verbose_echo "Removing: $input_dir/transforms.json $input_dir/sparse_pc.ply"
      rm -f "$input_dir/transforms.json" "$input_dir/sparse_pc.ply" "$input_dir/transforms.all.json" \
        "$input_dir/camera_check.json" "$input_dir/camera_check.jpg"
      rm -rf "$input_dir/images_unrepaired"
      if [ -d "$input_dir/images_orig" ]; then
        verbose_echo "Removing: $input_dir/images (will be restored from images_orig)"
        rm -rf "$input_dir/images"
      fi
    fi
    if [ -d "$input_dir/images" ] && ! [ -d "$input_dir/images_orig" ]; then
      mv "$input_dir/images" "$input_dir/images_orig"
    fi

    # After SfM this finds nothing. A model solved on turned photos (--skip) keeps its pixels.
    run_cmd python3 "$script_dir/upright.py" "$input_dir/images_orig" --keep-pixels

    process_data="$input_dir/images_orig"
    if [ "$mask" != none ]; then
      echo "Masking images using $mask"
      if [ "$mask" = rembg ] || [ "$mask" = sam3 ]; then
        mkdir -p "$input_dir/masks"
        echo "$mask" >"$input_dir/masks/.mini-mesh"
      else
        rm -f "$input_dir/masks/.mini-mesh"
      fi
      if [ "$mask" = rembg ]; then
        rembg_command "$input_dir/images_orig" "$input_dir/masks"
        show_cmd "${rembg_cmd[@]}"
        watched files process masks "$input_dir/masks" --progress-only \
          --total "$(count_sfm_images "$input_dir/images_orig")" -- "${rembg_cmd[@]}"
        restore_photo_under_masks "$input_dir/images_orig" "$input_dir/masks"
        offer masks --key masks/1 "$input_dir"/masks/*
      elif [ "$mask" = sam3 ]; then
        sam3_args=()
        if [ ${#mask_prompts[@]} -gt 0 ]; then
          sam3_args+=(--prompt "${mask_prompts[@]}")
        fi
        run_cmd python "$script_dir/sam3_masks.py" "$input_dir/images_orig" "$input_dir/masks" \
          "${sam3_args[@]}"
      elif [ "$mask" = true ]; then
        offer masks --key masks/1 "$input_dir"/masks/*
      else
        echo "[ERROR]: Unsupported mask method '$mask'"
        exit 1
      fi
      [ "$mask" = true ] || echo "done" >>"$input_dir/masks/.mini-mesh"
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
      # Photos whose outlines do not fit the others have a wrong camera or mask.
      # Only rembg's masks get a lost part back: the others are the user's or follow a prompt.
      if ! run_cmd python3 "$script_dir/camera_check.py" "$input_dir/transforms.json" \
        --repair "$camera_repair" --mask-repair "$([ "$mask" = rembg ] && echo "$mask_repair" || echo off)"; then
        echo "[WARN]: camera check failed; processing goes on without it"
      fi
    fi
    offer transforms "$input_dir/transforms.json"
    # The poses, SfM points, masks and their hull, to check before training: for the viewer that
    # started this run, or as one HTML file.
    if [ -n "${MINI_MESH_ATTEMPT_DIR:-}" ]; then
      prep_dir="$MINI_MESH_ATTEMPT_DIR/artifacts/prep"
      prep_cmd=(python3 "$script_dir/prep_viewer.py" "$input_dir/transforms.json" --out-dir "$prep_dir")
    else
      prep_cmd=(env "PYTHONPATH=$script_dir/../viewer/backend${PYTHONPATH:+:$PYTHONPATH}"
        python3 -m mini_mesh_viewer export "$input_dir" -o "$input_dir/prep.html" --inputs-only)
    fi
    if ! run_cmd "${prep_cmd[@]}"; then
      echo "[WARN]: data preview failed; processing goes on without it"
    elif [ -n "${MINI_MESH_ATTEMPT_DIR:-}" ]; then
      offer prep "$prep_dir"/{prep.json,*,thumbs/*}
    fi
    run_record "done" "$process_record"
    stage_event "done"
  else
    output_skip "Data processing" "$input_dir/transforms.json"
  fi
fi

enter_stage train
echo "============================="
echo "          4. TRAIN           "
echo "============================="

# A resume with no step left starts no trainer: it would only write its settings over the run's.
steps_left=true
resume_checkpoint_dir=""
[ "$train_resume" != true ] || resume_checkpoint_dir="$(training_checkpoint_dir "$model" "$exp_path")"
if [ "$train_skip" != true ] && [ "$train_resume" = true ] \
  && [ -n "$(last_checkpoint_step "$resume_checkpoint_dir")" ]; then
  end_step=$run_steps
  for ((i = 0; i < ${#train_args[@]} - 1; i++)); do
    case "${train_args[$i]}" in
      --trainer.max-num-iterations | --max-num-iterations) end_step=${train_args[$((i + 1))]} ;;
    esac
  done
  start_step=${train_resume_step:-$(last_checkpoint_step "$resume_checkpoint_dir")}
  if [ -n "$end_step" ] && [ "$start_step" -ge $((end_step - 1)) ]; then
    steps_left=false
  fi
fi
if [ "$train_skip" = true ]; then
  stage_skip "Train" "by --skip"
elif [ "$steps_left" != true ]; then
  stage_skip "Train" "nothing left to train: step $start_step is the last of $end_step"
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
      require_resume_checkpoints "$resume_checkpoint_dir" "$train_resume_step"
      start_step=${start_step:-$train_resume_step}
      echo "[INFO]: Resuming train stage from $resume_checkpoint_dir"
      load_step=$train_resume_step
      # The trainers take the newest file, which a stop during a save may have left half written.
      newest=$(compgen -G "$resume_checkpoint_dir/step-*.ckpt" | sort | tail -n 1)
      if [ -z "$load_step" ] && [[ "$newest" != *"$(printf 'step-%09d.ckpt' "$start_step")" ]]; then
        load_step=$start_step
      fi
      append_resume_args train_args "$model" "$resume_checkpoint_dir" "$load_step"
      if [ -f "$exp_path/config.yml" ]; then
        keep_checkpoint_options "$exp_path/config.yml"
      fi
    fi
    if [[ ${#train_args[@]} -gt 0 ]]; then
      echo "Train args: ${train_args[*]}"
    fi
    # Masked NeRF and splat runs composite the masked photos on a random colour; SDF models keep their
    # background model and mixed precision on masked data, since the mask loss acts on the
    # object's opacity alone (sdfstudio v0.11.0).
    if uses_nerfstudio_trainer "$model" && data_is_masked; then
      train_args+=("--pipeline.model.background-color" "random")
    fi
    if [ -n "$normal_prior" ]; then
      compute_normal_priors "$input_dir" "$normal_prior"
      # Flags appended here would override the train args' own, so theirs stay. The decay ends
      # halfway through the run but by step 5000 at the latest, as measured at 10k and 20k steps.
      [[ " ${train_args[*]}" == *" --pipeline.model.mono-normal-loss-mult"[\ =]* ]] ||
        train_args+=("--pipeline.model.mono-normal-loss-mult" "$(normal_prior_weight "$normal_prior")")
      [[ " ${train_args[*]}" == *" --pipeline.model.mono-normal-decay-end"[\ =]* ]] ||
        train_args+=("--pipeline.model.mono-normal-decay-end" "$(prior_decay_end "${run_steps:-10000}")")
      echo "[INFO]: Normal prior $normal_prior; train args set its weight and decay with --pipeline.model.mono-normal-loss-mult and --pipeline.model.mono-normal-decay-end"
    fi
    if [ -n "$dense_points" ]; then
      compute_dense_points "$input_dir"
      [[ " ${train_args[*]}" == *" --pipeline.model.sparse-points-sdf-loss-mult"[\ =]* ]] ||
        train_args+=("--pipeline.model.sparse-points-sdf-loss-mult" 0.1)
      echo "[INFO]: Dense points $dense_points; train args set their weight with --pipeline.model.sparse-points-sdf-loss-mult"
    fi
    preset_args=()
    if [ -n "$preset" ]; then
      preset_args=(--preset "$preset")
      if [ -n "$steps" ]; then
        preset_args+=(--steps "$steps")
      fi
      echo "[INFO]: Preset $preset ($preset_source): $model for $run_steps steps; train --preset, --steps and --model override this"
    else
      echo "[INFO]: Model $model with its own settings (train --model), no preset"
    fi
    if [ -d "$exp_path" ] && { [ "$overwrite" = true ] || [ "$train_overwrite" = true ]; }; then
      verbose_echo "Moving aside: $exp_path"
      mv "$exp_path" "$exp_path.previous"
    elif [[ " ${train_args[*]}" != *load-dir* && " ${train_args[*]}" != *load-config* ]]; then
      set_aside_checkpoints "$(training_checkpoint_dir "$model" "$exp_path")"
    fi
    # Exports of this run folder from before are out of date once the training goes on: export.sh
    # tells by the checkpoint they were made from. Noted here for exports of before that record.
    if [ -f "$exp_path/config.yml" ] && [ ! -f "$exp_path/export_step" ]; then
      run_record made-from "$exp_path" >"$exp_path/export_step"
    fi
    run_record start "$exp_path" --data "$process_record"
    run_cmd "$script_dir"/train.sh "$model" "$name" "$input_dir" "${preset_args[@]}" \
      "${train_args[@]}" --timestamp run
    trained=true
    settle_previous_run
    if [ -f "$exp_path/config.yml" ]; then
      resumed=()
      [ "$train_resume" != true ] || resumed=(--resume)
      run_record save "$exp_path" --preset "$preset" --model "$model" --steps "$run_steps" \
        --data "$process_record" "${resumed[@]}" -- "${asked_train_args[@]}"
    fi
    stage_event "done"
  else
    output_skip "Train" "$exp_path/config.yml"
  fi
fi

enter_stage export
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
  exported=true
  stage_event "done"
fi
