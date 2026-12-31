#!/usr/bin/env bash
set -e

# A container on a rented machine sees every core of the host but may use only a share of them. Programs start one
# thread per core they see, and the kernel then halts all of them most of the time (GLOMAP: 227 threads on 26 cores).
# So keep to as many cores as the share is; from a random one on, since other containers do the same.
if read -r quota period 2>/dev/null </sys/fs/cgroup/cpu.max && [ "$quota" != max ]; then
  cores=$((quota / period > 0 ? quota / period : 1))
  spare=$(($(nproc --all) - cores))
  if [ "$spare" -gt 0 ]; then
    first=$((RANDOM % (spare + 1)))
    taskset -cp "$first-$((first + cores - 1))" $$ >/dev/null 2>&1 || true
  fi
fi
NUM_THREADS=$(nproc)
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
stopped_by=""      # the signal that stopped the run

finish_script() {
  local exit_code=$?
  trap '' INT TERM HUP # a second signal does not cut the tidying short
  local status; status=$([ "$exit_code" -eq 0 ] && echo "SUCCESS" || echo "FAILED")
  [ -z "$stopped_by" ] || status="STOPPED by SIG$stopped_by"
  [ -z "$exp_path" ] || run_record settle-training "$exp_path" || true
  [ ! -d "${input_dir:-}" ] || run_record settle "$input_dir" || true
  local soft=() warning model_file # soft: the line for the log and the one for the app
  # Warnings that the log would bury go to the app as notices, which it shows on the finished result.
  # Also for a run that only exports again: the result still comes from that training.
  if [ "${model:-}" = neus-grid ] && [ -f "$exp_path/config.yml" ] \
    && { [ "$trained" = true ] || [ "$pipeline_stage" = export ] || [ "$exit_code" -eq 0 ]; }; then
    mapfile -t soft < <(python3 "$script_dir/soft_surface.py" "$exp_path" "$input_dir/transforms.json")
    [ -z "${soft[*]}" ] || emit notice "text=${soft[1]}"
  fi
  # The camera check's warnings stay with the dataset until it is processed again.
  if [ "$exit_code" -eq 0 ] && [ -f "${input_dir:-}/camera_check.json" ]; then
    while IFS= read -r warning; do
      [ -z "$warning" ] || emit notice "text=$warning"
    done < <(python3 -I -S -c 'import json, sys
print(*json.load(open(sys.argv[1])).get("notices", []), sep="\n")' "$input_dir/camera_check.json")
  fi
  if [ "$exit_code" -ne 0 ] && ! [ -e "${MINI_MESH_ATTEMPT_DIR:-}/stop" ]; then
    local reason="Ended with exit code $exit_code. The log shows why."
    # Without a result the app shows no notices.
    [ -z "${soft[*]}" ] || reason+=" ${soft[1]}"
    [ -z "$stopped_by" ] || reason="Stopped by SIG$stopped_by."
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
    model_file=$(run_record export-result "$exp_path")
    [ -z "$model_file" ] || echo "Model: $model_file"
  fi
  # An export that ends early leaves the one it was replacing there.
  if [ "$pipeline_stage" = export ] && [ "$exit_code" -ne 0 ]; then
    for model_file in "$exp_path"/previous_export/*.{glb,ply}; do
      if [ -f "$model_file" ] && [ ! -e "$exp_path/${model_file##*/}" ]; then
        echo "[INFO]: The earlier export is in $exp_path/previous_export"
        break
      fi
    done
  fi
  if [ -n "$exp_path" ] && [ -f "$exp_path.previous/config.yml" ]; then
    echo "[INFO]: The earlier training waits in $exp_path.previous until the new one is complete"
  fi
  # Last, so it is the line a reader ends on.
  [ -z "${soft[*]}" ] || echo "${soft[0]}"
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
# Without these the EXIT trap of a stopped run sees the last command's status, often 0, and a run
# goes on after a Ctrl-C that the running tool answered by ending well.
trap 'stopped_by=HUP; exit 129' HUP
trap 'stopped_by=INT; exit 130' INT
trap 'stopped_by=TERM; exit 143' TERM

# What mini-mesh made and from what: the rules for deleting, keeping and reusing are in run_record.py.
# -I: the sitecustomize that env.sh puts on PYTHONPATH imports torch, a second per call. -S: it needs no
# packages.
run_record() {
  python3 -I -S "$script_dir/run_record.py" "$@"
}

# SfM ran to its end, undistortion included. Without a record its model tells: it is written last.
sfm_finished() {
  local model_dir="$input_dir/sparse"
  [ "$recorded_sfm_done" != false ] && { valid_colmap_model "$model_dir" \
    || { [ -f "$model_dir/cameras.txt" ] && [ -f "$model_dir/images.txt" ] && [ -f "$model_dir/points3D.txt" ]; }; }
}

# Masks the pipeline did not make, or that were changed since.
own_masks() {
  compgen -G "$input_dir/masks/*" >/dev/null && ! run_record mine "$input_dir" masks
}

# folder_photos DIR: the photos at the top of DIR, NUL separated; camera_check.jpg and prep.jpg are the pipeline's.
folder_photos() {
  find "$1" -maxdepth 1 -type f \
    \( -iname "*.jpg" -o -iname "*.jpeg" -o -iname "*.png" -o -iname "*.tif" -o -iname "*.tiff" \
    -o -iname "*.bmp" -o -iname "*.webp" \) ! -name camera_check.jpg ! -name prep.jpg -print0
}

# A folder of photos under any other name than images is a project of its own: its photos are
# linked (or copied, across file systems) into images/, and the user's files stay as they are.
# .mini-mesh-photos marks such a project.
link_photos() {
  local photo images="$input_dir/images"
  touch "$input_dir/.mini-mesh-photos"
  run_record clear "$input_dir" video
  mkdir "$images"
  while IFS= read -r -d '' photo; do
    ln "$photo" "$images/" 2>/dev/null || cp -p "$photo" "$images/"
  done < <(folder_photos "$input_dir")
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
    # Sequential matching would not connect the shots of an edited video (video --shots).
    if (( image_count > 500 )) && [ -f "$input_path" ] && ! sfm_args_have_option "--pair-prior" \
      && ! compgen -G "$input_dir/images/s[0-9][0-9]*_*" > /dev/null; then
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
  if [ -z "$last_step" ]; then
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

# Compute the normals of PRIOR; what the priors write is ours.
prepare_normals() {
  local names=("normals-$1")
  [ "$1" != moge3 ] || names+=(normals-metric3d) # whose confidence it takes
  run_record amend "$input_dir" "${names[@]}" transforms.json
  compute_normal_priors "$input_dir" "$1"
}

# Train on the normals of PRIOR. Flags appended here would override the train args' own, so theirs stay. The decay ends
# halfway through the run but by step 5000 at the latest, as measured at 10k and 20k steps.
add_normal_args() {
  [[ " ${train_args[*]}" == *" --pipeline.model.mono-normal-loss-mult"[\ =]* ]] ||
    train_args+=("--pipeline.model.mono-normal-loss-mult" "$(normal_prior_weight "$1")")
  [[ " ${train_args[*]}" == *" --pipeline.model.mono-normal-decay-end"[\ =]* ]] ||
    train_args+=("--pipeline.model.mono-normal-decay-end" "$(prior_decay_end "${run_steps:-10000}")")
  echo "[INFO]: Normal prior $1; train args set its weight and decay with --pipeline.model.mono-normal-loss-mult and --pipeline.model.mono-normal-decay-end"
}

# Up to this many photos neus-grid trains with normals from the start (F@0.05 of two figures: .00 and .02 without and
# .61 and .21 with them from 8 photos, .44 and .80 against .76 and .81 from 16).
normals_photos=16

# Whether this training may get normals that nobody asked for. They change transforms.json: not one of the user.
may_add_normals() {
  [ "$model" = neus-grid ] && [ -z "$normal_prior" ] && [ "$train_resume" != true ] &&
    run_record mine "$input_dir" transforms.json
}

# Marigold's normals if there are few photos. They must not cost the run: without them it trains as it did before.
add_normals_for_few_photos() {
  local photos asked=" ${CONFIG[*]} ${train_args[*]} "
  photos=$(masked_photos "$input_dir/transforms.json")
  if [ "$photos" -eq 0 ] || [ "$photos" -gt "$normals_photos" ] \
    || [[ "${asked//_/-}" =~ " --"(pipeline.model.mono-normal-loss-mult|trainer.load-[a-z]+)[\ =] ]]; then
    return
  fi
  local why="Only $photos photos (at most $normals_photos)"
  if (prepare_normals marigold); then
    echo "[INFO]: $why: the training uses normals read from them (--normal-prior marigold);" \
      "train --normal-prior none turns this off"
    emit notice "text=$why, so the training used normals read from them (marigold). Normal prior set to none turns this off."
    normal_prior=marigold
    note_asked_train_args
    add_normal_args marigold
  else
    local failed=$?
    normals_failed=true
    echo "[WARN]: $why, and the normals that would help could not be computed (exit code $failed): training goes on" \
      "without them. They need the full Docker image, a download of about 5 GB and free GPU memory; train" \
      "--normal-prior marigold --overwrite then trains again with them, --normal-prior none does not try." >&2
    emit notice "text=$why. Normals read from them would help, but could not be computed, so the training went on without them. Run again with Normal prior set to marigold to try again."
  fi
}

start_training() {
  local resumed=()
  [ "$train_resume" != true ] || resumed=(--resume)
  run_record start "$exp_path" --data "$process_record" --preset="$preset" --model="$model" --steps="$run_steps" \
    "${resumed[@]}" -- "${asked_train_args[@]}"
}

run_trainer() {
  run_cmd "$script_dir"/train.sh "$model" "$name" "$input_dir" "${preset_args[@]}" "${train_args[@]}" "$@" \
    --timestamp run
}

# The surface was still soft at step 2000 and the training ended there with a checkpoint: set it aside and prepare one
# with Marigold's normals, whose licence allows commercial use, or go on from the checkpoint if there are none.
restart_with_normals() {
  local why="The surface was still soft after 2,000 steps"
  # A start from the visual hull, which train.sh may have chosen, stays.
  if grep -Eq '^ *hull_init: true$' "$exp_path/config.yml" \
    && [[ " ${train_args[*]//_/-}" != *" --pipeline.model.hull-init"[\ =]* ]]; then
    train_args+=(--pipeline.model.hull-init True)
  fi
  echo
  if (prepare_normals marigold); then
    run_record settle "$input_dir"
    echo "[WARN]: $why: training starts once again, with normals read from the photos (--normal-prior marigold)." \
      "train --normal-prior none never does this."
    emit notice "text=$why, so the training started again with normals read from the photos (marigold)."
    normal_prior=marigold
    note_asked_train_args
    add_normal_args marigold
    run_record settle-training "$exp_path"
    run_record aside "$exp_path"
    start_training
  else
    local failed=$?
    run_record settle "$input_dir"
    echo "[WARN]: $why, and the normals that would help could not be computed (exit code $failed): training goes on without them." >&2
    emit notice "text=$why. Normals read from the photos would help, but could not be computed, so the training went on without them."
    append_resume_args train_args "$model" "$(training_checkpoint_dir "$model" "$exp_path")" ""
  fi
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
  echo "                       --shots                                For an edited video: split it at its cuts and"
  echo "                                                              give each shot its own camera"
  echo "  sfm [...args]      Additional arguments for sfm.sh. Call sfm.sh --help for details."
  echo "                       --method <str>                         SfM method: colmap, glomap, hloc, vggsfm"
  echo "                                                              (vggsfm, and hloc as configured: non-commercial)"
  echo "                     default auto: <=150 colmap exhaustive, >150 glomap exhaustive"
  echo "                                   video inputs with >500 frames use glomap sequential"
  echo "                       --cameras <str>                        colmap and glomap: single, per-shot (one zoom per"
  echo "                                                              shot or video) or auto (per-shot for the frames"
  echo "                                                              of video --shots; default)"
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
  echo "                                                              (default: none; miniature presets: rembg)"
  echo "                       --mask-prompt <str>                    Object for --mask sam3 to keep; repeat to add parts it"
  echo "                                                              holds. Needed, except with the miniature presets"
  echo "                                                              (default there: 'figurine with base', 'weapon')"
  echo "                       --mask-repair <auto|off>               With --mask rembg: give masks back a thin part that"
  echo "                                                              a few photos lost (default: auto)"
  echo "                       --camera-repair <auto|off>             With masks: leave out photos whose outlines do not fit the"
  echo "                                                              others, at most a third (default: auto)"
  echo "                       --enlarge <off|on|auto>                Make the processed photos twice as large with the"
  echo "                                                              video upscaler PSRT (code and weights state no"
  echo "                                                              licence; GPU; minutes to half an hour). auto: only"
  echo "                                                              if the masks' box is under 800 pixels (default: off;"
  echo "                                                              miniature-best: auto). Train with --steps 30000"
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
      printf '                                                                %-14s %s\n' "$preset_name" "$PURPOSE")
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
  echo "                       --normal-prior <str>                   Monocular normal prior: moge3, metric3d, marigold, none"
  echo "                                                              (moge3: non-commercial; metric3d: weights without a"
  echo "                                                              licence; miniature-best: moge3)"
  echo "                                                              (SDF models on masked data; computes the priors for"
  echo "                                                              the processed frames and trains with the measured"
  echo "                                                              weight, decayed to 0 by step 5000 or halfway)."
  echo "                                                              Unset, a neus-grid run on masked data uses marigold"
  echo "                                                              from the start with at most $normals_photos photos, and starts"
  echo "                                                              again with it when its surface is still soft at"
  echo "                                                              step 2000; none prevents both"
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
  echo "                       --no-clean                                 Skip splat cleanup (floaters) and SDF mesh cleanup after export"
  echo "                       --no-mask-trim                             SDF only: keep solid pieces the masks rule out"
  echo "                       --clean-opacity <float>                    Drop Gaussians below this opacity, e.g. 0.05 (default: off)"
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
  elif [ ! -d "$input_dir/images" ] \
    && [ -n "$(find "$input_dir" -maxdepth 1 -type f \( -iname "*.heic" -o -iname "*.heif" \) -print -quit)" ]; then
    echo "[ERROR]: $input_dir holds HEIC photos, which mini-mesh cannot read: convert them to JPEG first." >&2
    exit 1
  fi
elif [ "${input_path##*/}" = images ] && [ -d "${input_path%/images}/images_orig" ]; then
  input_dir=$(cd "${input_path%/images}" && pwd) # a run was killed while it made images/ again
else
  echo "Input path does not exist: $input_path"
  exit 1
fi
shift
run_record killed "$input_dir"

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
enlarge=off
enlarge_given=false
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
    --enlarge)
      if [ "$current_context" != "process" ]; then
        echo "Error: --enlarge can only be used with the process context"
        exit 1
      fi
      if [ "$2" != off ] && [ "$2" != on ] && [ "$2" != auto ]; then
        echo "Error: --enlarge needs off, on or auto, got '$2'"
        exit 1
      fi
      enlarge="$2"
      enlarge_given=true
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
        if [ "$2" = moge3 ] || [ "$2" = metric3d ] || [ "$2" = marigold ] || [ "$2" = none ]; then
          normal_prior="$2"
          shift 2
        else
          echo "Error: Unsupported normal prior '$2'. Supported: moge3, metric3d, marigold, none"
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
recorded_done="" recorded_sfm_done="" recorded_video_done="" recorded_mask="" recorded_camera_repair=""
recorded_mask_repair="" recorded_mask_prompts=() recorded_user_process_args=() recorded_process_args=()
recorded_enlarge="" recorded_preset=""
recorded_sfm=()
eval "$(run_record read "$process_record")"
video_redo=false
if [ "$video_skip" != true ] && [ -f "$input_path" ] && { [ -d "$input_dir/images" ] || [ -d "$input_dir/images_orig" ]; } \
  && { [ "$overwrite" = true ] || [ "$video_overwrite" = true ] || [ "$recorded_video_done" = false ]; }; then
  video_redo=true
fi
sfm_runs=false
if [ "$sfm_skip" != true ] && { [ "$video_redo" = true ] || [ "$overwrite" = true ] || [ "$sfm_overwrite" = true ] \
  || ! sfm_finished; }; then
  sfm_runs=true
fi
data_stale=false
if [ "$video_redo" = true ] \
  || { [ "$sfm_runs" = true ] && { [ -d "$input_dir/sparse" ] || [ -n "$recorded_mask" ] \
    || [ "$overwrite" = true ] || [ "$sfm_overwrite" = true ]; }; } \
  || [ "$recorded_done" = false ]; then
  data_stale=true
fi
mask_restored=false
process_args_restored=false
if [ "$data_stale" = true ] && [ "$process_skip" != true ]; then
  if [ "$mask_given" != true ]; then
    if [ -n "$recorded_mask" ] && [ "$recorded_mask" != none ]; then
      mask="$recorded_mask"
      mask_given=true
      mask_restored=true
      [ ${#mask_prompts[@]} -gt 0 ] || mask_prompts=("${recorded_mask_prompts[@]}")
    elif [ -z "$recorded_mask" ] && grep -Eqs '"fg_mask_from_alpha": *true' "$input_dir/transforms.json"; then
      echo "[ERROR]: The data in $input_dir has to be processed again and was made with masks:" \
        "add process --mask rembg, sam3 or true" >&2
      exit 1
    fi
  fi
  if [ -n "$recorded_mask" ]; then
    [ "$camera_repair_given" = true ] || camera_repair=${recorded_camera_repair:-$camera_repair}
    [ "$mask_repair_given" = true ] || mask_repair=${recorded_mask_repair:-$mask_repair}
    [ "$enlarge_given" = true ] || enlarge=${recorded_enlarge:-$enlarge}
    if [ ${#process_args[@]} -eq 0 ]; then
      # With no preset or model asked, processing gets exactly what it got, the preset's included.
      if [ -z "$preset$model" ]; then
        process_args=("${recorded_process_args[@]}")
        process_args_restored=true
      else
        process_args=("${recorded_user_process_args[@]}")
      fi
    fi
  fi
  if [ -f "$input_dir/transforms.json" ] || [ -f "$process_record" ]; then
    process_overwrite=true
  fi
fi
# A model that is solved again for the same data is solved as before.
if [ "$data_stale" = true ] && [ "$sfm_runs" = true ] && [ "$sfm_overwrite" != true ] \
  && [ -z "$sfm_method" ] && [ ${#sfm_args[@]} -eq 0 ] && [ "$sfm_undistort" != true ]; then
  for ((i = 0; i < ${#recorded_sfm[@]}; i++)); do
    case "${recorded_sfm[$i]}" in
      --undistort) sfm_undistort=true ;;
      --method) i=$((i + 1)) && sfm_method=${recorded_sfm[$i]} ;;
      *) sfm_args+=("${recorded_sfm[$i]}") ;;
    esac
  done
fi
sfm_asked=("${sfm_args[@]}")
[ -z "$sfm_method" ] || sfm_asked=(--method "$sfm_method" "${sfm_asked[@]}")
[ "$sfm_undistort" != true ] || sfm_asked=(--undistort "${sfm_asked[@]}")
process_runs=false
if [ "$process_skip" != true ] && { ! [ -f "$input_dir/transforms.json" ] || [ "$overwrite" = true ] \
  || [ "$process_overwrite" = true ]; }; then
  process_runs=true
fi
if [ "$mask_restored" = true ] && [ "$mask" != true ] && [ "$process_runs" = true ] && own_masks; then
  echo "[ERROR]: $input_dir/masks holds files you made or changed: process --mask true uses them," \
    "process --mask $mask replaces them" >&2
  exit 1
fi

# --mask true feeds the user's own masked images in masks/ to data processing. Check for them
# before any stage deletes outputs, so a missing masks/ fails without side effects.
if [ "$mask" = true ] && [ "$process_runs" = true ] && ! compgen -G "$input_dir/masks/*" >/dev/null \
  && ! compgen -G "$input_dir/masks_distorted/*" >/dev/null; then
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
[ "$process_args_restored" != true ] || user_process_args=("${recorded_user_process_args[@]}")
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
preset_stem=${preset##*/}
preset_stem=${preset_stem%.sh}
preset_licences=()
if [ -n "$preset" ]; then
  preset_file=$(preset_path "$preset") || exit 1
  load_preset "$preset_file" || exit 1
  # A preset with a masker of its own makes the masks, unless process --mask says otherwise.
  if [ -n "$MASK" ] && [ "$mask_given" != true ] && [ "$process_runs" = true ]; then
    if own_masks; then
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
  if [ -n "$ENLARGE" ] && [ "$enlarge_given" != true ]; then
    # Data made for this preset keeps the size it was given, also when it has to be made again.
    if [ "$process_runs" = true ]; then
      [ "$data_stale$recorded_preset" = "true$preset_stem" ] || enlarge="$ENLARGE"
      [ "$enlarge" = off ] || preset_licences+=(psrt)
    elif [ "$train_skip" != true ] && reuses_dataset && [ "$recorded_preset" != "$preset_stem" ] \
      && [ "${recorded_enlarge:-off}" = off ]; then
      echo "[ERROR]: Preset $preset enlarges small photos, and the transforms.json in $input_dir was made" \
        "without that: process --overwrite, with the --mask it had, makes it again; process --enlarge off" \
        "trains on it as it is" >&2
      exit 1
    fi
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
if [ "${normal_prior:-none}" != none ] && uses_nerfstudio_trainer "$model"; then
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
# presets know what they are looking at.
if [ "$mask" = sam3 ] && [ "$process_runs" = true ]; then
  if [ ${#mask_prompts[@]} -eq 0 ] && [[ "$preset_stem" != miniature?(-best) ]]; then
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
# What this command asks of the training, before the run adds its own train args.
note_asked_train_args() {
  asked_train_args=("${train_args[@]}")
  [ -z "$normal_prior" ] || asked_train_args+=(--normal-prior "$normal_prior")
  [ -z "$dense_points" ] || asked_train_args+=(--dense-points "$dense_points")
}
note_asked_train_args
run_record settle-training "$exp_path" --late
run_exists=false run_finished=false slot_taken=false last_step=""
eval "$(run_record training "$exp_path")"
if [ "$slot_taken" = true ] && [ "$train_skip" != true ]; then
  echo "[ERROR]: $exp_path.previous was not made by mini-mesh, which keeps earlier trainings there; rename it" >&2
  exit 1
fi
train_anew=false
if [ "$train_skip" != true ] && { [ "$overwrite" = true ] || [ "$train_overwrite" = true ]; }; then
  train_anew=true
fi
# A resume with no step left starts no trainer: it would only write its settings over the run's.
steps_left=true
if [ "$train_resume" = true ] && [ -n "$last_step" ]; then
  end_step=$run_steps
  for ((i = 0; i < ${#train_args[@]} - 1; i++)); do
    case "${train_args[$i]}" in
      --trainer.max-num-iterations | --max-num-iterations) end_step=${train_args[$((i + 1))]} ;;
    esac
  done
  start_step=${train_resume_step:-$last_step}
  if [ -n "$end_step" ] && [ "$start_step" -ge $((end_step - 1)) ]; then
    steps_left=false
  fi
fi
differences=""
if [ "$train_anew" != true ] && [ "$run_exists" = true ] \
  && { [ "$train_resume" = true ] || [ "$train_skip" = true ] || [ "$run_finished" = true ]; }; then
  if [ "$train_skip" != true ] || [ "$export_skip" != true ]; then
    if [ "$process_runs" = true ] || [ "$data_stale" = true ]; then
      echo "[ERROR]: $exp_path was trained on data that this command makes again. Add train --overwrite to replace" \
        "it (without --resume or --skip), or train --name <new name> to train next to it." >&2
      exit 1
    fi
    run_record same-data "$exp_path" "$input_dir"
  fi
  if ! differences=$(run_record compare "$exp_path" --preset="$asked_preset" --model="$asked_model" \
    --steps="$steps" -- "${asked_train_args[@]}") && [ "$train_skip$train_resume" = falsefalse ]; then
    echo "[ERROR]: $exp_path holds a finished training with other settings ($differences)." \
      "train --name <new name> trains next to it, train --overwrite replaces it." >&2
    exit 1
  fi
fi
# A resumed training keeps the options it has, so that its record says what the trainer gets.
if [ "$train_resume$steps_left$train_skip$run_exists" = truetruefalsetrue ]; then
  resumed_args=() resumed_normal_prior="" resumed_dense_points=""
  eval "$(run_record resume-args "$exp_path" -- "${asked_train_args[@]}")"
  train_args=("${resumed_args[@]}" "${train_args[@]}")
  normal_prior=${normal_prior:-$resumed_normal_prior}
  dense_points=${dense_points:-$resumed_dense_points}
  [ -z "$resumed_dense_points" ] || require_dense_points
  [[ " ${train_args[*]} " != *" --fixed-light "* ]] || fixed_light=true
  note_asked_train_args
fi
# After the asked train args are noted: a prior that comes with the preset is recorded as the preset, like its CONFIG.
if [ -n "$preset" ] && [ -z "$normal_prior" ] && [ -n "$NORMAL_PRIOR" ]; then
  normal_prior="$NORMAL_PRIOR"
  if [ "$train_skip" != true ] && { [ "$run_finished" != true ] || [ "$train_anew" = true ]; }; then
    preset_licences+=("$NORMAL_PRIOR")
  fi
fi

# SfM reads the photos as they came: not the frames an earlier SfM undistorted or processing copied,
# which go with their model.
sfm_restores=false
if [ "$sfm_runs" = true ] && { [ "$data_stale" = true ] || [ ! -f "$input_dir/transforms.json" ]; }; then
  sfm_restores=true
fi
# images/ is made of the folder's own photos, also of the ones added since the last time.
link=false
if [ "$linked_photos" = true ] && { [ "$sfm_restores" = true ] || [ "$recorded_video_done" = false ] \
  || { [ ! -d "$input_dir/images" ] && [ ! -d "$input_dir/images_orig" ]; }; }; then
  link=true
fi
video_runs=false
if [ -f "$input_path" ] && [ "$video_skip" != true ] \
  && { [ "$video_redo" = true ] || { [ ! -d "$input_dir/images" ] && [ ! -d "$input_dir/images_orig" ]; }; }; then
  video_runs=true
fi
# Every file this run is going to replace has to be mini-mesh's own, before anything changes.
stages=()
[ "$link$video_runs" = falsefalse ] || stages+=(video)
[ "$sfm_restores" != true ] || stages+=(restore)
[ "$sfm_runs" != true ] || stages+=(sfm)
[ "$sfm_runs$sfm_undistort" != truetrue ] || stages+=(undistort)
[ "$process_runs" != true ] || stages+=(process)
[ "$train_skip" = true ] || [ -z "$dense_points" ] || stages+=(priors)
scales=3
for ((i = 0; i < ${#process_args[@]}; i++)); do
  case "${process_args[$i]//_/-}" in
    --num-downscales) scales=${process_args[$((i + 1))]:-3} ;;
    --num-downscales=*) scales=${process_args[$i]#*=} ;;
  esac
done
run_record check "$input_dir" "${stages[@]}" --scales "$scales"
if [ "$export_skip" != true ] && [ "$train_skip" != true ] && [ "$train_resume$steps_left" = truetrue ]; then
  run_record export-check "$exp_path"
elif [ "$train_skip$train_resume" = falsefalse ] && [ "$run_finished$train_anew" != truefalse ]; then
  run_record training-check "$exp_path"
fi
# From its first stage on the processed data is out of date, however this run ends.
stale=()
[ "$data_stale" != true ] || stale=(--stale)

# Set up logging if --mail is specified
if [ -n "$mail_addr" ]; then
  logfile="$input_dir/run.log"
  # tee stays when the run is stopped, so that the end of the log is written and mailed.
  exec > >(trap '' INT TERM HUP; exec tee -i -a "$logfile") 2>&1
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
if [ ${#preset_licences[@]} -gt 0 ]; then
  echo "[WARN]: Preset $preset uses models that grant no commercial use. For a model you will sell, add" \
    "process --enlarge off train --normal-prior marigold" >&2
  python3 "$script_dir/licences.py" "${preset_licences[@]}"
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

if [ "$link" = true ]; then
  run_record begin "$process_record" video "${stale[@]}"
  link_photos
  run_record end "$process_record" video
fi

if [ "$video_skip" = true ]; then
  stage_skip "Video" "by --skip"
elif [ -f "$input_path" ]; then
  if [ "$video_runs" = true ]; then
    stage_run "video"
    echo "Video args: ${video_args[*]}"
    run_record begin "$process_record" video "${stale[@]}"
    run_record clear "$input_dir" video
    run_cmd "$script_dir"/ffmpeg.sh "$input_path" "${video_args[@]}"
    run_record end "$process_record" video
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
    clear_args=()
    [ "$sfm_restores" != true ] || clear_args+=(--restore)
    if [ "$overwrite" = true ] || [ "$sfm_overwrite" = true ] || [ "$video_redo" = true ]; then
      clear_args+=(--fresh)
    fi
    run_record begin "$process_record" sfm "${stale[@]}" -- "${sfm_asked[@]}"
    run_record clear "$input_dir" sfm "${clear_args[@]}"
    run_cmd python3 "$script_dir/upright.py" "$input_dir/images"
    apply_sfm_auto_defaults
    echo "SFM args: ${sfm_args[*]}"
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
    run_record end "$process_record" sfm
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
    run_record begin "$process_record" process --mask="$mask" "${mask_prompts[@]/#/--prompt=}" \
      --camera-repair="$camera_repair" --mask-repair="$mask_repair" --enlarge="$enlarge" --preset="$preset" \
      "${user_process_args[@]/#/--user=}" -- "${process_args[@]}"
    run_record clear "$input_dir" process --scales "$scales"

    # After SfM this finds nothing. A model solved on turned photos (--skip) keeps its pixels.
    run_cmd python3 "$script_dir/upright.py" "$input_dir/images_orig" --keep-pixels

    process_data="$input_dir/images_orig"
    if [ "$mask" != none ]; then
      echo "Masking images using $mask"
      if [ "$mask" = rembg ] || [ "$mask" = sam3 ]; then
        # A mask left from a dropped frame has no photo, and an old one would hide a missing new one.
        run_record discard "$input_dir" masks
        run_record amend "$input_dir" masks
        mkdir "$input_dir/masks"
        echo "$mask" >"$input_dir/masks/.mini-mesh"
      else
        rm -f "$input_dir/masks/.mini-mesh"
        run_record release "$input_dir" masks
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
      run_cmd python3 -I -S - "$input_dir/transforms.json" <<'EOF'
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
    # Last on the data: the masks and cameras are checked on the photos as they are.
    if [ "$enlarge" != off ]; then
      run_cmd python3 "$script_dir/enlarge.py" "$input_dir/transforms.json" --mode "$enlarge"
    fi
    offer transforms "$input_dir/transforms.json"
    # The poses, SfM points, masks and their hull, to check before training: as one picture, and for
    # the viewer that started this run or as one HTML file.
    if ! run_cmd python3 "$script_dir/prep_viewer.py" "$input_dir/transforms.json" --picture "$input_dir/prep.jpg"; then
      echo "[WARN]: no picture of the masks and cameras; processing goes on without it"
    fi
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
    run_record end "$process_record" process
    stage_event "done"
  else
    output_skip "Data processing" "$input_dir/transforms.json"
  fi
fi

enter_stage train
echo "============================="
echo "          4. TRAIN           "
echo "============================="

if [ "$train_skip" = true ]; then
  stage_skip "Train" "by --skip"
elif [ "$steps_left" != true ]; then
  stage_skip "Train" "nothing left to train: step $start_step is the last of $end_step"
  [ -z "$differences" ] || echo "[WARN]: The training that is there has other settings: $differences"
else
  if [ "$run_finished" != true ] || [ "$train_anew" = true ] || [ "$train_resume" = true ]; then
    stage_run "train"
    if [ "$run_exists" = true ] && [ "$run_finished" != true ] && [ "$train_resume" != true ]; then
      echo "[WARN]: Training in $exp_path stopped before its last step; training again (train --resume continues from its last checkpoint instead)"
    fi
    if [ "$train_resume" = true ]; then
      resume_checkpoint_dir="$(training_checkpoint_dir "$model" "$exp_path")"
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
    normals_failed=false
    if [ "${normal_prior:-none}" != none ]; then
      prepare_normals "$normal_prior"
      add_normal_args "$normal_prior"
    elif may_add_normals; then
      add_normals_for_few_photos
    fi
    if [ -n "$dense_points" ]; then
      run_record amend "$input_dir" dense-points-roma transforms.json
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
    run_record settle "$input_dir"
    if [ "$train_anew" = true ] || [[ " ${train_args[*]}" != *load-dir* && " ${train_args[*]}" != *load-config* ]]; then
      run_record aside "$exp_path"
    fi
    run_record same-data "$exp_path" "$input_dir"
    start_training
    # train.sh knows when a soft surface ends the training.
    stop_if_soft=()
    if [ "$normals_failed" = false ] && may_add_normals; then
      stop_if_soft=(--stop-if-soft)
    fi
    status=0
    run_trainer "${stop_if_soft[@]}" || status=$?
    if [ "$status" = 87 ] && [ ${#stop_if_soft[@]} -gt 0 ]; then
      restart_with_normals
      status=0
      run_trainer || status=$?
    fi
    [ "$status" = 0 ] || exit "$status"
    trained=true
    run_record ended "$exp_path"
    run_record settle-training "$exp_path"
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
