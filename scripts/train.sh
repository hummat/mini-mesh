#!/usr/bin/env bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=scripts/env.sh
source "$SCRIPT_DIR/env.sh"
# shellcheck source=scripts/preset.sh
source "$SCRIPT_DIR/preset.sh"
# shellcheck source=scripts/events.sh
source "$SCRIPT_DIR/events.sh"

if [ $# -lt 3 ]; then
  echo "ERROR: Missing required arguments"
  echo "Usage: $0 MODEL_NAME EXP_NAME DATA_DIR [--preset NAME|PATH] [--steps N] [trainer args...]"
  exit 1
fi

start_time="$(date +%s)"
echo "============================="
echo "         JOB INFO            "
echo "============================="
echo "Job started on:    $start_time"
echo "Current directory: $(pwd)"
echo "Current user:      $(whoami)"
echo "Python version:    $(python -c 'import sys; print(sys.version)')"

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi
else
  echo "[ERROR] nvidia-smi not found, unable to display GPU status."
  exit 1
fi

MODEL_NAME="$1"
EXP_NAME="$2"
DATA_DIR="$3"
shift 3

# --preset, --steps, --live-* and --stop-if-soft are train.sh's own; every other argument goes to the trainer or
# dataparser. --live-* configure what a run started from the browser viewer reports while it trains. With
# --stop-if-soft a surface that needs normals (see below) ends with exit code 87, and run.sh computes them.
PRESET=""
STEPS_OVERRIDE=""
FIXED_LIGHT=false
STOP_IF_SOFT=false
LIVE_ARGS=()
TRAIN_ARGS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --preset)
      PRESET="$2"
      shift 2
      ;;
    --steps)
      STEPS_OVERRIDE="$2"
      shift 2
      ;;
    --fixed-light)
      FIXED_LIGHT=true
      shift
      ;;
    --stop-if-soft)
      STOP_IF_SOFT=true
      shift
      ;;
    --live-train-share|--live-snapshots|--live-snapshot-every)
      LIVE_ARGS+=("--live.${1#--live-}" "$2")
      shift 2
      ;;
    *)
      TRAIN_ARGS+=("$1")
      shift
      ;;
  esac
done

if [ "$MODEL_NAME" = splatfacto-w ]; then
  echo "[ERROR] splatfacto-w requires the plugin's splatfactow_dataparser and Phototourism/Nerf-W data layout." >&2
  echo "        mini-mesh produces Nerfstudio data; use --model splatfacto-w-light instead." >&2
  exit 1
fi

# ns-train names the run folder after the method, and these variants call themselves like the small
# one: their runs would replace each other, and export would look elsewhere.
case "$MODEL_NAME" in
  nerfacto-big|nerfacto-huge|splatfacto-big) TRAIN_ARGS=(--method-name "$MODEL_NAME" "${TRAIN_ARGS[@]}") ;;
esac

# The preset's trainer arguments, led by its length and its schedule ends scaled to that length.
# Without a preset the method trains with its own configuration and defaults.sh.
CONFIG=()
if [ -n "$PRESET" ]; then
  preset_file="$(preset_path "$PRESET")" || exit 1
  load_preset "$preset_file" || exit 1
  if [ "$MODEL" != "$MODEL_NAME" ]; then
    echo "[ERROR] Preset $PRESET trains $MODEL, not $MODEL_NAME" >&2
    exit 1
  fi
  steps="${STEPS_OVERRIDE:-$STEPS}"
  if ! [[ "$steps" =~ ^[1-9][0-9]*$ ]]; then
    echo "[ERROR] --steps needs a positive integer, not '$steps'" >&2
    exit 1
  fi
  # Both trainers run steps 0 to max-num-iterations - 1 and save the last one.
  length_option=--trainer.max-num-iterations
  if uses_nerfstudio_trainer "$MODEL_NAME"; then
    length_option=--max-num-iterations
  fi
  if [ "$FIXED_LIGHT" = true ]; then
    check_fixed_light "$MODEL_NAME" "$PRESET" "${CONFIG[@]}" "${TRAIN_ARGS[@]}" || exit 1
    SCHEDULE+=("${FIXED_LIGHT_SCHEDULE[@]}")
    CONFIG+=("${FIXED_LIGHT_ARGS[@]}")
  fi
  mapfile -t schedule < <(scaled_schedule "$steps" "${SCHEDULE[@]}")
  CONFIG=("$length_option" "$steps" "${schedule[@]}" "${CONFIG[@]}")
  echo "[INFO] Preset $PRESET ($preset_file): $MODEL_NAME for $steps steps"
elif [ -n "$STEPS_OVERRIDE" ]; then
  echo "[ERROR] --steps needs a preset: it scales the preset's schedule ends" >&2
  exit 1
else
  if [ "$FIXED_LIGHT" = true ]; then
    check_fixed_light "$MODEL_NAME" "" || exit 1
  fi
  echo "[INFO] No preset; $MODEL_NAME trains with its own configuration and defaults.sh"
fi
# shellcheck source=config/defaults.sh
if ! source "$preset_dir/defaults.sh"; then  # Defines DEFAULTS and DATA_DEFAULTS arrays
  echo "[ERROR] Failed to source $preset_dir/defaults.sh" >&2
  exit 1
fi

# Route arguments to trainer (ARGS/CONFIG_ARGS) or dataparser (DATA_ARGS/DATA_CONFIG_ARGS)
route_args() {
  local -n _trainer_out=$1
  local -n _data_out=$2
  shift 2
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --downscale-factor|--scale-factor|--object-radius|--center-method|--auto-scale-poses|--orientation-method|--train-split-fraction)
        _data_out+=("$1")
        shift
        if [[ $# -gt 0 && ! "$1" =~ ^-- ]]; then
            _data_out+=("$1")
            shift
        fi
        ;;
      --*scale*|--*center*|--*orientation*|--*split*)
        echo "[WARNING] '$1' looks like a data argument but doesn't match known patterns. Routing to trainer." >&2
        _trainer_out+=("$1")
        shift
        ;;
      *)
        _trainer_out+=("$1")
        shift
        ;;
    esac
  done
}

find_command_option_value() {
  local option="$1"
  local value=""
  local i=0
  while [[ $i -lt ${#COMMAND[@]} ]]; do
    if [[ "${COMMAND[$i]}" = "$option" && $((i + 1)) -lt ${#COMMAND[@]} ]]; then
      value="${COMMAND[$((i + 1))]}"
      i=$((i + 2))
    else
      i=$((i + 1))
    fi
  done
  printf '%s\n' "$value"
}

find_array_option_value() {
  local option="$1"
  shift
  local value=""
  while [[ $# -gt 0 ]]; do
    if [[ "$1" = "$option" && $# -gt 1 ]]; then
      value="$2"
      shift 2
    else
      shift
    fi
  done
  printf '%s\n' "$value"
}

enable_explicit_near_far_override_if_requested() {
  if [[ -n "$(find_array_option_value --pipeline.model.overwrite-near-far-plane "${CONFIG_ARGS[@]}" "${ARGS[@]}")" ]]; then
    return
  fi
  if [[ -n "$(find_array_option_value --pipeline.model.near-plane "${CONFIG_ARGS[@]}" "${ARGS[@]}")" ]] \
    || [[ -n "$(find_array_option_value --pipeline.model.far-plane "${CONFIG_ARGS[@]}" "${ARGS[@]}")" ]]; then
    ARGS+=("--pipeline.model.overwrite-near-far-plane" "True")
  fi
}

ARGS=()
DATA_ARGS=()
route_args ARGS DATA_ARGS "${TRAIN_ARGS[@]}"

# Also route CONFIG array (from config file) through the same logic
CONFIG_ARGS=()
DATA_CONFIG_ARGS=()
route_args CONFIG_ARGS DATA_CONFIG_ARGS "${CONFIG[@]}"

enable_explicit_near_far_override_if_requested

if [[ "$(find_array_option_value --vis "${CONFIG_ARGS[@]}" "${ARGS[@]}")" = viewer ]] \
  && [[ -z "$(find_array_option_value --viewer.quit-on-train-completion "${CONFIG_ARGS[@]}" "${ARGS[@]}")" ]]; then
  ARGS+=("--viewer.quit-on-train-completion" "True")
fi

# given NAMES: whether the preset or the user sets one of these trainer options (a regular expression).
given() {
  local all_args=" ${CONFIG_ARGS[*]} ${ARGS[*]} "
  [[ "${all_args//_/-}" =~ " --"($1)[\ =] ]]
}

masked=false
! grep -Eqs '"fg_mask_from_alpha": *true' "$DATA_DIR/transforms.json" || masked=true
# neus-grid draws most of its rays from the masks.
if [ "$MODEL_NAME" = neus-grid ] && [ "$masked" = false ] && ! given pipeline.datamanager.train-fg-sample-fraction; then
  CONFIG_ARGS+=(--pipeline.datamanager.train-fg-sample-fraction 0)
fi

# From few photos the surface often never finds the object when it starts from a sphere, and from photos that are
# one low ring (one_ring.py) it often loses the base, so the object presets then start it from the visual
# hull of the masks. The user's own --pipeline.model.hull-init wins.
if [ -n "${HULL_PHOTOS:-}" ] && [ -f "$DATA_DIR/transforms.json" ] && ! given pipeline.model.hull-init; then
  photos="$(python3 -c 'import json, sys
data = json.load(open(sys.argv[1]))
print(len(data.get("frames", [])) if data.get("fg_mask_from_alpha") else 0)' "$DATA_DIR/transforms.json")"
  hull_reason=""
  if [ "$photos" -gt 0 ] && [ "$photos" -le "$HULL_PHOTOS" ]; then
    hull_reason="$photos photos (at most $HULL_PHOTOS)"
  elif [ "$photos" -gt 0 ] && [ "$MODEL_NAME" = neus-grid ]; then
    ring="$(python3 "$SCRIPT_DIR/one_ring.py" "$DATA_DIR/transforms.json")"
    [ -z "$ring" ] || hull_reason="All photos from one height ($ring)"
  fi
  if [ -n "$hull_reason" ]; then
    if python -c 'import sys, importlib.util as u; sys.exit(not u.find_spec("sdfstudio.model_components.visual_hull"))' \
      2>/dev/null; then
      CONFIG_ARGS+=(--pipeline.model.hull-init True)
      echo "[INFO] $hull_reason: the surface starts from the masks' visual hull;" \
        "--pipeline.model.hull-init False starts it from a sphere"
    else
      echo "[WARN] $hull_reason: this sdfstudio cannot start from the masks' visual hull (it needs the fork at" \
        "v0.13.0 or later), so parts of the object may go missing" >&2
    fi
  fi
fi

# The surface of neus-grid on masked data may still be soft at step 2000. The fork decides that and ends the training:
# - Fog after a start from a sphere (stop_on_fog, exit code 86) trains once more from the masks' visual hull, below. A
#   hull-init of the user or of HULL_PHOTOS rules that out.
# - Otherwise, fog or not (stop_on_soft, exit code 87), run.sh trains once more with a normal prior. A prior rules that
#   out, so nothing restarts more than twice.
# Neither happens with a stop-on-* of the user or a loaded checkpoint or config.
fork_has() {
  python -c 'import sys, importlib.util as u
spec = u.find_spec("sdfstudio.models.neus")
sys.exit(not spec or sys.argv[1] + ":" not in open(spec.origin).read())' "$1" 2>/dev/null
}
restart_on_fog=false
if [ "$MODEL_NAME" = neus-grid ] && [ "$masked" = true ] \
  && ! given 'pipeline.model.stop-on-(fog|soft)|trainer.load-[a-z]+'; then
  if ! given pipeline.model.hull-init && fork_has stop_on_fog; then
    restart_on_fog=true
    CONFIG_ARGS+=(--pipeline.model.stop-on-fog True)
  fi
  if [ "$STOP_IF_SOFT" = true ] && ! given pipeline.model.mono-normal-loss-mult && fork_has stop_on_soft; then
    CONFIG_ARGS+=(--pipeline.model.stop-on-soft True)
  fi
fi

# The viewer's supervisor names the attempt; the trainer's live hook then reports metrics and
# evaluation images there and serves previews on a socket.
TRAINER=sdfstudio
uses_nerfstudio_trainer "$MODEL_NAME" && TRAINER=nerfstudio
if [ -z "$MINI_MESH_ATTEMPT_DIR" ]; then
  LIVE_ARGS=()
elif python -c 'import sys, importlib.util as u; sys.exit(not u.find_spec(sys.argv[1]))' "$TRAINER.engine.live"; then
  LIVE_ARGS+=(--live.attempt-dir "$MINI_MESH_ATTEMPT_DIR")
  [ -z "$MINI_MESH_LIVE_DIR" ] || LIVE_ARGS+=(--live.socket "$MINI_MESH_LIVE_DIR/live.sock")
else
  LIVE_ARGS=()
  echo "[WARN] This $TRAINER has no live hook: the app shows no curves or previews" >&2
fi

# Debug: show argument routing
[[ ${#DATA_ARGS[@]} -gt 0 ]] && echo "[DEBUG] Data args (CLI): ${DATA_ARGS[*]}"
[[ ${#DATA_CONFIG_ARGS[@]} -gt 0 ]] && echo "[DEBUG] Data args (config): ${DATA_CONFIG_ARGS[*]}"

if uses_nerfstudio_trainer "$MODEL_NAME"; then
  if [[ "$MODEL_NAME" == *splat* ]]; then
    NS_DEFAULTS=("${SPLAT_DEFAULTS[@]}")
  else
    NS_DEFAULTS=("${NERF_DEFAULTS[@]}")
  fi
  COMMAND=(
    ns-train
    "$MODEL_NAME"
    --output-dir "$DATA_DIR/train"
    --experiment-name "$EXP_NAME"
    "${NS_DEFAULTS[@]}"
    "${LIVE_ARGS[@]}"
    "${CONFIG_ARGS[@]}"
    "${ARGS[@]}"
    nerfstudio-data
    --data "$DATA_DIR"
    "${NS_DATA_DEFAULTS[@]}"
    "${DATA_CONFIG_ARGS[@]}"
    "${DATA_ARGS[@]}"
  )
else
  COMMAND=(
    sdf-train
    "$MODEL_NAME"
    --output-dir "$DATA_DIR/train"
    --experiment-name "$EXP_NAME"
    "${DEFAULTS[@]}"
    "${LIVE_ARGS[@]}"
    "${CONFIG_ARGS[@]}"
    "${ARGS[@]}"
    nerfstudio-data
    --data "$DATA_DIR"
    "${DATA_DEFAULTS[@]}"
    "${DATA_CONFIG_ARGS[@]}"
    "${DATA_ARGS[@]}"
  )
fi

if [[ "$(find_command_option_value --vis)" = viewer && -z "${TORCH_COMPILE_DISABLE+x}" ]]; then
  export TORCH_COMPILE_DISABLE=1
  echo "[INFO] Disabled torch.compile for viewer mode to avoid Nerfstudio render-thread compile interrupts."
fi

run_trainer() {
  if [ -z "$SLURM_JOB_NAME" ]; then
    echo "[INFO] Running LOCALLY with COMMAND:" "${COMMAND[@]}"
    "${COMMAND[@]}"
  else
    echo "============================="
    echo "        SLURM INFO           "
    echo "============================="
    echo "Node List:         $SLURM_NODELIST"
    echo "Job ID:            $SLURM_JOB_ID"
    echo "Job Name:          $SLURM_JOB_NAME"
    echo "Partition:         $SLURM_JOB_PARTITION"
    echo "Submit directory:  $SLURM_SUBMIT_DIR"
    echo "Submit host:       $SLURM_SUBMIT_HOST"
    echo "Nodes:             $SLURM_JOB_NUM_NODES"
    echo "Tasks per node:    $SLURM_NTASKS_PER_NODE"
    if [ "$SLURM_JOB_NAME" = "interactive" ]; then
      echo "[INFO] Running INTERACTIVELY with COMMAND:" "${COMMAND[@]}"
      "${COMMAND[@]}"
    else
      echo "[INFO] Running on SLURM with COMMAND: srun" "${COMMAND[@]}"
      srun "${COMMAND[@]}"
    fi
  fi
}

status=0
run_trainer || status=$?
if [ "$status" = 86 ] && [ "$restart_on_fog" = true ]; then
  echo
  echo "[WARN] Started from a sphere, the surface is still a soft fog: training starts once again, from the masks'" \
    "visual hull (--pipeline.model.hull-init True). train --pipeline.model.hull-init False keeps the sphere."
  emit notice "text=The surface was still a soft fog after 2,000 steps, so the training started again from the outlines in the masks."
  # Nothing of the first attempt may be resumed or taken for the second. Exports of earlier runs stay, and
  # run.sh has set aside the checkpoints of a cut-off training.
  timestamp="$(find_command_option_value --timestamp)"
  if [ -n "$timestamp" ]; then
    run_dir="$(find_command_option_value --output-dir)/$(find_command_option_value --experiment-name)"
    run_dir+="/$MODEL_NAME/$timestamp"
    rm -f "$run_dir"/sdfstudio_models/step-*.ckpt "$run_dir/config.yml" "$run_dir/dataparser_transforms.json" \
      "$run_dir"/events.out.tfevents.*
  fi
  # The second attempt swaps stop-on-fog True for hull-init True.
  for i in "${!COMMAND[@]}"; do
    if [ "${COMMAND[i]}" = --pipeline.model.stop-on-fog ]; then
      COMMAND[i]=--pipeline.model.hull-init
    fi
  done
  run_trainer
elif [ "$status" != 0 ]; then
  exit "$status"
fi

end_time="$(date +%s)"
echo
echo "Job ended on $(date)"
echo "Job execution took $((end_time - start_time)) seconds"
