#!/usr/bin/env bash
# Preset lookup and loading for run.sh, train.sh and presets.py. A preset is a shell file that sets
# the variables config/object.sh describes; a bare name is config/<name>.sh, a path with `/` a
# custom file. Files are sourced as shell, so a bare name never resolves against the working
# directory (the user's data mount in Docker).

preset_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/../config" && pwd)"

# The presets run.sh picks when train --preset and --model are both absent.
default_masked_preset=object
default_unmasked_preset=unmasked

preset_names() {
  local path
  for path in "$preset_dir"/*.sh; do
    path="${path##*/}"
    [ "$path" = defaults.sh ] || printf '%s\n' "${path%.sh}"
  done | LC_ALL=C sort
}

# preset_path NAME|PATH: the preset's file, or an error naming the bundled presets.
preset_path() {
  if [[ "$1" == */* ]]; then
    if [ -f "$1" ]; then
      printf '%s\n' "$1"
      return
    fi
  elif [ "$1" != defaults ] && [ -f "$preset_dir/$1.sh" ]; then
    printf '%s\n' "$preset_dir/$1.sh"
    return
  fi
  echo "[ERROR]: Preset '$1' not found; bundled presets: $(preset_names | paste -sd ' '), or a file path containing '/'" >&2
  return 1
}

# load_preset PATH: set the preset's variables in the calling shell.
load_preset() {
  PURPOSE="" EVIDENCE="" MODEL="" MASKS="" MASK="" STEPS="" HULL_PHOTOS="" ENLARGE="" NORMAL_PRIOR=""
  SCHEDULE=() PROCESS=() CONFIG=() EXPORT=()
  # shellcheck disable=SC1090
  if ! source "$1"; then
    echo "[ERROR]: Failed to source preset $1" >&2
    return 1
  fi
  if [ -z "$MODEL" ] || ! [[ "$STEPS" =~ ^[1-9][0-9]*$ ]]; then
    echo "[ERROR]: Preset $1 must set MODEL and STEPS (a positive integer)" >&2
    return 1
  fi
}

# scaled_schedule STEPS OPTION FRACTION[:CAP]...: each OPTION with FRACTION (a decimal or a/b) of
# STEPS, rounded to a whole step and at most CAP, one word per line.
scaled_schedule() {
  local steps="$1"
  shift
  while [ $# -ge 2 ]; do
    printf '%s\n' "$1"
    awk -v f="$2" -v n="$steps" 'BEGIN {
      has_cap = split(f, c, ":") > 1
      if (split(c[1], p, "/") < 2) p[2] = 1
      v = int(p[1] * n / p[2] + 0.5)
      if (has_cap && v > c[2] + 0) v = c[2] + 0
      printf "%d\n", v
    }'
    shift 2
  done
}

# masked_photos TRANSFORMS: how many photos the data has if they are masked, else 0. Few photos change how the
# surface trains.
masked_photos() {
  python3 -c 'import json, sys
data = json.load(open(sys.argv[1]))
print(len(data.get("frames", [])) if data.get("fg_mask_from_alpha") else 0)' "$1"
}

# The normal prior's decay end: halfway through the run, at most 5000 steps, as in every
# measured run (10k and 20k steps both decayed by step 5000).
prior_decay_end() {
  local half=$(($1 / 2))
  echo $((half < 5000 ? half : 5000))
}

# train --fixed-light, for photos taken under one light fixed to the object: the exposure and white balance of each
# photo (PPISP) in place of the appearance embedding, which gives every photo a light of its own.
FIXED_LIGHT_ARGS=(
  --pipeline.model.use-ppisp True
  --pipeline.model.sdf-field.use-appearance-embedding False
)
FIXED_LIGHT_SCHEDULE=(--optimizers.ppisp.scheduler.max-steps 1)

# check_fixed_light MODEL PRESET ARG...: fails with the reason unless train --fixed-light can train MODEL as PRESET
# and no ARG, of the preset or the train args, sets one of its options otherwise.
check_fixed_light() {
  local model="$1" preset="$2" i want value
  shift 2
  if [ "$model" != neus-grid ] && [ "$model" != neus-facto ]; then
    echo "[ERROR]: train --fixed-light is for the surface presets, not $model" \
      "(splats learn the exposure per photo with --pipeline.model.use-ppisp True)" >&2
    return 1
  fi
  if [ -z "$preset" ]; then
    echo "[ERROR]: train --fixed-light needs a preset: it scales a schedule to the preset's steps" >&2
    return 1
  fi
  local args=("$@")
  for ((i = 0; i < ${#args[@]}; i++)); do
    for ((want = 0; want < ${#FIXED_LIGHT_ARGS[@]}; want += 2)); do
      case "${args[i]}" in
        "${FIXED_LIGHT_ARGS[want]}") value="${args[i + 1]:-}" ;;
        "${FIXED_LIGHT_ARGS[want]}"=*) value="${args[i]#*=}" ;;
        *) continue ;;
      esac
      if [ "$value" != "${FIXED_LIGHT_ARGS[want + 1]}" ]; then
        echo "[ERROR]: train --fixed-light sets ${FIXED_LIGHT_ARGS[want]} ${FIXED_LIGHT_ARGS[want + 1]}," \
          "but it is also set to '$value'; drop one of the two" >&2
        return 1
      fi
    done
  done
  if ! python3 -c 'import sys, importlib.util as u
sys.exit(not u.find_spec("sdfstudio.model_components.lib_ppisp"))' 2>/dev/null; then
    echo "[ERROR]: train --fixed-light needs a newer sdfstudio fork, with PPISP for surfaces; in Docker," \
      "MINI_MESH_SDFSTUDIO_SRC can mount such a checkout" >&2
    return 1
  fi
}

# Nerfstudio trains NeRF and splat methods (ns-train); everything else is an sdfstudio SDF model.
uses_nerfstudio_trainer() {
  [[ "$1" == *nerf* ]] || [[ "$1" == *splat* ]] || [[ "$1" == *ngp* ]]
}
