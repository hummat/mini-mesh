#!/usr/bin/env bash
set -e

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=scripts/env.sh
source "$script_dir/env.sh"
# shellcheck source=scripts/colmap_model.sh
source "$script_dir/colmap_model.sh"
# shellcheck source=scripts/events.sh
source "$script_dir/events.sh"

CAMERA_MODEL="OPENCV"
CAMERAS=auto
MATCHER="exhaustive"
EXTRA=false
REFINE_PRINCIPAL_POINT=true
CONVERT_TXT=false
OVERWRITE=false
USE_GLOMAP=false
PAIR_PRIOR=none
FALLBACK=auto

NUM_THREADS=$(nproc)

promote_colmap_model() {
  local source_path="$1"
  local target_path="$2"
  local tmp_path
  tmp_path="$(dirname "$target_path")/.$(basename "$target_path").canonical.$$"
  rm -rf "$tmp_path"
  mkdir -p "$tmp_path"
  cp -a "$source_path"/. "$tmp_path"/
  rm -rf "$target_path"
  mv "$tmp_path" "$target_path"
}

canonicalize_sparse_model() {
  local sparse_path="$1"
  local components=()
  local component
  local component_count
  local largest_component=""
  local largest_count=-1
  local merge_candidate
  local merge_output
  local candidate_count
  local merged_count
  local failed_merges=0

  if valid_colmap_model "$sparse_path"; then
    return
  fi

  for component in "$sparse_path"/*; do
    if [[ -d "$component" ]] && valid_colmap_model "$component"; then
      components+=("$component")
    fi
  done

  if [[ ${#components[@]} -eq 0 ]]; then
    # The fallback takes an empty result too; the pair prior's gated mapping has none.
    if [ "${2:-}" = allow-empty ]; then
      return
    fi
    echo "[ERROR]: COLMAP did not produce a valid sparse model in $sparse_path" >&2
    exit 1
  fi

  for component in "${components[@]}"; do
    if ! component_count="$(registered_image_count "$component")"; then
      echo "[ERROR]: Failed to inspect COLMAP submodel $component" >&2
      exit 1
    fi
    echo "[INFO]: COLMAP submodel $(basename "$component") registered $component_count images"
    if (( component_count > largest_count )); then
      largest_count="$component_count"
      largest_component="$component"
    fi
  done

  if [[ ${#components[@]} -eq 1 ]]; then
    echo "[INFO]: Promoting COLMAP submodel $(basename "$largest_component") as canonical sparse model"
    promote_colmap_model "$largest_component" "$sparse_path"
    return
  fi

  echo "[WARN]: COLMAP produced ${#components[@]} disconnected sparse submodels; trying to merge them"
  merge_candidate="$(dirname "$sparse_path")/.sparse-merge-candidate.$$"
  rm -rf "$merge_candidate"
  mkdir -p "$merge_candidate"
  cp -a "$largest_component"/. "$merge_candidate"/
  candidate_count="$largest_count"

  for component in "${components[@]}"; do
    if [[ "$component" = "$largest_component" ]]; then
      continue
    fi
    merge_output="$(dirname "$sparse_path")/.sparse-merge-output.$$"
    rm -rf "$merge_output"
    mkdir -p "$merge_output"
    if colmap model_merger \
      --input_path1 "$merge_candidate" \
      --input_path2 "$component" \
      --output_path "$merge_output" \
      && valid_colmap_model "$merge_output"; then
      if merged_count="$(registered_image_count "$merge_output")" && (( merged_count > candidate_count )); then
        rm -rf "$merge_candidate"
        mv "$merge_output" "$merge_candidate"
        candidate_count="$merged_count"
        echo "[INFO]: Merged COLMAP submodel $(basename "$component"); canonical model has $candidate_count images"
      else
        failed_merges=$((failed_merges + 1))
        rm -rf "$merge_output"
        echo "[WARN]: Model merge for submodel $(basename "$component") did not increase registered image count; keeping current canonical candidate"
      fi
    else
      failed_merges=$((failed_merges + 1))
      rm -rf "$merge_output"
      echo "[WARN]: Model merge did not produce a valid model for submodel $(basename "$component"); keeping current canonical candidate"
    fi
  done

  if (( failed_merges > 0 )); then
    echo "[WARN]: Using largest mergeable COLMAP component with $candidate_count images; $failed_merges submodel(s) were left out"
  fi
  promote_colmap_model "$merge_candidate" "$sparse_path"
  rm -rf "$merge_candidate"
}

# --pair-prior: drop false pairs of the matched database "$DB" before the mapping. The pairs that a pose network
# puts under 45 degrees apart give a first model. Those alone cost precision, so all pairs whose own rotation
# agrees with that model stay for the final mapping.
filter_pairs_by_prior() {
  local pair_prior="$script_dir/pair_prior.py"
  work="$(dirname "$DB")/.pair-prior.$$"
  # rmdir: run.sh takes an existing sparse directory for a finished SfM, so a failed prior must not leave an empty one
  trap 'rm -rf "$work"; rmdir "$SPARSE" 2>/dev/null || true' EXIT
  mkdir -p "$work/sparse"
  if [ -n "${MONO_PRIORS_PYTHON:-}" ]; then
    "$MONO_PRIORS_PYTHON" "$pair_prior" poses "$IMAGES" "$work/rotations.npz"
  else
    uv run --script "$pair_prior" poses "$IMAGES" "$work/rotations.npz"
  fi
  cp "$DB" "$work/database.db"
  python3 "$pair_prior" gate "$work/database.db" "$work/rotations.npz"
  colmap mapper \
    --database_path "$work/database.db" \
    --image_path "$IMAGES" \
    --output_path "$work/sparse"
  canonicalize_sparse_model "$work/sparse"
  python3 "$pair_prior" consistent "$DB" "$work/sparse"
}

function show_help {
  echo "Usage: $0 <path-to-images> [options]"
  echo
  echo "Options:"
  echo "  --database_path <str>             Path to the COLMAP database file (default: <path-to-images>/../database.db)"
  echo "  --camera_model <str>              Camera model: SIMPLE_PINHOLE, PINHOLE, SIMPLE_RADIAL, RADIAL, OPENCV, FISHEYE (default: OPENCV)"
  echo "  --cameras <str>                   single: all images share one camera (zoom and lens). per-shot: one camera for"
  echo "                                    each shot or video, by file name (s01_0001.jpg from video --shots,"
  echo "                                    0001_clip_0001.jpg from scene.sh); without --fallback, which needs one camera."
  echo "                                    auto: per-shot for the frames of video --shots, else single (default)"
  echo "  --matcher <str>                   Matching method: exhaustive, sequential, vocab_tree (default: exhaustive)"
  echo "  --extra                           Set additional arguments for improved feature extraction and matching. No GPU support (slow), so without SiftGPU, which is not for commercial use."
  echo "  --refine_principal_point <bool>   Run bundle adjustment with principal point refinement (default: true)"
  echo "  --convert_txt                     Convert the model to TXT format after reconstruction"
  echo "  --overwrite                       Overwrite existing sparse directory without confirmation"
  echo "  --use_glomap                      Use GLOMAP mapper instead of COLMAP mapper if available"
  echo "  --pair-prior <str>                Repair a folded orbit around an object that repeats around its axis: drop"
  echo "                                    false image pairs using camera poses predicted by mapanything (default: none)."
  echo "                                    Needs the full image or uv; 84 frames need a 16 GB GPU, 60 fit on 12 GB"
  echo "  --fallback <str>                  Turntable fallback: map again with long focal lengths, then fit a ring model, or"
  echo "                                    fail saying why. auto: when under half of the photos get a pose, or a studio"
  echo "                                    turntable set (plain backdrop, names in order) gets wrong poses (default);"
  echo "                                    always: replace COLMAP's model however many it placed; none: off"
  echo "  --num_threads <int>               Number of threads to use for feature extraction and matching (default: all available)"
  echo "  --check-options                   Exit after checking the options; maps and removes nothing"
  echo "  --help                            Show this help message and exit"
  echo
  echo "This script automates the Structure-from-Motion (SfM) pipeline using COLMAP:"
  echo "1. Feature extraction from images"
  echo "2. Feature matching"
  echo "3. Sparse mapping (3D reconstruction)"
  echo "4. Bundle adjustment"
  echo
  echo "When under half of the photos get a pose, --fallback auto first runs COLMAP's mapper once more with the lens"
  echo "distortion held at zero, and leaves the principal point alone on that model. It takes the model when it holds"
  echo "90% of the photos and passes the fallback's checks; otherwise the turntable fallback follows."
  echo
  echo "Studio turntable photos taken with a very long lens defeat COLMAP's first guess of the focal length. The"
  echo "fallback needs their order from the file names: HH-AA (ring-step, e.g. 02-07.jpg) or one numbered sequence"
  echo "(01.jpg, 02.jpg, ...), each ring a full turn in equal steps of at least 8 photos, the camera level with the"
  echo "object or above it, a plain backdrop. No masks are needed. Without such names, or when no result passes its"
  echo "checks, the stage fails and leaves no sparse model; if COLMAP placed at least half of the photos, its model"
  echo "stays, with a warning."
  echo
  echo "With sfm --undistort, scripts/run.sh then undistorts the frames to pinhole cameras."
  echo
  echo "If GPU support is detected (via nvidia-smi), feature extraction and matching will use the GPU."
  exit 0
}

# Check if no arguments are provided
if [[ $# -eq 0 ]]; then
  show_help
fi

# Check if user wants help early
for arg in "$@"; do
  if [[ "$arg" == "--help" ]]; then
    show_help
  fi
done

IMAGES="$1"
DB=$(dirname "$IMAGES")/database.db
CHECK_OPTIONS=false
shift

while [[ $# -gt 0 ]]; do
  case "$1" in
    --database_path)
      DB="$2"
      shift 2
    ;;
    --camera_model)
      CAMERA_MODEL="$2"
      shift 2
    ;;
    --cameras)
      CAMERAS="$2"
      shift 2
    ;;
    --matcher)
      MATCHER="$2"
      shift 2
    ;;
    --extra)
      EXTRA=true
      shift
    ;;
    --refine_principal_point)
      REFINE_PRINCIPAL_POINT="$2"
      shift 2
    ;;
    --convert_txt)
      CONVERT_TXT=true
      shift
    ;;
    --overwrite)
      OVERWRITE=true
      shift
    ;;
    --num_threads)
      NUM_THREADS="$2"
      shift 2
    ;;
    --use_glomap)
      USE_GLOMAP=true
      shift
    ;;
    --pair-prior)
      PAIR_PRIOR="$2"
      shift 2
    ;;
    --fallback)
      FALLBACK="$2"
      shift 2
    ;;
    --check-options)
      CHECK_OPTIONS=true
      shift
    ;;
    --help)
      show_help
    ;;
    *)
      echo "[ERROR]: Unknown option: $1 (see --help)" >&2
      exit 1
    ;;
  esac
done

case "$PAIR_PRIOR" in
  none) ;;
  mapanything)
    if [ "$USE_GLOMAP" = true ] || [ "$MATCHER" != exhaustive ]; then
      echo "[ERROR]: --pair-prior needs the COLMAP mapper and --matcher exhaustive" >&2
      exit 1
    fi
    if [ -n "${MONO_PRIORS_PYTHON:-}" ] && [ ! -x "$MONO_PRIORS_PYTHON" ]; then
      echo "[ERROR]: sfm --pair-prior needs the priors venv, which only the full image has" >&2
      exit 1
    fi
  ;;
  *)
    echo "[ERROR]: Unknown pair prior: $PAIR_PRIOR (mapanything or none)" >&2
    exit 1
  ;;
esac

case "$FALLBACK" in
  auto|always|none) ;;
  *)
    echo "[ERROR]: Unknown fallback: $FALLBACK (auto, always or none)" >&2
    exit 1
  ;;
esac

case "$CAMERAS" in
  auto|single|per-shot) ;;
  *)
    echo "[ERROR]: Unknown cameras: $CAMERAS (auto, single or per-shot)" >&2
    exit 1
  ;;
esac

if [ "$CHECK_OPTIONS" = true ]; then
  exit 0
fi
if ! command -v colmap &> /dev/null; then
  echo "[ERROR]: COLMAP binary could not be found."
  exit 1
fi
if [ ! -d "$IMAGES" ]; then
  echo "[ERROR]: Image directory does not exist: $IMAGES"
  exit 1
fi

USE_GPU=false
if ! [ "$EXTRA" = true ]; then
  # Attempt to detect GPU support
  # A simple heuristic: if `nvidia-smi` is available and returns a GPU count > 0, assume GPU support.
  if command -v nvidia-smi &> /dev/null; then
    GPU_COUNT=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)
    if [ "$GPU_COUNT" -gt 0 ]; then
      USE_GPU=true
    echo "[INFO]: GPU detected. Using GPU for feature extraction and matching."
    fi
  fi
fi

MAPPER_CMD="colmap mapper"
if [ "$USE_GLOMAP" = true ]; then
  if command -v glomap &> /dev/null; then
    MAPPER_CMD="glomap mapper"
  else
    echo "[ERROR]: GLOMAP binary could not be found."
    exit 1
  fi
fi

# One list of images per camera; none when all share one.
camera_lists=()
if [ "$CAMERAS" != single ]; then
  lists_dir="$(dirname "$DB")/.cameras.$$"
  trap 'rm -rf "$lists_dir"' EXIT
  python3 "$script_dir/shots.py" "$IMAGES" "$lists_dir" --cameras "$CAMERAS" || exit 1
  if [ -d "$lists_dir" ]; then
    camera_lists=("$lists_dir"/*.txt)
    echo "[INFO]: ${#camera_lists[@]} shots, each with its own camera (--cameras single: one for all)"
    if [ "$FALLBACK" = always ]; then
      echo "[ERROR]: --fallback always needs all photos from one camera (--cameras single)" >&2
      exit 1
    fi
    FALLBACK=none
  fi
fi

SPARSE="$(dirname "$DB")/sparse"
if [ -d "$SPARSE" ]; then
  if [ "$OVERWRITE" != true ]; then
    read -r -p "[WARNING]: Directory '$SPARSE' already exists. Continue? (y/N): " confirm
    if ! [[ "$confirm" =~ ^[Yy]$ ]]; then
      exit 0
    fi
  else
    [ -f "$DB" ] && rm "$DB"
    rm -rf "$SPARSE"
    mkdir -p "$SPARSE"
  fi
else
  mkdir -p "$SPARSE"
fi

echo "[INFO]: Using $NUM_THREADS threads for feature extraction and matching."

image_count=$(find "$IMAGES" -maxdepth 1 -type f | wc -l)
# Every call with single_camera adds one camera to the database, for the images it reads.
extract_features() {
  watched colmap features -- colmap feature_extractor \
    --database_path "$DB" \
    --image_path "$IMAGES" \
    --ImageReader.camera_model "$CAMERA_MODEL" \
    --ImageReader.single_camera=true \
    --SiftExtraction.estimate_affine_shape="$EXTRA" \
    --SiftExtraction.domain_size_pooling="$EXTRA" \
    --FeatureExtraction.use_gpu="$USE_GPU" \
    --FeatureExtraction.num_threads="$NUM_THREADS" \
    "$@"
}
if [ ${#camera_lists[@]} -eq 0 ]; then
  extract_features
else
  for list in "${camera_lists[@]}"; do
    extract_features --image_list_path "$list"
  done
  rm -rf "$lists_dir"
fi

watched colmap matching -- colmap "${MATCHER}_matcher" \
  --database_path "$DB" \
  --FeatureMatching.guided_matching="$EXTRA" \
  --FeatureMatching.use_gpu="$USE_GPU" \
  --FeatureMatching.num_threads="$NUM_THREADS"

if [ "$PAIR_PRIOR" != none ]; then
  filter_pairs_by_prior
fi

# For the viewer COLMAP's mapper writes the model it has so far about every 15th of the frames;
# writing it changes nothing in the reconstruction. GLOMAP solves all cameras at once.
snapshot_args=()
watch_args=()
if [[ -n "${MINI_MESH_ATTEMPT_DIR:-}" && "$USE_GLOMAP" != true ]] \
  && [[ "$(colmap mapper -h 2>&1)" == *--Mapper.snapshot_path* ]]; then
  snapshot_dir="$MINI_MESH_ATTEMPT_DIR/snapshots"
  mkdir -p "$snapshot_dir"
  snapshot_args=(
    --Mapper.snapshot_path "$snapshot_dir"
    --Mapper.snapshot_frames_freq "$((image_count > 75 ? image_count / 15 : 5))"
  )
  watch_args=(--snapshots "$snapshot_dir")
fi
# A shot has few photos to tell its lens distortion from, and COLMAP's mapper lets it run away: on six
# shots of a miniature it placed 10 of 108 photos, and all with the distortion held at zero. The bundle
# adjustment below frees it on the finished model.
held_args=()
if [ ${#camera_lists[@]} -gt 0 ] && [ "$USE_GLOMAP" != true ]; then
  held_args=(--Mapper.ba_refine_extra_params 0)
fi
mapper_status=0
# shellcheck disable=SC2086  # MAPPER_CMD is two words
watched colmap mapping --total "$image_count" "${watch_args[@]}" -- $MAPPER_CMD \
  --database_path "$DB" \
  --image_path "$IMAGES" \
  --output_path "$SPARSE" \
  "${snapshot_args[@]}" "${held_args[@]}" || mapper_status=$?

# The mapper fails when it finds no first image pair, which the fallback can still repair.
replaced=false
retried=false
if [ "$FALLBACK" = none ]; then
  if [ "$mapper_status" -ne 0 ]; then
    exit "$mapper_status"
  fi
  canonicalize_sparse_model "$SPARSE"
else
  canonicalize_sparse_model "$SPARSE" allow-empty
  registered=0
  if valid_colmap_model "$SPARSE"; then
    registered=$(registered_image_count "$SPARSE")
  fi
  # A small object on a blank backdrop can let the lens distortion run away on the mapper's first two
  # photos, after which no other photo fits. Map once more with it held at zero; the bundle adjustment
  # below frees it on the finished model. Pinhole cameras have none to hold.
  if [ "$FALLBACK" = auto ] && [ "$USE_GLOMAP" != true ] && [[ "$CAMERA_MODEL" != *PINHOLE ]] \
    && ((2 * registered < image_count)); then
    echo "[WARN]: SfM registered $registered of $image_count photos; mapping again without lens distortion"
    retry="$(dirname "$DB")/.sfm-retry.$$"
    rm -rf "$retry"
    mkdir -p "$retry"
    # A failure leaves no model, and the fallback follows as before.
    watched colmap mapping --total "$image_count" "${watch_args[@]}" -- colmap mapper \
      --database_path "$DB" \
      --image_path "$IMAGES" \
      --output_path "$retry" \
      "${snapshot_args[@]}" \
      --Mapper.ba_refine_extra_params 0 || true
    canonicalize_sparse_model "$retry" allow-empty
    if valid_colmap_model "$retry" \
      && python3 "$script_dir/sfm_fallback.py" "$DB" "$IMAGES" "$retry" --accept; then
      rm -rf "$SPARSE"
      mv "$retry" "$SPARSE"
      registered=$(registered_image_count "$SPARSE")
      retried=true
    fi
    rm -rf "$retry"
  fi
  # Under half of the photos is no use for reconstruction. From half up COLMAP's model stays, so that
  # ordinary captures with some bad frames keep their result.
  if [ "$FALLBACK" = always ] || ! valid_colmap_model "$SPARSE" || ((2 * registered < image_count)); then
    echo "[WARN]: SfM registered $registered of $image_count photos; running the turntable fallback"
    # run.sh takes an existing sparse directory for a finished SfM, so a failed fallback leaves none.
    if ! python3 "$script_dir/sfm_fallback.py" "$DB" "$IMAGES" "$SPARSE"; then
      rm -rf "$SPARSE"
      exit 1
    fi
    replaced=true
  else
    echo "[INFO]: SfM registered $registered of $image_count photos; no fallback needed"
  fi
fi

# The fallback's model is adjusted already, with a lens that another round would let drift.
if [ "$replaced" = false ]; then
  colmap bundle_adjuster \
    --input_path "$SPARSE" \
    --output_path "$SPARSE"

  # A set that needed the second mapping does not determine the principal point: freeing it turned
  # the cameras of two rendered figures by 1 to 4 degrees. Nor do the few photos of one shot.
  if [ "$REFINE_PRINCIPAL_POINT" = true ] && [ "$retried" = false ] && [ ${#camera_lists[@]} -eq 0 ]; then
    colmap bundle_adjuster \
      --input_path "$SPARSE" \
      --output_path "$SPARSE" \
      --BundleAdjustment.refine_principal_point=true
  fi

  # A long lens can also make COLMAP place every photo of a turntable set wrongly. The fallback
  # looks at the finished model, leaves anything but a studio set alone, and replaces the model only
  # with a better one.
  if [ "$FALLBACK" != none ]; then
    python3 "$script_dir/sfm_fallback.py" "$DB" "$IMAGES" "$SPARSE" --verify \
      || echo "[WARN]: The check for wrong turntable poses did not finish; keeping COLMAP's poses" >&2
  fi
fi

# A turntable photo SfM left out still has matches that say where its camera was.
if [ "$FALLBACK" != none ]; then
  python3 "$script_dir/camera_place.py" "$DB" "$SPARSE" \
    || echo "[WARN]: Placing the left-out turntable photos did not finish; keeping the model" >&2
fi

python3 "$script_dir/sfm_coverage.py" "$IMAGES" "$SPARSE" \
  || echo "[WARN]: Counting the photos without a pose did not finish" >&2

if [ "$CONVERT_TXT" = true ]; then
  colmap model_converter \
    --input_path "$SPARSE" \
    --output_path "$SPARSE" \
    --output_type TXT
fi
