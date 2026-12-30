#!/usr/bin/env bash
set -e

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=scripts/env.sh
source "$script_dir/env.sh"
# shellcheck source=scripts/colmap_model.sh
source "$script_dir/colmap_model.sh"

# When mapping starts more than one model, HLoc can keep the wrong one in sparse/: it takes the index of the
# largest model in creation order, while COLMAP numbers the folders in sparse/models/ by point count
# (cvg/Hierarchical-Localization#422). Puts the model with the most registered images into sparse/.
keep_largest_hloc_model() {
  local sparse="$1"
  local models=("$sparse")
  local model
  local count
  local largest
  local largest_count=-1

  for model in "$sparse"/models/*; do
    if valid_colmap_model "$model"; then
      models+=("$model")
    fi
  done
  if [ ${#models[@]} -eq 1 ]; then
    return
  fi

  for model in "${models[@]}"; do
    if ! count="$(registered_image_count "$model")"; then
      echo "[ERROR]: Failed to inspect HLoc model $model" >&2
      exit 1
    fi
    if (( count > largest_count )); then
      largest="$model"
      largest_count="$count"
    fi
  done
  if [ "$largest" = "$sparse" ]; then
    return
  fi

  echo "[WARN]: HLoc kept a smaller model; using $largest with $largest_count images"
  cp -a "$largest"/. "$sparse"/
  # HLoc has bundle-adjusted only the model it kept.
  colmap bundle_adjuster --input_path "$sparse" --output_path "$sparse"
  colmap bundle_adjuster --input_path "$sparse" --output_path "$sparse" \
    --BundleAdjustment.refine_principal_point=true
}

function show_help {
  echo "Usage: $0 <path-to-images> [options]"
  echo
  echo "Options:"
  echo "  --method <str>                    Deep Learning SfM method: hloc, vggsfm (default: hloc)"
  echo "                                    vggsfm: non-commercial; hloc: so are its default feature and matcher"
  echo "  --matcher <str>                   Matching method: exhaustive, sequential (default: exhaustive)"
  echo "  --hloc_feature <str>              HLoc feature extractor config. See hloc --help for available options (default: superpoint_aachen)"
  echo "  --hloc_matcher <str>              HLoc matcher config. See hloc --help for available options (default: superglue)"
  echo "  --hloc_weights <str>              HLoc matcher weights type: indoor, outdoor (default: outdoor)"
  echo "  --hloc_camera <str>               HLoc camera model: SIMPLE_PINHOLE, PINHOLE, SIMPLE_RADIAL, RADIAL, OPENCV, FISHEYE (default: OPENCV)"
  echo "  --vggsfm_max_points <int>         Maximum number of points for VGGSfM (default: 32768)"
  echo "  --vggsfm_max_tri_points <int>     Maximum number of triangulation points for VGGSfM (default: 16384)"
  echo "  --overwrite                       Overwrite existing sparse directory without confirmation"
  echo "  --check-options                   Exit after checking the options; maps and removes nothing"
  echo "  --help                            Show this help message and exit"
  echo
  echo "This script performs Structure-from-Motion (SfM) using Deep Learning methods."
  exit 0
}

if [ $# -eq 0 ]; then
  show_help
fi

for arg in "$@"; do
  if [ "$arg" == "--help" ]; then
    show_help
  fi
done

IMAGES="$1"
DIR=$(dirname "$IMAGES")
CHECK_OPTIONS=false
METHOD="hloc"
MATCHER="exhaustive"
HLOC_FEATURE="superpoint_aachen"
HLOC_MATCHER="superglue"
HLOC_WEIGHTS="outdoor"
HLOC_CAMERA="OPENCV"
VGGSFM_MAX_POINTS=32768
VGGSFM_MAX_TRI_POINTS=16384
OVERWRITE=false
shift

while [[ $# -gt 0 ]]; do
  case "$1" in
    --method)
      METHOD="$2"
      shift 2
    ;;
    --matcher)
      MATCHER="$2"
      shift 2
    ;;
    --hloc_feature)
      HLOC_FEATURE="$2"
      shift 2
    ;;
    --hloc_matcher)
      HLOC_MATCHER="$2"
      shift 2
    ;;
    --hloc_weights)
      HLOC_WEIGHTS="$2"
      shift 2
    ;;
    --hloc_camera)
      HLOC_CAMERA="$2"
      shift 2
    ;;
    --vggsfm_max_points)
      VGGSFM_MAX_POINTS="$2"
      shift 2
    ;;
    --vggsfm_max_tri_points)
      VGGSFM_MAX_TRI_POINTS="$2"
      shift 2
    ;;
    --overwrite)
      OVERWRITE=true
      shift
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

if [ "$CHECK_OPTIONS" = true ]; then
  exit 0
fi
if [ ! -d "$IMAGES" ]; then
  echo "[ERROR]: Image directory does not exist: $IMAGES"
  exit 1
fi

if [ -d "$DIR/sparse" ]; then
  if [ "$OVERWRITE" = true ] || { read -r -p "[WARNING]: Directory '$DIR/sparse' already exists. Continue? (y/N): " confirm && [[ "$confirm" =~ ^[Yy]$ ]]; }; then
    rm -rf "$DIR/sparse" "$DIR/database.db" "$DIR/hloc"
  else
    exit 0
  fi
fi

if [ "$METHOD" = hloc ]; then
  if ! command -v hloc >/dev/null 2>&1; then
    echo "[ERROR]: hloc not found in PATH"
    echo "         Please install hloc following docs/installation.md"
    exit 1
  fi

  if [ "$MATCHER" != exhaustive ]; then
    MATCHER=retrieval
  fi
  NUM_THREADS=$(nproc)

  python3 "$script_dir/licences.py" "$HLOC_FEATURE" "$HLOC_MATCHER"
  python3 "$script_dir/fetch_models.py" "$HLOC_FEATURE" "$HLOC_MATCHER"
  hloc --images "$IMAGES" \
       --feature "$HLOC_FEATURE" \
       --pairs "$MATCHER" \
       --matcher "$HLOC_MATCHER" \
       --matcher-weights "$HLOC_WEIGHTS" \
       --camera-model "$HLOC_CAMERA" \
       --num-threads "$NUM_THREADS"
  keep_largest_hloc_model "$DIR/sparse"
elif [ "$METHOD" = vggsfm ]; then
  python3 "$script_dir/licences.py" vggsfm
  if ! command -v vggsfm-video >/dev/null 2>&1; then
    vggsfm_dir=$(python3 "$script_dir/fetch_models.py" vggsfm)
    export PATH="$vggsfm_dir/bin:$PATH" PYTHONPATH="$vggsfm_dir${PYTHONPATH:+:$PYTHONPATH}"
  fi
  if [ "$MATCHER" = sequential ]; then
    vggsfm-video SCENE_DIR="$DIR" \
      shared_camera=True \
      camera_type="SIMPLE_RADIAL" \
      max_tri_points_num="$VGGSFM_MAX_TRI_POINTS" \
      max_points_num="$VGGSFM_MAX_POINTS"
  elif [ "$MATCHER" = exhaustive ]; then
    vggsfm-image SCENE_DIR="$DIR" \
      shared_camera=True \
      camera_type="SIMPLE_RADIAL" \
      max_tri_points_num="$VGGSFM_MAX_TRI_POINTS" \
      max_points_num="$VGGSFM_MAX_POINTS"
  else
    echo "[ERROR]: Unknown matcher: $MATCHER. Supported matchers are: exhaustive, sequential"
    exit 1
  fi
  rm -rf video_demo.log demo.log .hydra
else
  echo "[ERROR]: Unknown method: $METHOD. Supported methods are: hloc, vggsfm"
  exit 1
fi

python3 "$script_dir/sfm_coverage.py" "$IMAGES" "$DIR/sparse" \
  || echo "[WARN]: Counting the photos without a pose did not finish" >&2
