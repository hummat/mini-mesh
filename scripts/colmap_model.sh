# shellcheck shell=bash
# COLMAP model checks shared by sfm.sh and dl_sfm.sh.

valid_colmap_model() {
  local model_path="$1"
  [[ -f "$model_path/cameras.bin" && -f "$model_path/images.bin" && -f "$model_path/points3D.bin" ]]
}

registered_image_count() {
  local model_path="$1"
  colmap model_analyzer --path "$model_path" 2>&1 \
    | awk '/Registered images:/ { print $NF; found=1 } END { if (!found) exit 1 }'
}
