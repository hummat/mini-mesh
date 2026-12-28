#!/usr/bin/env bash
set -e

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=scripts/env.sh
source "$script_dir/env.sh"

function show_help {
  echo "Usage: $0 <data_dir>"
  echo
  echo "Undistorts the SfM frames of <data_dir> in place. images/ and sparse/ (the COLMAP model of"
  echo "those frames) become pinhole frames and a PINHOLE model, and so does masks/ if it holds"
  echo "your masked images. The originals move to images_distorted/, sparse_distorted/ and"
  echo "masks_distorted/. COLMAP's image_undistorter picks each pinhole camera, the largest view"
  echo "without blank borders, so all frames of one camera keep one size; undistort.py then"
  echo "resamples the frames bicubically. Only frames SfM registered are kept. A model whose"
  echo "cameras are pinhole already is left as it is."
  exit 0
}

if [[ $# -ne 1 || "$1" == "--help" ]]; then
  show_help
fi

data_dir="$1"
images="$data_dir/images"
sparse="$data_dir/sparse"
masks="$data_dir/masks"
if ! [[ -d "$images" && -d "$sparse" ]]; then
  echo "[ERROR]: $data_dir needs images/ and sparse/ to undistort" >&2
  exit 1
fi
for kept in images_distorted sparse_distorted masks_distorted; do
  if [[ -e "$data_dir/$kept" ]]; then
    echo "[ERROR]: $data_dir/$kept is left from an earlier undistortion" >&2
    exit 1
  fi
done
if ! command -v colmap &> /dev/null; then
  echo "[ERROR]: COLMAP binary could not be found."
  exit 1
fi

work="$data_dir/.undistort"
python3 -I "$script_dir/run_record.py" fresh "$data_dir" .undistort
mkdir -p "$work/model"
colmap model_converter --input_path "$sparse" --output_path "$work/model" --output_type TXT
# cameras.txt: CAMERA_ID MODEL WIDTH HEIGHT PARAMS...
models="$(awk '!/^#/ && NF { print $2 }' "$work/model/cameras.txt" | sort -u | paste -sd " " -)"
if [[ -z "$models" ]]; then
  echo "[ERROR]: no cameras in $sparse" >&2
  exit 1
fi
if [[ "$models" =~ ^((SIMPLE_)?PINHOLE( |$))+$ ]]; then
  echo "[INFO]: SfM cameras are pinhole already ($models); frames stay as they are"
  python3 -I "$script_dir/run_record.py" discard "$data_dir" .undistort
  exit 0
fi

echo "[INFO]: Undistorting the frames of $models cameras to PINHOLE"
colmap image_undistorter \
  --image_path "$images" \
  --input_path "$sparse" \
  --output_path "$work/out"
python3 "$script_dir/undistort.py" "$sparse" "$work/out/sparse" "$images" "$work/out/images"
if compgen -G "$masks/*" > /dev/null; then
  python3 "$script_dir/undistort.py" "$sparse" "$work/out/sparse" "$masks" "$work/out/masks"
fi

python3 -I "$script_dir/run_record.py" undistorted "$data_dir" "$work/out"
python3 -I "$script_dir/run_record.py" discard "$data_dir" .undistort
echo "[INFO]: images/ and sparse/ hold the undistorted frames; the originals are in images_distorted/ and sparse_distorted/"
