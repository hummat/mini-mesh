#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(dirname "$script_dir")"

usage() {
  cat <<EOF
Usage: scripts/batch.sh [options] DIR -- PIPELINE_ARGS...
       scripts/batch.sh [options] INPUT1 [INPUT2 ...] -- PIPELINE_ARGS...

Runs mini-mesh once for each video and each folder of photos. An INPUT is a video
or a photo folder: one with the photos in it, or in its images/ folder. A single
DIR that is not a photo folder itself expands to its top-level videos and its
photo subfolders. Each job gets its own work directory, named after the video
stem or the folder, and PIPELINE_ARGS are passed unchanged to scripts/run.sh or
docker/run.sh. Runs are sequential; a failed one does not stop the others, and
the exit status is 1 if any failed.

Options:
  --runner <docker|local>  Runner to use (default: docker)
  --work-root <dir>        Parent directory for the work dirs (default: DIR, or
                           the folder the inputs share)
  --copy                   Copy videos into work dirs instead of hardlinking
                           (photos are always copied)
  -h, --help               Show this help

Example:
  scripts/batch.sh /data/figures -- train --preset miniature export --base-diameter 25
  scripts/batch.sh /data/videos -- \\
    video --fps 4 \\
    train --preset splat --name splat --vis viewer \\
    export --obb-scale 1.5 1.5 1.0
EOF
}

die() {
  echo "ERROR: $*" >&2
  exit 1
}

runner="docker"
stage_mode="link"
work_root=""
input_paths=()
pipeline_args=()
video_extensions=(mp4 mov m4v mkv avi webm)
photo_extensions=(jpg jpeg png tif tiff bmp webp)

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help)
      usage
      exit 0
      ;;
    --runner)
      [[ $# -ge 2 ]] || die "--runner requires an argument"
      runner="$2"
      shift 2
      ;;
    --work-root)
      [[ $# -ge 2 ]] || die "--work-root requires an argument"
      work_root="$2"
      shift 2
      ;;
    --copy)
      stage_mode="copy"
      shift
      ;;
    --)
      shift
      pipeline_args=("$@")
      break
      ;;
    -*)
      die "Unknown option: $1"
      ;;
    *)
      input_paths+=("$1")
      shift
      ;;
  esac
done

[[ ${#input_paths[@]} -gt 0 ]] || die "Missing DIR or input paths"
[[ ${#pipeline_args[@]} -gt 0 ]] || die "Missing PIPELINE_ARGS after --"

case "$runner" in
  docker)
    runner_cmd=("$repo_root/docker/run.sh")
    ;;
  local)
    runner_cmd=("$repo_root/scripts/run.sh")
    ;;
  *)
    die "--runner must be one of: docker, local"
    ;;
esac

has_extension() {
  local lower_path="${1,,}"
  local extension
  shift
  for extension in "$@"; do
    if [[ "$lower_path" == *."$extension" ]]; then
      return 0
    fi
  done
  return 1
}

# The folder's photos, NUL separated.
photos_in() {
  local file
  [[ -d "$1" ]] || return 0
  while IFS= read -r -d '' file; do
    if has_extension "$file" "${photo_extensions[@]}"; then
      printf '%s\0' "$file"
    fi
  done < <(find "$1" -maxdepth 1 -type f -print0 | sort -z)
}

is_photo_folder() {
  local folder found=()
  for folder in "$1/images" "$1/images_orig" "$1"; do
    mapfile -d '' found < <(photos_in "$folder")
    [[ ${#found[@]} -eq 0 ]] || return 0
  done
  return 1
}

has_video() {
  local file
  while IFS= read -r -d '' file; do
    if has_extension "$file" "${video_extensions[@]}"; then
      return 0
    fi
  done < <(find "$1" -maxdepth 1 -type f -print0)
  return 1
}

# Videos and photo folders, in the order they run.
jobs=()
declare -A seen_stems=()
add_job() {
  local path="$1" stem
  stem="$(basename "$path")"
  if [[ -f "$path" ]]; then
    stem="${stem%.*}"
  fi
  if [[ -n "${seen_stems[$stem]:-}" ]]; then
    die "Multiple inputs share the stem '$stem': ${seen_stems[$stem]} and $path"
  fi
  seen_stems[$stem]="$path"
  jobs+=("$path")
}

if [[ ${#input_paths[@]} -eq 1 && -d "${input_paths[0]}" ]] &&
  { has_video "${input_paths[0]}" || ! is_photo_folder "${input_paths[0]%/}"; }; then
  input_dir="${input_paths[0]%/}"
  work_root="${work_root:-$input_dir}"

  candidates=()
  mapfile -d '' candidates < <(find "$input_dir" -maxdepth 1 -type f -print0 | sort -z)
  for candidate in "${candidates[@]}"; do
    if has_extension "$candidate" "${video_extensions[@]}"; then
      add_job "$candidate"
    fi
  done
  mapfile -d '' candidates < <(find "$input_dir" -mindepth 1 -maxdepth 1 -type d -not -name '.*' -print0 | sort -z)
  for candidate in "${candidates[@]}"; do
    # a video's own work folder from an earlier run holds its frames, not another job
    if [[ -z "${seen_stems[$(basename "$candidate")]:-}" ]] && is_photo_folder "$candidate"; then
      add_job "$candidate"
    fi
  done
else
  common_parent=""
  for input_path in "${input_paths[@]}"; do
    input_path="${input_path%/}"
    if [[ -d "$input_path" ]]; then
      is_photo_folder "$input_path" || die "No photos in $input_path"
    else
      [[ -f "$input_path" ]] || die "Input path does not exist: $input_path"
      has_extension "$input_path" "${video_extensions[@]}" || die "Unsupported video extension: $input_path"
    fi
    add_job "$input_path"
    input_parent="$(dirname "$input_path")"
    if [[ -z "$common_parent" ]]; then
      common_parent="$input_parent"
    elif [[ "$common_parent" != "$input_parent" ]]; then
      common_parent="mixed"
    fi
  done

  if [[ -z "$work_root" ]]; then
    [[ "$common_parent" != mixed ]] || die "--work-root is required when explicit input paths are from different directories"
    work_root="$common_parent"
  fi
fi

[[ ${#jobs[@]} -gt 0 ]] || die "No videos or photo folders found"
mkdir -p "$work_root"

stage_video() {
  local video_path="$1"
  local work_video="$2"
  local tmp_video
  local work_dir
  work_dir="$(dirname "$work_video")"

  case "$stage_mode" in
    link)
      # The work video is a hardlink to the source; keep downstream stages read-only with respect to the input file.
      if [[ ! -e "$work_video" ]]; then
        ln "$video_path" "$work_video" \
          || die "Failed to hardlink $video_path into $work_dir. Use --copy for cross-filesystem batches."
      elif [[ ! "$work_video" -ef "$video_path" ]]; then
        die "Work video exists but is not the same file: $work_video"
      fi
      ;;
    copy)
      if [[ ! -e "$work_video" ]]; then
        tmp_video="$work_video.tmp.$$"
        cp -p "$video_path" "$tmp_video"
        mv "$tmp_video" "$work_video"
      elif [[ -f "$work_video" ]] && cmp -s "$video_path" "$work_video"; then
        :
      else
        die "Work video exists with different contents: $work_video"
      fi
      ;;
    *)
      die "Unsupported stage mode: $stage_mode"
      ;;
  esac
}

# run.sh reads the photos from <work dir>/images: copy them there unless the folder holds them already.
stage_photos() {
  local folder="$1" work_dir="$2" found=() record="$2/mini_mesh_source.txt" source photo copy part
  mapfile -d '' found < <(photos_in "$folder/images")
  if [[ ${#found[@]} -eq 0 ]]; then
    mapfile -d '' found < <(photos_in "$folder")
  fi
  source="$(cd "$folder" && pwd -P)"
  # The work folder belongs to the source it was staged from, as a video's does to its video.
  if [[ -f "$record" ]]; then
    [[ "$(<"$record")" == "$source" ]] && return 0
    echo "[ERROR]: $work_dir holds the work on $(<"$record"), not on $folder; use another --work-root" >&2
    return 1
  fi
  if [[ -d "$work_dir/images" || -d "$work_dir/images_orig" ]]; then
    # Staged by an earlier mini-mesh: only if it holds these very photos.
    for photo in "${found[@]}"; do
      for copy in "$work_dir"/{images_exif,images_orig,images}/"${photo##*/}"; do
        [[ -f "$copy" ]] && break
      done
      if ! cmp -s "$photo" "$copy"; then
        echo "[ERROR]: $work_dir holds other photos than $folder; use another --work-root" >&2
        return 1
      fi
    done
  else
    part="$(mktemp -d "$work_dir/.photos.XXXXXX")"
    mkdir "$part/images" # mktemp's own folder is closed to other users
    cp -p "${found[@]}" "$part/images/"
    mv "$part/images" "$work_dir/images"
    rmdir "$part"
  fi
  echo "$source" >"$record"
}

failed=()
for job in "${jobs[@]}"; do
  name="$(basename "$job")"
  if [[ -f "$job" ]]; then
    work_dir="$work_root/${name%.*}"
    run_input="$work_dir/$name"
    mkdir -p "$work_dir"
    stage_video "$job" "$run_input"
  else
    work_dir="$work_root/$name"
    run_input="$work_dir/images"
    mkdir -p "$work_dir"
    # A folder that stays where it is, is its own project: run.sh links its photos itself.
    if [[ "$job" -ef "$work_dir" ]] &&
      [[ -f "$job/.mini-mesh-photos" || ! -d "$job/images" && ! -d "$job/images_orig" ]]; then
      run_input="$work_dir"
    elif [[ ! "$job" -ef "$work_dir" ]] && ! stage_photos "$job" "$work_dir"; then
      failed+=("$name")
      continue
    fi
  fi

  echo "============================="
  echo "Running: $name"
  echo "Work dir: $work_dir"
  echo "Runner:   $runner"
  echo "============================="
  status=0
  "${runner_cmd[@]}" "$run_input" "${pipeline_args[@]}" || status=$?
  if [[ $status -eq 130 || $status -eq 143 ]]; then
    exit "$status" # stopped by the user, so stop the batch too
  elif [[ $status -ne 0 ]]; then
    echo "[WARN]: $name failed with exit status $status; going on with the next" >&2
    failed+=("$name")
  fi
done

if [[ ${#failed[@]} -gt 0 ]]; then
  echo "[ERROR]: ${#failed[@]} of ${#jobs[@]} failed: ${failed[*]}" >&2
  exit 1
fi
