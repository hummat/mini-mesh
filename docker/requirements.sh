#!/usr/bin/env bash
# Export the requirement files the Docker image installs from the locks
# (uv.lock and docker/idarb/uv.lock), used by docker/Dockerfile and docker/debug.sh.
#
# Usage: docker/requirements.sh <out-dir>
#
# Writes to <out-dir>:
#   core.txt, full.txt           registry packages with hashes (slim: core, full: every image extra)
#   core-vcs.txt, full-vcs.txt   VCS packages pinned to commits, installed with --no-deps
#   base-pins.txt                torch, torchvision, triton, nvidia-*: the base image must have exactly these
#   sources.txt                  packages the image builds from source checkouts (gsplat, hloc)
#   idarb.txt, idarb-base-pins.txt  the same split for the IDArb venv
set -euo pipefail

docker_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(dirname "$docker_dir")"
out="${1:?usage: docker/requirements.sh <out-dir>}"
mkdir -p "$out"

base_names='^(torch|torchvision|triton|nvidia-.*)$'
source_names='^(gsplat|hloc)$'
core_extras=(--extra core)
full_extras=(--extra core --extra rembg --extra nerf --extra splat --extra sam3 --extra vggsfm --extra hloc)

export_lock() {
  uv export --frozen --no-header --no-annotate --no-emit-project --no-dev --format requirements.txt "$@"
}

# Package name of each requirement line ("name==1.0 ; marker" or "name @ git+url@commit ; marker").
names() {
  awk '/^[A-Za-z0-9]/ { sub(/[ =@;\[].*/, ""); print }' "$1"
}

# export_split <project> <prefix> <extras...>: writes <prefix>.txt (hashed registry packages)
# and <prefix>-vcs.txt, and leaves the unhashed export in <prefix>.all for the pin files.
export_split() {
  local project="$1" prefix="$2"
  shift 2
  local -a skip=()
  local name

  export_lock --project "$project" --no-hashes "$@" > "$prefix.all"
  while read -r name; do
    skip+=(--no-emit-package "$name")
  done < <(names "$prefix.all" | awk -v base="$base_names" -v src="$source_names" '$0 ~ base || $0 ~ src')
  while read -r name; do
    skip+=(--no-emit-package "$name")
  done < <(awk '/ @ git\+/ { sub(/ @ .*/, ""); print }' "$prefix.all")

  export_lock --project "$project" "${skip[@]}" "$@" > "$prefix.txt"
  awk -v src="$source_names" '/ @ git\+/ { name = $1; if (name !~ src) print }' "$prefix.all" > "$prefix-vcs.txt"
  if ! awk '/^[A-Za-z0-9]/ && !/==/ { bad = 1 } END { exit bad }' "$prefix.txt"; then
    echo "error: $prefix.txt has requirements without an exact pin" >&2
    exit 1
  fi
}

pins() {
  awk -v re="$2" '/^[A-Za-z0-9]/ { name = $0; sub(/[ =@;\[].*/, "", name); if (name ~ re) print }' "$1"
}

export_split "$repo_root" "$out/core" "${core_extras[@]}"
export_split "$repo_root" "$out/full" "${full_extras[@]}"
pins "$out/full.all" "$base_names" > "$out/base-pins.txt"
pins "$out/full.all" "$source_names" > "$out/sources.txt"

export_split "$docker_dir/idarb" "$out/idarb"
pins "$out/idarb.all" "$base_names" > "$out/idarb-base-pins.txt"
if [[ -s "$out/idarb-vcs.txt" ]]; then
  echo "error: the IDArb lock has VCS packages; the image installs it from the registry only" >&2
  exit 1
fi

rm -f "$out"/*.all "$out/idarb-vcs.txt"
