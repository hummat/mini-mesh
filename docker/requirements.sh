#!/usr/bin/env bash
# Export the requirement files the Docker image installs from the locks
# (uv.lock, docker/idarb/uv.lock and docker/priors/uv.lock), used by docker/Dockerfile and
# docker/debug.sh.
#
# Usage: docker/requirements.sh <out-dir>
#
# Writes to <out-dir>. A registry group <name> is two files: pylock.<name>.toml, which uv
# installs from the locked URLs with their hashes, and <name>.txt, its pins.
# Main environment, in the order of the image's layers, without overlap:
#   torch                      torch, torchvision, nvidia-*
#   core                       the other registry packages of the slim image
#   full                       what the full image adds (every image extra)
#   core-vcs.txt, full-vcs.txt VCS packages of each variant, installed with --no-deps
#   sources.txt                packages the image builds from source (gsplat, hloc, fpsample)
#   fpsample-hashed.txt        fpsample's source distribution with its hash, for pip in the builder
# Venvs (idarb, priors), each split by one rule: a registry package that the full main
# environment holds at the same version is linked from there, the rest is installed.
#   <venv>                     what the venv installs itself
#   <venv>-linked.txt          what docker/link_shared.py links into it
#   <venv>-vcs.txt             the venv's VCS packages
# Packages that a dependency asks for and that the image leaves out on purpose
# (docker/absent_packages.py declares them):
#   core-absent.txt, full-absent.txt, priors-absent.txt
set -euo pipefail

docker_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(dirname "$docker_dir")"
out="${1:?usage: docker/requirements.sh <out-dir>}"
mkdir -p "$out"

torch_names='^(torch|torchvision|nvidia-.*)$'
source_names='^(gsplat|hloc|fpsample)$'
core_extras=(--extra core)
full_extras=(--extra core --extra rembg --extra nerf --extra splat --extra sam3 --extra vggsfm --extra hloc)

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

export_lock() {
  uv export --frozen --no-header --no-annotate --no-emit-project --no-dev \
    --no-emit-package vggsfm --no-emit-package nuscenes-devkit "$@"
}

# Package name of each requirement line ("name==1.0 ; marker" or "name @ git+url@commit ; marker").
names() {
  awk '/^[A-Za-z0-9]/ { sub(/[ =@;\[].*/, ""); print }' "$@"
}

# The "name==version" of each registry requirement line, without those only PyPy installs.
pins() {
  awk '/^[A-Za-z0-9]/ && $1 ~ /==/ && !/; implementation_name == .pypy./ { print $1 }' "$@"
}

# The VCS requirement lines, without the source builds.
vcs() {
  awk -v src="$source_names" '/ @ git\+/ && $1 !~ src' "$@"
}

# locked <project> <export of all packages> <names to keep> <export options...>: an export of
# exactly the named packages.
locked() {
  local project="$1" all="$2" keep="$3" name
  shift 3
  local -a skip=()
  while read -r name; do
    skip+=(--no-emit-package "$name")
  done < <(names "$all" | awk 'NR == FNR { keep[$0] = 1; next } !($0 in keep)' "$keep" -)
  export_lock --project "$project" "${skip[@]}" "$@"
}

# group <name> <project> <export of all packages> <names to keep> <extras...>
group() {
  local name="$1" project="$2" all="$3" keep="$4"
  shift 4
  locked "$project" "$all" "$keep" --format pylock.toml --output-file "$out/pylock.$name.toml" "$@" >/dev/null
  locked "$project" "$all" "$keep" --no-hashes "$@" > "$out/$name.txt"
}

export_lock --project "$repo_root" --no-hashes "${core_extras[@]}" > "$work/core"
export_lock --project "$repo_root" --no-hashes "${full_extras[@]}" > "$work/full"

pins "$work/full" | sed 's/==.*//' | awk -v re="$torch_names" '$0 ~ re' > "$work/torch.names"
# triton is torch's compiler backend. Only the full image has code that compiles.
pins "$work/core" | sed 's/==.*//' |
  awk -v torch="$torch_names" -v src="$source_names" '$0 !~ torch && $0 !~ src && $0 != "triton"' > "$work/core.names"
pins "$work/full" | sed 's/==.*//' | awk -v src="$source_names" '$0 !~ src' |
  grep -vxF -f "$work/torch.names" -f "$work/core.names" > "$work/full.names"

group torch "$repo_root" "$work/full" "$work/torch.names" "${full_extras[@]}"
group core "$repo_root" "$work/core" "$work/core.names" "${core_extras[@]}"
group full "$repo_root" "$work/full" "$work/full.names" "${full_extras[@]}"
vcs "$work/core" > "$out/core-vcs.txt"
vcs "$work/full" > "$out/full-vcs.txt"
awk -v src="$source_names" '/^[A-Za-z0-9]/ && $1 ~ /^(gsplat|hloc|fpsample)(==|$)/' "$work/full" > "$out/sources.txt"
echo fpsample > "$work/fpsample.names"
locked "$repo_root" "$work/full" "$work/fpsample.names" "${full_extras[@]}" > "$out/fpsample-hashed.txt"

# version_of <name> <export>: the version the export pins.
version_of() {
  pins "$2" | awk -F== -v name="$1" '$1 == name { print $2 }'
}
# torch requires triton, which the slim image leaves out. viser, VGGSfM, LightGlue and mmengine
# require opencv-python, which the locks drop for opencv-python-headless (the same cv2).
echo "triton==$(version_of triton "$work/full")" > "$out/core-absent.txt"
opencv="opencv-python==$(version_of opencv-python-headless "$work/full")"
# Nerfstudio requires the nuScenes devkit and imports it only for a nuScenes dataset; its
# classifier says free for non-commercial use. VGGSfM is not listed here because nothing
# requires it: scripts/fetch_models.py fetches it when chosen.
nuscenes="$(uv export --frozen --no-header --no-annotate --no-emit-project --no-dev \
  --project "$repo_root" --no-hashes "${full_extras[@]}" | grep '^nuscenes-devkit==' | sed 's/[ ;].*//')"
printf '%s\n' "$opencv" "$nuscenes" > "$out/full-absent.txt"
# MoGe requires gradio and MapAnything rerun-sdk (docker/priors/pyproject.toml). Any version in
# their declared ranges does; the image's `uv pip check` fails if one is outside.
printf '%s\n' "$opencv" gradio==6.34.0 rerun-sdk==0.24.1 > "$out/priors-absent.txt"

# The packages the full main environment holds, which the venvs can link.
pins "$work/full" | awk -v src="$source_names" -F== '$1 !~ src' > "$work/linkable"

for venv in idarb priors; do
  export_lock --project "$docker_dir/$venv" --no-hashes > "$work/$venv"
  pins "$work/$venv" | grep -xF -f "$work/linkable" > "$out/$venv-linked.txt"
  pins "$work/$venv" | grep -vxF -f "$work/linkable" | sed 's/==.*//' > "$work/$venv.names"
  group "$venv" "$docker_dir/$venv" "$work/$venv" "$work/$venv.names"
  vcs "$work/$venv" > "$out/$venv-vcs.txt"
done
