#!/usr/bin/env bash
set -euo pipefail

docker_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(dirname "$docker_dir")"
build_dir="$repo_root/.docker-build"

REGISTRIES=("hummat/mini-mesh" "ghcr.io/hummat/mini-mesh")

usage() {
  cat <<'EOF'
Usage: docker/publish.sh VERSION

Tags the images docker/build.sh last built (.docker-build/full.iid and slim.iid) as VERSION and
VERSION-slim, pushes them to Docker Hub and GHCR, then moves latest and slim to them.

Each image must have passed both stages of docker/test.sh (.docker-build/qualified/<id>.cpu
and .gpu) and carry the revision label of HEAD; the worktree must be clean and VERSION must
equal the version in pyproject.toml.

Prerequisites:
  docker login && docker login ghcr.io -u <username>

Example:
  docker/publish.sh 0.3.1
EOF
}

die() {
  echo "Error: $*" >&2
  exit 1
}

case "${1:-}" in
  -h|--help) usage; exit 0 ;;
esac
if [[ $# -ne 1 ]]; then
  usage >&2
  exit 2
fi
VERSION="$1"
if [[ ! "$VERSION" =~ ^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$ ]]; then
  echo "Error: VERSION must be MAJOR.MINOR.PATCH, got '$VERSION'" >&2
  exit 2
fi

cd "$repo_root"
project_version="$(python3 -c 'import tomllib; print(tomllib.load(open("pyproject.toml", "rb"))["project"]["version"])')"
[[ "$VERSION" == "$project_version" ]] || die "VERSION $VERSION does not match pyproject.toml ($project_version)"
[[ -z "$(git status --porcelain)" ]] || die "working tree is not clean"
head="$(git rev-parse HEAD)"

declare -A image_ids
for variant in full slim; do
  iid_file="$build_dir/$variant.iid"
  [[ -f "$iid_file" ]] || die "$iid_file missing; run docker/build.sh $variant"
  id="$(<"$iid_file")"
  docker image inspect "$id" >/dev/null || die "image $id from $iid_file not found"
  for stage in cpu gpu; do
    [[ -f "$build_dir/qualified/${id#sha256:}.$stage" ]] ||
      die "$variant image $id has no $stage qualification record; run docker/test.sh --gpu $id"
  done
  labels="$(docker image inspect --format \
    '{{index .Config.Labels "io.github.hummat.mini-mesh.variant"}} {{index .Config.Labels "org.opencontainers.image.revision"}}' "$id")"
  [[ "$labels" == "$variant $head" ]] ||
    die "$variant image $id has labels '$labels', expected '$variant $head'"
  image_ids[$variant]="$id"
done

# Pushes a tag and checks the registry serves the image that was pushed.
push() {
  local ref="$1" id="$2" remote
  docker tag "$id" "$ref"
  docker push "$ref"
  remote="$(docker buildx imagetools inspect --format '{{.Manifest.Digest}}' "$ref")"
  docker image inspect --format '{{range .RepoDigests}}{{println .}}{{end}}' "$id" |
    awk -v want="${ref%:*}@$remote" '$0 == want {found = 1} END {exit !found}' ||
    die "$ref resolves to $remote remotely, which is not image $id"
  echo "$ref -> $remote"
}

echo "Publishing $VERSION: full ${image_ids[full]}, slim ${image_ids[slim]}"
for registry in "${REGISTRIES[@]}"; do
  push "$registry:$VERSION" "${image_ids[full]}"
  push "$registry:$VERSION-slim" "${image_ids[slim]}"
done
for registry in "${REGISTRIES[@]}"; do
  push "$registry:latest" "${image_ids[full]}"
  push "$registry:slim" "${image_ids[slim]}"
done
echo "Done. Published $VERSION, $VERSION-slim, latest and slim to ${REGISTRIES[*]}"
