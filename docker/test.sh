#!/usr/bin/env bash
# Qualify a built mini-mesh image: a CPU stage that every image passes before it is tagged, and a
# GPU stage (--gpu) that runs CUDA kernels and a short pipeline run. docs/agent/releases.md.
set -euo pipefail

docker_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(dirname "$docker_dir")"
records="$repo_root/.docker-build/qualified"

# Test tools for the sdfstudio fork's tests, installed beside (not into) the image's environment.
test_tools=(pytest==8.4.2 pluggy==1.6.0 iniconfig==2.1.0)
# A short pipeline run: train steps, and steps between evaluations and checkpoints within them.
smoke_steps=200
smoke_interval=50
memory=8g

usage() {
  cat <<EOF
Usage: docker/test.sh [--gpu] <image>

Runs the CPU stage (lock files, uv pip check, versions, the sdfstudio fork's fast tests, imports,
shared libraries) and with --gpu also the GPU stage (CUDA kernels and a short pipeline run on a
synthetic scene). A passing stage writes .docker-build/qualified/<image id>.cpu or .gpu.

Options:
  --gpu     Also run the GPU stage
  --help    Show this help
EOF
}

gpu=false
image=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpu) gpu=true; shift ;;
    --help|-h) usage; exit 0 ;;
    -*) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
    *)
      [[ -z "$image" ]] || { usage >&2; exit 2; }
      image="$1"; shift ;;
  esac
done
[[ -n "$image" ]] || { usage >&2; exit 2; }

image_id="$(docker image inspect --format '{{.Id}}' "$image")"
label() {
  docker image inspect --format "{{index .Config.Labels \"$1\"}}" "$image_id"
}
variant="$(label io.github.hummat.mini-mesh.variant)"
revision="$(label org.opencontainers.image.revision)"

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

failed=()
passed=()
check() {
  local name="$1"
  shift
  echo "== $name"
  local start=$SECONDS
  if "$@"; then
    passed+=("$name")
    echo "-- $name: PASS ($((SECONDS - start))s)"
  else
    failed+=("$name")
    echo "-- $name: FAIL ($((SECONDS - start))s)"
  fi
}

in_image() {
  docker run --rm --memory "$memory" --memory-swap "$memory" \
    -u "$(id -u):$(id -g)" -e HOME=/tmp \
    -v "$docker_dir/image_checks.py:/qa/image_checks.py:ro" \
    "$@"
}
cpu_run() {
  in_image -e CUDA_VISIBLE_DEVICES= "$@"
}
gpu_run() {
  in_image --gpus all --ipc=host "$@"
}

check_labels() {
  echo "variant: ${variant:-<none>}, revision: ${revision:-<none>}"
  [[ "$variant" == full || "$variant" == slim ]] && [[ "$revision" =~ ^[0-9a-f]{40}$ ]]
}

# Clone only tests/ of the fork at the installed commit and run its fast tests against the
# installed package. LPIPS weights stay in the host's torch cache between runs.
check_fork_tests() {
  local url commit clone="$work/sdfstudio" tools="$work/tools"
  read -r url commit < <(cpu_run "$image_id" python /qa/image_checks.py sdfstudio-commit)
  echo "sdfstudio $url at $commit"
  git init -q "$clone"
  git -C "$clone" remote add origin "$url"
  git -C "$clone" sparse-checkout set --no-cone /tests/
  git -C "$clone" fetch -q --depth 1 --filter=blob:none origin "$commit"
  git -C "$clone" checkout -q FETCH_HEAD
  [[ "$(git -C "$clone" rev-parse HEAD)" == "$commit" ]] || { echo "checked out the wrong commit"; return 1; }
  mkdir -p "$tools" "$HOME/.cache/torch"
  cpu_run -v "$tools:/qa/tools" "$image_id" \
    uv pip install -q --python /opt/venv --no-deps --no-cache --target /qa/tools "${test_tools[@]}"
  local fork_run=(cpu_run -v "$clone:/qa/sdfstudio:ro" -v "$tools:/qa/tools:ro"
    -v "$HOME/.cache/torch:/.cache/torch" -e TORCH_HOME=/.cache/torch
    -e PYTHONPATH=/qa/tools -w /qa/sdfstudio "$image_id")
  "${fork_run[@]}" python /qa/image_checks.py sdfstudio-origin &&
    "${fork_run[@]}" python -m pytest -q -p no:cacheprovider -o addopts= \
      -m "not integration and not slow" tests
}

check_deps() {
  cpu_run "$image_id" uv pip check --no-cache --python "$1"
}

check_record() {
  local python="$1" environment="$2"
  cpu_run "$image_id" "$python" /qa/image_checks.py locks "$environment"
}

# Train and export on the synthetic scene. Frames, poses and transforms.json are given, so the
# video, SfM and process stages have nothing to do, as for scripts/validate.sh --poses given.
smoke_run() {
  local log="$work/pipeline.log"
  if ! env -u MINI_MESH_SDFSTUDIO_SRC MINI_MESH_DOCKER_APP=image MINI_MESH_IMAGE="$image_id" \
    MINI_MESH_DOCKER_X11=off MINI_MESH_DOCKER_TTY=off MINI_MESH_DOCKER_PORT=none \
    "$docker_dir/run.sh" "$work/scene/data/images" \
    video --skip sfm --skip process --skip train "$@" >"$log" 2>&1; then
    echo "pipeline run failed; last lines of $log:"
    awk '{line[NR % 60] = $0} END {for (i = NR - 59; i <= NR; i++) if (i > 0) print line[i % 60]}' "$log"
    return 1
  fi
}

check_splat() {
  smoke_run --name smoke-splat --preset splat --steps "$smoke_steps" export || return 1
  local ply
  ply="$(find "$work/scene/data/train/smoke-splat" -name splat.ply -size +1k)"
  [[ -n "$ply" ]] || { echo "the splat run wrote no splat.ply"; return 1; }
}

check_pipeline() {
  local scene="$work/scene" run
  smoke_run --name smoke --preset asset-pbr --steps "$smoke_steps" \
    --trainer.steps-per-eval-image "$smoke_interval" \
    --trainer.steps-per-eval-batch "$smoke_interval" \
    --trainer.steps-per-eval-all-images $((2 * smoke_interval)) \
    --trainer.steps-per-save $((2 * smoke_interval)) \
    export --resolution 512 --num-pixels-per-side 512 || return 1
  run="/qa/scene/data/train/smoke/neus-grid/run"
  cpu_run -v "$scene:/qa/scene:ro" "$image_id" \
    python /qa/image_checks.py outputs "$run" --steps "$smoke_steps"
}

record() {
  mkdir -p "$records"
  printf 'image %s\nvariant %s\nrevision %s\ndate %s\n' \
    "$image_id" "$variant" "$revision" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" >"$records/${image_id#sha256:}.$1"
  echo "Qualified $image_id ($1): $records/${image_id#sha256:}.$1"
}

echo "Testing $image ($image_id)"
check labels check_labels
# Unlabelled images still get the variant's checks, judged from their contents.
checks_variant="$variant"
if [[ "$checks_variant" != full && "$checks_variant" != slim ]]; then
  checks_variant=slim
  if cpu_run "$image_id" test -d /opt/idarb; then checks_variant=full; fi
  echo "checking as $checks_variant"
fi
full=false
[[ "$checks_variant" == full ]] && full=true

echo "=== CPU stage"
check "uv pip check" check_deps /opt/venv
$full && check "uv pip check (IDArb)" check_deps /opt/idarb
$full && check "uv pip check (priors)" check_deps /opt/priors
check "lock record" check_record python main
$full && check "lock record (IDArb)" check_record /opt/idarb/bin/python idarb
$full && check "lock record (priors)" check_record /opt/priors/bin/python priors
check "torch and CUDA" cpu_run "$image_id" python /qa/image_checks.py versions
check "sdfstudio tests" check_fork_tests
$full && check "imports" cpu_run "$image_id" python /qa/image_checks.py imports
$full && check "imports (IDArb)" cpu_run "$image_id" /opt/idarb/bin/python /qa/image_checks.py idarb-imports
$full && check "imports (RoMa v2)" cpu_run "$image_id" python /qa/image_checks.py roma-imports
check "shared libraries" cpu_run "$image_id" python /qa/image_checks.py libs --variant "$checks_variant"
cpu_failed=${#failed[@]}
[[ $cpu_failed -eq 0 ]] && record cpu

if $gpu; then
  echo "=== GPU stage"
  gpu_start=$SECONDS
  check "CUDA kernels" gpu_run "$image_id" python /qa/image_checks.py gpu-native
  # MoGe imports flex-gemm, whose triton kernels need a GPU driver at import.
  $full && check "imports (priors)" gpu_run "$image_id" /opt/priors/bin/python /qa/image_checks.py priors-imports
  $full && check "CUDA kernels (full)" gpu_run -v "$HOME/.cache:/.cache" -e U2NET_HOME=/.cache/u2net \
    "$image_id" python /qa/image_checks.py gpu-full
  mkdir -p "$work/scene"
  cpu_run -v "$work/scene:/qa/scene" "$image_id" python /qa/image_checks.py scene /qa/scene/data
  check "pipeline" check_pipeline
  $full && check "pipeline (splat)" check_splat
  echo "GPU stage: $((SECONDS - gpu_start))s"
  [[ ${#failed[@]} -eq $cpu_failed ]] && record gpu
fi

echo "=== Summary for $image_id"
for name in "${passed[@]}"; do echo "PASS $name"; done
for name in "${failed[@]}"; do echo "FAIL $name"; done
[[ ${#failed[@]} -eq 0 ]]
