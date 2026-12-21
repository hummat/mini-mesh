#!/usr/bin/env bash
# Run the pipeline and score its mesh against a benchmark scene (docs/benchmark.md). The viewer's
# supervisor calls this for a run that is bound to a scene:
#
#   MINI_MESH_ATTEMPT_DIR=... scripts/score_run.sh SCENE EXPERIMENTS -- COMMAND...
#
# EXPERIMENTS is <dataset>/train/<name>, where COMMAND writes the experiment. Needs uv and Blender.
set -e

script_dir="$(cd "$(dirname "$0")" && pwd)"
# shellcheck source=scripts/events.sh
source "$script_dir/events.sh"

scene="$1"
experiments="$2"
shift 3

finish_script() {
  local exit_code=$?
  if [ "$exit_code" -ne 0 ] && [ -n "$scoring" ] && ! [ -e "$MINI_MESH_ATTEMPT_DIR/stop" ]; then
    emit stage stage=score state=failed reason="exit $exit_code"
  fi
  emit exit "code:=$exit_code"
}
scoring=""
trap finish_script EXIT
trap 'exit 143' TERM  # else the EXIT trap would see the last command's status

"$@"

scoring=true
emit stage stage=score state=running
mesh=""
for candidate in mesh.clean.glb mesh.glb mesh.ply tsdf_mesh.ply poisson_mesh.ply; do
  mesh=$(compgen -G "$experiments/*/run/$candidate" | xargs -r -d '\n' ls -t | sed -n 1p)
  [ -z "$mesh" ] || break
done
if [ -z "$mesh" ]; then
  echo "[ERROR]: No mesh to score in $experiments" >&2
  exit 1
fi
out="$MINI_MESH_ATTEMPT_DIR/artifacts/scores"
mkdir -p "$out"
printf '{"name": "%s"}\n' "$(basename "$experiments")" > "$out/meta.json"
echo "[INFO]: Scoring $mesh on $(basename "$scene")"
uv run "$script_dir/benchmark.py" score "$scene" "$mesh" --meta "$out/meta.json" --out "$out/score"
uv run "$script_dir/benchmark_viewer.py" "$out/score/metrics.json" \
  --scenes "$(dirname "$scene")" --out "$out"
offer scores "$out/manifest.json" "$out/files.json"
emit stage stage=score state=done
