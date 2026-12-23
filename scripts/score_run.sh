#!/usr/bin/env bash
# Run the pipeline and score its mesh against a benchmark scene (docs/benchmark.md). The viewer's
# supervisor calls this for a run that is bound to a scene:
#
#   MINI_MESH_ATTEMPT_DIR=... scripts/score_run.sh SCENE EXPERIMENT -- COMMAND...
#
# EXPERIMENT is <dataset>/train/<name>/<model>/run, where COMMAND trains. Needs uv and Blender.
set -e

script_dir="$(cd "$(dirname "$0")" && pwd)"
# shellcheck source=scripts/events.sh
source "$script_dir/events.sh"

scene="$1"
experiment="$2"
shift 3

finish_script() {
  local exit_code=$?
  if [ "$exit_code" -ne 0 ] && [ -n "$scoring" ] && ! [ -e "$MINI_MESH_ATTEMPT_DIR/stop" ]; then
    emit stage stage=score state=failed "reason=Ended with exit code $exit_code. The log shows why."
  fi
  emit exit "code:=$exit_code"
}
scoring=""
trap finish_script EXIT
trap 'exit 143' TERM  # else the EXIT trap would see the last command's status

"$@"

scoring=true
emit stage stage=score state=running
# The cleaned mesh, unless it is of an earlier export. The comparison loads GLB only.
mesh="$experiment/mesh.glb"
if [ -f "$experiment/mesh.clean.glb" ] && ! [ "$mesh" -nt "$experiment/mesh.clean.glb" ]; then
  mesh="$experiment/mesh.clean.glb"
fi
if ! [ -f "$mesh" ]; then
  echo "[ERROR]: No GLB mesh to score in $experiment" >&2
  exit 1
fi
out="$MINI_MESH_ATTEMPT_DIR/artifacts/scores"
mkdir -p "$out"
printf '{"name": "%s"}\n' "$(basename "${experiment%/*/run}")" > "$out/meta.json"
echo "[INFO]: Scoring $mesh on $(basename "$scene")"
uv run "$script_dir/benchmark.py" score "$scene" "$mesh" --meta "$out/meta.json" --out "$out/score"
uv run "$script_dir/benchmark_viewer.py" "$out/score/metrics.json" \
  --scenes "$(dirname "$scene")" --out "$out"
if ! python3 -c 'import json, sys
sys.exit(not any(name.startswith("runs/") for name in json.load(open(sys.argv[1]))))' \
  "$out/files.json"; then
  echo "[ERROR]: The comparison does not show the scored mesh" >&2
  exit 1
fi
offer scores "$out/manifest.json" "$out/files.json"
emit stage stage=score state=done
