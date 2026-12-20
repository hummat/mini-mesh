#!/usr/bin/env bash
# Run the pipeline on benchmark scenes and score the exported meshes (docs/benchmark.md).
set -e

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="$(dirname "$script_dir")"

usage() {
  cat <<EOF
Usage: scripts/validate.sh [options] <scene_dir>... [-- pipeline args...]

Copies each scene's input/ to <runs>/<name>/<scene>/, runs the pipeline there with
'process --mask true', scores the exported mesh against the scene's reference/, and
writes <runs>/report.md over every <name>/<scene>/score/metrics.json under <runs>. Stages
that already have outputs are skipped, so an interrupted run resumes.

Options:
  --runs <dir>      Output root (default: ./benchmark-runs)
  --name <str>      Method name in the report (default: mini-mesh)
  --runner <path>   Pipeline entry point (default: docker/run.sh; scripts/run.sh when
                    the pipeline is installed locally)
  --poses <mode>    estimated (default): the pipeline runs SfM; given: points are
                    triangulated at the scene's input/cameras.json, SfM is skipped,
                    and the mesh is scored in the frame those cameras fix (no ICP;
                    also when method.json of a --score-only run says given)
  --score-only      Skip the pipeline and rescore existing meshes
  --help            Show this help and exit

Arguments after -- go to the runner, e.g. -- train --config neus-facto-short
Scoring needs uv (scripts/benchmark.py installs its own dependencies) and Blender on PATH.
EOF
}

runs="benchmark-runs"
name="mini-mesh"
runner="$repo_dir/docker/run.sh"
score_only=false
poses=estimated
scenes=()
pipeline_args=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --runs) runs="$2"; shift 2 ;;
    --name) name="$2"; shift 2 ;;
    --runner) runner="$2"; shift 2 ;;
    --score-only) score_only=true; shift ;;
    --poses) poses="$2"; shift 2 ;;
    --help|-h) usage; exit 0 ;;
    --) shift; pipeline_args=("$@"); break ;;
    -*) echo "[ERROR]: Unknown option $1" >&2; usage >&2; exit 1 ;;
    *) scenes+=("$1"); shift ;;
  esac
done

if [[ ${#scenes[@]} -eq 0 ]]; then
  usage >&2
  exit 1
fi

if [[ "$poses" != estimated && "$poses" != given ]]; then
  echo "[ERROR]: --poses must be estimated or given, not '$poses'" >&2
  exit 1
fi

bench() {
  uv run --script "$script_dir/benchmark.py" "$@"
}

for scene in "${scenes[@]}"; do
  scene="$(cd "$scene" && pwd)"
  if ! [ -f "$scene/reference/scene.json" ]; then
    echo "[ERROR]: $scene is not a benchmark scene (no reference/scene.json)" >&2
    exit 1
  fi
  run_dir="$runs/$name/$(basename "$scene")"
  mkdir -p "$run_dir"
  run_dir="$(cd "$run_dir" && pwd)"
  if [ "$score_only" != true ]; then
    if ! [ -d "$run_dir/images" ] && ! [ -d "$run_dir/images_orig" ]; then
      # -L: a scene that links its inputs to another scene's still gets its own copy. A copied
      # link sends processing and training into the other scene's directory, on its inputs.
      cp -RL "$scene/input/images" "$scene/input/masks" "$run_dir/"
    fi
    if [ "$poses" = given ] && ! [ -d "$run_dir/sparse" ]; then
      bench colmap "$scene" "$run_dir/sparse"
    fi
    start=$(date +%s)
    "$runner" "$run_dir/images" process --mask true "${pipeline_args[@]}"
    views=$(find -L "$scene/input/images" -name '*.png' | wc -l)
    printf '{"name": "%s", "views": %d, "poses": "%s", "time_s": %d}\n' \
      "$name" "$views" "$poses" "$(($(date +%s) - start))" > "$run_dir/method.json"
  fi
  # Score what the export hands the user: the cleaned mesh unless --no-clean skipped it.
  mesh=$(find "$run_dir/train" -name mesh.clean.glb -print -quit 2>/dev/null)
  if [ -z "$mesh" ]; then
    mesh=$(find "$run_dir/train" -name mesh.glb -print -quit 2>/dev/null)
  fi
  if [ -z "$mesh" ]; then
    echo "[ERROR]: no mesh.glb under $run_dir/train" >&2
    exit 1
  fi
  meta=()
  if [ -f "$run_dir/method.json" ]; then
    meta=(--meta "$run_dir/method.json")
  fi
  # Trained on the scene's cameras, the mesh sits in a known frame: score it there, not by ICP.
  frame_args=()
  if [ "$poses" = given ] || grep -qs '"poses": "given"' "$run_dir/method.json"; then
    frame="$(dirname "$mesh")/mesh_frame.json"
    if [ -f "$frame" ]; then
      frame_args=(--frame "$frame")
    else
      echo "[WARN]: no $frame (export --no-clean without --delight writes none); aligning by ICP"
    fi
  fi
  bench score "$scene" "$mesh" --out "$run_dir/score" "${meta[@]}" "${frame_args[@]}"
done

# Only the scores this script writes: other tools may keep their own metrics.json in a run.
mapfile -t metrics < <(find "$runs" -mindepth 4 -maxdepth 4 -path '*/score/metrics.json' | sort)
bench report "${metrics[@]}" > "$runs/report.md"
echo "Report: $runs/report.md"
