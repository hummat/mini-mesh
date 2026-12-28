#!/usr/bin/env bash
set -e

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=scripts/env.sh
source "$script_dir/env.sh"
# shellcheck source=scripts/events.sh
source "$script_dir/events.sh"
# shellcheck source=config/defaults.sh
if ! source "$script_dir/../config/defaults.sh"; then
  echo "[ERROR]: Failed to source config/defaults.sh"
  exit 1
fi
if [ -z "${EXPORT_DEFAULTS+x}" ]; then
  echo "[ERROR]: EXPORT_DEFAULTS not defined in config/defaults.sh"
  exit 1
fi

verbose=false

# Helper to check if enough arguments remain for a flag
require_args() {
  local flag="$1"
  local needed="$2"
  local have="$3"
  if [ "$have" -lt "$needed" ]; then
    echo "[ERROR]: $flag requires $needed value(s)"
    exit 1
  fi
}

# Run a command, logging it first if verbose mode is enabled
run_cmd() {
  if [ "$verbose" = true ] || [ "${VERBOSE:-}" = true ]; then
    echo "[CMD]: $*"
  fi
  "$@"
}

# run_task TASK COMMAND...: run_cmd, which the app shows as TASK while it runs.
run_task() {
  local task="$1"
  shift
  emit progress stage=export "task=$task" done:=0
  run_cmd "$@"
  emit progress stage=export "task=$task" done:=1 total:=1
}

experiment_model_name() {
  local path="$1"
  local name
  name="$(basename "$path")"
  if [ "$name" = run ]; then
    name="$(basename "$(dirname "$path")")"
  fi
  echo "$name"
}

nerfstudio_python() {
  # scripts/env.sh prepends $repo/.venv/bin to PATH whenever that directory exists,
  # so `python` may be a dev venv interpreter with no torch while the pipeline itself
  # runs under another one. Probe candidates for torch rather than trusting the name,
  # and check for the module without importing it so this stays cheap.
  local probe candidate entry shebang first
  probe='import importlib.util as u, sys; sys.exit(0 if u.find_spec("torch") else 1)'

  # A console script's shebang names the interpreter it was installed for, which is
  # the one that owns nerfstudio.
  entry="$(command -v ns-export 2>/dev/null)" || entry=""
  shebang=""
  if [ -n "$entry" ]; then
    first="$(head -n 1 "$entry" 2>/dev/null)"
    case "$first" in
      '#!'*)
        first="${first#\#!}"
        shebang="${first%% *}"
        if [ "$(basename "$shebang")" = env ]; then
          first="${first#* }"
          shebang="${first%% *}"
        fi
        ;;
    esac
  fi

  for candidate in python python3 "$shebang"; do
    [ -n "$candidate" ] || continue
    command -v "$candidate" >/dev/null 2>&1 || continue
    if "$candidate" -c "$probe" >/dev/null 2>&1; then
      echo "$candidate"
      return
    fi
  done

  # Nothing claims torch: keep the historical call so the failure is the script's own.
  echo python
}

clean_splat_output() {
  local output_path="$1"
  local clean_path="${output_path%.ply}.clean.ply"
  if [ "$clean_splat" != true ] || [ "${#clean_splat_args[@]}" -eq 0 ]; then
    run_cmd rm -f "$clean_path" # filtered from the export this one replaces
    return 0
  fi
  if [ ! -f "$output_path" ]; then
    return 0
  fi
  # Never touch the raw checkpoint: removed Gaussians cannot be recovered, so
  # the cleaned result goes to a sibling file and splat.ply stays pristine.
  run_cmd "$(nerfstudio_python)" "$script_dir/clean_splat.py" "$output_path" \
    -o "$clean_path" "${clean_splat_args[@]}"
}

sog_output() {
  local ply_path="$1"
  local clean_path="${ply_path%.ply}.clean.ply"
  local source_path="$ply_path"
  if [ "$clean_splat" = true ] && [ -f "$clean_path" ]; then
    source_path="$clean_path"
  fi
  if [ "$sog_requested" != true ] || [ ! -f "$source_path" ]; then
    return 0
  fi
  # Pinned, and SOG version 2: Spark 2.4 and older viewers can't read the tool's default, version 3.
  local tool=(npx -y @playcanvas/splat-transform@3.13.1)
  if command -v splat-transform >/dev/null; then
    tool=(splat-transform) # the image has no npx
  fi
  run_cmd "${tool[@]}" --sog-version 2 -w "$source_path" "${ply_path%.ply}.sog"
}

# Options shape an export only when it is made: a finished output is kept whatever a later run asks for. So
# export_options.txt in the run folder keeps what each output was made with, and a run that skips an output
# says which of its options differ.
option_changes=()
options_unrecorded=false

# One line per option in ARGS, the flag and its values; --data shapes nothing.
option_lines() {
  local line="" arg
  for arg in "$@" --; do
    if [[ "$arg" == --* ]]; then
      case "$line" in
        ""|"--data "*) ;;
        *) echo "$line" ;;
      esac
      line="$arg"
    else
      line+=" $arg"
    fi
  done
}

# record_options OUTPUT ARGS...: OUTPUT was just made with ARGS.
record_options() {
  local file="$exp_path/export_options.txt" output
  output="$(basename "$1")"
  shift
  {
    if [ -f "$file" ]; then
      awk -v output="$output" '$1 != output' "$file"
    fi
    echo "$output"
    option_lines "$@" | sed "s/^/$output /"
  } >"$file.new"
  mv "$file.new" "$file"
}

# compare_options OUTPUT ARGS...: OUTPUT is kept; note how ARGS differ from what it was made with.
compare_options() {
  local file="$exp_path/export_options.txt" output changes
  output="$(basename "$1")"
  shift
  if [ ! -f "$file" ] || ! awk -v output="$output" '$1 == output { found = 1 } END { exit !found }' "$file"; then
    options_unrecorded=true
    return 0
  fi
  mapfile -t changes < <(awk -v output="$output" '
    function value(line, flag) { line = substr(line, length(flag) + 2); return line == "" ? "set" : line }
    FILENAME == ARGV[1] { if ($1 == output && NF > 1) old[$2] = value(substr($0, length(output) + 2), $2); next }
    { new[$1] = value($0, $1) }
    END {
      for (flag in old) if (!(flag in new)) new[flag] = "default"
      for (flag in new) {
        was = flag in old ? old[flag] : "default"
        if (was != new[flag]) print flag " " was " -> " new[flag]
      }
    }' "$file" <(option_lines "$@") | sort)
  option_changes+=("${changes[@]}")
}

report_kept_options() {
  local list
  if [ "$options_unrecorded" = true ]; then
    echo "[INFO]: The kept export has no record of its options; export --overwrite applies this run's"
  fi
  if [ ${#option_changes[@]} -gt 0 ]; then
    list="$(printf '%s, ' "${option_changes[@]}")"
    echo "[WARN]: Kept the existing export, not rewritten for: ${list%, }. export --overwrite applies these options."
  fi
}

# An SDF post-processing output is current when it exists and is newer than the
# GLB it was made from, so a re-textured mesh.glb reruns what depends on it.
sdf_output_current() {
  local output_path="$1"
  local source_path="$2"
  [ -f "$output_path" ] && [ "${overwrite:-false}" != true ] && [ ! "$source_path" -nt "$output_path" ]
}

# --retopo instant: Instant Meshes rebuilds the marching-cubes mesh from quads (-D: plus a few
# triangles and pentagons, which keeps the face count near the target; without it the count is
# four times that). The texture bake splits them into triangles when it loads the file.
# Off by default: edges run along the surface, which helps editing, but the mesh follows the
# extracted surface less closely than the default simplification (docs/choosing_settings.md).
retopo_sdf_mesh() {
  local input_path="$1"
  local output_path="$2"
  if sdf_output_current "$output_path" "$input_path"; then
    echo "[INFO]: $output_path is current; skipping retopology (use --overwrite to rerun)"
    compare_options "$output_path" --retopo-target "$retopo_target"
    return 0
  fi
  run_task "Rebuilding from quads" instant-meshes "$input_path" -o "$output_path" -f "$retopo_target" -D -d
  record_options "$output_path" --retopo-target "$retopo_target"
}

# The cleanup (on unless --no-clean) writes mesh.clean.glb next to mesh.glb, and
# --delight idarb bakes IDArb's albedo and material onto whichever of the two is
# the final mesh. Both, and --round-base, need the training cameras in the mesh's
# frame, which only the run's dataparser knows, so mesh_frame.py writes them first.
postprocess_sdf_mesh() {
  local exp_path="$1"
  local glb="$exp_path/mesh.glb"
  local frame="$exp_path/mesh_frame.json"
  local final="$glb"
  local clean_path="$exp_path/mesh.clean.glb"
  local delit_path

  if [ "$clean_mesh" != true ] && [ "$delight" = none ] && [ "$round_base" != true ] &&
    [ "$photo_detail" != true ]; then
    return 0
  fi
  if [ ! -f "$glb" ]; then
    echo "[WARN]: $glb not found; skipping mesh cleanup, --delight and --photo-detail"
    return 0
  fi
  if [ -z "$data_path" ] || [ ! -f "$data_path/transforms.json" ]; then
    echo "[WARN]: no data directory with transforms.json for $exp_path;" \
      "skipping mesh cleanup, --delight and --photo-detail"
    return 0
  fi
  local clean_options=()
  if [ "$mask_trim" != true ]; then
    clean_options+=(--no-mask-trim)
  fi
  if [ "$clean_mesh" = true ]; then
    final="$clean_path"
    if sdf_output_current "$clean_path" "$glb"; then
      compare_options "$clean_path" "${clean_options[@]}"
    fi
  fi
  delit_path="${final%.glb}.idarb.glb"
  local detail_source="$final"
  if [ "$delight" != none ]; then
    detail_source="$delit_path"
  fi
  local detail_path="${detail_source%.glb}.photo.glb"
  if { [ "$clean_mesh" != true ] || sdf_output_current "$clean_path" "$glb"; } &&
    { [ "$delight" = none ] || sdf_output_current "$delit_path" "$final"; } &&
    { [ "$photo_detail" != true ] || sdf_output_current "$detail_path" "$detail_source"; } &&
    { [ "$round_base" != true ] || sdf_output_current "$frame" "$glb"; }; then
    echo "[INFO]: Post-processed meshes for $glb are current; skipping (use --overwrite to rerun)"
    return 0
  fi

  run_cmd python "$script_dir/mesh_frame.py" \
    --load-config "$exp_path/config.yml" \
    --data "$data_path" \
    --output "$frame"
  if [ "$clean_mesh" = true ] && ! sdf_output_current "$clean_path" "$glb"; then
    run_task "Removing loose parts" python "$script_dir/clean_mesh.py" "$glb" \
      --frame "$frame" \
      --sparse "$data_path/sparse" \
      --output "$clean_path" \
      "${clean_options[@]}"
    record_options "$clean_path" "${clean_options[@]}"
  fi
  if [ "$delight" = idarb ]; then
    python3 "$script_dir/licences.py" idarb
    local predict_args=()
    if [ "${overwrite:-false}" = true ]; then
      predict_args+=(--overwrite)
    fi
    # IDArb's diffusers needs transformers 4, which conflicts with SAM 3's;
    # the Docker image keeps it in its own venv and points IDARB_PYTHON there.
    run_task "Removing the lighting" "${IDARB_PYTHON:-python}" "$script_dir/idarb_delight.py" predict \
      --frame "$frame" \
      --maps "$exp_path/idarb" \
      "${predict_args[@]}"
    run_cmd python "$script_dir/idarb_delight.py" bake "$final" \
      --frame "$frame" \
      --maps "$exp_path/idarb" \
      --output "$delit_path"
  fi
  if [ "$photo_detail" = true ] && ! sdf_output_current "$detail_path" "$detail_source"; then
    run_task "Adding detail from the photos" python "$script_dir/photo_detail.py" "$detail_source" \
      --frame "$frame" \
      --output "$detail_path"
  fi
}

# What was textured from the mesh before this one moves to previous_export/: it is not this mesh's
# result, and it is not lost before the new one is done.
retire_textures() {
  local exp_path="$1" file old=()
  for file in "$exp_path"/{mesh.obj,mesh_retopo.ply,final_mesh.txt,idarb} "$exp_path"/mesh*.glb "$exp_path"/*.sheet.jpg; do
    [ ! -e "$file" ] || old+=("$file")
  done
  [ ${#old[@]} -gt 0 ] || return 0
  rm -rf "$exp_path/previous_export"
  mkdir "$exp_path/previous_export"
  mv "${old[@]}" "$exp_path/previous_export/"
}

# Remove what was made from a mesh that has been replaced or removed since: it
# would be taken for the current result.
remove_stale_meshes() {
  local exp_path="$1"
  local pair source derived
  [ -f "$exp_path/mesh.glb" ] || return 0
  # "source:suffix of what is made from it", each source before what is made from it
  for pair in mesh:.clean mesh:.idarb mesh.clean:.idarb \
    {mesh,mesh.clean,mesh.idarb,mesh.clean.idarb}:.photo \
    {mesh,mesh.clean,mesh.idarb,mesh.clean.idarb}{,.photo}:{.round,.web} \
    {mesh,mesh.clean,mesh.idarb,mesh.clean.idarb}{,.photo}.round:.web; do
    source="$exp_path/${pair%:*}.glb"
    derived="$exp_path/${pair%:*}${pair#*:}.glb"
    if [ -f "$derived" ] && { [ ! -f "$source" ] || [ "$source" -nt "$derived" ]; }; then
      run_cmd rm -f "$derived"
    fi
  done
  for derived in "$exp_path"/mesh*.lod*.glb; do
    source="${derived%.lod*.glb}.glb"
    if [ -f "$derived" ] && { [ ! -f "$source" ] || [ "$source" -nt "$derived" ]; }; then
      run_cmd rm -f "$derived"
    fi
  done
}

# The mesh that cleanup and --delight leave as the result.
sdf_final_mesh() {
  local exp_path="$1"
  local final="$exp_path/mesh.glb"
  if [ "$clean_mesh" = true ] && [ -f "$exp_path/mesh.clean.glb" ]; then
    final="$exp_path/mesh.clean.glb"
  fi
  if [ "$delight" != none ] && [ -f "${final%.glb}.idarb.glb" ]; then
    final="${final%.glb}.idarb.glb"
  fi
  if [ "$photo_detail" = true ] && [ -f "${final%.glb}.photo.glb" ]; then
    final="${final%.glb}.photo.glb"
  fi
  echo "$final"
}

# round_base.py exits with 3 and writes nothing for a model without a round base,
# which must not fail the export.
replace_base() {
  local status=0
  python "$script_dir/round_base.py" "$@" || status=$?
  [ "$status" = 3 ] || return "$status"
}

# Whether OUTPUT was last made with exactly ARGS (nothing recorded is no args).
made_with() {
  local file="$exp_path/export_options.txt" output made=""
  output="$(basename "$1")"
  shift
  if [ -f "$file" ]; then
    made="$(awk -v output="$output" '$1 == output && NF > 1 { print substr($0, length(output) + 2) }' "$file")"
  fi
  [ "$made" = "$(option_lines "$@")" ]
}

# --matte and --no-matte: the paint of the final mesh, changed in place. matte.py leaves a file that is
# as asked for alone, so what was made from it stays current.
paint_output() {
  local final mesh meshes matte_options=()
  final="$(sdf_final_mesh "$1")"
  if [ "$matte" = keep ] || [ ! -f "$final" ]; then
    return 0
  fi
  if [ "$matte" = off ]; then
    matte_options=(--off)
  fi
  # And what an earlier export made from any mesh, so that none of it counts as out of date.
  meshes=("$final")
  for mesh in "$1"/mesh*.glb; do
    [ "$mesh" = "$final" ] || meshes+=("$mesh")
  done
  run_cmd python "$script_dir/matte.py" "${meshes[@]}" "${matte_options[@]}"
}

# --round-base: the final mesh once more with an exact rim and underside of its
# round base (*.round.glb). It takes seconds, so another --base-diameter makes it again.
round_base_output() {
  local exp_path="$1"
  local final rounded
  local frame_args=() size_args=()
  final="$(sdf_final_mesh "$exp_path")"
  rounded="${final%.glb}.round.glb"
  if [ "$drop_round_base" = true ]; then
    run_cmd rm -f "$rounded" "${rounded%.glb}.web.glb"
  fi
  if [ "$round_base" != true ] || [ ! -f "$final" ]; then
    return 0
  fi
  if [ -n "$base_diameter" ]; then
    size_args=(--diameter "$base_diameter")
  fi
  if sdf_output_current "$rounded" "$final" && made_with "$rounded" "${size_args[@]}"; then
    echo "[INFO]: $rounded is current; skipping (use --overwrite to rerun)"
  else
    run_cmd rm -f "$rounded" "${rounded%.glb}.web.glb"
    if [ -f "$exp_path/mesh_frame.json" ]; then
      frame_args=(--frame "$exp_path/mesh_frame.json")
    fi
    run_task "Replacing the base" replace_base "$final" --output "$rounded" "${frame_args[@]}" "${size_args[@]}"
    if [ -f "$rounded" ]; then
      record_options "$rounded" "${size_args[@]}"
    fi
  fi
  if [ -f "$rounded" ]; then
    offer mesh "$rounded"
    shown_mesh="$rounded"
  else
    echo "[WARN]: No round base found: the figure keeps its own base${base_diameter:+ and has no real size}."
  fi
}

# Say how many of the extracted triangles the textured mesh keeps, never reduce it silently.
log_kept_triangles() {
  local mesh_path="$1"
  local count
  if [ "$retopo" != off ]; then
    return 0
  fi
  count="$(LC_ALL=C sed -n '/^element face /{s/^element face //p;q};/^end_header/q' "$mesh_path")"
  if [ "$target_num_faces" = None ]; then
    echo "[INFO]: Keeping all ${count:-its} triangles of $mesh_path (--target-num-faces <int> reduces them)"
  else
    echo "[INFO]: Reducing the ${count:-} triangles of $mesh_path to at most $target_num_faces;" \
      "--target-num-faces 0 keeps them all"
  fi
}

# A mesh without a picture is still a result, so a failure only warns.
draw_sheet() {
  python "$script_dir/sheet.py" "$@" || echo "[WARN]: The picture sheet failed; the mesh is complete."
}

# One picture of the finished mesh beside its photos (sheet.py), unless --no-sheet.
sheet_output() {
  local exp_path="$1"
  local frame="$exp_path/mesh_frame.json"
  local picture
  if [ "$sheet" != true ] || [ ! -f "$shown_mesh" ]; then
    return 0
  fi
  if [ ! -f "$frame" ]; then
    echo "[INFO]: No picture sheet: it needs the cameras in $frame, which the mesh cleanup writes."
    return 0
  fi
  picture="${shown_mesh%.glb}.sheet.jpg"
  if sdf_output_current "$picture" "$shown_mesh"; then
    echo "[INFO]: $picture is current; skipping (use --overwrite to rerun)"
  else
    run_cmd rm -f "$picture"
    run_task "Drawing the picture sheet" draw_sheet "$shown_mesh" --frame "$frame" --output "$picture"
  fi
  offer sheet "$picture"
}

make_levels() {
  python "$script_dir/lod.py" "$@" || echo "[WARN]: The coarser levels failed; the mesh is complete."
}

# --lod: coarser copies of the finished mesh (lod.py), each simplified from it, with its textures.
lod_output() {
  local count level missing=()
  if [ ${#lod_counts[@]} -eq 0 ] || [ ! -f "$shown_mesh" ]; then
    return 0
  fi
  for count in "${lod_counts[@]}"; do
    if ! sdf_output_current "${shown_mesh%.glb}.lod$count.glb" "$shown_mesh"; then
      missing+=("$count")
    fi
  done
  if [ ${#missing[@]} -gt 0 ]; then
    run_task "Writing coarser levels" make_levels "$shown_mesh" "${missing[@]}"
  fi
  for count in "${lod_counts[@]}"; do
    level="${shown_mesh%.glb}.lod$count.glb"
    if [ -f "$level" ]; then
      offer mesh "$level"
    fi
  done
}

# The final mesh once more as a small file for web pages: every triangle, compressed geometry and
# textures (viewer/backend/mini_mesh_viewer/web_copy.py).
web_copy_output() {
  local exp_path="$1"
  local final web_path
  final="$(sdf_final_mesh "$exp_path")"
  if [ "$web_copy" != true ] || [ ! -f "$final" ]; then
    return 0
  fi
  if [ "$round_base" = true ] && [ -f "${final%.glb}.round.glb" ]; then
    final="${final%.glb}.round.glb"
  fi
  web_path="${final%.glb}.web.glb"
  if sdf_output_current "$web_path" "$final"; then
    echo "[INFO]: $web_path is current; skipping (use --overwrite to rerun)"
  else
    run_task "Writing the web copy" python "$script_dir/web_copy.py" "$final" --output "$web_path"
  fi
  offer mesh "$web_path"
}

nerf_export_output_path() {
  local exp_path="$1"
  local model_name="$2"
  local method="$3"

  if [[ "$model_name" == *splat* ]]; then
    echo "$exp_path/splat.ply"
  elif [ "$method" = pointcloud ]; then
    echo "$exp_path/point_cloud.ply"
  elif [ "$method" = tsdf ]; then
    echo "$exp_path/tsdf_mesh.ply"
  else
    echo "$exp_path/poisson_mesh.ply"
  fi
}

orbit_frames_output_path() {
  local exp_path="$1"
  echo "$exp_path/orbit_frames"
}

# Offer what texturing wrote to the viewer: the OBJ with its material and maps, and the GLB.
offer_textured_mesh() {
  offer mesh "$1/mesh.obj" "$1"/*.mtl "$1"/*.png
  offer mesh "$1/mesh.glb"
}

infer_data_path() {
  local candidate="$1"

  while [ "$candidate" != "/" ] && [ -n "$candidate" ]; do
    if [ -f "$candidate/transforms.json" ]; then
      echo "$candidate"
      return 0
    fi
    candidate="$(dirname "$candidate")"
  done
}

# should_run_export OUTPUT ARGS...: no if OUTPUT exists and there is no --overwrite; ARGS would shape it.
should_run_export() {
  local output_path="$1"
  shift
  if [ -f "$output_path" ] && [ "${overwrite:-false}" != true ]; then
    echo "[INFO]: Export output $output_path already exists; skipping (use --overwrite to rerun)"
    compare_options "$output_path" "$@"
    return 1
  fi
  return 0
}

should_run_export_dir() {
  local output_path="$1"
  local existing_output

  if [ -d "$output_path" ]; then
    existing_output="$(find "$output_path" -mindepth 1 -maxdepth 1 -print -quit)"
    if [ -n "$existing_output" ] && [ "${overwrite:-false}" != true ]; then
      echo "[INFO]: Export output $output_path already exists; skipping (use --overwrite to rerun)"
      return 1
    fi
  fi
  return 0
}

# Orbit frames are the one export whose contents depend on a format flag, so a
# directory left over from an earlier format is not the output that was asked
# for. Rendering into it anyway would mix .jpg and .png in one sequence, and a
# consumer globbing for either would then read a set that is part one and part
# the other.
should_run_orbit_export() {
  local output_path="$1"
  local want="$2"
  local stale

  if [ -d "$output_path" ] && [ "${overwrite:-false}" = true ]; then
    # Re-rendering into frames of the other format would leave one sequence
    # holding both, so the old ones go before the new ones land.
    find "$output_path" -mindepth 1 -maxdepth 1 \
      \( -iname '*.jpg' -o -iname '*.jpeg' -o -iname '*.png' \) -delete
  fi

  should_run_export_dir "$output_path" || {
    if [ "$want" = png ]; then
      stale="$(find "$output_path" -mindepth 1 -maxdepth 1 \
        \( -iname '*.jpg' -o -iname '*.jpeg' \) -print -quit)"
    else
      stale="$(find "$output_path" -mindepth 1 -maxdepth 1 -iname '*.png' -print -quit)"
    fi
    if [ -n "$stale" ]; then
      echo "[WARN]: those frames are not $want; --overwrite re-renders them in the requested format"
    fi
    return 1
  }
  return 0
}

run_nerfstudio_orbit_frames_export() {
  local exp_path="$1"
  local output_path
  output_path="$(orbit_frames_output_path "$exp_path")"

  if should_run_orbit_export "$output_path" "$orbit_image_format"; then
    if [ -n "$data_path" ]; then
      run_cmd python "$script_dir/render_nerfstudio_orbit.py" \
        --load-config "$exp_path/config.yml" \
        --output-path "$output_path" \
        --data "$data_path" \
        --image-format "$orbit_image_format" \
        --seconds 30 \
        --frame-rate 1
    else
      run_cmd ns-render spiral \
        --load-config "$exp_path/config.yml" \
        --output-path "$output_path" \
        --output-format images \
        --image-format "$orbit_image_format" \
        --seconds 30 \
        --frame-rate 1
    fi
  fi
}

# 10 s along the photos in the order of their names, at most 1280 pixels wide or high.
run_nerfstudio_video_export() {
  local exp_path="$1"
  local output_path="$exp_path/camera_path.mp4"

  if should_run_export "$output_path"; then
    run_cmd python "$script_dir/camera_path.py" "$exp_path" --data "$data_path" \
      --frames 240 --max-size 1280
    run_task "Rendering the video" python "$script_dir/render_nerfstudio_orbit.py" \
      --load-config "$exp_path/config.yml" \
      --camera-path "$exp_path/camera_path.json" \
      --output-path "$output_path" \
      --data "$data_path"
  fi
  offer video "$output_path"
}

run_sdf_orbit_frames_export() {
  local exp_path="$1"
  local output_path
  local sdf_render_args=()
  output_path="$(orbit_frames_output_path "$exp_path")"

  if [ -n "$data_path" ]; then
    sdf_render_args+=("--data" "$data_path")
  fi

  if [ "$orbit_image_format" != jpeg ]; then
    echo "[WARN]: sdf-render has no image format option; SDF orbit frames stay JPEG"
  fi

  if should_run_orbit_export "$output_path" jpeg; then
    run_cmd sdf-render \
      --load-config "$exp_path/config.yml" \
      --traj spiral \
      --output-path "$output_path" \
      --output-format images \
      "${sdf_render_args[@]}"
  fi
}

validate_export_method() {
  local method_name="$1"
  case "$method_name" in
    poisson|tsdf|pointcloud|video|orbit-frames) ;;
    "") echo "[ERROR]: --method requires at least one value"; exit 1 ;;
    *) echo "[ERROR]: --method must be one of: poisson, tsdf, pointcloud, video, orbit-frames"; exit 1 ;;
  esac
}

add_export_methods() {
  local raw="$1"
  local method_name

  method_requested=true
  while true; do
    method_name="${raw%%,*}"
    validate_export_method "$method_name"
    if [ "$method_name" = orbit-frames ]; then
      orbit_frames_requested=true
    elif [ "$method_name" = video ]; then
      video_requested=true
    else
      nerf_methods+=("$method_name")
    fi
    if [[ "$raw" != *,* ]]; then
      break
    fi
    raw="${raw#*,}"
  done
}

function show_help {
  echo "Usage: export.sh <exp_path> [export_args...]"
  echo
  echo "This script automates the export process for the pipeline."
  echo "It loads the experiment configuration and executes mesh extraction and texturing."
  echo
  echo "Arguments:"
  echo "  <exp_path>                Path to the experiment directory (must contain config.yml)"
  echo "  [export_args...]          Additional options for export:"
  echo "                              --resolution <int>                        Marching cubes resolution, a multiple of 512 (default: 1024)"
  echo "                              --bounding-box-min <float float float>    Minimum bounding box (default: -1 -1 -1)"
  echo "                              --bounding-box-max <float float float>    Maximum bounding box (default: 1 1 1)"
  echo "                              --marching-cube-threshold <float>         Isosurface threshold (default: 0.0)"
  echo "                              --px-per-uv-triangle <int>                Pixels per UV triangle, NeRF exports only (default: 4)"
  echo "                              --num-pixels-per-side <int>               Pixels per side (default: 2048)"
  echo "                              --target-num-faces <int>                  Reduce the mesh to this many triangles; 0 keeps all"
  echo "                                                                        (default: 0 for SDF models, 50000 for NeRF exports)"
  echo "                              --lod <int>                               SDF only: a coarser copy with this many triangles beside the mesh;"
  echo "                                                                        repeat for more levels (mesh[.clean][.round].lod<int>.glb)"
  echo "                              --retopo <off|instant>                    SDF only: rebuild the mesh from quads with Instant Meshes (mesh_retopo.ply)"
  echo "                                                                        and texture that instead of the simplified mesh (default: off)"
  echo "                              --retopo-target <int>                     Quads for --retopo, about twice as many triangles (default: 50000);"
  echo "                                                                        replaces --target-num-faces"
  echo "                              --use-average-appearance-embedding <bool> Use average appearance embedding (default: True)"
  echo "                              --num-cameras <int>                       Training cameras averaged per texel for texturing (default: 3)"
  echo "                              --pad-px <int>                            Chart edge dilation pixels (default: 32)"
  echo "                              --normal-map-convention <string>          Normal map convention: opengl, directx (default: opengl)"
  echo "                              --appearance-mode <mean|index>            Appearance bake mode for splatfacto-w-light (default: mean)"
  echo "                              --appearance-idx <int>                    Camera index for appearance embedding"
  echo "                              --method <string[,string...]>             Export method(s): poisson, tsdf, pointcloud, video, orbit-frames (default: poisson for NeRF)"
  echo "                              --orbit-image-format <jpeg|png>           Orbit frame format for NeRF/splat exports (default: jpeg)"
  echo "                              --obb-center <float float float>          Center of crop box, turns cropping on (default: 0 0 0)"
  echo "                              --obb-rotation <float float float>        Rotation of crop box, turns cropping on (default: 0 0 0)"
  echo "                              --obb-scale <float float float>           Size of crop box, turns cropping on (default: 1 1 1)"
  echo "                                                                        Nothing is cropped unless one of these is given"
  echo "                              --downscale-factor <int>                  Image downscale factor for TSDF extraction (default: 2)"
  echo "                              --normal-fd-step <float|None>             SDF normal map from SDF finite differences over this share of the mesh diagonal;"
  echo "                                                                        None bakes the analytic gradient (default: 0.001)"
  echo "                              --delight <none|idarb>                    SDF only: bake IDArb's albedo, roughness and metallic onto the mesh"
  echo "                                                                        (idarb: weights without a licence)"
  echo "                                                                        (needs masked data and a GPU; writes mesh[.clean].idarb.glb; default: none)"
  echo "                              --photo-detail                            SDF only: fine detail of the photos on the trained base colour"
  echo "                                                                        (needs sharp photos; writes mesh[.clean][.idarb].photo.glb)"
  echo "                              --no-web-copy                             SDF only: skip the compressed copy of the final mesh"
  echo "                                                                        for web pages (mesh[.clean][.idarb].web.glb)"
  echo "                              --no-sheet                                SDF only: skip the picture of photos beside the model"
  echo "                                                                        (mesh[.clean].sheet.jpg)"
  echo "                              --round-base, --no-round-base             SDF only: give a miniature's round base an exact rim and underside"
  echo "                                                                        (writes mesh[.clean][.idarb].round.glb; default: off)"
  echo "                              --base-diameter <mm>                      SDF only: scale so the round base is this wide; implies --round-base"
  echo "                              --matte, --no-matte                       SDF only: metalness 0 and roughness 0.72 on the final mesh, or"
  echo "                                                                        the trained values back (default: as trained)"
  echo "                              --no-clean                                Skip SDF mesh cleanup (mesh.clean.glb) and any --clean-* splat filter after export"
  echo "                              --no-mask-trim                            SDF only: keep solid pieces that the masks rule out"
  echo "                              --clean-opacity <float>                   Drop Gaussians below this opacity, e.g. 0.05 (default: off)"
  echo "                              --clean-crop-quantile <float>             Keep Gaussians within this distance quantile of the subject (default: off)"
  echo "                              --clean-crop-radius <float>               Explicit crop radius, overrides the quantile"
  echo "                              --clean-crop-centre <x,y,z>               Explicit crop centre (default: median of visible Gaussians)"
  echo "                              --clean-max-scale-quantile <float>        Drop Gaussians above this size quantile (default: off)"
  echo "                              --clean-max-anisotropy <float>            Drop Gaussians above this axis ratio (default: off)"
  echo "                              --clean-sor                               Statistical outlier removal on centres (needs scipy)"
  echo "                              --clean-sor-neighbours <int>              Neighbours per outlier test (default: 16)"
  echo "                              --clean-sor-std-ratio <float>             Outlier cut in std devs (default: 2.0)"
  echo "                              --sog                                     Also write a compressed .sog web asset next to the splat PLY"
  echo "                              --mesh-only                               Extract mesh but skip texturing (SDF only)"
  echo "                              --texture-only                            Texture existing mesh, skip extraction (SDF only)"
  echo "                              --input-mesh-filename <path>              Custom mesh file for texturing (requires --texture-only)"
  echo "                              --overwrite                               Overwrite existing files"
  echo "                              --verbose                                 Enable verbose output"
  echo "                              --data <path>                             Override data path (for Docker/local portability)"
  echo "                              --help                                    Show this help message"
  echo
  exit 0
}

if [ "$#" -lt 1 ]; then
  show_help
fi

for arg in "$@"; do
  if [ "$arg" == "--help" ]; then
    show_help
  fi
done

exp_path="$1"
shift
export_args=("$@")
extract_mesh_args=()
# Finite differences keep the hash grid's finest ripple out of the baked normal map, but blur relief finer than two
# steps: at 0.004 of the mesh diagonal the map of a 50,000-face figure was blurrier than the mesh itself.
texture_mesh_args=("${EXPORT_DEFAULTS[@]}" --normal-fd-step 0.001)
nerf_args=()
nerf_tsdf_args=()
splatfactow_args=()
clean_splat_args=()
clean_splat=true
clean_mesh=true
mask_trim=true
web_copy=true
sheet=true
round_base=false
drop_round_base=false
base_diameter=""
lod_counts=()
photo_detail=false
matte=keep
target_num_faces=None
delight=none
retopo=off
retopo_target=50000
nerf_methods=()
method_requested=false
orbit_frames_requested=false
video_requested=false
sog_requested=false
# Delivery frames are what orbit-frames is for, so JPEG stays the default. Frames
# meant to be scored against other renders need png; see docs/evaluation.md.
orbit_image_format=jpeg
# These are the values used when the user asks for a box, not a default box.
# nerfstudio crops only when all three flags are given (exporter.py:619), so
# passing them unconditionally would clip every export to a half-unit cube in a
# frame the dataparser picked by auto-scaling the cameras.
nerf_obb_center=(0 0 0)
nerf_obb_rotation=(0 0 0)
nerf_obb_scale=(1 1 1)
nerf_obb_requested=false
mesh_only=false
texture_only=false
input_mesh_filename=""
data_path=""

check_options=false
i=0
while [ $i -lt ${#export_args[@]} ]; do
  remaining=$((${#export_args[@]} - i - 1))
  case "${export_args[$i]}" in
    # Read the options and stop: run.sh checks them before it trains.
    --check-options)
      check_options=true
      i=$((i+1))
      ;;
    --resolution|--marching-cube-threshold)
      require_args "${export_args[$i]}" 1 "$remaining"
      extract_mesh_args+=("${export_args[$i]}" "${export_args[$((i+1))]}")
      i=$((i+2))
      ;;
    --downscale-factor)
      require_args "${export_args[$i]}" 1 "$remaining"
      nerf_tsdf_args+=("${export_args[$i]}" "${export_args[$((i+1))]}")
      i=$((i+2))
      ;;
    --bounding-box-min|--bounding-box-max)
      require_args "${export_args[$i]}" 3 "$remaining"
      extract_mesh_args+=("${export_args[$i]}" "${export_args[$((i+1))]}" "${export_args[$((i+2))]}" "${export_args[$((i+3))]}")
      nerf_tsdf_args+=("${export_args[$i]}" "${export_args[$((i+1))]}" "${export_args[$((i+2))]}" "${export_args[$((i+3))]}")
      i=$((i+4))
      ;;
    --target-num-faces)
      require_args "${export_args[$i]}" 1 "$remaining"
      target_num_faces="${export_args[$((i+1))]}"
      if [ "$target_num_faces" = 0 ]; then
        target_num_faces=None
      fi
      nerf_args+=("${export_args[$i]}" "$target_num_faces")
      i=$((i+2))
      ;;
    --num-pixels-per-side)
      require_args "${export_args[$i]}" 1 "$remaining"
      texture_mesh_args+=("${export_args[$i]}" "${export_args[$((i+1))]}")
      nerf_args+=("${export_args[$i]}" "${export_args[$((i+1))]}")
      i=$((i+2))
      ;;
    # ns-export's UV layout only; sdfstudio's texture bake has no such option.
    --px-per-uv-triangle)
      require_args "${export_args[$i]}" 1 "$remaining"
      nerf_args+=("${export_args[$i]}" "${export_args[$((i+1))]}")
      i=$((i+2))
      ;;
    # sdfstudio's texture bake only; ns-export rejects them.
    --num-cameras|--pad-px|--normal-fd-step)
      require_args "${export_args[$i]}" 1 "$remaining"
      texture_mesh_args+=("${export_args[$i]}" "${export_args[$((i+1))]}")
      i=$((i+2))
      ;;
    --appearance-idx|--appearance-index)
      require_args "${export_args[$i]}" 1 "$remaining"
      texture_mesh_args+=("--appearance-idx" "${export_args[$((i+1))]}")
      splatfactow_args+=("${export_args[$i]}" "${export_args[$((i+1))]}")
      i=$((i+2))
      ;;
    --appearance-mode)
      require_args "${export_args[$i]}" 1 "$remaining"
      val="${export_args[$((i+1))]}"
      case "$val" in
        mean|index) ;;
        *) echo "[ERROR]: --appearance-mode must be one of: mean, index"; exit 1 ;;
      esac
      splatfactow_args+=("${export_args[$i]}" "$val")
      i=$((i+2))
      ;;
    --normal-map-convention)
      require_args "${export_args[$i]}" 1 "$remaining"
      val="${export_args[$((i+1))]}"
      case "$val" in
        opengl|directx) ;;
        *) echo "[ERROR]: --normal-map-convention must be one of: opengl, directx"; exit 1 ;;
      esac
      texture_mesh_args+=("${export_args[$i]}" "$val")
      i=$((i+2))
      ;;
    --use-average-appearance-embedding)
      require_args "${export_args[$i]}" 1 "$remaining"
      val="${export_args[$((i+1))]}"
      case "$val" in
        True|False|true|false) ;;
        *) echo "[ERROR]: --use-average-appearance-embedding must be True or False"; exit 1 ;;
      esac
      # Remove default value to avoid duplicate
      local_texture_args=()
      for ((j=0; j<${#texture_mesh_args[@]}; j++)); do
        if [ "${texture_mesh_args[$j]}" = "--use-average-appearance-embedding" ]; then
          j=$((j+1))  # Skip the value too
        else
          local_texture_args+=("${texture_mesh_args[$j]}")
        fi
      done
      texture_mesh_args=("${local_texture_args[@]}" "${export_args[$i]}" "$val")
      i=$((i+2))
      ;;
    --method)
      require_args "${export_args[$i]}" 1 "$remaining"
      val="${export_args[$((i+1))]}"
      add_export_methods "$val"
      i=$((i+2))
      ;;
    --orbit-image-format)
      require_args "${export_args[$i]}" 1 "$remaining"
      val="${export_args[$((i+1))]}"
      case "$val" in
        jpeg|png) ;;
        *) echo "[ERROR]: --orbit-image-format must be one of: jpeg, png"; exit 1 ;;
      esac
      orbit_image_format="$val"
      i=$((i+2))
      ;;
    --obb-center|--obb-rotation|--obb-scale)
      require_args "${export_args[$i]}" 3 "$remaining"
      nerf_obb_requested=true
      case "${export_args[$i]}" in
        --obb-center)
          nerf_obb_center=("${export_args[$((i+1))]}" "${export_args[$((i+2))]}" "${export_args[$((i+3))]}")
          ;;
        --obb-rotation)
          nerf_obb_rotation=("${export_args[$((i+1))]}" "${export_args[$((i+2))]}" "${export_args[$((i+3))]}")
          ;;
        --obb-scale)
          nerf_obb_scale=("${export_args[$((i+1))]}" "${export_args[$((i+2))]}" "${export_args[$((i+3))]}")
          ;;
      esac
      i=$((i+4))
      ;;
    --no-clean)
      clean_splat=false
      clean_mesh=false
      i=$((i+1))
      ;;
    --no-mask-trim)
      mask_trim=false
      i=$((i+1))
      ;;
    --no-sheet)
      sheet=false
      i=$((i+1))
      ;;
    --lod)
      require_args "${export_args[$i]}" 1 "$remaining"
      if ! [[ "${export_args[$((i+1))]}" =~ ^[1-9][0-9]*$ ]]; then
        echo "[ERROR]: --lod must be a number of triangles above 0"
        exit 1
      fi
      lod_counts+=("${export_args[$((i+1))]}")
      i=$((i+2))
      ;;
    --photo-detail)
      photo_detail=true
      i=$((i+1))
      ;;
    --no-web-copy)
      web_copy=false
      i=$((i+1))
      ;;
    --round-base)
      round_base=true
      drop_round_base=false
      i=$((i+1))
      ;;
    --no-round-base)
      round_base=false
      drop_round_base=true
      i=$((i+1))
      ;;
    --base-diameter)
      require_args "${export_args[$i]}" 1 "$remaining"
      base_diameter="${export_args[$((i+1))]}"
      if ! [[ "$base_diameter" =~ ^[0-9]+(\.[0-9]+)?$ ]] || [[ "$base_diameter" =~ ^[0.]+$ ]]; then
        echo "[ERROR]: --base-diameter must be a number of millimetres above 0"
        exit 1
      fi
      i=$((i+2))
      ;;
    --matte)
      matte=on
      i=$((i+1))
      ;;
    --no-matte)
      matte=off
      i=$((i+1))
      ;;
    --delight)
      require_args "${export_args[$i]}" 1 "$remaining"
      delight="${export_args[$((i+1))]}"
      case "$delight" in
        none|idarb) ;;
        *) echo "[ERROR]: --delight must be one of: none, idarb"; exit 1 ;;
      esac
      i=$((i+2))
      ;;
    --retopo)
      require_args "${export_args[$i]}" 1 "$remaining"
      retopo="${export_args[$((i+1))]}"
      case "$retopo" in
        off|instant) ;;
        *) echo "[ERROR]: --retopo must be one of: off, instant"; exit 1 ;;
      esac
      i=$((i+2))
      ;;
    --retopo-target)
      require_args "${export_args[$i]}" 1 "$remaining"
      retopo_target="${export_args[$((i+1))]}"
      if ! [[ "$retopo_target" =~ ^[1-9][0-9]*$ ]]; then
        echo "[ERROR]: --retopo-target must be a positive integer"
        exit 1
      fi
      i=$((i+2))
      ;;
    --clean-opacity|--clean-max-scale-quantile|--clean-max-anisotropy|--clean-crop-quantile|--clean-crop-radius|--clean-crop-centre|--clean-sor-neighbours|--clean-sor-std-ratio)
      require_args "${export_args[$i]}" 1 "$remaining"
      clean_splat_args+=("${export_args[$i]/--clean-/--}" "${export_args[$((i+1))]}")
      i=$((i+2))
      ;;
    --clean-sor)
      clean_splat_args+=("--sor")
      i=$((i+1))
      ;;
    --sog)
      sog_requested=true
      i=$((i+1))
      ;;
    --mesh-only)
      mesh_only=true
      i=$((i+1))
      ;;
    --texture-only)
      texture_only=true
      i=$((i+1))
      ;;
    --input-mesh-filename)
      require_args "${export_args[$i]}" 1 "$remaining"
      input_mesh_filename="${export_args[$((i+1))]}"
      i=$((i+2))
      ;;
    --overwrite)
      overwrite=true
      i=$((i+1))
      ;;
    --verbose)
      verbose=true
      i=$((i+1))
      ;;
    --data)
      require_args "${export_args[$i]}" 1 "$remaining"
      data_path="${export_args[$((i+1))]}"
      extract_mesh_args+=("${export_args[$i]}" "${export_args[$((i+1))]}")
      texture_mesh_args+=("${export_args[$i]}" "${export_args[$((i+1))]}")
      i=$((i+2))
      ;;
    *)
      echo "[ERROR]: Unknown option: ${export_args[$i]} (see --help)" >&2
      exit 1
      ;;
  esac
done

if [ -n "$base_diameter" ]; then
  if [ "$drop_round_base" = true ]; then
    echo "[WARN]: --base-diameter has no effect with --no-round-base"
  else
    round_base=true
  fi
fi

if [ "$check_options" = true ]; then
  exit 0
fi

# One box for every exporter. Any single flag turns the box on and the other two
# keep their values, since nerfstudio ignores a partial triplet entirely.
nerf_obb_args=()
if [ "$nerf_obb_requested" = true ]; then
  nerf_obb_args=(
    --obb-center "${nerf_obb_center[@]}"
    --obb-rotation "${nerf_obb_rotation[@]}"
    --obb-scale "${nerf_obb_scale[@]}"
  )
fi

if [ -f "$exp_path/config.yml" ]; then
  if [[ ${#export_args[@]} -gt 0 ]]; then
    echo "[INFO]: Export args: ${export_args[*]}"
  fi
  if [ -z "$data_path" ]; then
    data_path="$(infer_data_path "$exp_path")"
  fi
  if [ "$method_requested" != true ] && [[ ${#nerf_methods[@]} -eq 0 ]]; then
    nerf_methods=(poisson)
  fi
  model_name="$(experiment_model_name "$exp_path")"
  # export_step notes the checkpoint the exports here were made from: after more training all of
  # them are made again.
  made_from="$(python3 "$script_dir/run_record.py" made-from "$exp_path")"
  if [ -n "$made_from" ] && [ -f "$exp_path/export_step" ] && [ "$(<"$exp_path/export_step")" != "$made_from" ]; then
    echo "[INFO]: The training went on since the last export; exporting again"
    overwrite=true
  fi
  if [[ "$model_name" == *nerf* ]] || [[ "$model_name" == *splat* ]] || [[ "$model_name" == *ngp* ]]; then
    if [ "$mesh_only" = true ] || [ "$texture_only" = true ] || [ -n "$input_mesh_filename" ]; then
      echo "[ERROR]: --mesh-only/--texture-only/--input-mesh-filename are only supported for SDF experiments."
      exit 1
    fi
    if [ "$delight" != none ]; then
      echo "[ERROR]: --delight is only supported for SDF experiments."
      exit 1
    fi
    if [ "$photo_detail" = true ]; then
      echo "[ERROR]: --photo-detail is only supported for SDF experiments."
      exit 1
    fi
    if [ "$retopo" != off ]; then
      echo "[ERROR]: --retopo is only supported for SDF experiments."
      exit 1
    fi
    if [ "$round_base" = true ]; then
      echo "[ERROR]: --round-base and --base-diameter are only supported for SDF experiments."
      exit 1
    fi
    if [ ${#lod_counts[@]} -gt 0 ]; then
      echo "[ERROR]: --lod is only supported for SDF experiments."
      exit 1
    fi
    if [ "$matte" = on ]; then
      echo "[ERROR]: --matte is only supported for SDF experiments."
      exit 1
    fi
    if [ "$model_name" != splatfacto-w-light ] && [[ ${#splatfactow_args[@]} -gt 0 ]]; then
      echo "[ERROR]: --appearance-mode/--appearance-index are only supported for splatfacto-w-light exports."
      exit 1
    fi
    if [[ "$model_name" == *splat* ]]; then
      nerf_output_path="$(nerf_export_output_path "$exp_path" "$model_name" poisson)"
      splat_options=("${nerf_obb_args[@]}" "${splatfactow_args[@]}" "${nerf_args[@]}")
      if [ "$clean_splat" = true ]; then
        splat_options+=("${clean_splat_args[@]/#--/--clean-}")
      fi
      if [ "$sog_requested" = true ]; then
        splat_options+=(--sog)
      fi
      if should_run_export "$nerf_output_path" "${splat_options[@]}"; then
        if [ "$model_name" = splatfacto-w-light ]; then
          run_cmd "$(nerfstudio_python)" "$script_dir/export_splatfactow.py" \
            --load-config "$exp_path/config.yml" \
            --output-dir "$exp_path" \
            "${nerf_obb_args[@]}" \
            "${splatfactow_args[@]}" \
            "${nerf_args[@]}"
        else
          run_cmd ns-export gaussian-splat \
            --load-config "$exp_path/config.yml" \
            --output-dir "$exp_path" \
            "${nerf_obb_args[@]}" \
            "${nerf_args[@]}"
        fi
        clean_splat_output "$nerf_output_path"
        sog_output "$nerf_output_path"
        record_options "$nerf_output_path" "${splat_options[@]}"
      fi
      for splat in "$nerf_output_path" "${nerf_output_path%.ply}.clean.ply" "${nerf_output_path%.ply}.sog"; do
        offer splat "$splat"
      done
      if [ "$orbit_frames_requested" = true ]; then
        run_nerfstudio_orbit_frames_export "$exp_path"
      fi
      if [ "$video_requested" = true ]; then
        run_nerfstudio_video_export "$exp_path"
      fi
    else
      if [ "$video_requested" = true ]; then
        run_nerfstudio_video_export "$exp_path"
      fi
      # Poisson and point cloud want normals: a model that predicts none has Open3D estimate them.
      normal_args=()
      if grep -q 'predict_normals: false' "$exp_path/config.yml"; then
        normal_args=(--normal-method open3d)
      fi
      for method in "${nerf_methods[@]}"; do
        nerf_output_path="$(nerf_export_output_path "$exp_path" "$model_name" "$method")"
        method_options=("${nerf_obb_args[@]}" "${nerf_args[@]}")
        if [ "$method" = tsdf ]; then
          method_options=("${nerf_tsdf_args[@]}" "${nerf_args[@]}")
        fi
        if should_run_export "$nerf_output_path" "${method_options[@]}"; then
          if [ "$method" = pointcloud ]; then
            run_cmd ns-export pointcloud \
              --load-config "$exp_path/config.yml" \
              --output-dir "$exp_path" \
              "${nerf_obb_args[@]}" \
              --std-ratio 1 \
              "${normal_args[@]}" \
              "${nerf_args[@]}"
          elif [ "$method" = tsdf ]; then
            run_cmd ns-export tsdf \
              --load-config "$exp_path/config.yml" \
              --output-dir "$exp_path" \
              --batch-size 1 \
              --resolution 256 256 256 \
              "${nerf_tsdf_args[@]}" \
              "${nerf_args[@]}"
          else
            run_cmd ns-export poisson \
              --load-config "$exp_path/config.yml" \
              --output-dir "$exp_path" \
              --save-point-cloud True \
              "${nerf_obb_args[@]}" \
              --std-ratio 1 \
              --density-quantile 0.01 \
              "${normal_args[@]}" \
              "${nerf_args[@]}"
          fi
          record_options "$nerf_output_path" "${method_options[@]}"
        fi
        case "$method" in
          pointcloud) offer point_cloud "$nerf_output_path" ;;
          tsdf) offer mesh "$nerf_output_path" ;;
          *)
            offer mesh "$nerf_output_path"
            offer point_cloud "$exp_path/point_cloud.ply"
            ;;
        esac
        offer_textured_mesh "$exp_path"
      done
      if [ "$orbit_frames_requested" = true ]; then
        run_nerfstudio_orbit_frames_export "$exp_path"
      fi
    fi
  else
    if [ "$mesh_only" = true ] && [ "$texture_only" = true ]; then
      echo "[ERROR]: --mesh-only and --texture-only cannot be used together"
      exit 1
    fi
    if [ -n "$input_mesh_filename" ] && [ "$texture_only" != true ]; then
      echo "[ERROR]: --input-mesh-filename requires --texture-only for SDF experiments"
      exit 1
    fi
    if [ "$mesh_only" = true ] && [ "$delight" != none ]; then
      echo "[ERROR]: --delight needs the textured mesh; drop --mesh-only"
      exit 1
    fi
    if [ "$mesh_only" = true ] && [ "$round_base" = true ]; then
      echo "[ERROR]: --round-base needs the textured mesh; drop --mesh-only"
      exit 1
    fi
    if [ "$retopo" != off ]; then
      if [ "$texture_only" = true ]; then
        echo "[ERROR]: --retopo runs after mesh extraction; drop --texture-only"
        exit 1
      fi
      if ! command -v instant-meshes >/dev/null 2>&1; then
        echo "[ERROR]: --retopo instant needs the instant-meshes binary on PATH; see docs/installation.md"
        exit 1
      fi
    fi

    default_mesh_path="$exp_path/mesh.ply"

    # What shapes mesh.obj and mesh.glb, once the target and the input mesh are settled.
    texture_options() {
      shaping=("${texture_mesh_args[@]}")
      if [ "$target_num_faces" != None ]; then
        shaping+=(--target-num-faces "$target_num_faces")
      fi
      if [ "$retopo" != off ]; then
        shaping+=(--retopo "$retopo")
      fi
      if [ -n "$input_mesh_filename" ]; then
        shaping+=(--input-mesh-filename "$input_mesh_filename")
      fi
    }

    if [ "$texture_only" = true ]; then
      if [ -n "$input_mesh_filename" ]; then
        # Resolve relative paths against exp_path
        if [[ "$input_mesh_filename" = /* ]]; then
          mesh_path="$input_mesh_filename"
        else
          mesh_path="$exp_path/$input_mesh_filename"
        fi
      else
        mesh_path="$default_mesh_path"
      fi
      if [ ! -f "$mesh_path" ]; then
        echo "[ERROR]: Mesh file $mesh_path not found"
        exit 1
      fi
      if [ ! -f "$exp_path/mesh.obj" ] || [ "${overwrite:-false}" = true ]; then
        log_kept_triangles "$mesh_path"
        run_task "Making the texture" sdf-texture-mesh \
          --load-config "$exp_path/config.yml" \
          --output-dir "$exp_path" \
          --input-mesh-filename "$mesh_path" \
          --target-num-faces "$target_num_faces" \
          "${texture_mesh_args[@]}"
        texture_options
        record_options "$exp_path/mesh.obj" "${shaping[@]}"
      else
        texture_options
        compare_options "$exp_path/mesh.obj" "${shaping[@]}"
      fi
    else
      if [ ! -f "$default_mesh_path" ] || [ "${overwrite:-false}" = true ]; then
        # Under another name until it is all there, so a stop leaves the last one.
        run_task "Extracting the surface" sdf-extract-mesh \
          --load-config "$exp_path/config.yml" \
          --output-path "$exp_path/mesh.part.ply" \
          "${extract_mesh_args[@]}"
        if [ -f "$exp_path/mesh.part.ply" ]; then
          retire_textures "$exp_path"
          mv "$exp_path/mesh.part.ply" "$default_mesh_path"
        fi
        [ -z "$made_from" ] || echo "$made_from" >"$exp_path/export_step"
        record_options "$default_mesh_path" "${extract_mesh_args[@]}"
      else
        compare_options "$default_mesh_path" "${extract_mesh_args[@]}"
      fi
      offer mesh "$default_mesh_path"
      mesh_path="$default_mesh_path"
      if [ "$retopo" != off ] && [ -f "$default_mesh_path" ]; then
        mesh_path="$exp_path/mesh_retopo.ply"
        retopo_sdf_mesh "$default_mesh_path" "$mesh_path"
        offer mesh "$mesh_path"
        # Simplifying the quads again would undo them.
        target_num_faces=None
      fi
      if [ "$mesh_only" != true ]; then
        if [ -f "$default_mesh_path" ]; then
          if [ ! -f "$exp_path/mesh.obj" ] || [ "${overwrite:-false}" = true ] ||
            { [ "$retopo" != off ] && [ "$mesh_path" -nt "$exp_path/mesh.obj" ]; }; then
            log_kept_triangles "$mesh_path"
            run_task "Making the texture" sdf-texture-mesh \
              --load-config "$exp_path/config.yml" \
              --output-dir "$exp_path" \
              --input-mesh-filename "$mesh_path" \
              --target-num-faces "$target_num_faces" \
              "${texture_mesh_args[@]}"
            texture_options
            record_options "$exp_path/mesh.obj" "${shaping[@]}"
          else
            texture_options
            compare_options "$exp_path/mesh.obj" "${shaping[@]}"
          fi
        else
          echo "[ERROR]: Mesh file $default_mesh_path not found"
          exit 1
        fi
      fi
    fi
    if [ "$mesh_only" != true ]; then
      offer_textured_mesh "$exp_path"
      postprocess_sdf_mesh "$exp_path"
      paint_output "$exp_path"
      remove_stale_meshes "$exp_path"
      # The mesh the viewer opens first (RANKING in artifacts.py), which score_run.sh scores.
      shown_mesh="$exp_path/mesh.glb"
      for final_mesh in mesh.clean.glb mesh.idarb.glb mesh.clean.idarb.glb; do
        offer mesh "$exp_path/$final_mesh"
        # With --no-clean a cleaned mesh from an earlier export is not the result.
        if [ -f "$exp_path/$final_mesh" ] && { [ "$clean_mesh" = true ] || [[ "$final_mesh" != *.clean* ]]; }; then
          shown_mesh="$exp_path/$final_mesh"
        fi
      done
      if [ "$photo_detail" = true ] && [ -f "${shown_mesh%.glb}.photo.glb" ]; then
        shown_mesh="${shown_mesh%.glb}.photo.glb"
        offer mesh "$shown_mesh"
      fi
      round_base_output "$exp_path"
      if [ -f "$shown_mesh" ]; then
        basename "$shown_mesh" >"$exp_path/final_mesh.txt"
      fi
      lod_output
      web_copy_output "$exp_path"
      sheet_output "$exp_path"
      offer mesh_frame "$exp_path/mesh_frame.json"
    fi
    if [ "$orbit_frames_requested" = true ]; then
      run_sdf_orbit_frames_export "$exp_path"
    fi
    if [ "$video_requested" = true ]; then
      echo "[WARN]: --method video renders NeRF and splat runs only"
    fi
  fi
  if [ "$orbit_frames_requested" = true ]; then
    offer orbit_frames --key orbit_frames "$(orbit_frames_output_path "$exp_path")"/*
  fi
  report_kept_options
  [ -z "$made_from" ] || [ "$texture_only" = true ] || echo "$made_from" >"$exp_path/export_step"
else
  echo "[ERROR]: Config file $exp_path/config.yml not found"
  exit 1
fi
