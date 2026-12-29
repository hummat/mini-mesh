#!/usr/bin/env bash
set -e

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=scripts/env.sh
source "$script_dir/env.sh"
# shellcheck source=scripts/events.sh
source "$script_dir/events.sh"

FPS=2
FPS_SET=false
FRAMES_TARGET=""
MAX_FRAMES=""
TIME_SLICE=""
HDR=auto
UNIFORM=false
SHOTS=false
OVERWRITE=false
CHECK_OPTIONS=false

function show_help {
  echo "Usage: $0 <video_path> [options]"
  echo
  echo "Options:"
  echo "  --images <path>            Set the path to the output directory for the images (default: <video_dir>/images)"
  echo "  --fps <value>              Set the frame rate for the extracted images (default: $FPS)"
  echo "  --frames <int>             Extract approximately this many frames across the video or time slice"
  echo "  --max-frames <int>         Cap extracted frames by lowering FPS only when needed"
  echo "  --time_slice <start,end>   Extract images between <start> and <end> seconds (e.g. --time_slice 10,20)"
  echo "  --hdr, --no-hdr            Convert the video's HDR colours to SDR, or never (default: convert"
  echo "                             when ffprobe says the video is HDR)"
  echo "  --uniform                  Take the frame at each fixed time step. By default the sharpest"
  echo "                             frame of each 1/FPS window is taken and a clearly blurred one is"
  echo "                             dropped while 32 remain (scripts/sharp_frames.py, needs python3"
  echo "                             with numpy and ffprobe)"
  echo "  --shots                    For an edited video: find its cuts, share the frames out among the"
  echo "                             shots and name them by shot (s01_0001.jpg), so that sfm gives each"
  echo "                             shot its own camera. Pieces under half a second are left out"
  echo "  --overwrite                Overwrite existing images directory without confirmation"
  echo "  --check-options            Exit after checking the options; extracts and removes nothing"
  echo "  --help                     Show this help message and exit"
  exit 0
}

# Check if no arguments are provided
if [[ $# -eq 0 ]]; then
  show_help
fi

# Check if user wants help early
for arg in "$@"; do
  if [[ "$arg" == "--help" ]]; then
    show_help
  fi
done

VIDEO_IN="$1"
if [[ ! -f "$VIDEO_IN" ]]; then
  echo "[ERROR] Video file '$VIDEO_IN' does not exist or is not readable"
  exit 1
fi
VIDEO_DIR="$(dirname "$VIDEO_IN")"
IMAGES="$VIDEO_DIR/images"
shift

while [[ $# -gt 0 ]]; do
  case "$1" in
    --images)
      IMAGES="$2"
      shift 2
    ;;
    --fps)
      FPS="$2"
      if ! [[ "$FPS" =~ ^[0-9]+(\.[0-9]+)?$ ]]; then
        echo "[ERROR] FPS must be a numeric value"
        exit 1
      fi
      FPS_SET=true
      shift 2
    ;;
    --frames)
      FRAMES_TARGET="$2"
      if ! [[ "$FRAMES_TARGET" =~ ^[1-9][0-9]*$ ]]; then
        echo "[ERROR] frames must be a positive integer"
        exit 1
      fi
      shift 2
    ;;
    --max-frames)
      MAX_FRAMES="$2"
      if ! [[ "$MAX_FRAMES" =~ ^[1-9][0-9]*$ ]]; then
        echo "[ERROR] max-frames must be a positive integer"
        exit 1
      fi
      shift 2
    ;;
    --time_slice)
      TIME_SLICE="$2"
      IFS=',' read -r start end <<< "$TIME_SLICE"
      if ! [[ "$start" =~ ^[0-9]+(\.[0-9]+)?$ && "$end" =~ ^[0-9]+(\.[0-9]+)?$ ]]; then
        echo "[ERROR] time_slice values must be numeric (e.g. --time_slice 10,20)"
        exit 1
      fi
      if ! awk -v start="$start" -v end="$end" 'BEGIN { exit !(end > start) }'; then
        echo "[ERROR] time_slice end must be greater than start"
        exit 1
      fi
      shift 2
    ;;
    --hdr)
      HDR=true
      shift
    ;;
    --no-hdr)
      HDR=false
      shift
    ;;
    --uniform)
      UNIFORM=true
      shift
    ;;
    --shots)
      SHOTS=true
      shift
    ;;
    --overwrite)
      OVERWRITE=true
      shift
    ;;
    --check-options)
      CHECK_OPTIONS=true
      shift
    ;;
    *)
      echo "[ERROR] Unknown option: $1 (see --help)" >&2
      exit 1
    ;;
  esac
done

if [[ -n "$FRAMES_TARGET" && "$FPS_SET" = true ]]; then
  echo "[ERROR] --fps and --frames cannot be used together" >&2
  exit 1
fi
if [[ -n "$FRAMES_TARGET" && -n "$MAX_FRAMES" ]]; then
  echo "[ERROR] --frames and --max-frames cannot be used together" >&2
  exit 1
fi
if [[ "$SHOTS" = true && "$UNIFORM" = true ]]; then
  echo "[ERROR] --shots and --uniform cannot be used together" >&2
  exit 1
fi
if [ "$CHECK_OPTIONS" = true ]; then
  exit 0
fi

if ! command -v ffmpeg &> /dev/null; then
  echo "[ERROR] ffmpeg could not be found"
  exit 1
fi

if [ -d "$IMAGES" ]; then
  if [ "$OVERWRITE" = false ]; then
    read -r -p "[WARNING] Directory '$IMAGES' already exists. Continue? (y/N): " confirm
    if ! [[ "$confirm" =~ ^[Yy]$ ]]; then
      exit 0
    fi
  else
    rm -rf "$IMAGES"
    mkdir -p "$IMAGES"
  fi
else
  mkdir -p "$IMAGES"
fi

# The video's properties, for the viewer; a field ffprobe cannot tell stays null.
probe_video() {
  ffprobe -v error -select_streams v:0 -of default=noprint_wrappers=1 \
    -show_entries stream=width,height,avg_frame_rate,nb_frames:format=duration "$VIDEO_IN" |
    awk -F= '
      $1 == "avg_frame_rate" { split($2, r, "/"); if (r[2] > 0) print "fps:=" r[1] / r[2]; next }
      $2 !~ /^[0-9.]+$/ { next }
      $1 == "nb_frames" { print "frames:=" $2; next }
      { print $1 ":=" $2 }'
}
if [[ -n "${MINI_MESH_ATTEMPT_DIR:-}" ]] && command -v ffprobe &> /dev/null; then
  mapfile -t probe < <(probe_video)
  emit video.probe "${probe[@]}"
fi

if [[ -n "$FRAMES_TARGET" || -n "$MAX_FRAMES" || "$UNIFORM" != true ]]; then
  duration=""
  if [[ -n "$TIME_SLICE" ]]; then
    duration="$(awk -v start="$start" -v end="$end" 'BEGIN { printf "%.6f", end - start }')"
  else
    if ! command -v ffprobe &> /dev/null; then
      echo "[ERROR] ffprobe could not be found; frame budgeting and sharp frame selection read the video duration with it (--uniform alone does without)"
      exit 1
    fi
    duration="$(ffprobe -v error -show_entries format=duration -of default=nokey=1:noprint_wrappers=1 "$VIDEO_IN")"
  fi
fi
if [[ -n "$FRAMES_TARGET" ]]; then
  if ! FPS="$(awk -v frames="$FRAMES_TARGET" -v duration="$duration" 'BEGIN { if (duration <= 0) exit 1; printf "%.6f", frames / duration }')"; then
    echo "[ERROR] Could not calculate FPS for --frames $FRAMES_TARGET from duration '$duration'"
    exit 1
  fi
fi
if [[ -n "$MAX_FRAMES" ]]; then
  if ! FPS="$(awk -v fps="$FPS" -v frames="$MAX_FRAMES" -v duration="$duration" 'BEGIN { if (duration <= 0) exit 1; capped = frames / duration; if (fps * duration > frames) printf "%.6f", capped; else print fps }')"; then
    echo "[ERROR] Could not calculate FPS for --max-frames $MAX_FRAMES from duration '$duration'"
    exit 1
  fi
fi

# PQ (HDR10) and HLG are the transfer curves of HDR video.
if [[ "$HDR" = auto ]]; then
  HDR=false
  if command -v ffprobe &> /dev/null; then
    transfer="$(ffprobe -v error -select_streams v:0 -show_entries stream=color_transfer \
      -of default=nokey=1:noprint_wrappers=1 "$VIDEO_IN" || true)"
    if [[ "$transfer" == smpte2084 || "$transfer" == arib-std-b67 ]]; then
      if ffmpeg -hide_banner -filters 2>/dev/null | grep -q ' zscale '; then
        HDR=true
      else
        echo "[WARN]: the video is HDR, but this ffmpeg has no zscale filter; colours are not converted"
      fi
    fi
  fi
fi

hdr_to_sdr=""
if [[ "$HDR" = true ]]; then
  hdr_to_sdr=",zscale=t=linear:npl=100,tonemap=hable:desat=0,zscale=transfer=bt709:matrix=bt709:primaries=bt709,format=yuv420p"
fi

echo "-----------------------------"
echo "Video input:    $VIDEO_IN"
echo "FPS:            $FPS"
[[ -n "$FRAMES_TARGET" ]] && echo "Frames target:  $FRAMES_TARGET"
[[ -n "$MAX_FRAMES" ]] && echo "Max frames:     $MAX_FRAMES"
[[ -n "$TIME_SLICE" ]] && echo "Time slice:     $TIME_SLICE"
$HDR && echo "HDR to SDR:     Enabled"
if [[ "$UNIFORM" = true ]]; then
  echo "Frame choice:   uniform (one per 1/FPS step)"
else
  echo "Frame choice:   sharpest within each 1/FPS window"
fi
[[ "$SHOTS" = true ]] && echo "Shots:          split at cuts"
echo "Images dir:     $IMAGES"
echo "Overwrite dir:  $OVERWRITE"
echo "-----------------------------"

# The select expression for the picked frames on stdin, one index at the start of each line. select's n
# counts the frames reaching it, which is sharp_frames.py's decoding order. The sum of eq(n,i) terms is
# nested as a balanced tree: recent ffmpeg releases refuse an expression nested deeper than 100, which a
# flat sum of 101 terms is.
picked_sum() {
  awk 'function sum(lo, hi,  mid) {
      if (lo == hi) return "eq(n," idx[lo] ")"
      mid = int((lo + hi) / 2)
      return "(" sum(lo, mid) "+" sum(mid + 1, hi) ")"
    }
    NF { idx[n++] = $1 }
    END { print sum(0, n - 1) }'
}

# -fps_mode replaced -vsync in ffmpeg 5.1, and later releases dropped -vsync
fps_mode=-vsync
if ffmpeg -hide_banner -h long 2>/dev/null | grep -q -- "-fps_mode"; then
  fps_mode=-fps_mode
fi
outputs=()
# add_output FILTER NAME: ffmpeg writes the frames FILTER selects as NAME, a pattern for their numbers.
add_output() {
  outputs+=(-q:v 1 -qmin 1 "$fps_mode" vfr -vf "$1$hdr_to_sdr" "$IMAGES/$2")
}

if [[ "$UNIFORM" = true ]]; then
  frame_filter="fps=$FPS"
  if [[ -n "$TIME_SLICE" ]]; then
    frame_filter+=",select='between(t,$start,$end)'"
  fi
  add_output "$frame_filter" "%04d.jpg"
else
  if ! python3 -c "import numpy" 2>/dev/null; then
    echo "[ERROR] picking sharp frames needs python3 with numpy; install it, or pass --uniform" >&2
    exit 1
  fi
  windows="$(awk -v fps="$FPS" -v duration="$duration" 'BEGIN { n = int(fps * duration + 0.5); print (n < 1 ? 1 : n) }')"
  sharp_args=("$VIDEO_IN" --windows "$windows")
  frame_filter=""
  if [[ -n "$TIME_SLICE" ]]; then
    sharp_args+=(--time_slice "$start,$end")
    frame_filter="select='between(t,$start,$end)',"
  fi
  if [[ "$SHOTS" = true ]]; then
    sharp_args+=(--shots)
  fi
  if [[ -n "${MINI_MESH_ATTEMPT_DIR:-}" ]]; then
    sharp_args+=(--scores "$MINI_MESH_ATTEMPT_DIR/artifacts/sharpness.json")
  fi
  picked="$(python3 "$script_dir/sharp_frames.py" "${sharp_args[@]}")"
  # fewer than the windows if blurred picks were dropped
  windows="$(awk 'NF { n++ } END { print n + 0 }' <<< "$picked")"
  # Two picked frames can share a timestamp in a variable-rate video, and vfr would drop one of
  # them; one second apart, none is.
  if [[ "$SHOTS" = true ]]; then
    while read -r shot; do
      add_output "${frame_filter}select='$(awk -v s="$shot" '$2 == s' <<< "$picked" | picked_sum)',setpts=N/TB" \
        "$(printf 's%02d' "$shot")_%04d.jpg"
    done < <(awk 'NF { print $2 }' <<< "$picked" | uniq)
  else
    add_output "${frame_filter}select='$(picked_sum <<< "$picked")',setpts=N/TB" "%04d.jpg"
  fi
fi
watched files video frames "$IMAGES" ${windows:+--total "$windows"} -- \
  ffmpeg -i "$VIDEO_IN" "${outputs[@]}"
